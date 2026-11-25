# SPDX-License-Identifier: MIT

"""A fixed results grid on a model with no continuous state reads each row
after a located event with the state after the event's reset.

Such a model's major step has no solver steps: its rows are written with the
state held at the step's start, up to the step's planned end. A zero crossing
inside the step (a chart's guard on the time, a fault striking) cuts the step
short at the crossing, and the next step starts there from the reset state;
the rows between the crossing and the planned end belong to that next step.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import StateMachineBuilder
from jaxonomy import library as lib
from jaxonomy.framework.event import IntegerTime
from jaxonomy.library.faults import Fault, FaultSpec, check_safe_state, simulate_faults
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal

DT = 0.01
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=DT)


def _changes(t, x):
    x = np.asarray(x).astype(float)
    idx = np.flatnonzero(np.diff(x)) + 1
    return [(float(t[i]), float(x[i])) for i in idx]


def _on_the_grid(changes):
    """Where each change of a run's own record falls on the grid: the first
    instant at or after the event's located time less its edge tolerance (two
    ticks here), on the integer clock."""
    out = []
    for time, value in changes:
        tick = int(IntegerTime.from_decimal(time)) - 2
        k = int(np.ceil(tick / int(IntegerTime.from_decimal(DT))))
        out.append((round(k * DT, 9), value))
    return out


def _rounded(changes):
    return [(round(t, 9), v) for t, v in changes]


def _with(d, **params):
    """The diagram's context with block parameters set, ``block__name=value``."""
    ctx = d.create_context()
    for key, value in params.items():
        block, name = key.split("__")
        sub = d[block].system_id
        ctx = ctx.with_subcontext(sub, ctx[sub].with_parameters({name: value}))
    return ctx


def _fault_model(duration):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="healthy"))
    fault = b.add(Fault("stuck", value=0.0, t_start=5.0, duration=duration, name="fault"))
    b.connect(src.output_ports[0], fault.input_ports[0])
    return b.build(name="root"), fault


@pytest.mark.parametrize("duration", [np.inf, 1.0], ids=["for_good", "for_1s"])
def test_a_fault_reads_struck_on_the_grid_from_its_strike(duration):
    d, fault = _fault_model(duration)
    signals = {"y": fault.output_ports[0], "active": fault.output_ports[1]}
    own = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), recorded_signals=signals)
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), results_options=GRID,
                            recorded_signals=signals)
    t = np.asarray(res.time)
    expected = _on_the_grid(_changes(np.asarray(own.time), own.outputs["y"]))
    assert [v for _, v in expected] == ([0.0, 1.0] if np.isfinite(duration) else [0.0])
    assert expected[0][0] == 5.0
    assert _rounded(_changes(t, res.outputs["y"])) == expected
    assert _rounded(_changes(t, res.outputs["active"])) == _on_the_grid(
        _changes(np.asarray(own.time), own.outputs["active"]))


def _failsafe_chart():
    """Lands 1 s after the link is lost, or at once on a low battery."""
    smb = StateMachineBuilder()
    nominal, wait, land = (smb.add_state(n) for n in ("nominal", "wait", "land"))
    for i, s in enumerate((nominal, wait, land)):
        s.on_entry = [f"mode = {float(i)}"]
    smb.set_initial_state(nominal)
    smb.add_transition(nominal, land, guard="batt < 0.15")
    smb.add_transition(nominal, wait, guard="link < 0.5", actions=["t_mark = t"])
    smb.add_transition(wait, land, guard="batt < 0.15 or t - t_mark >= 1.0")
    smb.add_transition(wait, nominal, guard="link > 0.5")
    b = jaxonomy.DiagramBuilder()
    chart = b.add(smb.build(name="failsafe"))
    port = {p.name: p for p in chart.input_ports}
    b.connect(b.add(lib.Clock(name="clock")).output_ports[0], port["t"])
    for name, healthy in (("link", 1.0), ("batt", 0.8)):
        src = b.add(lib.Constant(healthy, name=f"{name}_healthy"))
        f = b.add(Fault("stuck", value=0.0, name=f"{name}_fault"))
        b.connect(src.output_ports[0], f.input_ports[0])
        b.connect(f.output_ports[0], port[name])
    mode = next(p for p in chart.output_ports if p.name == "mode")
    return b.build(name="root"), mode


def test_a_charts_mode_on_the_grid_matches_its_own_record():
    d, mode = _failsafe_chart()
    specs = [
        FaultSpec("link_fault", t_start=5.0, value=0.0, deadline=1.5, name="link_loss"),
        FaultSpec("link_fault", t_start=5.0, value=0.0, duration=0.5, deadline=1.5, name="link_blip"),
        FaultSpec("batt_fault", t_start=5.0, value=0.1, deadline=0.05, name="battery"),
    ]
    contexts = {
        "link_loss": _with(d, link_fault__t_start=5.0),
        "link_blip": _with(d, link_fault__t_start=5.0, link_fault__duration=0.5),
        "battery": _with(d, batt_fault__t_start=5.0, batt_fault__value=0.1),
    }
    modes = {"link_loss": [1.0, 2.0], "link_blip": [1.0, 0.0], "battery": [2.0]}
    opts = SimulatorOptions(max_major_steps=3000)
    res = simulate_faults(d, specs, (0.0, 12.0), {"mode": mode}, options=opts, results_options=GRID)
    t = np.asarray(res.time)
    for i, spec in enumerate(specs):
        own = jaxonomy.simulate(d, contexts[spec.name], (0.0, 12.0), options=opts,
                                recorded_signals={"mode": mode})
        expected = _on_the_grid(_changes(np.asarray(own.time), own.outputs["mode"]))
        assert [v for _, v in expected] == modes[spec.name], spec.name
        assert _rounded(_changes(t, res.outputs["mode"][i])) == expected, spec.name
    landed = {o.name: o for o in check_safe_state(res, specs, lambda row: row["mode"] == 2.0)}
    assert landed["link_loss"].passed and 6.0 <= landed["link_loss"].t_safe <= 6.0 + DT + 1e-9
    assert landed["battery"].passed and 5.0 <= landed["battery"].t_safe <= 5.0 + DT + 1e-9
    assert not landed["link_blip"].passed and landed["link_blip"].t_safe is None
