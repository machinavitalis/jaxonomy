# SPDX-License-Identifier: MIT

"""A fixed results grid's row on the instant a located event means reads the
state that event made.

A crossing is located by bisecting the step it ends. Forty iterations of a
step longer than about a second (2**40 ticks of the picosecond clock) leave a
bracket several ticks wide, and the event fired at the bracket's far end: a
fault's end at ``t_on + duration``, or a chart's ``t - t_mark >= 1.0``, then
fell a few picoseconds past its instant, and the row exactly there read the
state before it, one interval late. A crossing is now located to one tick,
and a row within the clock's edge tolerance before it (two ticks, as a timed
source reads its edge) reads the state after it: the guard of an instant
meant exactly can read a hair short of zero there from rounding, which puts
the crossing a tick past it. Each case below runs in one long step, and again
with the steps capped at half a second, where the bracket was already one
tick wide.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import StateMachineBuilder
from jaxonomy import library as lib
from jaxonomy.library.faults import Fault
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal

DT = 0.01
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=DT)
STEPS = {
    "one_long_step": SimulatorOptions(),
    "half_second_steps": SimulatorOptions(max_major_step_length=0.5),
}


def _row(res, name, t):
    k = int(np.flatnonzero(np.isclose(np.asarray(res.time), t, rtol=0, atol=1e-9))[0])
    return float(np.asarray(res.outputs[name])[k])


def _located(own, name, instants):
    """The run's own record changes within two ticks of each instant."""
    changes = _changes(own, name)
    assert len(changes) == len(instants), changes
    for got, meant in zip(changes, instants):
        assert meant <= got <= meant + 2e-12 + 1e-15, (got, meant)


def _changes(res, name):
    t, x = np.asarray(res.time), np.asarray(res.outputs[name]).astype(float)
    return [float(t[i]) for i in np.flatnonzero(np.diff(x)) + 1]


def _fault(with_state):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="healthy"))
    fault = b.add(Fault("stuck", value=0.0, t_start=5.0, duration=1.0, name="fault"))
    b.connect(src.output_ports[0], fault.input_ports[0])
    signals = {"y": fault.output_ports[0]}
    if with_state:
        x = b.add(lib.Integrator(0.0, name="x"))
        b.connect(fault.output_ports[0], x.input_ports[0])
        signals["x"] = x.output_ports[0]
    return b.build(name="root"), signals


@pytest.mark.parametrize("steps", STEPS, ids=list(STEPS))
@pytest.mark.parametrize("with_state", [False, True], ids=["held", "integrated"])
def test_a_faults_strike_and_end_rows_read_the_state_they_made(with_state, steps):
    d, signals = _fault(with_state)
    opts = STEPS[steps]
    own = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), options=opts,
                            recorded_signals=signals)
    _located(own, "y", [5.0, 6.0])
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), options=opts,
                            results_options=GRID, recorded_signals=signals)
    assert _row(res, "y", 5.0) == 0.0
    assert _row(res, "y", 6.0) == 1.0
    assert _changes(res, "y") == [5.0, 6.0]
    if with_state:
        assert _row(res, "x", 6.0) == pytest.approx(5.0, abs=1e-9)
        assert _row(res, "x", 6.01) == pytest.approx(5.01, abs=1e-9)


def _chart():
    """Lands 1 s after the link is lost."""
    smb = StateMachineBuilder()
    nominal, wait, land = (smb.add_state(n) for n in ("nominal", "wait", "land"))
    for i, s in enumerate((nominal, wait, land)):
        s.on_entry = [f"mode = {float(i)}"]
    smb.set_initial_state(nominal)
    smb.add_transition(nominal, wait, guard="link < 0.5", actions=["t_mark = t"])
    smb.add_transition(wait, land, guard="t - t_mark >= 1.0")
    b = jaxonomy.DiagramBuilder()
    chart = b.add(smb.build(name="failsafe"))
    port = {p.name: p for p in chart.input_ports}
    b.connect(b.add(lib.Clock(name="clock")).output_ports[0], port["t"])
    src = b.add(lib.Constant(1.0, name="link_healthy"))
    f = b.add(Fault("stuck", value=0.0, t_start=5.0, name="link_fault"))
    b.connect(src.output_ports[0], f.input_ports[0])
    b.connect(f.output_ports[0], port["link"])
    mode = next(p for p in chart.output_ports if p.name == "mode")
    return b.build(name="root"), {"mode": mode}


@pytest.mark.parametrize("steps", STEPS, ids=list(STEPS))
def test_a_charts_timed_transition_row_reads_the_state_it_entered(steps):
    d, signals = _chart()
    opts = STEPS[steps]
    own = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), options=opts,
                            recorded_signals=signals)
    _located(own, "mode", [5.0, 6.0])
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 12.0), options=opts,
                            results_options=GRID, recorded_signals=signals)
    assert _row(res, "mode", 5.0) == 1.0
    assert _row(res, "mode", 6.0) == 2.0
    assert _changes(res, "mode") == [5.0, 6.0]


def _reset():
    """Integrates 1, reset to zero and held there while a fault is active."""
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    x = b.add(lib.Integrator(0.0, enable_reset=True, name="x"))
    fault = b.add(Fault("stuck", value=0.0, t_start=5.0, duration=1.0, name="fault"))
    b.connect(one.output_ports[0], fault.input_ports[0])
    trigger = b.add(lib.SignalDatatypeConversion(convert_to_type="bool", name="trigger"))
    b.connect(one.output_ports[0], x.input_ports[0])
    b.connect(fault.output_ports[1], trigger.input_ports[0])
    b.connect(trigger.output_ports[0], x.input_ports[1])
    return b.build(name="root"), {"x": x.output_ports[0]}


@pytest.mark.parametrize("steps", STEPS, ids=list(STEPS))
def test_a_resets_row_reads_the_reset_state(steps):
    d, signals = _reset()
    opts = STEPS[steps]
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 8.0), options=opts,
                            results_options=GRID, recorded_signals=signals)
    assert _row(res, "x", 4.99) == pytest.approx(4.99, abs=1e-9)
    assert _row(res, "x", 5.0) == pytest.approx(0.0, abs=1e-9)
    assert _row(res, "x", 6.0) == pytest.approx(0.0, abs=1e-9)
    assert _row(res, "x", 6.01) == pytest.approx(0.01, abs=1e-9)
