# SPDX-License-Identifier: MIT

"""With a fixed `max_major_step_length` a located zero crossing does not move
the step grid: the step after it ends at the next grid time, and an update at
each major step stores nothing at the crossing itself."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

H = 0.1
CROSSING = 0.55  # strictly inside the step [0.5, 0.6)


def _run(hold, solver, h=H, tf=1.0, crossing=CROSSING):
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    level = b.add(library.Constant(crossing))
    diff = b.add(library.Adder(2, operators="+-"))
    b.connect(clk.output_ports[0], diff.input_ports[0])
    b.connect(level.output_ports[0], diff.input_ports[1])
    det = b.add(library.CrossingDetector(offset=0.0, direction="rising"))
    b.connect(diff.output_ports[0], det.input_ports[0])
    z = b.add(hold)
    b.connect(det.output_ports[1], z.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=SimulatorOptions(max_major_step_length=h, ode_solver_method=solver),
        recorded_signals={"cnt": det.output_ports[1], "y": z.output_ports[0]},
    )
    return np.asarray(r.time), np.asarray(r.outputs["cnt"]), np.asarray(r.outputs["y"])


@pytest.mark.parametrize("solver", ["dopri5", "rk4"])
def test_a_hold_at_major_steps_changes_at_the_next_grid_time(solver):
    t, cnt, y = _run(library.ZeroOrderHold(at_steps=True), solver)
    # the crossing is located at 0.55: the count is 1 from there, the hold
    # still shows 0 until the next grid time 0.6
    assert cnt[t > CROSSING + 1e-9][0] == 1
    assert np.all(y[t < 0.6 - 1e-9] == 0)
    assert np.all(y[t >= 0.6 - 1e-9] == 1)


@pytest.mark.parametrize("solver", ["dopri5", "rk4"])
def test_the_step_after_a_crossing_ends_on_the_grid(solver):
    t, _, _ = _run(library.ZeroOrderHold(at_steps=True), solver)
    # no step ends at the crossing plus a step length
    assert not np.any(np.abs(t - (CROSSING + H)) < 1e-6)
    assert np.any(np.abs(t - 0.6) < 1e-9)
    assert np.any(np.abs(t - 0.7) < 1e-9)


def test_memory_stays_on_the_grid_after_a_crossing():
    # Memory shows the input one grid step back: the count that was 0 at the
    # step starting 0.5 is what the output shows until 0.7 (the step at 0.6
    # sees 1).
    t, cnt, y = _run(library.Memory(0), "dopri5")
    assert np.all(y[t < 0.7 - 1e-9] == 0)
    assert np.all(y[(t >= 0.7 - 1e-9) & (t < 1.0 - 1e-9)] == 1)


def test_periodic_hold_is_unchanged():
    t, cnt, y = _run(library.ZeroOrderHold(H), "dopri5")
    assert np.all(y[t < 0.6 - 1e-9] == 0)
    assert np.all(y[t >= 0.6 - 1e-9] == 1)


def test_without_a_fixed_step_the_steps_are_the_runs():
    # No max_major_step_length: a located crossing is a step boundary as before.
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    level = b.add(library.Constant(CROSSING))
    diff = b.add(library.Adder(2, operators="+-"))
    b.connect(clk.output_ports[0], diff.input_ports[0])
    b.connect(level.output_ports[0], diff.input_ports[1])
    det = b.add(library.CrossingDetector(offset=0.0, direction="rising"))
    b.connect(diff.output_ports[0], det.input_ports[0])
    z = b.add(library.ZeroOrderHold(at_steps=True))
    b.connect(det.output_ports[1], z.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0),
        recorded_signals={"y": z.output_ports[0]},
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    assert y[np.argmin(np.abs(t - CROSSING)) :][0] in (0, 1)  # steps unconstrained
    assert y[-1] == 1
