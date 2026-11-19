# SPDX-License-Identifier: MIT

"""A state held at an enable edge is the state at the edge.

An ``EnabledSubsystem(state_mode="hold")`` integrating 1 while a pulse of
period 0.4 and width 0.5 enables it holds 0.2 after its first window, 0.3
after its second and so on. Three things made it hold less at the default
tolerances: the pulse's first falling edge was not a timed event, so a step
integrated through it; the step that ends at an edge read the level after
the edge at its last stage; and the step after a discrete update started
from the derivative stored before it. A held input (a zero-order hold) and a
step source show the last two on their own.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

# Default tolerances: rtol 1e-6, atol 1e-8.
TOL = 1e-6


def _gated(state_mode="hold"):
    gated = library.EnabledSubsystem(
        lambda u: u, n_inputs=1, state_mode=state_mode,
        state_dynamics=lambda t, x, u: u, initial_state=jnp.asarray(0.0),
        name="gated",
    )
    b = jaxonomy.DiagramBuilder()
    en = b.add(library.Pulse(amplitude=1.0, period=0.4, pulse_width=0.5, name="en"))
    u = b.add(library.Constant(1.0, name="u"))
    g = b.add(gated)
    b.connect(en.output_ports[0], g.input_ports[0])
    b.connect(u.output_ports[0], g.input_ports[1])
    return b.build(), g


@pytest.mark.parametrize("t_end, held", [(0.3, 0.2), (0.5, 0.3), (0.7, 0.4), (0.9, 0.5)])
def test_held_state_is_the_state_at_the_edge(t_end, held):
    d, g = _gated()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, t_end))
    x = float(res.context[g.system_id].continuous_state)
    assert abs(x - held) <= TOL * held, x


def test_a_pulse_first_falling_edge_ends_a_step():
    b = jaxonomy.DiagramBuilder()
    en = b.add(library.Pulse(amplitude=1.0, period=0.4, pulse_width=0.5, name="en"))
    x = b.add(library.Integrator(0.0, name="x"))
    b.connect(en.output_ports[0], x.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.3), recorded_signals={"x": x.output_ports[0]}
    )
    t = np.asarray(res.time)
    assert np.any(np.abs(t - 0.2) < 1e-12), t
    assert abs(float(np.asarray(res.outputs["x"])[-1]) - 0.2) <= TOL * 0.2


@pytest.mark.parametrize("method", ["dopri5", "rk4"])
def test_a_held_input_is_integrated_from_its_new_value(method):
    # x' = ZOH(t) sampled every 0.1 s: x(1) = 0.1 * 0.1 * (0 + 1 + ... + 9).
    b = jaxonomy.DiagramBuilder()
    c = b.add(library.Clock(name="c"))
    h = b.add(library.ZeroOrderHold(0.1, name="h"))
    x = b.add(library.Integrator(0.0, name="x"))
    b.connect(c.output_ports[0], h.input_ports[0])
    b.connect(h.output_ports[0], x.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0),
        options=SimulatorOptions(ode_solver_method=method),
        recorded_signals={"x": x.output_ports[0]},
    )
    assert abs(float(np.asarray(res.outputs["x"])[-1]) - 0.45) <= TOL * 0.45


@pytest.mark.parametrize("step_time", [0.3, 0.4, 0.7, 1.0])
def test_a_step_is_integrated_from_its_edge(step_time):
    b = jaxonomy.DiagramBuilder()
    s = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=step_time, name="s"))
    x = b.add(library.Integrator(0.0, name="x"))
    b.connect(s.output_ports[0], x.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 2.0), recorded_signals={"x": x.output_ports[0]}
    )
    t, xx = np.asarray(res.time), np.asarray(res.outputs["x"])
    np.testing.assert_allclose(xx, np.maximum(t - step_time, 0.0), rtol=TOL, atol=1e-8)


@pytest.mark.parametrize("step_time", [0.3, 0.4, 0.7])
def test_a_step_sampled_at_its_edge_reads_its_end_value(step_time):
    # The step's value at step_time is its end value, whatever the rounding
    # of the event's instant: a hold sampling there reads it there.
    b = jaxonomy.DiagramBuilder()
    s = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=step_time, name="s"))
    h = b.add(library.ZeroOrderHold(0.1, name="h"))
    b.connect(s.output_ports[0], h.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"h": h.output_ports[0]}
    )
    t, hh = np.asarray(res.time), np.asarray(res.outputs["h"])
    assert abs(t[np.argmax(hh > 0.5)] - step_time) < 1e-12
