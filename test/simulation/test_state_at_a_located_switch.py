# SPDX-License-Identifier: MIT

"""The state at a located switching event is the state at the event's time.

An ``Integrator`` fed through ``Switch(Comparator(ramp > 2.5))`` integrates
-1 up to t = 2.5 and +5 after it, so its state is -t up to the switch and
-2.5 + 5 (t - 2.5) after it: -2.5 at the event and 10 at t = 5. The solver
step that crosses the switch evaluates the right-hand side on both sides of
it, so its dense output is not the trajectory before the switch: the state
at the event is the one a step that ends at the switch reaches, within the
solver's tolerance, and so is everything after it.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

METHODS = ["dopri5", "bdf", "rk4"]


def _switched_integrator(threshold=2.5):
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(library.Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="ramp"))
    lim = b.add(library.Constant(threshold, name="lim"))
    cmp = b.add(library.Comparator(operator=">", name="cmp"))
    up = b.add(library.Constant(5.0, name="up"))
    down = b.add(library.Constant(-1.0, name="down"))
    sel = b.add(library.Switch(threshold=0.5, criteria=">=", name="sel"))
    y = b.add(library.Integrator(0.0, name="y"))
    b.connect(ramp.output_ports[0], cmp.input_ports[0])
    b.connect(lim.output_ports[0], cmp.input_ports[1])
    b.connect(up.output_ports[0], sel.input_ports[0])
    b.connect(cmp.output_ports[0], sel.input_ports[1])
    b.connect(down.output_ports[0], sel.input_ports[2])
    b.connect(sel.output_ports[0], y.input_ports[0])
    return b.build(), y, cmp


def _exact(t, threshold=2.5):
    t = np.asarray(t)
    return np.where(t <= threshold, -t, -threshold + 5.0 * (t - threshold))


@pytest.mark.parametrize("method", METHODS)
def test_state_at_a_switch_is_the_state_at_its_time(method):
    d, y, cmp = _switched_integrator()
    opts = SimulatorOptions(ode_solver_method=method)
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 5.0), options=opts,
        recorded_signals={"y": y.output_ports[0], "cmp": cmp.output_ports[0]},
    )
    t = np.asarray(res.time)
    yy = np.asarray(res.outputs["y"])
    switched = np.asarray(res.outputs["cmp"]).astype(bool)
    first = int(np.argmax(switched))
    # The event is located at the switch...
    assert abs(t[first] - 2.5) < 1e-9
    # ...and the state there is -2.5 within the solver's tolerance
    # (rtol 1e-6, atol 1e-8), not the straddling step's dense output.
    assert abs(yy[first] + 2.5) <= 1e-6 * 2.5 + 1e-8, yy[first]
    # Every row agrees with the exact trajectory, and the end is 10.
    np.testing.assert_allclose(yy, _exact(t), rtol=1e-6, atol=1e-7)
    assert abs(yy[-1] - 10.0) <= 1e-6 * 10.0 + 1e-8, yy[-1]


def test_a_switch_away_from_any_step_boundary_is_also_exact():
    # A threshold no step lands on by chance.
    d, y, _ = _switched_integrator(threshold=1.7320508)
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 4.0),
        recorded_signals={"y": y.output_ports[0]},
    )
    t = np.asarray(res.time)
    np.testing.assert_allclose(
        np.asarray(res.outputs["y"]), _exact(t, 1.7320508), rtol=1e-6, atol=1e-7
    )


@pytest.mark.parametrize("method", ["dopri5", "bdf"])
def test_an_impact_keeps_its_located_state(method):
    # A bouncing ball's right-hand side is smooth through its impact, so its
    # state there is read from the crossing step as before; dropped from
    # 1 m with a restitution of 1 it bounces back to 1 m every 2 sqrt(2 / g).
    # (rk4 takes fixed steps, which no tolerance bounds.)
    from jaxonomy.models.bouncing_ball import BouncingBall

    g = 9.81
    ball = BouncingBall(g=g, e=1.0)
    ctx = ball.create_context().with_continuous_state(np.array([1.0, 0.0]))
    res = jaxonomy.simulate(
        ball, ctx, (0.0, 1.0),
        options=SimulatorOptions(ode_solver_method=method),
    )
    t1 = np.sqrt(2.0 / g)
    phase = 1.0 % (2.0 * t1)
    s = phase if phase <= t1 else 2.0 * t1 - phase
    x, v = np.asarray(res.context.continuous_state)
    assert abs(x - (1.0 - 0.5 * g * s**2)) < 1e-5
    assert abs(abs(v) - g * s) < 1e-5


@pytest.mark.parametrize("method", ["dopri5", "bdf"])
def test_a_located_switch_keeps_its_state_and_gradient_under_autodiff(method):
    # Under autodiff the forward run steps to the state at the switch as the
    # plain run does, and the gradient of the end state in the value switched
    # in is the time spent on it: 5 - 2.5.
    import jax

    d, y, _ = _switched_integrator()
    up = d["up"]
    ctx = d.create_context()
    opts = SimulatorOptions(
        ode_solver_method=method, enable_autodiff=True, max_major_steps=200
    )

    def end_state(value):
        c = ctx.with_subcontext(
            up.system_id, ctx[up.system_id].with_parameter("value", value)
        )
        res = jaxonomy.simulate(d, c, (0.0, 5.0), options=opts)
        return res.context[y.system_id].continuous_state

    assert abs(float(end_state(5.0)) - 10.0) <= 1e-6 * 10.0 + 1e-8
    assert abs(float(jax.grad(end_state)(5.0)) - 2.5) < 1e-5
