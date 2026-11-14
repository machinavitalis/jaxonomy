# SPDX-License-Identifier: MIT

"""A PID's integrator can be recorded, and the 2-DOF PID's anti-windup and
tracking time constants act as documented."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

DT = 1e-3


def _run(block, inputs, t_end):
    b = jaxonomy.DiagramBuilder()
    pid = b.add(block)
    for i, value in enumerate(inputs):
        src = b.add(lib.Constant(value, name=f"in{i}"))
        b.connect(src.output_ports[0], pid.input_ports[i])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        recorded_signals={
            "u": d[block.name].output_ports[0],
            "i": d[block.name].get_output_port("integrator"),
        },
        options=jaxonomy.SimulatorOptions(max_minor_step_size=DT),
    )
    return np.asarray(r.time), np.asarray(r.outputs["u"]), np.asarray(r.outputs["i"])


def test_continuous_pid_records_the_integral_ki_multiplies():
    kp, ki, kd, n = 2.0, 3.0, 0.5, 50.0
    block = lib.PID(kp=kp, ki=ki, kd=kd, n=n, enable_output_integrator=True, name="pid")
    t, u, i = _run(block, [1.0], 2.0)
    np.testing.assert_allclose(i, t, atol=1e-6)  # the integral of e = 1
    # u = kp e + ki * integrator + kd * (filtered de/dt, which decays to 0).
    late = t > 0.5
    np.testing.assert_allclose(u[late], kp + ki * i[late], atol=1e-6)
    assert len(block.output_ports) == 2
    assert len(lib.PID(kp=kp, ki=ki, kd=kd, n=n).output_ports) == 1


def test_discrete_pids_record_their_integrator_state():
    disc = lib.PIDDiscrete(DT, kp=1.0, ki=2.0, kd=0.0, enable_output_integrator=True, name="pid")
    t, u, i = _run(disc, [0.5], 0.1)
    k = np.round(t / DT)
    # e_int[k] = 0.5 k dt at tick k: the running sum that tick's output uses.
    np.testing.assert_allclose(i, 0.5 * k * DT, atol=1e-9)
    np.testing.assert_allclose(u, 0.5 + 2.0 * i, atol=1e-9)

    two = lib.PIDController2DOF(DT, kp=1.0, ki=2.0, kd=0.0, enable_output_integrator=True, name="pid")
    t, u, i = _run(two, [1.0, 0.25], 0.1)
    np.testing.assert_allclose(i, 0.75 * np.round(t / DT) * DT, atol=1e-9)


def _efold_time(t, x):
    """When ``x`` (decaying from ``x[0]``) first reaches ``x[0] / e``."""
    target = x[0] / np.e
    k = int(np.argmax(x <= target))
    return float(np.interp(target, [x[k], x[k - 1]], [t[k], t[k - 1]]))


@pytest.mark.parametrize("ki", [6.0, 0.5])
def test_back_calculation_unwinds_with_the_stated_time_constant(ki):
    """Saturated with no error, the integral term's excess over the limit
    decays with time constant ``anti_windup_gain``, whatever ``ki``."""
    tt, u_max, excess0 = 0.1, 1.0, 5.0
    block = lib.PIDController2DOF(
        DT, kp=0.0, ki=ki, kd=0.0, output_max=u_max, anti_windup_method="back_calc",
        anti_windup_gain=tt, initial_state=(u_max + excess0) / ki,
        enable_output_integrator=True, name="pid",
    )
    t, u, i = _run(block, [0.0, 0.0], 0.4)
    excess = ki * i - u_max
    assert np.all(u <= u_max + 1e-12)
    assert _efold_time(t, excess) == pytest.approx(tt, rel=0.02)


def test_tracking_follows_the_external_command_with_the_stated_time_constant():
    tt, ki, u_ext = 0.05, 6.0, 2.0
    block = lib.PIDController2DOF(
        DT, kp=0.0, ki=ki, kd=0.0, tracking_enabled=True, tracking_gain=tt,
        enable_output_integrator=True, name="pid",
    )
    # r = y = 0: the integral term moves only toward u_ext.
    t, u, i = _run(block, [0.0, 0.0, u_ext], 0.3)
    gap = u_ext - ki * i
    assert _efold_time(t, gap) == pytest.approx(tt, rel=0.03)


def test_back_calculation_without_an_integral_term_leaves_the_integrator_alone():
    """With ki = 0 there is no integral term to wind up: the integrator
    moves only with the error, and the saturated output stays finite."""
    block = lib.PIDController2DOF(
        DT, kp=4.0, ki=0.0, kd=0.0, output_max=1.0, anti_windup_method="back_calc",
        anti_windup_gain=0.1, enable_output_integrator=True, name="pid",
    )
    t, u, i = _run(block, [1.0, 0.0], 0.1)
    assert np.all(np.isfinite(u)) and np.all(np.isfinite(i))
    np.testing.assert_allclose(u, 1.0)
    np.testing.assert_allclose(i, np.round(t / DT) * DT, atol=1e-9)


def test_the_time_constant_division_lowers_without_a_comparison():
    """The ki = 0 guard is written with min and max, so the update is made of
    the smooth operations code generators take, and is exactly correction / ki."""
    import jax
    import jax.numpy as jnp
    from jaxonomy.library.dynamics import _per_ki

    jaxpr = jax.make_jaxpr(_per_ki)(jnp.asarray(0.3), jnp.asarray(2.0))
    prims = {e.primitive.name for e in jaxpr.jaxpr.eqns}
    assert not prims & {"eq", "ne", "lt", "le", "gt", "ge", "select_n"}, prims
    for ki in (2.0, -0.7, 1e-9, 3e5):
        assert float(_per_ki(jnp.asarray(0.3), jnp.asarray(ki))) == 0.3 / ki
    assert float(_per_ki(jnp.asarray(0.3), jnp.asarray(0.0))) == 0.0
