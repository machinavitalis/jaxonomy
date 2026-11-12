# SPDX-License-Identifier: MIT

import pytest  # noqa
pytest.importorskip("cyipopt")

import jax.numpy as jnp
import numpy as np

import jaxonomy
from jaxonomy.models import PendulumDiagram
from jaxonomy.models.planar_quadrotor import PlanarQuadrotor

from jaxonomy.library import (
    Constant,
    DirectShootingNMPC,
    DirectTranscriptionNMPC,
    HermiteSimpsonNMPC,
)

from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def test_nmpc_direct_transcription():
    """
    The `DirectTranscriptionNMPC` LeafSystem raises an Exception if the NLP solver
    of CyIPPOT fails. Getting analytical solutions for a test NMPC problem is
    challenging. This test creates a pendulum model with a `DirectTranscriptionNMPC`
    controller and simulates the system for a short duration. The LeafSystem is
    considered to have passed if the CyIPOPT exception is not raised.
    """
    jaxonomy.set_backend("jax")
    plant = PendulumDiagram(input_port=True, full_state_output=True)

    x0 = jnp.array([1.0, 0.0])

    nu = 1

    N = 5
    nh = 2
    dt = 0.1

    x0 = jnp.array([1.0, 0.0])
    xf = jnp.array([0.0, 0.0])
    ur = jnp.array([0.0])
    x_ref = jnp.tile(xf, (N + 1, 1))  # target reference x -- a constant
    u_ref = jnp.tile(ur, (N, 1))  # target reference u -- a constant

    lb_x = jnp.array([-jnp.pi / 2, -5.0])
    ub_x = jnp.array([+jnp.pi / 2, +5.0])

    lb_u = jnp.array([-10.0])
    ub_u = jnp.array([+10.0])
    Q = jnp.eye(2)
    QN = Q
    R = 0.1 * jnp.eye(1)

    x_optvars_0 = jnp.tile(x0, (N + 1, 1))
    u_optvars_0 = jnp.tile(jnp.zeros(nu), (N, 1))

    builder = jaxonomy.DiagramBuilder()

    mpc = builder.add(
        DirectTranscriptionNMPC(
            plant,
            Q,
            QN,
            R,
            N,
            nh,
            dt,
            lb_x=lb_x,
            ub_x=ub_x,
            lb_u=lb_u,
            ub_u=ub_u,
            x_optvars_0=x_optvars_0,
            u_optvars_0=u_optvars_0,
            name="controller",
        )
    )

    plant = builder.add(PendulumDiagram(x0=x0, input_port=True, full_state_output=True))
    ref_u = builder.add(Constant(u_ref, name="ref_u"))
    ref_x = builder.add(Constant(x_ref, name="ref_x"))

    builder.connect(plant.output_ports[0], mpc.input_ports[0])
    builder.connect(ref_x.output_ports[0], mpc.input_ports[1])
    builder.connect(ref_u.output_ports[0], mpc.input_ports[2])

    builder.connect(mpc.output_ports[0], plant.input_ports[0])

    diagram = builder.build()

    context = diagram.create_context()

    jaxonomy.simulate(diagram, context, (0.0, 0.2))


def test_nmpc_direct_shooting():
    """
    The `DirectShootingNMPC` LeafSystem raises an Exception if the NLP solver
    of CyIPPOT fails. Getting analytical solutions for a test NMPC problem is
    challenging. This test creates a pendulum model with a `DirectShootingNMPC`
    controller and simulates the system for a short duration. The LeafSystem is
    considered to have passed if the CyIPOPT exception is not raised.
    """
    jaxonomy.set_backend("jax")
    plant = PendulumDiagram(input_port=True, full_state_output=True)

    x0 = jnp.array([1.0, 0.0])

    nu = 1

    N = 5
    nh = 2
    dt = 0.1

    x0 = jnp.array([1.0, 0.0])
    xf = jnp.array([0.0, 0.0])
    ur = jnp.array([0.0])
    x_ref = jnp.tile(xf, (N + 1, 1))  # target reference x -- a constant
    u_ref = jnp.tile(ur, (N, 1))  # target reference u -- a constant

    lb_u = jnp.array([-10.0])
    ub_u = jnp.array([+10.0])
    Q = jnp.eye(2)
    QN = Q
    R = 0.1 * jnp.eye(1)

    u_optvars_0 = jnp.tile(jnp.zeros(nu), (N, 1))

    builder = jaxonomy.DiagramBuilder()

    mpc = builder.add(
        DirectShootingNMPC(
            plant,
            Q,
            QN,
            R,
            N,
            nh,
            dt,
            lb_u=lb_u,
            ub_u=ub_u,
            u_optvars_0=u_optvars_0,
            name="controller",
        )
    )

    plant = builder.add(PendulumDiagram(x0=x0, input_port=True, full_state_output=True))
    ref_u = builder.add(Constant(u_ref, name="ref_u"))
    ref_x = builder.add(Constant(x_ref, name="ref_x"))

    builder.connect(plant.output_ports[0], mpc.input_ports[0])
    builder.connect(ref_x.output_ports[0], mpc.input_ports[1])
    builder.connect(ref_u.output_ports[0], mpc.input_ports[2])

    builder.connect(mpc.output_ports[0], plant.input_ports[0])

    diagram = builder.build()
    context = diagram.create_context()

    jaxonomy.simulate(diagram, context, (0.0, 0.2))


def test_nmpc_hermite_simpson():
    """
    The `HermiteSimpsonNMPC` LeafSystem raises an Exception if the NLP solver
    of CyIPPOT fails. Getting analytical solutions for a test NMPC problem is
    challenging. This test creates a pendulum model with a `DirectTranscriptionNMPC`
    controller and simulates the system for a short duration. The LeafSystem is
    considered to have passed if the CyIPOPT exception is not raised.
    """
    jaxonomy.set_backend("jax")
    plant = PendulumDiagram(input_port=True, full_state_output=True)

    x0 = jnp.array([1.0, 0.0])

    nu = 1

    N = 5
    dt = 0.1

    x0 = jnp.array([1.0, 0.0])
    xf = jnp.array([0.0, 0.0])
    ur = jnp.array([0.0])
    x_ref = jnp.tile(xf, (N + 1, 1))  # target reference x -- a constant
    u_ref = jnp.tile(ur, (N + 1, 1))  # target reference u -- a constant

    lb_x = jnp.array([-jnp.pi / 2, -5.0])
    ub_x = jnp.array([+jnp.pi / 2, +5.0])

    lb_u = jnp.array([-10.0])
    ub_u = jnp.array([+10.0])
    Q = jnp.eye(2)
    QN = Q
    R = 0.1 * jnp.eye(1)

    x_optvars_0 = jnp.tile(x0, (N + 1, 1))
    u_optvars_0 = jnp.tile(jnp.zeros(nu), (N + 1, 1))

    builder = jaxonomy.DiagramBuilder()

    mpc = builder.add(
        HermiteSimpsonNMPC(
            plant,
            Q,
            QN,
            R,
            N,
            dt,
            lb_x=lb_x,
            ub_x=ub_x,
            lb_u=lb_u,
            ub_u=ub_u,
            x_optvars_0=x_optvars_0,
            u_optvars_0=u_optvars_0,
            name="controller",
        )
    )

    plant = builder.add(PendulumDiagram(x0=x0, input_port=True, full_state_output=True))
    ref_u = builder.add(Constant(u_ref, name="ref_u"))
    ref_x = builder.add(Constant(x_ref, name="ref_x"))

    builder.connect(plant.output_ports[0], mpc.input_ports[0])
    builder.connect(ref_x.output_ports[0], mpc.input_ports[1])
    builder.connect(ref_u.output_ports[0], mpc.input_ports[2])

    builder.connect(mpc.output_ports[0], plant.input_ports[0])

    diagram = builder.build()

    context = diagram.create_context()

    jaxonomy.simulate(diagram, context, (0.0, 0.2))


def test_hermite_simpson_trajectory_optimization():
    """
    The `HermiteSimpsonTrajectoryOptimization` class `solve` method raises an
    Exception if the NLP solver of CyIPPOT fails. Getting analytical solutions for a
    test NMPC problem is challenging. This test creates a pendulum model with a
    `DirectTranscriptionNMPC` controller and simulates the system for a short duration.
    The LeafSystem is considered to have passed if the CyIPOPT exception is not raised.
    """
    jaxonomy.set_backend("jax")
    plant = PendulumDiagram(input_port=True, full_state_output=True)

    x0 = jnp.array([1.0, 0.0])

    nu = 1

    Tf = 0.2
    N = 5

    x0 = jnp.array([1.0, 0.0])
    xf = jnp.array([0.0, 0.0])
    ur = jnp.array([0.0])
    x_ref = jnp.tile(xf, (N + 1, 1))  # target reference x -- a constant
    u_ref = jnp.tile(ur, (N + 1, 1))  # target reference u -- a constant

    lb_x = jnp.array([-jnp.pi / 2, -5.0])
    ub_x = jnp.array([+jnp.pi / 2, +5.0])

    lb_u = jnp.array([-10.0])
    ub_u = jnp.array([+10.0])
    Q = jnp.eye(2)
    QN = Q
    R = 0.1 * jnp.eye(1)

    x_optvars_0 = jnp.tile(x0, (N + 1, 1))
    u_optvars_0 = jnp.tile(jnp.zeros(nu), (N + 1, 1))

    mpc = HermiteSimpsonNMPC(
        plant,
        Q,
        QN,
        R,
        N,
        Tf / N,
        lb_x=lb_x,
        ub_x=ub_x,
        lb_u=lb_u,
        ub_u=ub_u,
    )

    mpc.solve_trajectory_optimzation(0.0, x0, x_ref, u_ref, x_optvars_0, u_optvars_0)


def test_nmpc_warm_start():
    """
    Ensure that passing `warm_start=True` to an NMPC block works correctly without
    exceptions, utilizing the internal host-side cache.
    """
    jaxonomy.set_backend("jax")
    plant = PendulumDiagram(input_port=True, full_state_output=True)

    x0 = jnp.array([1.0, 0.0])
    nu = 1
    N = 5
    nh = 2
    dt = 0.1

    xf = jnp.array([0.0, 0.0])
    ur = jnp.array([0.0])
    x_ref = jnp.tile(xf, (N + 1, 1))
    u_ref = jnp.tile(ur, (N, 1))

    lb_x = jnp.array([-jnp.pi / 2, -5.0])
    ub_x = jnp.array([+jnp.pi / 2, +5.0])

    lb_u = jnp.array([-10.0])
    ub_u = jnp.array([+10.0])
    Q = jnp.eye(2)
    QN = Q
    R = 0.1 * jnp.eye(1)

    x_optvars_0 = jnp.tile(x0, (N + 1, 1))
    u_optvars_0 = jnp.tile(jnp.zeros(nu), (N, 1))

    builder = jaxonomy.DiagramBuilder()

    mpc = builder.add(
        DirectTranscriptionNMPC(
            plant,
            Q,
            QN,
            R,
            N,
            nh,
            dt,
            lb_x=lb_x,
            ub_x=ub_x,
            lb_u=lb_u,
            ub_u=ub_u,
            x_optvars_0=x_optvars_0,
            u_optvars_0=u_optvars_0,
            name="controller",
            warm_start=True,
        )
    )

    plant_sys = builder.add(PendulumDiagram(x0=x0, input_port=True, full_state_output=True))
    ref_u_sys = builder.add(Constant(u_ref, name="ref_u"))
    ref_x_sys = builder.add(Constant(x_ref, name="ref_x"))

    builder.connect(plant_sys.output_ports[0], mpc.input_ports[0])
    builder.connect(ref_x_sys.output_ports[0], mpc.input_ports[1])
    builder.connect(ref_u_sys.output_ports[0], mpc.input_ports[2])
    builder.connect(mpc.output_ports[0], plant_sys.input_ports[0])

    diagram = builder.build()
    context = diagram.create_context()

    jaxonomy.simulate(diagram, context, (0.0, 0.2))


# ---------------------------------------------------------------------------
# Planar quadrotor with a tilt bound. Holding hover thrust from the start below
# keeps theta = 0, so every constraint can be met; the controller rides the
# tilt bound on its way to the origin.
# ---------------------------------------------------------------------------

_N, _NH, _DT = 10, 2, 0.1
_HOVER = 9.81 / 2
_TILT = 0.35
_X0 = jnp.array([1.0, 0.5, 0.0, 1.0, 0.0, 0.0])


def _quad_nmpc(**kwargs):
    inf = jnp.inf
    Q = jnp.diag(jnp.array([10.0, 10.0, 10.0, 1.0, 1.0, 0.1]))
    return DirectTranscriptionNMPC(
        PlanarQuadrotor(m=1.0, I_B=1.0, r=0.5, g=9.81, name="quad"),
        Q, 3 * Q, 0.1 * jnp.eye(2), _N, _NH, _DT,
        lb_x=jnp.array([-inf, -inf, -_TILT, -inf, -inf, -inf]),
        ub_x=jnp.array([inf, inf, _TILT, inf, inf, inf]),
        lb_u=jnp.zeros(2), ub_u=jnp.full(2, 10.0), name="mpc", **kwargs,
    )


def _quad_refs():
    return jnp.zeros((_N + 1, 6)), jnp.full((_N, 2), _HOVER)


@pytest.mark.parametrize("warm_start", [False, True])
def test_direct_transcription_meets_bounds_on_feasible_start(warm_start):
    x_ref, u_ref = _quad_refs()
    builder = jaxonomy.DiagramBuilder()
    quad = builder.add(PlanarQuadrotor(m=1.0, I_B=1.0, r=0.5, g=9.81, name="quad"))
    xr = builder.add(Constant(x_ref, name="xr"))
    ur = builder.add(Constant(u_ref, name="ur"))
    mpc = builder.add(_quad_nmpc(warm_start=warm_start))
    builder.connect(quad.output_ports[0], mpc.input_ports[0])
    builder.connect(xr.output_ports[0], mpc.input_ports[1])
    builder.connect(ur.output_ports[0], mpc.input_ports[2])
    builder.connect(mpc.output_ports[0], quad.input_ports[0])
    diagram = builder.build(name="loop")
    ctx = diagram.create_context().with_continuous_state([_X0])

    res = jaxonomy.simulate(
        diagram, ctx, (0.0, 1.0),
        recorded_signals={"x": quad.output_ports[0], "u": mpc.output_ports[0]},
    )

    t = np.asarray(res.time)
    assert t[-1] == pytest.approx(1.0)
    u = np.asarray(res.outputs["u"])
    assert np.all((u >= 0.0) & (u <= 10.0)), (u.min(), u.max())
    # The tilt bound holds where the controller enforces it, at each sample,
    # up to the integration error of its RK4 prediction model.
    theta = np.asarray(res.outputs["x"])[:, 2]
    at_samples = np.isclose(t[:, None], _DT * np.arange(11)[None, :]).any(axis=1)
    assert np.all(np.abs(theta[at_samples]) <= _TILT + 1e-4), theta[at_samples]


class _RecordingIpopt:
    """Stands in for the cyipopt module, recording each solve's initial guess."""

    def __init__(self, real):
        self.guesses = []
        recorder = self

        class Problem:
            def __init__(self, **kwargs):
                self._problem = real.Problem(**kwargs)

            def add_option(self, *args):
                self._problem.add_option(*args)

            def solve(self, guess):
                recorder.guesses.append(np.asarray(guess))
                return self._problem.solve(guess)

        self.Problem = Problem


@pytest.fixture
def ipopt_guesses(monkeypatch):
    import cyipopt
    from jaxonomy.library.nmpc.base import nmpc_ipopt_base

    recorder = _RecordingIpopt(cyipopt)
    monkeypatch.setattr(nmpc_ipopt_base, "cyipopt", recorder)
    return recorder.guesses


def _split(optvars):
    u = np.asarray(optvars[: 2 * _N]).reshape(_N, 2)
    x = np.asarray(optvars[2 * _N :]).reshape(_N + 1, 6)
    return u, x


@pytest.mark.parametrize("warm_start", [False, True])
def test_direct_transcription_starts_from_initial_guesses(ipopt_guesses, warm_start):
    x_guess = jnp.tile(_X0, (_N + 1, 1))
    u_guess = jnp.full((_N, 2), _HOVER)
    mpc = _quad_nmpc(x_optvars_0=x_guess, u_optvars_0=u_guess, warm_start=warm_start)
    x_ref, u_ref = _quad_refs()
    sol = mpc.solve(0.0, None, _X0, x_ref, u_ref)
    mpc.solve(0.1, None, _X0, x_ref, u_ref)

    u0, x0 = _split(ipopt_guesses[0])
    np.testing.assert_array_equal(u0, u_guess)
    np.testing.assert_array_equal(x0, x_guess)
    u1, x1 = _split(ipopt_guesses[1])
    if warm_start:
        # The previous plan advanced one step, its last point repeated
        u_sol, x_sol = _split(sol)
        np.testing.assert_allclose(u1, np.vstack([u_sol[1:], u_sol[-1:]]))
        np.testing.assert_allclose(x1, np.vstack([x_sol[1:], x_sol[-1:]]))
    else:
        np.testing.assert_array_equal(u1, u_guess)
        np.testing.assert_array_equal(x1, x_guess)


def test_direct_transcription_failure_names_block_time_and_status():
    # Tilted to 1 rad at rest: the tilt bound cannot be regained in one step.
    x_ref, u_ref = _quad_refs()
    mpc = _quad_nmpc()
    x_bad = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError) as err:
        mpc.solve(0.3, None, x_bad, x_ref, u_ref)
    msg = str(err.value)
    assert "'mpc'" in msg and "t=0.3" in msg and "infeasib" in msg, msg


if __name__ == "__main__":
    # test_nmpc_direct_shooting()
    # test_nmpc_direct_transcription()
    # test_nmpc_hermite_simpson()
    test_hermite_simpson_trajectory_optimization()
    test_nmpc_warm_start()
