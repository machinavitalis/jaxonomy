# SPDX-License-Identifier: MIT

"""Regression tests for ``LinearDiscreteTimeMPC``'s OSQP setup.

The block passed the OSQP **1.x** ``warm_starting`` setting to ``setup`` while
the package pinned ``osqp ~= 0.6.5`` (whose setting is ``warm_start``), so on
the documented ``jaxonomy[nmpc]`` install ``setup`` raised
``TypeError: 'warm_starting' is an invalid keyword argument``. The setup is now
version-adaptive (:func:`jaxonomy.library.mpc._osqp_warm_start_kwarg`). This
path previously had no unit test — which is how the mismatch shipped.
"""

import types
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.library import (
    LTISystem,
    LTISystemDiscrete,
    LinearDiscreteTimeMPC,
    LinearizedSystem,
)
from jaxonomy.library import mpc as mpc_mod

pytestmark = pytest.mark.minimal

pytest.importorskip("osqp")


@pytest.mark.parametrize(
    "version,expected",
    [
        ("0.6.5", "warm_start"),
        ("0.6.7", "warm_start"),
        ("1.0.0", "warm_starting"),
        ("1.1.3", "warm_starting"),
        ("", "warm_start"),
        ("not-a-version", "warm_start"),
    ],
)
def test_warm_start_kwarg_by_version(monkeypatch, version, expected):
    # The setting was renamed warm_start -> warm_starting in OSQP 1.0; the
    # helper must pick the right keyword for whichever version is installed.
    monkeypatch.setattr(mpc_mod, "osqp", types.SimpleNamespace(__version__=version))
    assert mpc_mod._osqp_warm_start_kwarg() == expected


def _double_integrator_mpc(warm_start):
    # Controllable double integrator; unconstrained input so the QP (with its
    # hard terminal equality) is always feasible.
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    C = np.eye(2)
    D = np.zeros((2, 1))
    plant = LTISystem(A, B, C, D)
    Q = np.eye(2)
    R = np.array([[0.1]])
    return LinearDiscreteTimeMPC(
        plant, Q, R, N=5, dt=0.1, x_ref=np.zeros(2), warm_start=warm_start
    )


@pytest.mark.parametrize("warm_start", [False, True])
def test_setup_and_solve(warm_start):
    # Construction runs OSQP `setup` (the crash site pre-fix); `_np_solve`
    # exercises `update` + `solve`. Both must work on the installed OSQP.
    mpc = _double_integrator_mpc(warm_start)
    u = mpc._np_solve(0.0, None, np.array([1.0, 0.0]))
    assert np.asarray(u).shape == ((2 + 1) * 5,)
    assert np.all(np.isfinite(u))


# ---------------------------------------------------------------------------
# Already-discrete prediction models (dmdc/edmd fits, discretize() output).
# Previously the block always applied its internal Euler step, so a discrete
# model had to be hand-"un-discretized" (A_c=(A-I)/dt, B_c=B/dt) — a silent
# wrong-answer trap for anyone who skipped that step.
# ---------------------------------------------------------------------------

_A_C = np.array([[0.0, 1.0], [0.0, 0.0]])
_B_C = np.array([[0.0], [1.0]])
_DT = 0.1
# Forward-Euler discretization — exactly what the continuous path constructs
# internally, so the two paths must produce identical QPs.
_A_D = np.eye(2) + _DT * _A_C
_B_D = _DT * _B_C


def _mpc_args():
    return dict(Q=np.eye(2), R=np.array([[0.1]]), N=5, dt=_DT, x_ref=np.zeros(2))


def test_discrete_linearized_system_used_as_is():
    # A LinearizedSystem carrying dt must skip the internal Euler step: feeding
    # the Euler-discretized (A_d, B_d) directly must reproduce the continuous
    # path's control exactly.
    cont = LinearDiscreteTimeMPC(
        LTISystem(_A_C, _B_C, np.eye(2), np.zeros((2, 1))), **_mpc_args()
    )
    disc = LinearDiscreteTimeMPC(
        LinearizedSystem(_A_D, _B_D, np.eye(2), np.zeros((2, 1)), {}, dt=_DT),
        **_mpc_args(),
    )
    x0 = np.array([1.0, 0.0])
    u_cont = np.asarray(cont._np_solve(0.0, None, x0))
    u_disc = np.asarray(disc._np_solve(0.0, None, x0))
    assert np.all(np.isfinite(u_disc))
    np.testing.assert_allclose(u_disc, u_cont, rtol=1e-6, atol=1e-8)


def test_discrete_lti_block_accepted():
    plant = LTISystemDiscrete(_A_D, _B_D, np.eye(2), np.zeros((2, 1)), dt=_DT)
    mpc = LinearDiscreteTimeMPC(plant, **_mpc_args())
    u = np.asarray(mpc._np_solve(0.0, None, np.array([1.0, 0.0])))
    assert np.all(np.isfinite(u))


def test_discrete_model_dt_mismatch_raises():
    model = LinearizedSystem(_A_D, _B_D, np.eye(2), np.zeros((2, 1)), {}, dt=0.05)
    with pytest.raises(ValueError, match="discrete-time with dt"):
        LinearDiscreteTimeMPC(model, **_mpc_args())


# ---------------------------------------------------------------------------
# Infeasible QPs. The terminal state is pinned to the reference by an
# equality, so from 100 m away no force within +-1 N reaches the origin in
# one horizon (1 s): the QP is primal infeasible.
# ---------------------------------------------------------------------------

_FAR = np.array([100.0, 0.0])
_NEAR = np.array([0.1, 0.0])  # reachable within the horizon at |u| <= 1


def _bounded_mpc(**kwargs):
    plant = LTISystem(_A_C, _B_C, np.eye(2), np.zeros((2, 1)))
    return LinearDiscreteTimeMPC(
        plant, np.eye(2), np.eye(1), 10, _DT, np.zeros(2), lbu=-1.0, ubu=1.0,
        name="mpc", **kwargs,
    )


def _eval_outputs(mpc, x0):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with mpc.input_ports[0].fixed(jnp.asarray(x0)):
            ctx = mpc.create_context()
            u = mpc.output_ports[0].eval(ctx)
            status = mpc.output_ports[1].eval(ctx)
    ours = [w for w in caught if "LinearDiscreteTimeMPC" in str(w.message)]
    return np.asarray(u), int(status), ours


def test_infeasible_qp_keeps_command_within_bounds():
    mpc = _bounded_mpc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mpc.input_ports[0].fixed(jnp.asarray(_FAR)):
            u = mpc.output_ports[0].eval(mpc.create_context())
    assert abs(float(u[0])) <= 1.0, float(u[0])


def test_infeasible_qp_warns_naming_block_and_time():
    _, _, ours = _eval_outputs(_bounded_mpc(), _FAR)
    assert ours, "an infeasible solve must warn"
    msg = str(ours[0].message)
    assert "'mpc'" in msg and "t=0" in msg and "infeasible" in msg, msg


def test_status_port_reports_infeasible_and_solved():
    mpc = _bounded_mpc()
    u, status, _ = _eval_outputs(mpc, _FAR)
    assert status == LinearDiscreteTimeMPC.STATUS_INFEASIBLE
    u, status, ours = _eval_outputs(_bounded_mpc(), _NEAR)
    assert status == LinearDiscreteTimeMPC.STATUS_SOLVED
    assert not ours
    assert -1.0 <= float(u[0]) <= 1.0


def _closed_loop(x0, t_end, **kwargs):
    builder = jaxonomy.DiagramBuilder()
    plant = builder.add(
        LTISystem(_A_C, _B_C, np.eye(2), np.zeros((2, 1)),
                  initialize_states=x0, name="plant")
    )
    mpc = builder.add(_bounded_mpc(**kwargs))
    builder.connect(plant.output_ports[0], mpc.input_ports[0])
    builder.connect(mpc.output_ports[0], plant.input_ports[0])
    diagram = builder.build()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, t_end),
            recorded_signals={"u": mpc.output_ports[0], "status": mpc.output_ports[1]},
        )
    ours = [str(w.message) for w in caught if "LinearDiscreteTimeMPC" in str(w.message)]
    return res, ours


def test_infeasible_closed_loop_stays_in_bounds_and_records_status():
    # Under simulate the solve runs in a host callback inside jit; the
    # command, the status port and the warning must all hold there too.
    res, ours = _closed_loop(_FAR, 0.3)
    u = np.asarray(res.outputs["u"])
    status = np.asarray(res.outputs["status"])
    assert np.all(np.abs(u) <= 1.0), u
    assert np.all(status == LinearDiscreteTimeMPC.STATUS_INFEASIBLE), status
    assert any("t=0.2" in m for m in ours), ours


def test_soft_terminal_weight_recovers_far_start():
    # Opt-in: the terminal equality becomes a terminal cost, so the QP stays
    # feasible and the best admissible command pushes toward the origin.
    res, ours = _closed_loop(_FAR, 0.3, soft_terminal_weight=100.0)
    u = np.asarray(res.outputs["u"])
    status = np.asarray(res.outputs["status"])
    assert not ours
    assert np.all(status == LinearDiscreteTimeMPC.STATUS_SOLVED), status
    np.testing.assert_allclose(u, -1.0, atol=1e-6)


def test_soft_terminal_weight_keeps_hard_default():
    # The default formulation is unchanged: a feasible start gives the same
    # command as before, and the soft option moves it.
    hard = _bounded_mpc()
    soft = _bounded_mpc(soft_terminal_weight=1.0)
    u_hard, s_hard, _ = _eval_outputs(hard, _NEAR)
    u_soft, s_soft, _ = _eval_outputs(soft, _NEAR)
    assert s_hard == s_soft == LinearDiscreteTimeMPC.STATUS_SOLVED
    z = np.asarray(_bounded_mpc()._np_solve(0.0, None, _NEAR))
    np.testing.assert_allclose(u_hard, np.clip(z[2:3], -1.0, 1.0), atol=1e-9)
    assert abs(float(u_hard[0]) - float(u_soft[0])) > 1e-3
