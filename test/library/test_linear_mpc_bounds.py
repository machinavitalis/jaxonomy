# SPDX-License-Identifier: MIT

"""`LinearDiscreteTimeMPC` with per-channel input bounds, state and output
bounds, soft constraints, a reference port, a solve log, and copies."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import LinearDiscreteTimeMPC
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()
pytest.importorskip("osqp")

DT = 0.1
A = np.array([[1.0, DT], [0.0, 1.0]])  # a discrete double integrator
B = np.array([[0.5 * DT**2], [DT]])
TIGHT = {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 20000, "polish": True}
V_MAX = 1.0


def _model(B_=B):
    return lib.LTISystemDiscrete(A, B_, np.eye(2), np.zeros((2, B_.shape[1])), DT)


def _loop(mpc, x0, B_=B):
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystemDiscrete(A, B_, np.eye(2), np.zeros((2, B_.shape[1])), DT,
                                        initialize_states=x0, name="plant"))
    b.add(mpc)
    b.connect(plant.output_ports[0], mpc.input_ports[0])
    b.connect(mpc.output_ports[0], plant.input_ports[0])
    return b.build(name="loop"), plant


def _run(diagram, plant, mpc, t_end=6.0):
    rec = {"x": plant.output_ports[0], "u": mpc.output_ports[0], "status": mpc.output_ports[1]}
    if len(mpc.output_ports) > 2:
        rec["slack"] = mpc.output_ports[2]
    return jaxonomy.simulate(diagram, diagram.create_context(), (0.0, t_end), recorded_signals=rec,
                             options=SimulatorOptions(max_major_steps=200))


def test_per_channel_input_bounds_hold_each_channel():
    B2 = np.hstack([B, 0.5 * B])
    mpc = LinearDiscreteTimeMPC(_model(B2), np.eye(2), 0.01 * np.eye(2), N=15, dt=DT, x_ref=np.zeros(2),
                                lbu=[-0.3, -2.0], ubu=[0.3, 2.0], soft_terminal_weight=100.0,
                                osqp_settings=TIGHT, name="mpc")
    d, plant = _loop(mpc, [4.0, 0.0], B2)
    u = np.asarray(_run(d, plant, mpc).outputs["u"])
    assert np.all(u[:, 0] >= -0.3) and np.all(u[:, 0] <= 0.3)
    assert np.all(np.abs(u[:, 1]) <= 2.0)
    assert np.max(np.abs(u[:, 1])) > 0.3  # the second channel uses its wider range


def test_a_state_bound_holds_in_closed_loop():
    def run(**bounds):
        mpc = LinearDiscreteTimeMPC(_model(), np.diag([10.0, 0.1]), 0.01 * np.eye(1), N=30, dt=DT,
                                    x_ref=np.zeros(2), lbu=-5.0, ubu=5.0, soft_terminal_weight=100.0,
                                    osqp_settings=TIGHT, name="mpc", **bounds)
        d, plant = _loop(mpc, [5.0, 0.0])
        return np.asarray(_run(d, plant, mpc).outputs["x"])

    free = run()
    held = run(lbx=[-np.inf, -V_MAX], ubx=[np.inf, V_MAX])
    assert np.max(np.abs(free[:, 1])) > 1.5 * V_MAX  # the bound matters
    assert np.max(np.abs(held[:, 1])) <= V_MAX + 1e-6  # and holds
    assert abs(held[-1, 0]) < 0.05  # still reaches the reference


def test_an_output_bound_holds():
    C = np.array([[1.0, 1.0]])  # position plus velocity
    mpc = LinearDiscreteTimeMPC(_model(), np.diag([10.0, 0.1]), 0.01 * np.eye(1), N=30, dt=DT,
                                x_ref=np.zeros(2), lbu=-5.0, ubu=5.0, soft_terminal_weight=100.0,
                                C=C, lby=-0.5, uby=np.inf, osqp_settings=TIGHT, name="mpc")
    d, plant = _loop(mpc, [-4.0, 0.0])
    x = np.asarray(_run(d, plant, mpc).outputs["x"])
    assert np.min(x @ C.T) >= -4.0 - 1e-9  # the start
    assert np.all((x @ C.T)[1:] >= -4.0)


def _too_fast_start(slack_weight):
    """A start at twice the speed limit: no input can bring it under the limit
    by the next step."""
    return LinearDiscreteTimeMPC(_model(), np.eye(2), np.eye(1), N=10, dt=DT, x_ref=np.zeros(2),
                                 lbu=-1.0, ubu=1.0, soft_terminal_weight=10.0,
                                 lbx=[-np.inf, -V_MAX], ubx=[np.inf, V_MAX],
                                 slack_weight=slack_weight, osqp_settings=TIGHT, name="mpc_fast")


def test_an_infeasible_step_is_reported_or_softened():
    hard = _too_fast_start(None)
    with hard.input_ports[0].fixed(jnp.array([0.0, 2.0])):
        with pytest.warns(RuntimeWarning, match=r"'mpc_fast'.*t=0"):
            ctx = hard.create_context()  # the context holds the first solve
            assert int(hard.output_ports[1].eval(ctx)) == LinearDiscreteTimeMPC.STATUS_INFEASIBLE

    soft = _too_fast_start(1e3)
    with soft.input_ports[0].fixed(jnp.array([0.0, 2.0])):
        with pytest.warns(RuntimeWarning, match=r"'mpc_fast'.*t=0.*slack"):
            ctx = soft.create_context()
            status = int(soft.output_ports[1].eval(ctx))
        assert status == LinearDiscreteTimeMPC.STATUS_SOFTENED
        slack = float(soft.output_ports[2].eval(ctx))
        u = np.asarray(soft.output_ports[0].eval(ctx))
    # The best it can do: full braking, and the overshoot of the limit is the slack.
    assert u[0] == pytest.approx(-1.0, abs=1e-6)
    assert slack == pytest.approx(2.0 - DT * 1.0 - V_MAX, rel=1e-4)


def test_every_solve_is_logged_against_the_sample_period():
    mpc = LinearDiscreteTimeMPC(_model(), np.eye(2), np.eye(1), N=10, dt=DT, x_ref=np.zeros(2),
                                lbu=-1.0, ubu=1.0, soft_terminal_weight=10.0, name="mpc")
    d, plant = _loop(mpc, [1.0, 0.0])
    mpc.clear_solve_log()
    _run(d, plant, mpc, t_end=2.0)
    times = [s.time for s in mpc.solve_log]
    assert times == pytest.approx(np.arange(0.0, 2.0 + 1e-9, DT).tolist())
    summary = mpc.solve_summary()
    assert summary["solves"] == len(times) and summary["period"] == DT
    assert summary["max_fraction_of_period"] == pytest.approx(summary["max_seconds"] / DT)
    assert all(s.seconds > 0 and s.iterations > 0 for s in mpc.solve_log)


def test_a_reference_port_moves_the_target():
    model = _model()
    mpc = LinearDiscreteTimeMPC(model, np.diag([10.0, 0.1]), 0.01 * np.eye(1), N=30, dt=DT,
                                x_ref=np.zeros(2), lbu=-5.0, ubu=5.0, soft_terminal_weight=100.0,
                                reference_port=True, osqp_settings=TIGHT, name="mpc")
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystemDiscrete(A, B, np.eye(2), np.zeros((2, 1)), DT, name="plant"))
    ref = b.add(lib.Constant(np.array([2.5, 0.0]), name="ref"))
    b.add(mpc)
    b.connect(plant.output_ports[0], mpc.input_ports[0])
    b.connect(ref.output_ports[0], mpc.input_ports[1])
    b.connect(mpc.output_ports[0], plant.input_ports[0])
    d = b.build()
    x = np.asarray(_run(d, plant, mpc).outputs["x"])
    assert x[-1, 0] == pytest.approx(2.5, abs=0.02)


def test_a_diagram_with_the_mpc_copies_with_parameters():
    mpc = LinearDiscreteTimeMPC(_model(), np.eye(2), np.eye(1), N=10, dt=DT, x_ref=np.zeros(2),
                                lbu=-1.0, ubu=1.0, soft_terminal_weight=10.0, name="mpc")
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystemDiscrete(A, B, np.eye(2), np.zeros((2, 1)), DT,
                                        initialize_states=[1.0, 0.0], name="plant"))
    g = b.add(lib.Gain(1.0, name="g"))
    b.add(mpc)
    b.connect(plant.output_ports[0], mpc.input_ports[0])
    b.connect(mpc.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], plant.input_ports[0])
    d = b.build()
    first = _run(d, plant, mpc, t_end=2.0)
    copy = d.with_parameters({"g.gain": jnp.asarray(1.0)})
    again = jaxonomy.simulate(copy, copy.create_context(), (0.0, 2.0),
                              recorded_signals={"x": copy["plant"].output_ports[0]},
                              options=SimulatorOptions(max_major_steps=200))
    np.testing.assert_array_equal(np.asarray(again.outputs["x"]), np.asarray(first.outputs["x"]))
    assert copy["mpc"].solver is not mpc.solver


def test_a_solve_depends_on_its_inputs_alone():
    """Without warm start, a solve gives the same command whatever was solved
    before it (members of a batch, a replay)."""
    mpc = LinearDiscreteTimeMPC(_model(), np.eye(2), np.eye(1), N=10, dt=DT, x_ref=np.zeros(2),
                                lbu=-1.0, ubu=1.0, soft_terminal_weight=10.0, name="mpc")
    first = np.asarray(mpc._np_solve(0.0, None, np.array([1.0, 0.0])))
    mpc._np_solve(0.0, None, np.array([-3.0, 2.0]))
    again = np.asarray(mpc._np_solve(0.0, None, np.array([1.0, 0.0])))
    fresh = LinearDiscreteTimeMPC(_model(), np.eye(2), np.eye(1), N=10, dt=DT, x_ref=np.zeros(2),
                                  lbu=-1.0, ubu=1.0, soft_terminal_weight=10.0, name="mpc")
    np.testing.assert_array_equal(again, first)
    np.testing.assert_array_equal(np.asarray(fresh._np_solve(0.0, None, np.array([1.0, 0.0]))), first)
