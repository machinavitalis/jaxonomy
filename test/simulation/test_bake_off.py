# SPDX-License-Identifier: MIT

"""Several designs on one scenario set: a table of metrics whose every row is
the run of that design on that scenario, ranked by a stated rule."""

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import trajectory_metrics as tm
from jaxonomy.simulation import (
    ResultsMode,
    ResultsOptions,
    SimulatorOptions,
    bake_off,
    simulate_batch,
)
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

# The plant: a motor's angle, theta'' = -theta' + u, from rest to a reference.
A = np.array([[0.0, 1.0], [0.0, -1.0]])
B = np.array([[0.0], [1.0]])
DT = 0.05
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=DT)
OPTIONS = SimulatorOptions(math_backend="jax", max_major_steps=600, rtol=1e-8, atol=1e-10)
REFS = np.linspace(0.5, 2.0, 20)  # 20 scenarios: the reference changes per scenario
T_END = 6.0


def _plant(b):
    return b.add(lib.LTISystem(A, B, np.eye(2), np.zeros((2, 1)), name="plant"))


def _angle(b, plant):
    pick = b.add(lib.Demultiplexer(2, name="pick"))
    b.connect(plant.output_ports[0], pick.input_ports[0])
    return pick


def _pid():
    b = jaxonomy.DiagramBuilder()
    plant = _plant(b)
    pick = _angle(b, plant)
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PID(kp=4.0, ki=0.5, kd=1.0, n=50.0, name="pid"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(pick.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="pid_loop"), {"theta": pick.output_ports[0], "u": pid.output_ports[0]}


def _lqr_gain():
    P = scipy.linalg.solve_continuous_are(A, B, np.diag([10.0, 1.0]), np.eye(1))
    return (B.T @ P).ravel()


def _lqr():
    k = _lqr_gain()
    b = jaxonomy.DiagramBuilder()
    plant = _plant(b)
    pick = _angle(b, plant)
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp = b.add(lib.Gain(float(k[0]), name="k_theta"))
    kv = b.add(lib.Gain(float(k[1]), name="k_omega"))
    u = b.add(lib.Adder(2, operators="+-", name="u"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(pick.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], kp.input_ports[0])
    b.connect(pick.output_ports[1], kv.input_ports[0])
    b.connect(kp.output_ports[0], u.input_ports[0])
    b.connect(kv.output_ports[0], u.input_ports[1])
    b.connect(u.output_ports[0], plant.input_ports[0])
    return b.build(name="lqr_loop"), {"theta": pick.output_ports[0], "u": u.output_ports[0]}


def _mpc():
    pytest.importorskip("osqp")
    b = jaxonomy.DiagramBuilder()
    plant = _plant(b)
    pick = _angle(b, plant)
    ref = b.add(lib.Constant(1.0, name="ref"))
    zero = b.add(lib.Constant(0.0, name="zero"))
    x_ref = b.add(lib.Multiplexer(2, name="x_ref"))
    model = lib.LTISystem(A, B, np.eye(2), np.zeros((2, 1)))
    mpc = b.add(lib.LinearDiscreteTimeMPC(
        model, np.diag([10.0, 1.0]), np.eye(1), N=20, dt=DT, x_ref=np.zeros(2),
        lbu=-6.0, ubu=6.0, soft_terminal_weight=10.0, reference_port=True, name="mpc",
    ))
    b.connect(ref.output_ports[0], x_ref.input_ports[0])
    b.connect(zero.output_ports[0], x_ref.input_ports[1])
    b.connect(plant.output_ports[0], mpc.input_ports[0])
    b.connect(x_ref.output_ports[0], mpc.input_ports[1])
    b.connect(mpc.output_ports[0], plant.input_ports[0])
    return b.build(name="mpc_loop"), {"theta": pick.output_ports[0], "u": mpc.output_ports[0]}


def _normalized_iae(run):
    # The reference is the run's final target: the scenario's value.
    target = np.asarray(run.outputs["theta"])[-1]
    return float(tm.iae(run.time, run.outputs["theta"], reference=target)) / abs(target)


def _effort(run):
    return float(tm.ise(run.time, run.outputs["u"]))


@pytest.fixture(scope="module")
def table():
    designs = {"PID": _pid(), "LQR": _lqr(), "MPC": _mpc()}
    return designs, bake_off(
        designs, (0.0, T_END), {"ref.value": jnp.asarray(REFS)},
        {"normalized_iae": _normalized_iae, "effort": _effort},
        rank_by="normalized_iae", options=OPTIONS, results_options=GRID, seed=7,
    )


def test_every_row_is_the_separate_run_of_that_design_and_scenario(table):
    designs, result = table
    assert result.designs == ["PID", "LQR", "MPC"] and len(result.rows()) == 60
    for name, (diagram, recorded) in designs.items():
        for i in (0, 7, 19):
            alone = diagram.with_parameters({"ref.value": jnp.asarray(REFS[i])})
            run = jaxonomy.simulate(
                alone, alone.create_context(), (0.0, T_END), options=OPTIONS,
                recorded_signals={k: alone[p.system.name].output_ports[p.index] for k, p in recorded.items()},
                results_options=GRID, seed=result.batches[name].seeds[i],
            )
            assert _normalized_iae(run) == result.values[name][i, 0]
            assert _effort(run) == result.values[name][i, 1]
            member = result.member(name, i)
            assert _effort(member.replay()) == member.values["effort"]


def test_the_mpc_follows_a_reference_that_changes_per_scenario(table):
    _, result = table
    theta = np.asarray(result.batches["MPC"].outputs["theta"])[:, -1]
    np.testing.assert_allclose(theta, REFS, rtol=0.02)


def test_the_ranking_follows_its_stated_rule(table):
    _, result = table
    means = {d: np.mean(result.values[d][:, 0]) for d in result.designs}
    assert result.ranking == sorted(means, key=means.get)
    assert result.rule == "mean normalized_iae over 20 scenarios, lowest first"
    assert result.summary["MPC"]["normalized_iae"] == pytest.approx(means["MPC"])


def test_a_vmapped_batch_of_the_mpc_equals_the_kernel_path():
    """The MPC's solve is a host callback; members of a vmapped batch are
    solved one after the other and give the rows of the kernel path."""
    d, rec = _mpc()
    refs = {"ref.value": jnp.asarray([0.5, 1.0, 1.5])}
    kernel = simulate_batch(d, (0.0, 2.0), refs, OPTIONS, rec, results_options=GRID)
    vmapped = simulate_batch(d, (0.0, 2.0), refs, OPTIONS, rec, results_options=GRID, use_vmap=True)
    assert vmapped.used_vmap and not kernel.used_vmap
    # A vectorised member may differ in the last bits on some platforms
    # (see KNOWN_GAPS.md); replay(i) is the bit-for-bit path.
    np.testing.assert_allclose(
        np.asarray(vmapped.outputs["theta"]), np.asarray(kernel.outputs["theta"]), rtol=1e-12, atol=1e-14
    )
