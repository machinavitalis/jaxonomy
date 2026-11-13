# SPDX-License-Identifier: MIT

"""Optimizing against requirements on the recorded trajectory: an overshoot,
a settling time and an effort bound as constraints, with no integrator added
to the diagram, the optimizer's trace kept, and the result as a change table."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, Parameter
from jaxonomy import library as lib
from jaxonomy.library import step_metrics
from jaxonomy.library import trajectory_metrics as tm
from jaxonomy.optimization import MetricsWriter, Optimizable, Scipy, tune_parameters
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax
from jaxonomy.uq import Requirement

skip_if_not_jax()

T_END, DT = 5.0, 0.02
OPTIONS = SimulatorOptions(enable_autodiff=True, rtol=1e-8, atol=1e-10)
START = {"kp": 1.0, "ki": 0.3}
BOUNDS = {"kp": (0.1, 10.0), "ki": (0.05, 10.0)}
REQUIREMENTS = [
    Requirement("overshoot", "overshoot", 5.0, signal="y", options={"final_value": 1.0}),
    Requirement("settling", "settling_time", 2.0, signal="y", options={"final_value": 1.0}),
    Requirement("effort", "peak", 4.0, signal="u"),
]


def _loop():
    """A PI loop around 1 / ((s + 1)(0.2 s + 1)), tracking a unit step.
    Nothing in it measures a requirement."""
    params = {"kp": Parameter(START["kp"]), "ki": Parameter(START["ki"])}
    b = DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PID(kp=params["kp"], ki=params["ki"], kd=0.0, n=100.0, name="pid"))
    plant = b.add(lib.TransferFunction([1.0], [0.2, 1.2, 1.0], name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    d = b.build(parameters=params)
    return d, {"y": plant.output_ports[0], "u": pid.output_ports[0]}


def _tune(d, signals):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return tune_parameters(
            d, d.create_context(), (0.0, T_END), START,
            set_params=lambda ctx, p: ctx.with_parameters(p),
            objective_fn=lambda traj: tm.iae(traj.time, traj.outputs["y"], reference=1.0),
            requirements=REQUIREMENTS,
            recorded_signals=signals, record_interval=DT,
            bounds=BOUNDS, n_iter=60, sim_options=OPTIONS, verbose=False,
        )


@pytest.fixture(scope="module")
def tuned():
    d, signals = _loop()
    n_blocks = len(d.nodes)
    return d, signals, n_blocks, _tune(d, signals)


def test_tuning_against_trajectory_requirements_meets_every_bound(tuned):
    d, signals, n_blocks, res = tuned

    assert len(d.nodes) == n_blocks  # nothing added to the diagram
    assert res.success, res.message
    assert set(res.margins) == {"overshoot", "settling", "effort"}
    assert all(m >= 0.0 for m in res.margins.values()), res.margins

    # The margins hold on an independent run of the result, scored by step_metrics.
    tuned = d.with_parameters({k: jnp.asarray(v) for k, v in res.params.items()})
    run = jaxonomy.simulate(
        tuned, tuned.create_context(), (0.0, T_END),
        options=SimulatorOptions(rtol=1e-8, atol=1e-10),
        recorded_signals={"y": tuned["plant"].output_ports[0], "u": tuned["pid"].output_ports[0]},
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=DT),
    )
    s = step_metrics(np.asarray(run.time), np.asarray(run.outputs["y"]), final_value=1.0)
    assert s.overshoot <= 5.0 + 1e-6
    assert s.settling_time <= 2.0 + 1e-6
    assert float(np.max(np.abs(np.asarray(run.outputs["u"])))) <= 4.0 + 1e-6

    # The start missed a requirement: the optimizer moved the gains.
    assert min(r.margin(r.value(_start_trajectory(d, signals))) for r in REQUIREMENTS) < 0


def _start_trajectory(d, signals):
    from jaxonomy.simulation import record_trajectory

    return record_trajectory(d, d.create_context(), (0.0, T_END), signals, DT, options=OPTIONS)


def test_the_trace_has_one_row_per_iteration_without_a_metrics_writer(tuned):
    res = tuned[3]
    assert len(res.trace) == res.raw.nit >= 1
    assert [row["iteration"] for row in res.trace] == list(range(1, res.raw.nit + 1))
    assert all({"objective", "kp", "ki"} <= set(row) for row in res.trace)
    assert len(res.history) == res.raw.nit


def test_the_change_table_lists_each_gain_before_and_after(tuned):
    res = tuned[3]
    table = res.change_table()
    gains = {row["name"]: row for row in table if "name" in row}
    assert set(gains) == {"kp", "ki"}
    for name in ("kp", "ki"):
        assert gains[name]["before"] == START[name]
        assert gains[name]["after"] == pytest.approx(float(res.params[name]))
        assert (gains[name]["lower"], gains[name]["upper"]) == BOUNDS[name]
    margins = {row["requirement"]: row["margin"] for row in table if "requirement" in row}
    assert margins == res.margins


class _NoParamsHook(Optimizable):
    def prepare_context(self, context, params):
        return context.with_parameters(params)

    def objective_from_context(self, traj):
        return tm.ise(traj.time, traj.outputs["y"], reference=1.0)

    def constraints_from_context(self, traj):
        return jnp.stack([r.constraint(traj) for r in REQUIREMENTS])


def test_an_optimizable_needs_only_params_0_and_records_its_trace(tmp_path):
    d, signals = _loop()
    problem = _NoParamsHook(
        d, d.create_context(), sim_t_span=(0.0, T_END), params_0=START, bounds=BOUNDS,
        sim_options=OPTIONS, recorded_signals=signals, record_interval=DT,
    )
    assert problem.has_constraints
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plain = Scipy(problem, "SLSQP", opt_method_config={"maxiter": 3}).optimize()
        written = Scipy(problem, "SLSQP", opt_method_config={"maxiter": 3},
                        metrics_writer=MetricsWriter(str(tmp_path / "trace.csv"))).optimize()
    assert len(plain.trace) == plain.nit and len(plain.loss_history) == plain.nit
    # A writer streams the same rows; the in-memory trace is not doubled.
    assert len(written.loss_history) == written.nit
    rows = (tmp_path / "trace.csv").read_text().strip().splitlines()
    assert len(rows) - 1 == written.nit

    with pytest.raises(TypeError, match="params_0"):
        _NoParamsHook(d, d.create_context(), sim_t_span=(0.0, T_END), sim_options=OPTIONS,
                      recorded_signals=signals, record_interval=DT)
