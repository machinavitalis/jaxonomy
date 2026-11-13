# SPDX-License-Identifier: MIT

"""A trajectory recorded on a fixed grid that jax.grad, jax.jit and jax.vmap
go through."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, Parameter
from jaxonomy import library as lib
from jaxonomy.simulation import (
    ResultsMode,
    ResultsOptions,
    SimulatorOptions,
    record_trajectory,
    trajectory_grid,
)
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

TIGHT = SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12)


def _first_order():
    params = {"K": Parameter(2.0), "a": Parameter(1.5)}
    b = DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    k = b.add(lib.Gain(params["K"], name="k"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    rate = b.add(lib.Gain(params["a"], name="rate"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(one.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], rate.input_ports[0])
    b.connect(rate.output_ports[0], x.input_ports[0])
    return b.build(parameters=params)


def test_samples_are_the_solution_on_the_grid_and_match_simulate():
    d = _first_order()
    sig = {"x": d["x"].output_ports[0], "e": d["err"].output_ports[0]}
    traj = record_trajectory(d, d.create_context(), (0.0, 3.0), sig, 0.1, options=TIGHT)
    t = np.asarray(traj.time)
    np.testing.assert_allclose(t, np.arange(31) * 0.1, atol=1e-12)
    np.testing.assert_allclose(traj.outputs["x"], 2.0 * (1 - np.exp(-1.5 * t)), atol=1e-8)
    assert float(traj.context.time) == pytest.approx(3.0)

    ref = jaxonomy.simulate(
        d, d.create_context(), (0.0, 3.0), options=SimulatorOptions(rtol=1e-10, atol=1e-12),
        recorded_signals=sig,
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1),
    )
    np.testing.assert_allclose(traj.outputs["x"], ref.outputs["x"], atol=1e-8)
    np.testing.assert_allclose(traj.outputs["e"], ref.outputs["e"], atol=1e-8)


def test_gradients_of_a_function_of_the_samples_are_exact():
    d = _first_order()
    sig = {"x": d["x"].output_ports[0]}
    t = trajectory_grid((0.0, 3.0), 0.1)

    def f(theta):
        ctx = d.create_context().with_parameters({"K": theta[0], "a": theta[1]})
        x = record_trajectory(d, ctx, (0.0, 3.0), sig, 0.1, options=TIGHT).outputs["x"]
        return jnp.sum(x**2)

    theta = jnp.array([2.0, 1.5])
    g = jax.grad(f)(theta)
    K, a = 2.0, 1.5
    x = K * (1 - np.exp(-a * t))
    dK = np.sum(2 * x * (1 - np.exp(-a * t)))
    da = np.sum(2 * x * K * t * np.exp(-a * t))
    np.testing.assert_allclose(g, [dK, da], rtol=1e-6)


def test_a_record_vmaps_over_parameters():
    d = _first_order()
    sig = {"x": d["x"].output_ports[0]}

    def final(K):
        ctx = d.create_context().with_parameters({"K": K})
        return record_trajectory(d, ctx, (0.0, 2.0), sig, 0.5, options=TIGHT).outputs["x"][-1]

    out = jax.vmap(final)(jnp.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(out, np.array([1.0, 2.0, 3.0]) * (1 - np.exp(-3.0)), rtol=1e-7)


def test_a_horizon_off_the_grid_ends_at_the_horizon():
    d = _first_order()
    traj = record_trajectory(d, d.create_context(), (0.0, 1.05), {"x": d["x"].output_ports[0]}, 0.1, options=TIGHT)
    assert traj.time.shape == (11,)
    assert float(traj.context.time) == pytest.approx(1.05)
    with pytest.raises(ValueError, match="interval"):
        trajectory_grid((0.0, 1.0), 0.0)


def test_an_interval_that_runs_out_of_major_steps_is_reported():
    b = DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    hold = b.add(lib.ZeroOrderHold(0.01, name="hold"))  # an update every 0.01 s
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(one.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], x.input_ports[0])
    d = b.build()
    sig = {"x": x.output_ports[0]}
    ok = record_trajectory(d, d.create_context(), (0.0, 1.0), sig, 0.1, options=TIGHT)
    assert abs(float(ok.shortfall)) <= 1e-12  # rounding of the integer time only
    np.testing.assert_allclose(ok.outputs["x"], np.asarray(ok.time), atol=1e-9)
    with pytest.raises(RuntimeError, match="max_major_steps_per_interval"):
        record_trajectory(d, d.create_context(), (0.0, 1.0), sig, 0.1, options=TIGHT,
                          max_major_steps_per_interval=2)
