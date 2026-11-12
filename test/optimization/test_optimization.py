# SPDX-License-Identifier: MIT

"""
Standalone tests for optimization framework. These are separated from any UI or json
processing.
"""

import importlib.util
import platform
import pytest
import numpy as np
import jax.numpy as jnp

HAS_EVOSAX = importlib.util.find_spec("evosax") is not None
from jaxonomy import DiagramBuilder, Parameter, SimulatorOptions
from jaxonomy.library import Adder, Constant, Gain, Integrator, Power
from jaxonomy.optimization import (
    IPOPT,
    DistributionConfig,
    Evosax,
    NLopt,
    Optax,
    OptaxWithStochasticVars,
    Optimizable,
    OptimizableWithStochasticVars,
    Scipy,
)
from jaxonomy.optimization import (
    NormalizeTransform,
    LogitTransform,
    CompositeTransform,
)


def _make_diagram(m=1.0, v0=0.1, x0=1.0):
    model_parameters = {
        "c": Parameter(np.array(1.0)),
        "k": Parameter(np.array(1.0)),
    }

    builder = DiagramBuilder()
    k_x = builder.add(Gain(model_parameters["k"], name="k_x"))
    c_v = builder.add(Gain(model_parameters["c"], name="c_v"))
    adder = builder.add(Adder(2, operators="--", name="adder"))
    one_over_m = builder.add(Gain(1.0 / m, name="one_over_m"))
    v = builder.add(Integrator(v0, name="v"))
    x = builder.add(Integrator(x0, name="x"))

    builder.connect(k_x.output_ports[0], adder.input_ports[0])
    builder.connect(c_v.output_ports[0], adder.input_ports[1])
    builder.connect(adder.output_ports[0], one_over_m.input_ports[0])
    builder.connect(one_over_m.output_ports[0], v.input_ports[0])
    builder.connect(v.output_ports[0], x.input_ports[0])

    builder.connect(v.output_ports[0], c_v.input_ports[0])
    builder.connect(x.output_ports[0], k_x.input_ports[0])

    ref_x = builder.add(Constant(0.0, name="ref_x"))
    ref_v = builder.add(Constant(0.0, name="ref_v"))

    err_v = builder.add(Adder(2, operators="+-", name="err_v"))
    err_x = builder.add(Adder(2, operators="+-", name="err_x"))
    sq_err_v = builder.add(Power(2.0, name="sq_err_v"))
    sq_err_x = builder.add(Power(2.0, name="sq_err_x"))
    cost_v = builder.add(Integrator(0.0, name="cost_v"))
    cost_x = builder.add(Integrator(0.0, name="cost_x"))
    objective = builder.add(Adder(2, operators="++", name="objective"))

    builder.connect(ref_v.output_ports[0], err_v.input_ports[0])
    builder.connect(v.output_ports[0], err_v.input_ports[1])
    builder.connect(ref_x.output_ports[0], err_x.input_ports[0])
    builder.connect(x.output_ports[0], err_x.input_ports[1])

    builder.connect(err_v.output_ports[0], sq_err_v.input_ports[0])
    builder.connect(err_x.output_ports[0], sq_err_x.input_ports[0])
    builder.connect(sq_err_v.output_ports[0], cost_v.input_ports[0])
    builder.connect(sq_err_x.output_ports[0], cost_x.input_ports[0])
    builder.connect(cost_v.output_ports[0], objective.input_ports[0])
    builder.connect(cost_x.output_ports[0], objective.input_ports[1])

    diagram = builder.build(parameters=model_parameters)

    return diagram


class OptimizableModel(Optimizable):
    def __init__(
        self,
        diagram,
        base_context,
        params_0,
        **kwargs,
    ):
        super().__init__(
            diagram=diagram,
            base_context=base_context,
            params_0=params_0,
            **kwargs,
        )

        self.params_keys = list(self.params_0.keys())

        self.system_for_objective = diagram["objective"]
        self.objective_port_index = 0

    def optimizable_params(self, context):
        params = {k: context.parameters[k] for k in self.params_keys}
        return params

    def objective_from_context(self, context):
        objective = self.system_for_objective.output_ports[
            self.objective_port_index
        ].eval(context)
        return objective

    def prepare_context(self, context, params):
        new_context = context.with_parameters(params)
        return new_context


class OptimizableModelWithConstraints(Optimizable):
    def __init__(
        self,
        diagram,
        base_context,
        params_0,
        **kwargs,
    ):
        self.params_keys = list(params_0.keys())

        self.system_for_objective = diagram["objective"]
        self.objective_port_index = 0

        super().__init__(
            diagram=diagram,
            base_context=base_context,
            params_0=params_0,
            **kwargs,
        )

    def optimizable_params(self, context):
        params = {k: context.parameters[k] for k in self.params_keys}
        return params

    def objective_from_context(self, context):
        objective = self.system_for_objective.output_ports[
            self.objective_port_index
        ].eval(context)
        return objective

    def constraints_from_context(self, context):
        constraint = (
            self.system_for_objective.output_ports[self.objective_port_index].eval(
                context
            )
            - 1.67
        )
        return jnp.array(constraint)

    def prepare_context(self, context, params):
        new_context = context.with_parameters(params)
        return new_context


class OptimizableModelStochastic(OptimizableWithStochasticVars):
    def __init__(
        self,
        diagram,
        base_context,
        params_0=None,
        **kwargs,
    ):
        self.params_keys = list(params_0.keys())
        self.vars_keys = ["k"]

        self.system_for_objective = diagram["objective"]
        self.objective_port_index = 0

        super().__init__(
            diagram=diagram,
            base_context=base_context,
            params_0=params_0,
            **kwargs,
        )

    def optimizable_params(self, context):
        params = {k: context.parameters[k] for k in self.params_keys}
        return params

    def stochastic_vars(self, context):
        params = {k: context.parameters[k] for k in self.vars_keys}
        return params

    def objective_from_context(self, context):
        objective = self.system_for_objective.output_ports[
            self.objective_port_index
        ].eval(context)
        return objective

    def prepare_context(self, context, params, vars):
        params_and_vars = params.copy()
        params_and_vars.update(vars)
        new_context = context.with_parameters(params_and_vars)
        return new_context


@pytest.mark.slow
def test_optimization_unbounded():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)

    sim_options = SimulatorOptions(max_major_steps=1)

    optimizable_model = OptimizableModel(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        sim_options=sim_options,
    )

    # Scipy with L-BFGS-B
    optim = Scipy(
        optimizable_model,
        "L-BFGS-B",
        opt_method_config={"maxiter": 20},
        use_autodiff_grad=True,
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)

    # JAX's scipy minimize with BFGS
    optim = Scipy(optimizable_model, "BFGS", opt_method_config={}, use_jax_scipy=True)
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)

    # Optax adam
    optim = Optax(
        optimizable_model, "adam", 0.005, {}, num_epochs=1000, print_every=100
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_EVOSAX, reason="evosax not installed")
def test_optimization_unbounded_evosax():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)
    sim_options = SimulatorOptions(max_major_steps=1)
    optimizable_model = OptimizableModel(diagram, base_context, params_0=params_0, sim_t_span=sim_t_span, sim_options=sim_options)

    # Evosax Particle Swarm Optimization
    optim = Evosax(optimizable_model, "PSO", pop_size=50, num_generations=50, print_every=10, seed=42)
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)

    # Evosax Simulated Annealing (currently the original test uses PSO twice - keep as-is)
    optim = Evosax(optimizable_model, "PSO", pop_size=50, num_generations=50, print_every=10, seed=42)
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)


@pytest.mark.slow
def test_optimization_bounded():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)

    optimizable_model = OptimizableModel(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        bounds={"c": (0.0, 1.62)},
    )

    # Scipy with L-BFGS-B
    optim = Scipy(
        optimizable_model,
        "L-BFGS-B",
        opt_method_config={"maxiter": 20},
        use_autodiff_grad=True,
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.62, atol=0.01)

    # inf bounds with non-bound supporting algorithms should also work
    optimizable_model = OptimizableModel(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        bounds={"c": (-jnp.inf, jnp.inf)},
    )
    optim = Scipy(
        optimizable_model,
        "BFGS",
        opt_method_config={"maxiter": 20},
        use_autodiff_grad=True,
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.65, atol=0.1)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_EVOSAX, reason="evosax not installed")
def test_optimization_bounded_evosax():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)
    optimizable_model = OptimizableModel(diagram, base_context, params_0=params_0, sim_t_span=sim_t_span, bounds={"c": (0.0, 1.62)})

    optim = Evosax(optimizable_model, "PSO", pop_size=50, num_generations=50, print_every=10, seed=42)
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.62, atol=0.01)


# if nlopt publishes a compatible version, reactivate this for all
@pytest.mark.skipif(
    platform.machine() == "arm64", reason="nlopt not available for arm64"
)
@pytest.mark.slow
def test_optimization_constrained():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)
    optimizable_model = OptimizableModelWithConstraints(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
    )

    # Scipy SLSQP
    optim = Scipy(
        optimizable_model,
        "SLSQP",
        opt_method_config={"maxiter": 20},
        use_autodiff_grad=True,
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 0.36, atol=0.1)
    assert np.isclose(
        optimizable_model.constraints_flat(opt_param["c"]), 0.0, atol=1e-03
    )

    # NLopt SLSQP
    optim = NLopt(optimizable_model, "slsqp")
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 0.36, atol=0.1)
    assert np.isclose(
        optimizable_model.constraints_flat(opt_param["c"]), 0.0, atol=1e-03
    )


HAS_CYIPOPT = importlib.util.find_spec("cyipopt") is not None


@pytest.mark.skipif(not HAS_CYIPOPT, reason="cyipopt not installed")
@pytest.mark.slow
def test_optimization_constrainted_ipopt():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)
    optimizable_model = OptimizableModelWithConstraints(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
    )

    optim = IPOPT(optimizable_model, options={"maxiter": 20, "disp": 0})
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 0.36, atol=0.1)
    assert np.isclose(
        optimizable_model.constraints_flat(opt_param["c"]), 0.0, atol=1e-03
    )


@pytest.mark.slow
def test_optimization_stochastic():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)

    names = ["k"]
    shapes = [()]
    distributions = ["uniform"]
    distributions_configs = [{"min": 0.5, "max": 1.5}]

    distribution_config_vars = DistributionConfig(
        names, shapes, distributions, distributions_configs
    )

    sim_options = SimulatorOptions(max_major_steps=1)

    optimizable_model = OptimizableModelStochastic(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        distribution_config_vars=distribution_config_vars,
        sim_options=sim_options,
    )

    # Optax SGD
    optim = OptaxWithStochasticVars(
        optimizable_model,
        "sgd",
        0.1,
        {},
        batch_size=10,
        num_batches=10,
        num_epochs=50,
        print_every=10,
    )
    opt_param = optim.optimize()
    assert np.isclose(opt_param["c"], 1.74, atol=0.2)


@pytest.mark.slow
def test_optimization_transforms():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)

    params_min = {"c": 0.0}
    params_max = {"c": 1.62}

    normalize = NormalizeTransform(params_min, params_max)
    logit = LogitTransform()
    composite = CompositeTransform([normalize, logit])

    optimizable_model = OptimizableModel(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        bounds=None,
        transformation=composite,
    )

    # Optax sgd
    optim = Optax(
        optimizable_model, "adam", 0.005, {}, num_epochs=10000, print_every=500
    )
    opt_param = optim.optimize()
    print(opt_param)
    assert np.isclose(opt_param["c"], 1.62, atol=0.02)
    assert opt_param["c"] >= params_min["c"]
    assert opt_param["c"] <= params_max["c"]


@pytest.mark.slow
def test_optimization_transforms_stochastic():
    diagram = _make_diagram()
    base_context = diagram.create_context()
    params_0 = {"c": 0.5}
    sim_t_span = (0.0, 2.0)

    params_min = {"c": 0.45}
    params_max = {"c": 1.15}

    normalize = NormalizeTransform(params_min, params_max)
    logit = LogitTransform()
    composite = CompositeTransform([normalize, logit])

    names = ["k"]
    shapes = [()]
    distributions = ["uniform"]
    distributions_configs = [{"min": 0.5, "max": 1.5}]

    distribution_config_vars = DistributionConfig(
        names, shapes, distributions, distributions_configs
    )

    sim_options = SimulatorOptions(max_major_steps=1)

    optimizable_model = OptimizableModelStochastic(
        diagram,
        base_context,
        params_0=params_0,
        sim_t_span=sim_t_span,
        bounds=None,
        transformation=composite,
        distribution_config_vars=distribution_config_vars,
        sim_options=sim_options,
        seed=42,
    )

    # Optax SGD
    optim = OptaxWithStochasticVars(
        optimizable_model,
        "sgd",
        0.1,
        {},
        batch_size=10,
        num_batches=10,
        num_epochs=100,
        print_every=10,
    )
    opt_param = optim.optimize()
    print(opt_param)
    assert np.isclose(opt_param["c"], params_max["c"], atol=0.2)
    assert opt_param["c"] >= params_min["c"]
    assert opt_param["c"] <= params_max["c"]


# ---------------------------------------------------------------------------
# Bounds belong to the parameter they name, whatever the key order.
# The flat parameter vector is ordered by `ravel_pytree` (sorted keys), so
# keys given out of alphabetical order exercise the pairing.
# ---------------------------------------------------------------------------

HAS_NLOPT = importlib.util.find_spec("nlopt") is not None


class _EachConstantWantsFive(Optimizable):
    """Two constants, ``za`` and ``aa``, both pulled towards 5."""

    def __init__(self, **kwargs):
        builder = DiagramBuilder()
        self.blocks = {
            "za": builder.add(Constant(0.5, name="za")),
            "aa": builder.add(Constant(0.5, name="aa")),
        }
        total = builder.add(Adder(2, name="s"))
        builder.connect(self.blocks["za"].output_ports[0], total.input_ports[0])
        builder.connect(self.blocks["aa"].output_ports[0], total.input_ports[1])
        diagram = builder.build(name="d")
        kwargs.setdefault("params_0", {"za": 0.5, "aa": 0.5})
        super().__init__(
            diagram, diagram.create_context(), sim_t_span=(0.0, 0.1), **kwargs
        )

    def optimizable_params(self, context):
        return {k: context[b.system_id].parameters["value"] for k, b in self.blocks.items()}

    def prepare_context(self, context, params):
        for key, block in self.blocks.items():
            context = context.with_subcontext(
                block.system_id,
                context[block.system_id].with_parameters({"value": params[key]}),
            )
        return context

    def objective_from_context(self, context):
        return sum(
            (context[b.system_id].parameters["value"] - 5.0) ** 2
            for b in self.blocks.values()
        )


_ZA_LOW_AA_HIGH = {"za": (0.0, 1.0), "aa": (0.0, 10.0)}


def test_flat_bounds_follow_their_names_in_any_key_order():
    """`bounds_flat` and `init_min_max_flat` line up with `params_0_flat`."""
    model = _EachConstantWantsFive(
        params_0={"zz": jnp.array([0.5, 0.5]), "aa": 0.5},
        bounds={"zz": (0.0, 1.0), "aa": (0.0, 10.0)},
        init_min_max={"zz": (0.1, 0.9), "aa": (2.0, 8.0)},
    )
    flat_names = ["aa", "zz", "zz"]  # ravel_pytree order: sorted keys
    assert model.unflatten_params(jnp.array([7.0, 1.0, 2.0]))["aa"] == 7.0
    expected_bounds = {"aa": (0.0, 10.0), "zz": (0.0, 1.0)}
    expected_init = {"aa": (2.0, 8.0), "zz": (0.1, 0.9)}
    assert model.bounds_flat == [expected_bounds[n] for n in flat_names]
    assert model.init_min_max_flat == [expected_init[n] for n in flat_names]


def test_scipy_bounds_follow_their_names_in_any_key_order():
    model = _EachConstantWantsFive(bounds=_ZA_LOW_AA_HIGH)
    result = Scipy(model, "L-BFGS-B", use_autodiff_grad=True).optimize()
    assert np.isclose(float(result["za"]), 1.0, atol=1e-6), result.params
    assert np.isclose(float(result["aa"]), 5.0, atol=1e-4), result.params


@pytest.mark.slow
@pytest.mark.parametrize(
    "make_optimizer",
    [
        pytest.param(lambda m, method=method: Scipy(m, method), id=f"scipy-{method}")
        for method in ("SLSQP", "TNC", "trust-constr", "Powell", "Nelder-Mead")
    ]
    + [
        pytest.param(
            lambda m: IPOPT(m, options={"disp": 0}),
            id="ipopt",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("cyipopt") is None,
                reason="cyipopt not installed",
            ),
        ),
        pytest.param(
            lambda m: NLopt(m, "slsqp"),
            id="nlopt",
            marks=pytest.mark.skipif(not HAS_NLOPT, reason="nlopt not installed"),
        ),
    ],
)
def test_every_bounded_optimizer_pairs_bounds_by_name(make_optimizer):
    model = _EachConstantWantsFive(bounds=_ZA_LOW_AA_HIGH)
    result = make_optimizer(model).optimize()
    assert np.isclose(float(result["za"]), 1.0, atol=1e-3), result.params
    assert np.isclose(float(result["aa"]), 5.0, atol=1e-2), result.params


@pytest.mark.slow
@pytest.mark.skipif(not HAS_EVOSAX, reason="evosax not installed")
def test_evosax_bounds_follow_their_names_in_any_key_order():
    model = _EachConstantWantsFive(bounds=_ZA_LOW_AA_HIGH)
    result = Evosax(
        model, "PSO", pop_size=30, num_generations=40, print_every=None, seed=0
    ).optimize()
    assert 0.0 <= float(result["za"]) <= 1.0 + 1e-9, result.params
    assert float(result["aa"]) > 2.0, result.params  # not held to za's [0, 1]


def test_multistart_samples_each_parameter_within_its_own_bounds():
    from jaxonomy.optimization import MultiStart

    model = _EachConstantWantsFive(
        params_0={"za": 0.5, "aa": 9.0}, bounds=_ZA_LOW_AA_HIGH
    )
    starts = MultiStart(
        model, lambda m: None, n_starts=50, sample_scale=20.0, seed=0
    )._generate_starts()
    named =[model.unflatten_params(jnp.array(row)) for row in starts]
    assert all(0.0 <= float(p["za"]) <= 1.0 for p in named)
    assert any(float(p["aa"]) > 1.0 for p in named)


# ---------------------------------------------------------------------------
# A fit over parameters the objective sees only in combination warns
# (fixtures in conftest.py)
# ---------------------------------------------------------------------------


def test_fit_over_gains_seen_only_as_their_product_warns(product_only_gains):
    with pytest.warns(UserWarning, match=r"S, a are not separately identifiable"):
        fit = Scipy(
            product_only_gains,
            "L-BFGS-B",
            use_autodiff_grad=True,
            opt_method_config={"maxiter": 200, "ftol": 1e-14},
        ).optimize()
    assert float(fit["S"]) * float(fit["a"]) == pytest.approx(1.0, rel=1e-4)
    (direction,) = fit.unidentifiable_directions
    assert direction.combination == "S * a"


@pytest.mark.slow
@pytest.mark.parametrize(
    "make_optimizer",
    [
        pytest.param(
            lambda m: IPOPT(m, options={"disp": 0}),
            id="ipopt",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("cyipopt") is None,
                reason="cyipopt not installed",
            ),
        ),
        pytest.param(
            lambda m: NLopt(m, "slsqp"),
            id="nlopt",
            marks=pytest.mark.skipif(not HAS_NLOPT, reason="nlopt not installed"),
        ),
        pytest.param(lambda m: Optax(m, "adam", 0.01, {}, num_epochs=50), id="optax"),
    ],
)
def test_other_optimizers_warn_over_gains_seen_only_as_their_product(
    product_only_gains, make_optimizer
):
    with pytest.warns(UserWarning, match=r"only S \* a is determined"):
        fit = make_optimizer(product_only_gains).optimize()
    (direction,) = fit.unidentifiable_directions
    assert set(direction.params) == {"a", "S"}


def test_fit_of_separable_gains_does_not_warn(separable_gains):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = Scipy(separable_gains, "L-BFGS-B", use_autodiff_grad=True).optimize()
    assert float(fit["a"]) == pytest.approx(1.0, rel=1e-3)
    assert float(fit["S"]) == pytest.approx(1.0, rel=1e-3)
    assert fit.unidentifiable_directions == []
    assert not [w for w in caught if "identifiable" in str(w.message)]


if __name__ == "__main__":
    # test_optimization_unbounded()
    # test_optimization_bounded()
    # test_optimization_constrained()
    # test_optimization_stochastic()
    # test_optimization_transforms()
    test_optimization_transforms_stochastic()
