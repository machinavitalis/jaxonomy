# SPDX-License-Identifier: MIT

"""
Base classes for optimizables.

Once created, the optimizables can be passed to an optimizer instance for optimization.
"""

from typing import Optional
from abc import ABC, abstractmethod
import dataclasses
from dataclasses import dataclass, field
import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.flatten_util import ravel_pytree


def _raise_if_unsettled(diagram, context):
    """Raise the error of a chart whose transitions did not settle in the
    run that ended in ``context``, as ``simulate`` does (through a callback
    when traced, as under the optimizer's jit and grad)."""
    if context is None:
        return
    from ....library.state_machine import raise_if_unsettled, unsettled_charts

    raise_if_unsettled(diagram, unsettled_charts(context))

from jaxonomy.backend.typing import Array
from jaxonomy.simulation import Simulator, SimulatorOptions, estimate_max_major_steps
from jaxonomy.logging import logger


@dataclass
class DesignParameter:
    """
    For UI purposes, this is used to structure optimization jobs from UI
    """

    param_name: str
    initial: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None


@dataclass
class Distribution:
    """
    For UI purposes, this is used to structure optimization jobs from UI
    """

    name: str
    # shape is not defined in json: ui_jobs.py creates shapes from json input
    shape: Optional[tuple] = None
    # includes min, max, mean, std_dev
    options: Optional[dict] = field(default_factory=dict)


@dataclass
class StochasticParameter:
    """
    For UI purposes, this is used to structure optimization jobs from UI
    """

    param_name: str
    distribution: Distribution


@dataclass
class DistributionConfig:
    """
    Structure of attributes for specifying distributions for stochastic variables
    """

    names: list[str]
    shapes: list[tuple]
    distributions: list[str]
    distributions_configs: list[dict]


def _flatten_bounds(bounds, params):
    # `ravel_pytree(params)` orders the flat vector by leaf order, which for a
    # dict is sorted by key, not insertion order. Walk the leaves in that same
    # order so each flat entry carries the bounds of the parameter it belongs to.
    bounds_flat = []
    for path, value in jax.tree_util.tree_flatten_with_path(params)[0]:
        lower, upper = bounds[path[0].key]
        size = np.size(value)
        bounds_flat.extend(
            zip(jnp.full(size, lower).tolist(), jnp.full(size, upper).tolist())
        )
    return bounds_flat


class OptimizableBase(ABC):
    """
    Base class for all optimizables.

    It creates a simulator for the user diagram, sets initial parameter values, and
    creates unflattening function for the parameters.

    The abstract methods `optimizable_params` and `objective_from_context` must be
    provided by concrete classes. The `constraints_from_context` method is optional.
    Its default implementation returns None, implying no constraints. When constraints
    are present, derived classes should override this method.

    Parameters:
        diagram: Diagram or LeafSystem
            The system to be optimized.
        base_context: Context
            The base context for the system, which can be used for parameter
            initialization when initial values are not directly provided.
        sim_t_span: tuple
            The time span for simulation.
        params_0: dict of {parameter_name: parameter_value} pairs
            Initial parameter values. If not provided, the `optimizable_params` method
            will be used to extract these from the base context.
        bounds: dict of {parameter_name: (lower_bound, upper_bound)} pairs
            Bounds for optimization. For array parameters a single tuple representing
            the bounds on all the array members is expected.
        transformation: Transform
            transformation to be applied to the parameters before optimization. This
            object should provide two methods `transform` and `inverse_transform`. The
            `transform` method should take a dict of parameters and return a transformed
            dict of parameters. The `inverse_transform` method should take a dict of
            transformed parameters and return the original dict of parameters.
            See the classes in `optimization.framework.base.transformations`.
        init_min_max: dict of {parameter_name: (min, max)} pairs
            Min and max values for initialization. Applies only to population-based
            optimizers. For array parameters a single tuple representing the min/max
            values for all the array members is expected.
        seed: int
            Seed for any necessary randomization.
        sim_options: SimulatorOptions
            Options for the simulator that will be used in the optimization loop.
            The reverse-mode gradient's accuracy follows the solver tolerances
            (``rtol``, ``atol``) as the simulated loss does; ``max_checkpoints``
            sets only how much of the forward pass is kept in memory.
    """

    def __init__(
        self,
        diagram,
        base_context,
        sim_t_span,
        params_0,
        bounds,
        transformation,
        init_min_max,
        seed,
        sim_options=None,
    ):
        self.diagram = diagram
        self.base_context = base_context

        self.start_time, self.stop_time = sim_t_span

        # Create simulator
        if sim_options is None:
            sim_options = {}
        else:
            sim_options = dataclasses.asdict(sim_options)
            sim_options.pop("enable_autodiff", None)  # will be hard set to True

        max_major_steps = sim_options.pop("max_major_steps", None)
        if max_major_steps is None:
            max_major_steps = estimate_max_major_steps(
                diagram,
                sim_t_span,
            )

        options = SimulatorOptions(
            enable_autodiff=True,
            max_major_steps=max_major_steps,
            **sim_options,
        )
        self.simulator = Simulator(diagram, options=options)

        # Initialize params
        if params_0 is None:
            self.params_0 = self.optimizable_params(base_context)
        else:
            self.params_0 = params_0

        # Convert to jnp arrays if params_0 values were lists or tuples
        self.params_0 = {key: jnp.array(value) for key, value in self.params_0.items()}

        # Transform parameters
        self.transformation = transformation
        if transformation is not None:
            self.params_0 = transformation.transform(self.params_0)

        self.params_0_flat, self.unflatten_params = ravel_pytree(self.params_0)
        self.num_optvars = self.params_0_flat.size

        # key for any randomization
        self.key = jr.PRNGKey(
            np.random.randint(0, 2**32, dtype=np.int64) if seed is None else seed
        )

        # bounds for optimization
        self.bounds = bounds

        # Transform bounds
        if transformation is not None and bounds is not None:
            lbs = {key: value[0] for key, value in bounds.items()}
            ubs = {key: value[1] for key, value in bounds.items()}
            lbs = transformation.transform(lbs)
            ubs = transformation.transform(ubs)
            self.bounds = {key: (lbs[key], ubs[key]) for key in lbs.keys()}

        self.bounds_flat = (
            _flatten_bounds(self.bounds, self.params_0) if bounds is not None else None
        )

        # min max for initilization —-- only for population-based optimizers
        self.init_min_max = init_min_max

        # Transform init_min_max
        if transformation is not None and init_min_max is not None:
            mins = {key: value[0] for key, value in init_min_max.items()}
            maxs = {key: value[1] for key, value in init_min_max.items()}
            mins = transformation.transform(mins)
            maxs = transformation.transform(maxs)
            self.init_min_max = {key: (mins[key], maxs[key]) for key in mins.keys()}

        self.init_min_max_flat = (
            _flatten_bounds(self.init_min_max, self.params_0)
            if init_min_max is not None
            else None
        )

        if getattr(self, "_record", None) is not None:
            # The hooks take a recorded trajectory: one is not made here.
            self.has_constraints = (
                type(self).constraints_from_context
                is not OptimizableBase.constraints_from_context
            )
        else:
            self.has_constraints = (
                self.constraints_from_context(base_context) is not None
            )

    def optimizable_params(self, context) -> dict:
        """
        Extract optimizable model-specific parameters from the context.
        These should be in the form of a dict of Pytrees.

        Only called when ``params_0`` is not given; override it, or pass
        ``params_0``.
        """
        raise TypeError(
            f"{type(self).__name__}: pass params_0 (the initial parameter values) "
            "or override optimizable_params(context)"
        )

    @abstractmethod
    def objective_from_context(self, context):
        """Model-specific objective function, evaluated on final context
        (on a :class:`~jaxonomy.simulation.Trajectory` when the optimizable
        records signals)."""
        pass

    def constraints_from_context(self, context):
        """Model-specific constraints, evaluated on final context (on a
        :class:`~jaxonomy.simulation.Trajectory` when the optimizable records
        signals). Each entry must be >= 0 at a feasible point.
        If constraints are present then this method should be overridden by the user.
        """
        return None


class Optimizable(OptimizableBase):
    """
    Base class for all optimizables with no stochastic variables.

    For parameters, see `OptimizableBase`.

    The abstract method `prepare_context` should update the context to incorporate the
    optimization parameters.

    With ``recorded_signals`` (``{name: output port}``) and ``record_interval``
    (seconds), the objective and constraints are functions of the recorded
    trajectory: `objective_from_context` and `constraints_from_context` receive
    a :class:`~jaxonomy.simulation.Trajectory` (``time``, ``outputs``,
    ``context``) recorded with :func:`~jaxonomy.simulation.record_trajectory`,
    so an overshoot, a settling time or an integral of the error is a
    constraint without an integrator added to the diagram.

    This classs creates methods for evaluation of the objective and constraints from the
    concrete implementation of the abstract methods. This class also creates methods for
    batched evaluation of the objective and constraints, which are useful for optimizers
    that can work with batches (eg. Optax), and population-based optimizers.
    """

    def __init__(
        self,
        diagram,
        base_context,
        sim_t_span=(0.0, 1.0),
        params_0=None,
        bounds=None,
        transformation=None,
        init_min_max=None,
        seed=None,
        sim_options=None,
        recorded_signals=None,
        record_interval=None,
    ):
        self._record = None
        if recorded_signals is not None:
            if record_interval is None:
                raise ValueError(
                    "recorded_signals needs record_interval, the spacing in seconds "
                    "of the grid the signals are recorded on"
                )
            from jaxonomy.simulation.trajectory import make_trajectory_recorder

            self._record = make_trajectory_recorder(
                diagram, recorded_signals, sim_t_span, record_interval, sim_options
            )
        super().__init__(
            diagram,
            base_context,
            sim_t_span,
            params_0,
            bounds,
            transformation,
            init_min_max,
            seed,
            sim_options,
        )
        self.batched_objective = jax.jit(jax.vmap(self.objective, in_axes=(0,)))
        self.batched_objective_flat = jax.jit(
            jax.vmap(self.objective_flat, in_axes=(0,))
        )

        self.batched_constraints = jax.jit(jax.vmap(self.constraints, in_axes=(0,)))
        self.batched_constraints_flat = jax.jit(
            jax.vmap(self.constraints_flat, in_axes=(0,))
        )

    @abstractmethod
    def prepare_context(self, context, params: dict):
        """
        Model-specific updates to incorporate the sample data and parameters.
        Return the updated context.
        """
        pass

    def run_simulation(self, params: dict):
        """
        Run simulation and return final results context, or, when the
        optimizable records signals, the :class:`~jaxonomy.simulation.Trajectory`
        (its ``time``, ``outputs`` and final ``context``), differentiably.
        """
        context = self.base_context.with_time(self.start_time)
        context = self.prepare_context(context, params)
        if self._record is not None:
            trajectory = self._record(context)
            _raise_if_unsettled(self.diagram, getattr(trajectory, "context", None))
            return trajectory
        results = self.simulator.advance_to(self.stop_time, context)
        _raise_if_unsettled(self.diagram, results.context)
        return results.context

    def objective_flat(self, params: Array):
        """Objective function for optimization with flattened parameters input"""
        return self.objective(self.unflatten_params(jnp.atleast_1d(params)))

    def objective(self, params: dict):
        """Objective function for optimization with dict parameters input"""
        if self.transformation is not None:
            params = self.transformation.inverse_transform(params)
        results_context = self.run_simulation(params)
        return self.objective_from_context(results_context)

    def constraints_flat(self, params: Array):
        """Constraints function for optimization with flattened parameters input"""
        return self.constraints(self.unflatten_params(jnp.atleast_1d(params)))

    def constraints(self, params: dict):
        """Constraints function for optimization with dict parameters input"""
        if self.transformation is not None:
            params = self.transformation.inverse_transform(params)
        results_context = self.run_simulation(params)
        return self.constraints_from_context(results_context)


class OptimizableWithStochasticVars(OptimizableBase):
    """
    Base class for all optimizables with stochastic variables. This is designed
    only for Optax optimizers and without constraints. Other optimizers are unlikely to
    work well with stochastic variables.

    This class is similar to `Optimizable` with the key difference that both `params`
    and `vars` (stochastic variables) need to be updated as opposed to `params` alone

    Parameters:
        vars_0: dict
            Initial stochastic variable values. If not provided, the
            `stochastic_vars` method will be used to extract these from the
            base context.
        distribution_config_vars: DistributionConfig
            Configuration for stochastic variables. If not provided, standard normal
            distribution is used.
    """

    def __init__(
        self,
        diagram,
        base_context,
        sim_t_span=(0.0, 1.0),
        params_0=None,
        vars_0=None,
        distribution_config_vars=None,
        bounds=None,
        transformation=None,
        seed=None,
        sim_options=None,
    ):
        super().__init__(
            diagram,
            base_context,
            sim_t_span,
            params_0,
            bounds,
            transformation,
            init_min_max=None,
            seed=seed,
            sim_options=sim_options,
        )

        if vars_0 is None:
            self.vars_0 = self.stochastic_vars(base_context)
        else:
            self.vars_0 = vars_0

        self.vars_0_flat, self.unflatten_vars = ravel_pytree(self.vars_0)
        self.num_stochastic_vars = self.vars_0_flat.size

        self.batched_objective = jax.jit(jax.vmap(self.objective, in_axes=(None, 0)))
        self.batched_objective_flat = jax.jit(
            jax.vmap(self.objective_flat, in_axes=(None, 0))
        )

        if distribution_config_vars is None:
            logger.warning(
                "`distribution_config_vars` is not specified. Using standard normal "
                "as the default distribution"
            )
            self.distribution_config_vars = DistributionConfig(
                names=list(self.vars_0.keys()),
                shapes=[jnp.shape(x) for x in self.vars_0.values()],
                distributions=["normal"] * len(self.vars_0),
                distributions_configs=[{}] * len(self.vars_0),
            )
        else:
            self.distribution_config_vars = distribution_config_vars

    @abstractmethod
    def prepare_context(self, context, params: dict, vars: dict):
        """
        Model-specific updates to incorporate the parameters and stochastic vars.
        Return the updated context.
        """
        pass

    @abstractmethod
    def stochastic_vars(self, context) -> dict:
        """
        Extract stochastic `vars` from the context.
        These should be in the form of a dict of Pytrees.
        """
        pass

    def run_simulation(self, params: dict, vars: dict):
        """Run simulation and return final results context."""
        context = self.base_context.with_time(self.start_time)
        context = self.prepare_context(context, params, vars)
        results = self.simulator.advance_to(self.stop_time, context)
        _raise_if_unsettled(self.diagram, results.context)
        return results.context

    def objective_flat(self, params: Array, vars: Array):
        """Objective function for optimization with flattened parameters and vars
        input"""
        return self.objective(
            self.unflatten_params(jnp.atleast_1d(params)),
            self.unflatten_vars(jnp.atleast_1d(vars)),
        )

    def objective(self, params: dict, vars: dict):
        """Objective function for optimization with dict parameters and vars input"""
        if self.transformation is not None:
            params = self.transformation.inverse_transform(params)
        results_context = self.run_simulation(params, vars)
        return self.objective_from_context(results_context)

    def sample_random_vars(self, num_samples):
        """Generate random samples of the stochastic variables"""
        names = self.distribution_config_vars.names
        shapes = self.distribution_config_vars.shapes
        distributions = self.distribution_config_vars.distributions
        distributions_configs = self.distribution_config_vars.distributions_configs
        data, flat_data = self._generate_random_data(
            names,
            shapes,
            distributions,
            distributions_configs,
            num_samples,
        )
        return data, flat_data

    def generate_batches(
        self,
        data,
        num_batches,
        batch_size,
    ):
        """
        Given all samples `data`, generate `num_batches` random batches of size
        `batch_size` each
        """
        num_samples = data.shape[0]
        self.key, subkey = jr.split(self.key)
        batch_indices = jax.random.choice(
            subkey, num_samples, (num_batches, batch_size), replace=True
        )
        batches = data[batch_indices]
        return batches

    @staticmethod
    def _distribution(name: str, key, shape, options: dict):
        # remap options from json names to jax.random names
        # NOTE: code users should be able to pass default argnames (i.e. those used
        # by jax.random), for example, "minval" and "maxval" for uniform distribution
        if name == "normal":
            mean = options.get("mean", 0.0)
            std_dev = options.get("std_dev", 1.0)
            return jr.normal(key, shape) * std_dev + mean

        if name == "lognormal":
            mean = options.get("mean", 0.0)
            sigma = options.get("std_dev", 1.0)
            return jr.lognormal(key, sigma=sigma, shape=shape) + mean

        if name == "uniform":
            minval = options.get("min", 0.0)
            maxval = options.get("max", 1.0)
            return jr.uniform(key, shape=shape, minval=minval, maxval=maxval)

        warnings.warn(f"Unknown distribution: {name}.")
        sample_func = getattr(jr, name)
        return sample_func(key, shape, **options)

    def _generate_random_data(
        self,
        names,
        shapes,
        distributions,
        distributions_configs,
        num_samples,
    ):
        data = {}
        self.key, *subkeys = jr.split(self.key, len(names) + 1)
        for key, name, shape, distribution, distribution_config in zip(
            subkeys, names, shapes, distributions, distributions_configs
        ):
            data[name] = self._distribution(
                distribution,
                key,
                (num_samples, *shape),
                distribution_config,
            )

        def _flatten(x):
            x_flat, _ = ravel_pytree(x)
            return x_flat

        return data, _flatten(data)
