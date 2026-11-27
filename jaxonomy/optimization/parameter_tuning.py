# SPDX-License-Identifier: MIT

"""High-level autodiff-based parameter tuning for jaxonomy diagrams.

This module wraps the lower-level `Optimizable` framework into a single
function-call API for the common case: "I have a diagram with some scalar
parameters (controller gains, set-points, time constants, etc.) and I want
to find values that minimize an objective evaluated over a simulation."

The simulator is differentiable, so the gradient of the objective with
respect to the parameters is computed automatically via JAX, and a
standard nonlinear optimizer (Scipy L-BFGS-B by default, or any Optax
optimizer) is used to find a local minimum.

Why this exists
---------------
Without this API, tuning controller gains in a closed-loop diagram is
typically done by hand: edit a constant, re-run the simulation, look at
a plot, repeat. Each iteration is wall-clock-bound by simulation time
and exploits exactly zero of the gradient information that JAX already
computes for free. With this API the same loop runs at simulation speed
times a small constant overhead per gradient step, and finds locally
optimal parameter values without human intervention.

Example
-------
    >>> import jax.numpy as jnp
    >>> import jaxonomy
    >>> from jaxonomy.optimization import tune_parameters
    >>>
    >>> # Build a closed-loop diagram once. The controller exposes some
    >>> # parameters via the jaxonomy `Parameter` mechanism (or via context
    >>> # manipulation in `set_params`).
    >>> diagram, plant, controller = build_my_loop(K_p_init=1.0)
    >>> ctx = diagram.create_context()
    >>>
    >>> def set_params(context, params):
    ...     # Write parameter values into the context.
    ...     return context.with_parameter(controller, "K_p", params["K_p"])
    >>>
    >>> def objective(results_context):
    ...     # Final continuous state, want it near zero (regulation).
    ...     x_f = results_context.continuous_state
    ...     return jnp.sum(x_f ** 2)
    >>>
    >>> result = tune_parameters(
    ...     diagram=diagram,
    ...     base_context=ctx,
    ...     sim_t_span=(0.0, 10.0),
    ...     params_0={"K_p": 1.0},
    ...     set_params=set_params,
    ...     objective_fn=objective,
    ...     bounds={"K_p": (0.0, 100.0)},
    ...     optimizer="scipy-lbfgs",
    ...     n_iter=50,
    ... )
    >>> print("Optimal K_p:", float(result.params["K_p"]))
    >>> print("Final objective:", float(result.objective))
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from jaxonomy.logging import logger
from jaxonomy.optimization.framework import (
    Optimizable,
    Scipy,
    OptimizationResult,
)
from jaxonomy.simulation import SimulatorOptions, estimate_max_major_steps


__all__ = [
    "tune_parameters",
    "TuningResult",
    "co_design",
    "CoDesignResult",
]


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass
class TuningResult:
    """Result of a `tune_parameters` call.

    Attributes:
        params: Optimal parameter values as a dict {name: jax.Array}.
        objective: Final objective value (scalar).
        history: The objective at each optimizer iteration.
        success: True if the optimizer reported successful convergence.
        message: Human-readable status from the underlying optimizer.
        raw: Underlying `OptimizationResult` from the optimizer framework
            (for inspection of optimizer-specific fields).
        trace: One row per iteration: ``{"iteration", "objective", <each
            parameter>}``.
        params_0, bounds: The starting values and bounds, for the change table.
        margins: ``{requirement name: margin}`` at the result, when
            ``requirements`` were given (each >= 0 when it holds).
        param_names: Flat parameter names (``"theta[1]"`` for an entry of an
            array parameter), the order of ``covariance``.
        covariance: Parameter covariance at the optimum, ``sigma^2 (J^T J)^-1``
            (Gauss-Newton, ``J`` the Jacobian of the residuals, ``sigma^2``
            their variance estimated from the fit), when ``residual_fn`` was
            given; else ``None``.
        standard_errors: ``{name: standard error}``; ``inf`` for a parameter
            the data does not determine.
        confidence_intervals: ``{name: (low, high)}`` at ``confidence_level``
            (Student t with ``n_residuals - n_params`` degrees of freedom).
        confidence_level: The level of the intervals.
        residual_variance: ``sigma^2 = SSR / (n_residuals - n_params)``.
        n_residuals: Number of residuals.
        rank_deficient: True when the residual Jacobian is (numerically) rank
            deficient: some parameter or combination is not determined by
            the data.
        unidentifiable: The flat directions found (``UnidentifiableDirection``,
            each naming its parameters and the combination that is
            determined).
    """

    params: Dict[str, jax.Array]
    objective: float
    history: list = field(default_factory=list)
    success: bool = True
    message: str = ""
    raw: Optional[OptimizationResult] = None
    trace: list = field(default_factory=list)
    params_0: dict = field(default_factory=dict)
    bounds: Optional[dict] = None
    margins: dict = field(default_factory=dict)
    param_names: list = field(default_factory=list)
    covariance: Optional[np.ndarray] = None
    standard_errors: Optional[dict] = None
    confidence_intervals: Optional[dict] = None
    confidence_level: Optional[float] = None
    residual_variance: Optional[float] = None
    n_residuals: Optional[int] = None
    rank_deficient: bool = False
    unidentifiable: list = field(default_factory=list)

    @property
    def unidentifiable_params(self) -> list:
        """Names of the parameters on a flat direction, sorted."""
        return sorted({p for d in self.unidentifiable for p in d.params})

    def interval(self, name: str) -> Tuple[float, float]:
        """The confidence interval of parameter ``name``."""
        if self.confidence_intervals is None:
            raise ValueError(
                "no confidence intervals: pass residual_fn to tune_parameters"
            )
        return self.confidence_intervals[name]

    def change_table(self) -> list:
        """One row per tuned parameter: ``{"name", "before", "after",
        "lower", "upper"}``, then one per requirement: ``{"requirement",
        "margin"}`` at the result."""
        rows = []
        for name in sorted(self.params):
            lo, hi = (None, None) if not self.bounds or name not in self.bounds else self.bounds[name]
            rows.append(
                {
                    "name": name,
                    "before": np.asarray(self.params_0.get(name)).tolist(),
                    "after": np.asarray(self.params[name]).tolist(),
                    "lower": lo,
                    "upper": hi,
                }
            )
        rows.extend({"requirement": r, "margin": m} for r, m in self.margins.items())
        return rows


# ---------------------------------------------------------------------------
# Internal Optimizable subclass — constructed dynamically per call
# ---------------------------------------------------------------------------


class _CallableOptimizable(Optimizable):
    """An Optimizable whose `prepare_context` and `objective_from_context`
    are user-supplied callables.

    This is the lightweight bridge between the high-level `tune_parameters`
    surface and the existing Optimizable / Optimizer framework. We do not
    expose this class publicly — users get one-call simplicity through
    `tune_parameters`.
    """

    def __init__(
        self,
        diagram,
        base_context,
        sim_t_span,
        params_0,
        bounds,
        set_params_fn,
        objective_fn,
        sim_options,
        requirements=None,
        recorded_signals=None,
        record_interval=None,
        requirement_guard=0.0,
        params_cost=None,
    ):
        self._guard = float(requirement_guard)
        self._set_params_fn = set_params_fn
        self._objective_fn = objective_fn
        self._params_cost = params_cost
        self._params_init = dict(params_0)
        # Set after the base class has probed the constraints on a context.
        self._requirements = []
        super().__init__(
            diagram=diagram,
            base_context=base_context,
            sim_t_span=sim_t_span,
            params_0=params_0,
            bounds=bounds,
            sim_options=sim_options,
            recorded_signals=recorded_signals,
            record_interval=record_interval,
        )
        self._requirements = list(requirements or [])
        self.has_constraints = bool(self._requirements)

    def prepare_context(self, context, params: dict):
        return self._set_params_fn(context, params)

    def objective_from_context(self, context):
        return self._objective_fn(context)

    def objective(self, params: dict):
        value = super().objective(params)
        if self._params_cost is not None:
            if self.transformation is not None:
                params = self.transformation.inverse_transform(params)
            value = value + self._params_cost(params)
        return value

    def constraints_from_context(self, context):
        if not self._requirements:
            return None
        return jnp.stack(
            [jnp.asarray(r.constraint(context), dtype=float) for r in self._requirements]
        ) - self._guard

    def optimizable_params(self, context) -> dict:
        # The framework calls this when params_0 was not supplied; in our
        # API params_0 is always passed explicitly, so we just echo it.
        # Each value is wrapped in a JAX-compatible array.
        return {k: jnp.asarray(v) for k, v in self._params_init.items()}


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------


# Optimizer aliases supported as strings. Anything not in this map is
# interpreted as a scipy method name and routed to the Scipy optimizer.
# Scipy method names are case-sensitive in the underlying framework.
_OPTIMIZER_ALIASES = {
    "scipy": ("scipy", "L-BFGS-B"),
    "scipy-lbfgs": ("scipy", "L-BFGS-B"),
    "scipy-lbfgsb": ("scipy", "L-BFGS-B"),
    "scipy-bfgs": ("scipy", "BFGS"),
    "scipy-slsqp": ("scipy", "SLSQP"),
    "scipy-trust-constr": ("scipy", "trust-constr"),
    "scipy-nelder-mead": ("scipy", "Nelder-Mead"),
    "scipy-nm": ("scipy", "Nelder-Mead"),
    "optax": ("optax", "adam"),
    "optax-adam": ("optax", "adam"),
    "optax-sgd": ("optax", "sgd"),
}

# Set of accepted scipy method names (mixed case). Lower-case aliases are
# converted to these canonical forms.
_SCIPY_METHODS = {
    "nelder-mead": "Nelder-Mead",
    "powell": "Powell",
    "cg": "CG",
    "bfgs": "BFGS",
    "newton-cg": "Newton-CG",
    "l-bfgs-b": "L-BFGS-B",
    "tnc": "TNC",
    "cobyla": "COBYLA",
    "slsqp": "SLSQP",
    "trust-constr": "trust-constr",
    "dogleg": "dogleg",
    "trust-ncg": "trust-ncg",
    "trust-krylov": "trust-krylov",
    "trust-exact": "trust-exact",
}


def tune_parameters(
    diagram,
    base_context,
    sim_t_span: Tuple[float, float],
    params_0: Dict[str, Any],
    set_params: Callable[[Any, Dict[str, jax.Array]], Any],
    objective_fn: Optional[Callable[[Any], jax.Array]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    optimizer: str = "scipy-lbfgs",
    n_iter: int = 100,
    learning_rate: float = 0.05,
    sim_options: Optional[SimulatorOptions] = None,
    verbose: bool = True,
    *,
    residual_fn: Optional[Callable[[Any], jax.Array]] = None,
    recorded_signals: Optional[Dict[str, Any]] = None,
    record_interval: Optional[float] = None,
    requirements: Optional[list] = None,
    requirement_guard: float = 1e-6,
    confidence_level: float = 0.95,
    params_cost: Optional[Callable[[Dict[str, jax.Array]], jax.Array]] = None,
    callback: Optional[Callable[[int, float], Any]] = None,
) -> TuningResult:
    """Tune scalar parameters of a jaxonomy diagram to minimize an objective.

    The simulator is differentiated through using JAX autodiff; the gradient
    of `objective_fn` with respect to each entry of `params_0` is computed
    automatically, and an optimizer minimizes the objective.

    Args:
        diagram: A built jaxonomy diagram.
        base_context: A `Context` created from the diagram. The optimizer
            calls `set_params(base_context, params)` each iteration to inject
            the current parameter values, then advances the simulator over
            `sim_t_span`, then evaluates `objective_fn` on the final context.
        sim_t_span: `(t0, tf)` simulation interval.
        params_0: Dict of initial parameter values. Each value must be a
            scalar or a JAX-compatible array.
        set_params: Callback `(context, params_dict) -> updated_context`.
            Typical implementations write parameter values into LeafSystem
            parameters via `context.with_parameter(...)`, or modify initial
            states.
        objective_fn: Callback `(results_context) -> scalar`. The optimizer
            minimizes this. Must be differentiable through JAX. Optional when
            `residual_fn` is given (the objective is then the sum of squared
            residuals).
        bounds: Optional dict `{param_name: (lb, ub)}` for box constraints.
            Only honoured by box-constrained optimizers (l-bfgs-b, slsqp,
            trust-constr); ignored otherwise.
        optimizer: Optimizer alias or scipy method name. Defaults to
            "scipy-lbfgs". See `_OPTIMIZER_ALIASES` for shortcuts.
        n_iter: Maximum number of optimizer iterations.
        learning_rate: Learning rate for optax optimizers (ignored by scipy).
        sim_options: Optional `SimulatorOptions`. If None, a default with
            autodiff enabled is used. The gradient's accuracy follows the
            solver tolerances (`rtol`, `atol`) as the simulated objective does;
            `max_checkpoints` sets only how much of the forward pass is kept.
        verbose: If True, log progress to the jaxonomy logger.
        residual_fn: Callback `(results) -> residual vector` for a
            least-squares fit (model minus measurement at each sample). With
            it, the result carries the parameter covariance at the optimum
            (Gauss-Newton: ``sigma^2 (J^T J)^-1``, ``J`` the residuals'
            Jacobian by reverse-mode autodiff, ``sigma^2`` the residual
            variance ``SSR / (n - p)``), standard errors, confidence intervals
            at `confidence_level`, and, when ``J`` is rank deficient, the
            parameters the data does not determine.
        recorded_signals: ``{name: output port}`` recorded every
            `record_interval` seconds, differentiably
            (:func:`jaxonomy.simulation.record_trajectory`). With them, the
            callbacks receive a ``Trajectory`` (``time``, ``outputs``,
            ``context``) instead of the final context, so an objective or a
            residual can be any function of the recorded signals.
        record_interval: Grid spacing for `recorded_signals`, in seconds.
        requirements: :class:`jaxonomy.uq.Requirement` list, each kept with a
            margin >= 0 as a constraint of the fit (SLSQP is used, as
            L-BFGS-B takes bounds only). Their margins at the result are in
            ``TuningResult.margins``.
        requirement_guard: Each requirement is held at a margin of at least
            this (relative), so that a result on a constraint's boundary,
            which an optimizer meets only to its tolerance, still meets it.
        confidence_level: Level of the confidence intervals (default 0.95).
        params_cost: Optional callback ``(params) -> scalar`` added to the
            objective: a cost of the parameter values themselves, such as the
            mass or price of a hardware variable, which the simulation does
            not see. Differentiated with the rest.
        callback: Optional ``callback(iteration, objective)``, called after
            each optimizer iteration with its number (from 1) and its
            objective (its entry of ``history``), to report progress while
            the optimizer runs.

    Returns:
        A `TuningResult` with optimal parameter values, the final objective,
        the iteration trace, the change table, and a reference to the raw
        optimizer result; with `residual_fn`, the covariance and intervals.

    Example (a fit with intervals)::

        result = tune_parameters(
            plant, plant.create_context(), (0.0, 4.0), {"K": 1.0, "a": 1.0},
            set_params=lambda ctx, p: ctx.with_parameters(p),
            residual_fn=lambda traj: traj.outputs["y"] - y_measured,
            recorded_signals={"y": plant["x"].output_ports[0]},
            record_interval=0.05,
            bounds={"K": (0.1, 10.0), "a": (0.1, 10.0)},
        )
        result.confidence_intervals["K"]   # (low, high) at 95 %
        result.unidentifiable_params       # [] when the data determines all

    Notes:
        - **Discrete parameters** (e.g., a horizon length `N`, a state-machine
          guard threshold) are not differentiable through the simulator and
          should be left as fixed hyperparameters. If you need to sweep them,
          wrap `tune_parameters` in an outer loop or grid search.
        - **Saturation regions** (`jnp.clip`, `jax.lax.cond` with hard
          switches) have zero gradient. Tuning parameters whose value
          determines a saturation region may be impossible from a starting
          point already saturated; consider warm-starting away from the
          saturation boundary.
        - **Bounds enforcement**: with `scipy-lbfgs` / `slsqp` /
          `trust-constr`, bounds are honoured by the solver. With `optax`
          optimizers, bounds are not enforced; clip parameters yourself in
          `set_params` if you need them.

    See also:
        `jaxonomy.optimization.Optimizable` — the lower-level interface this
        function wraps. Use it directly if you need stochastic variables,
        constraints, or batched evaluations.
    """
    if objective_fn is None:
        if residual_fn is None:
            raise TypeError("tune_parameters needs objective_fn or residual_fn")

        def objective_fn(results):
            r = jnp.ravel(residual_fn(results))
            return jnp.sum(r * r)

    if requirements and recorded_signals is None:
        if any(isinstance(getattr(r, "metric", None), str) for r in requirements):
            raise ValueError(
                "a requirement on a named metric reads a recorded signal: pass "
                "recorded_signals and record_interval"
            )

    if sim_options is None:
        sim_options = SimulatorOptions(enable_autodiff=True)

    # Default max_major_steps if user didn't provide it
    if sim_options.max_major_steps is None:
        sim_options = dataclasses.replace(
            sim_options,
            max_major_steps=estimate_max_major_steps(diagram, sim_t_span),
        )

    # Normalize bounds: the Optimizable framework expects a dict of (lb, ub)
    # tuples; missing keys mean unbounded. We pass through as-is.
    optimizable = _CallableOptimizable(
        diagram=diagram,
        base_context=base_context,
        sim_t_span=sim_t_span,
        params_0=params_0,
        bounds=bounds,
        set_params_fn=set_params,
        objective_fn=objective_fn,
        sim_options=sim_options,
        requirements=requirements,
        recorded_signals=recorded_signals,
        record_interval=record_interval,
        requirement_guard=requirement_guard,
        params_cost=params_cost,
    )

    # Resolve optimizer choice
    opt_kind, opt_method = _resolve_optimizer(optimizer)
    if requirements and opt_kind == "scipy" and opt_method not in ("SLSQP", "trust-constr", "COBYLA"):
        logger.info(
            f"tune_parameters: {opt_method} takes no constraints; using SLSQP "
            "to keep the requirements"
        )
        opt_method = "SLSQP"

    if verbose:
        logger.info(
            f"tune_parameters: optimizer={opt_kind}/{opt_method}, "
            f"params={list(params_0.keys())}, n_iter={n_iter}"
        )

    raw_result: OptimizationResult
    if opt_kind == "scipy":
        opt = Scipy(
            optimizable=optimizable,
            opt_method=opt_method,
            opt_method_config={"maxiter": int(n_iter), "disp": bool(verbose)},
            callback=callback,
        )
        raw_result = opt.optimize()
    elif opt_kind == "optax":
        # The Optax runner in jaxonomy is wired for stochastic-variable
        # optimization. Tuning deterministic diagram parameters via optax is
        # not yet exposed at this top-level API. Users who need it should
        # build an OptimizableWithStochasticVars directly.
        raise NotImplementedError(
            "Optax-based tuning for deterministic diagrams is not yet supported "
            "by `tune_parameters`. Use optimizer='scipy-lbfgs' (default) for now, "
            "or drop down to OptimizableWithStochasticVars + Optax directly."
        )
    else:
        raise ValueError(f"Unknown optimizer kind: {opt_kind!r}")

    # Reassemble result
    optimal_params = raw_result.params
    final_objective = (
        float(raw_result.final_loss)
        if raw_result.final_loss is not None
        else float("nan")
    )
    success = bool(getattr(raw_result, "success", True))
    message = str(getattr(raw_result, "message", ""))

    if verbose:
        logger.info(
            f"tune_parameters: done. final objective={final_objective:.6g}, "
            f"success={success}"
        )

    result = TuningResult(
        params=optimal_params,
        objective=final_objective,
        history=list(getattr(raw_result, "loss_history", []) or []),
        success=success,
        message=message,
        raw=raw_result,
        trace=list(getattr(raw_result, "trace", []) or []),
        params_0={k: np.asarray(v) for k, v in params_0.items()},
        bounds=None if bounds is None else dict(bounds),
    )
    if requirements:
        at_result = jax.jit(optimizable.run_simulation)(
            {k: jnp.asarray(v) for k, v in optimal_params.items()}
        )
        result.margins = {
            r.name: float(r.margin(r.value(at_result))) for r in requirements
        }
    if residual_fn is not None:
        _attach_uncertainty(
            result, optimizable, residual_fn, optimal_params, confidence_level
        )
    return result


@dataclass
class CoDesignResult:
    """A joint and a size-then-tune design on one objective; see :func:`co_design`.

    Attributes:
        joint: The :class:`TuningResult` of the hardware and control
            variables tuned together.
        sequential: The :class:`TuningResult` of the control variables tuned
            with the hardware held at its sized values.
        sized: The hardware values the sequential design holds.
        joint_objective: The objective at the joint optimum.
        sequential_objective: The objective at the sequential optimum, the
            hardware at its sized values.
        stopped: Whether a ``callback`` stopped the two designs; each is then
            where its optimizer was when it did.
    """

    joint: TuningResult
    sequential: TuningResult
    sized: Dict[str, Any]
    joint_objective: float
    sequential_objective: float
    stopped: bool = False

    @property
    def improvement(self) -> float:
        """How much lower the joint objective is, as a fraction of the
        sequential one (negative when the joint design is worse)."""
        return (self.sequential_objective - self.joint_objective) / abs(self.sequential_objective)

    @property
    def joint_wins(self) -> bool:
        """Whether the joint optimum beats size-then-tune on the objective."""
        return self.joint_objective < self.sequential_objective

    def table(self) -> str:
        """Each variable in both designs, and their objectives."""
        names = [*self.sized, *(k for k in self.joint.params if k not in self.sized)]
        rows = [f"{'':16s} {'size-then-tune':>16s} {'joint':>16s}"]
        for k in names:
            seq = self.sized[k] if k in self.sized else self.sequential.params[k]
            rows.append(f"{k:16s} {float(np.asarray(seq)):16.6g} {float(np.asarray(self.joint.params[k])):16.6g}")
        rows.append(f"{'objective':16s} {self.sequential_objective:16.6g} {self.joint_objective:16.6g}")
        return "\n".join(rows)


@dataclass(frozen=True)
class CoDesignStep:
    """What :func:`co_design` passes its ``callback`` after each iteration.

    Attributes:
        design: ``"sequential"`` (size-then-tune) or ``"joint"``.
        iteration: The iteration of that design's optimizer (from 1).
        objective: Its objective there.
    """

    design: str
    iteration: int
    objective: float


def co_design(
    diagram,
    base_context,
    sim_t_span: Tuple[float, float],
    hardware: Dict[str, Any],
    control: Dict[str, Any],
    set_params: Callable[[Any, Dict[str, jax.Array]], Any],
    objective_fn: Callable[[Any], jax.Array],
    *,
    hardware_cost: Optional[Callable[[Dict[str, jax.Array]], jax.Array]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    callback: Optional[Callable[[CoDesignStep], Any]] = None,
    side_by_side: bool = True,
    **tune_options,
) -> CoDesignResult:
    """Design the hardware and its control together, and against size-then-tune.

    ``hardware`` holds the hardware variables (an inertia, a motor constant,
    a spring) at the values sizing gave them: a rule the hardware must meet
    on its own, such as a datasheet margin or an open-loop requirement.
    Size-then-tune holds them there and tunes the ``control`` variables
    alone; the joint design tunes all of them together, from the same
    start. Both minimise the same objective, ``objective_fn(results) +
    hardware_cost(params)``, over the same bounds with the same optimizer,
    so the two optima compare, and both objectives are evaluated by one
    function. A joint optimum never loses to a sequential one it starts
    from, unless the optimizer stops at a worse local minimum.

    The two designs are independent, so they run side by side, each in a
    thread of its own (the simulation releases the interpreter while it
    runs), as a study's members do; each gives what it gives alone.

    Args:
        diagram, base_context, sim_t_span, objective_fn: As for
            :func:`tune_parameters`.
        hardware: ``{name: sized value}`` of the hardware variables.
        control: ``{name: start}`` of the control variables.
        set_params: ``(context, params) -> context``, ``params`` holding
            every hardware and control variable.
        hardware_cost: Optional ``(params) -> scalar`` added to the
            objective (the mass or price of the hardware), with ``params``
            as for ``set_params``.
        bounds: ``{name: (low, high)}`` for any of the variables.
        callback: ``callback(step)``, called after each iteration of either
            design with a :class:`CoDesignStep`, one call at a time, to report
            progress while the designs run; it stops both where they are by
            raising ``StopIteration`` (``scipy.optimize``'s norm), and the
            result says so (``stopped``).
        side_by_side: Run the two designs at once (default), or size-then-tune
            first and the joint design after it.
        **tune_options: Further keyword arguments of
            :func:`tune_parameters` (``optimizer``, ``n_iter``,
            ``sim_options``, ``recorded_signals``, ``record_interval``,
            ``requirements``...), the same for both designs.

    Returns:
        :class:`CoDesignResult`.
    """
    import concurrent.futures
    import threading

    overlap = set(hardware) & set(control)
    if overlap:
        raise ValueError(f"co_design: {sorted(overlap)} are both hardware and control variables")
    bounds = dict(bounds or {})
    tune_options.setdefault("verbose", False)
    sized = {k: jnp.asarray(v) for k, v in hardware.items()}
    one_at_a_time, stop = threading.Lock(), threading.Event()

    def reporter(design):
        if callback is None:
            return None

        def report(iteration, objective):
            if stop.is_set():
                raise StopIteration
            with one_at_a_time:
                try:
                    callback(CoDesignStep(design, int(iteration), float(objective)))
                except StopIteration:
                    stop.set()
                    raise

        return report

    def held(ctx, p):
        return set_params(ctx, {**sized, **p})

    def size_then_tune():
        return tune_parameters(
            diagram, base_context, sim_t_span, dict(control), held, objective_fn,
            bounds={k: v for k, v in bounds.items() if k in control} or None,
            params_cost=None if hardware_cost is None else (lambda p: hardware_cost({**sized, **p})),
            callback=reporter("sequential"), **tune_options,
        )

    def together():
        return tune_parameters(
            diagram, base_context, sim_t_span, {**hardware, **control}, set_params, objective_fn,
            bounds=bounds or None, params_cost=hardware_cost, callback=reporter("joint"), **tune_options,
        )

    if side_by_side:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="co_design") as pool:
            running = [pool.submit(size_then_tune), pool.submit(together)]
            sequential, joint = (f.result() for f in running)
    else:
        # After a stop, the joint design stops at its first iteration.
        sequential = size_then_tune()
        joint = together()

    options = tune_options.get("sim_options") or SimulatorOptions(enable_autodiff=True)
    if options.max_major_steps is None:
        options = dataclasses.replace(
            options, max_major_steps=estimate_max_major_steps(diagram, sim_t_span)
        )
    judge = _CallableOptimizable(
        diagram=diagram, base_context=base_context, sim_t_span=sim_t_span,
        params_0={**hardware, **control}, bounds=None, set_params_fn=set_params,
        objective_fn=objective_fn, sim_options=options,
        recorded_signals=tune_options.get("recorded_signals"),
        record_interval=tune_options.get("record_interval"), params_cost=hardware_cost,
    )

    def value(params):
        return float(judge.objective({k: jnp.asarray(v) for k, v in params.items()}))

    return CoDesignResult(
        joint=joint,
        sequential=sequential,
        sized=dict(hardware),
        joint_objective=value(joint.params),
        sequential_objective=value({**sized, **sequential.params}),
        stopped=stop.is_set(),
    )


def _attach_uncertainty(result, optimizable, residual_fn, params, level):
    """Gauss-Newton covariance, standard errors and intervals at the optimum."""
    from scipy.stats import t as student_t

    from jax.flatten_util import ravel_pytree

    from jaxonomy.optimization.framework.base.identifiability import (
        _expand_param_names,
        find_unidentifiable_directions,
    )

    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {level}")
    flat, unflatten = ravel_pytree({k: jnp.asarray(v, dtype=float) for k, v in params.items()})

    def residuals(theta):
        return jnp.ravel(residual_fn(optimizable.run_simulation(unflatten(theta))))

    def with_value(theta):
        r_ = residuals(theta)
        return r_, r_

    J, r = jax.jit(jax.jacrev(with_value, has_aux=True))(flat)
    r = np.asarray(r, dtype=float)
    J = np.asarray(J, dtype=float).reshape(r.size, -1)
    n, p = J.shape
    names = _expand_param_names(unflatten(flat))
    dof = n - p
    if dof < 1:
        raise ValueError(
            f"{n} residuals cannot give intervals for {p} parameters: the "
            "residual variance needs more residuals than parameters"
        )
    sigma2 = float(r @ r) / dof
    JtJ = J.T @ J
    theta = np.asarray(flat, dtype=float)

    def sum_of_squares(th):
        rr = residuals(th)
        return jnp.sum(rr * rr)

    directions = find_unidentifiable_directions(
        JtJ, J.T @ r, theta, names, objective=jax.jit(sum_of_squares)
    )
    lam, V = np.linalg.eigh(0.5 * (JtJ + JtJ.T))
    top = float(np.max(np.abs(lam))) if lam.size else 0.0
    keep = lam > 1e-12 * top if top > 0 else np.zeros_like(lam, dtype=bool)
    inv = (V[:, keep] / lam[keep]) @ V[:, keep].T
    cov = sigma2 * inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    flat_members = {p_ for d in directions for p_ in d.params}
    se = np.array([np.inf if nm in flat_members else v for nm, v in zip(names, se)])
    q = float(student_t.ppf(0.5 * (1.0 + level), dof))
    result.param_names = names
    result.covariance = cov
    result.standard_errors = dict(zip(names, se.tolist()))
    result.confidence_intervals = {
        nm: (float(th - q * e), float(th + q * e)) for nm, th, e in zip(names, theta, se)
    }
    result.confidence_level = float(level)
    result.residual_variance = sigma2
    result.n_residuals = int(n)
    result.unidentifiable = directions
    result.rank_deficient = bool(directions) or int(np.sum(keep)) < p
    if result.rank_deficient:
        named = ", ".join(sorted(flat_members)) or "a combination of parameters"
        note = (
            f"the data does not determine {named}: their intervals are unbounded "
            "(" + "; ".join(str(d) for d in directions) + ")"
        )
        result.message = (result.message + "; " if result.message else "") + note
        warnings.warn(f"tune_parameters: {note}", UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_optimizer(spec: str) -> Tuple[str, str]:
    """Resolve an optimizer alias to (kind, method)."""
    if spec in _OPTIMIZER_ALIASES:
        return _OPTIMIZER_ALIASES[spec]
    # Bare scipy method name passthrough — case-insensitive matching against
    # canonical names.
    canonical = _SCIPY_METHODS.get(spec.lower())
    if canonical is not None:
        return ("scipy", canonical)
    raise ValueError(
        f"Unknown optimizer {spec!r}. Use one of {sorted(_OPTIMIZER_ALIASES)} "
        f"or a scipy method name."
    )


