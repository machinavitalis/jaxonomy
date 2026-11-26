# SPDX-License-Identifier: MIT

"""The worst case of a requirement over a box of parameters.

:func:`worst_case_search` looks for the point of a box where a requirement is
missed by most (or a metric is largest):

1. a space-filling start: Latin hypercube (or Sobol) points over the box, each
   scored;
2. from the best few, a gradient ascent projected onto the box, the gradient
   taken through the simulation by reverse-mode autodiff (the run is recorded
   with :func:`jaxonomy.simulation.record_trajectory`); a peak or an
   overshoot, whose gradient follows a single sample, is replaced for the
   direction by a smooth stand-in (a power mean of its samples), and every step
   is accepted or refused on the true metric;
3. the worst point, its metric, a run of it that replays alone, and the budget
   spent (simulations and gradient calls), so that "no violation found" is a
   statement about that budget, not a proof.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["WorstCase", "worst_case_search"]

# Exponent of the power mean that stands in for a peak during the ascent:
# (mean |x|^p)^(1/p) is within a factor K^(-1/p) of the largest of K samples
# and, unlike the max, moves with every sample near the peak.
_PEAK_POWER = 32


@dataclasses.dataclass
class WorstCase:
    """What :func:`worst_case_search` found.

    Attributes:
        params: The worst point, ``{name: value}``.
        value: The metric there (from the replayable run in simulation mode).
        margin: The requirement's margin there (negative: violated), or
            ``None`` for a bare metric.
        violated: ``margin < 0``, or ``None`` for a bare metric.
        member: The worst point as a one-member batch,
            :class:`~jaxonomy.simulation.BatchMember`, whose ``replay()`` runs it
            alone; ``None`` without a diagram.
        budget: ``{"simulations", "gradient_calls", "starts", "refined",
            "steps"}``: what the search spent.
        stand_in: How the gradient direction was taken, when not from the
            metric itself; ``None`` otherwise.
        starts: The start points, ``{name: (n_starts,)}``, and
            ``start_values``, their metric.
        history: The metric after each accepted step of each refined start.
    """

    params: dict
    value: float
    margin: float | None
    violated: bool | None
    member: Any
    budget: dict
    stand_in: str | None
    starts: dict
    start_values: np.ndarray
    history: list

    def statement(self) -> str:
        """The finding with its budget."""
        b = self.budget
        spent = (
            f"{b['simulations']} simulations and {b['gradient_calls']} gradient "
            f"calls ({b['starts']} space-filling starts, {b['refined']} refined "
            f"for up to {b['steps']} steps)"
        )
        where = ", ".join(f"{k}={v:.6g}" for k, v in self.params.items())
        if self.margin is None:
            return f"largest metric {self.value:.6g} at {where}, after {spent}"
        if self.violated:
            return (
                f"violated: margin {self.margin:.6g} (metric {self.value:.6g}) at "
                f"{where}, found after {spent}"
            )
        return (
            f"no violation found after {spent}: the smallest margin seen is "
            f"{self.margin:.6g} (metric {self.value:.6g}) at {where}"
        )

    def replay(self):
        """Run the worst point alone (``member.replay()``)."""
        if self.member is None:
            raise ValueError("no diagram: call the metric at .params to replay it")
        return self.member.replay()


def _stand_in(requirement):
    """A smooth version of a max-type named metric for the ascent direction,
    or ``None`` when the metric's own gradient is used."""
    from jaxonomy.uq import Requirement

    if not isinstance(requirement, Requirement) or requirement.metric not in ("peak", "overshoot"):
        return None, None
    opts = dict(requirement.options)
    p = _PEAK_POWER

    def power_mean(x):
        x = jnp.abs(x).reshape(-1)
        scale = jax.lax.stop_gradient(jnp.max(x)) + 1e-300
        return scale * jnp.mean((x / scale) ** p) ** (1.0 / p)

    if requirement.metric == "peak":
        ref = opts.get("reference", 0.0)

        def smooth(run):
            return power_mean(run.outputs[requirement.signal] - ref)

        text = f"peak replaced by the power mean of order {p} of |y - reference| over the samples"
    else:
        final = opts["final_value"]
        initial = opts.get("initial_value")

        def smooth(run):
            y = run.outputs[requirement.signal].reshape(-1)
            y0 = y[0] if initial is None else initial
            d = (y - y0) / (final - y0)
            return 100.0 * (power_mean(jnp.maximum(d, 0.0)) - 1.0)

        text = f"overshoot replaced by 100 (M - 1), M the power mean of order {p} of the normalised response"
    sign = 1.0 if requirement.sense == "<=" else -1.0
    return (lambda run: sign * smooth(run)), text


def _check_delays(diagram, context, names, box):
    """Check on the host every ``TransportDelay`` delay the search's runs read, at its largest.

    A delay in the box is checked at the box's top, any other at the context's
    value: one past its buffer is refused here, before the search, with the
    block's own error. The blocks checked are the ones whose runs then trace no
    host callback (``SimulatorOptions.checked_delays``), so the search's programs are kept by a
    compilation cache. Returns their system ids.
    """
    from jaxonomy.simulation.batch import resolve_parameter_path

    boxed = {}
    for name in names:
        owner, param = resolve_parameter_path(diagram, name)
        if param == "delay_seconds" and hasattr(owner, "check_delay_in_run"):
            boxed[owner.system_id] = max(float(box[name][0]), float(box[name][1]))
    checked = []
    for leaf in getattr(diagram, "leaf_systems", None) or [diagram]:
        check = getattr(leaf, "check_delay_in_run", None)
        if check is None:
            continue
        value = boxed.get(leaf.system_id, context[leaf.system_id].parameters["delay_seconds"])
        try:
            value = float(value)
        except (TypeError, ValueError):  # a traced context the caller gave: its runs check it themselves
            continue
        check(value)
        checked.append(leaf.system_id)
    return tuple(checked)


def worst_case_search(
    requirement,
    box: Mapping[str, tuple],
    *,
    diagram=None,
    t_span=None,
    recorded_signals=None,
    record_interval=None,
    options=None,
    context=None,
    log_scale=(),
    n_starts: int = 32,
    n_refine: int = 4,
    steps: int = 30,
    sampler: str = "lhs",
    seed: int = 0,
) -> WorstCase:
    """Search a box of parameters for the worst case of a requirement.

    Args:
        requirement: A :class:`jaxonomy.uq.Requirement` (the worst case is its
            smallest margin), or a callable to maximize. With a diagram, a
            callable takes a run (``time``, ``outputs``, ``context``); without
            one, it takes the parameters ``{name: value}`` (a frequency-domain
            margin through ``linearize``, say). Write it with ``jax.numpy``.
        box: ``{name: (low, high)}``. With a diagram the names are parameter
            dot paths (``Diagram.with_parameters``'s spelling).
        diagram, t_span, recorded_signals, record_interval, options: The run:
            each point is simulated over ``t_span`` and ``recorded_signals``
            recorded every ``record_interval`` seconds.
        context: The initial context (default ``diagram.create_context()``).
        log_scale: Names searched on a log scale (a frequency over decades).
        n_starts: Space-filling start points.
        n_refine: How many of the worst starts the gradient ascent refines.
        steps: Gradient steps per refined start.
        sampler: ``"lhs"`` (Latin hypercube) or ``"sobol"``.
        seed: Seed of the start points.

    Returns:
        A :class:`WorstCase`.
    """
    from jaxonomy.uq import Requirement

    names = list(box)
    if not names:
        raise ValueError("worst_case_search needs a box of at least one parameter")
    lo = np.array([float(box[k][0]) for k in names])
    hi = np.array([float(box[k][1]) for k in names])
    if np.any(hi <= lo):
        raise ValueError(f"each box entry needs low < high; got {dict(box)}")
    logs = np.array([k in set(log_scale) for k in names])
    if np.any(logs & (lo <= 0)):
        raise ValueError("a log-scale parameter needs a positive range")
    llo = np.where(logs, np.log(np.where(logs, lo, 1.0)), lo)
    lhi = np.where(logs, np.log(np.where(logs, hi, 1.0)), hi)

    def to_params(u):
        z = llo + (lhi - llo) * u
        values = jnp.where(jnp.asarray(logs), jnp.exp(z), z)
        return {k: values[i] for i, k in enumerate(names)}

    is_req = isinstance(requirement, Requirement)

    # badness(run_or_params): larger is worse; returns (true, smooth)
    if diagram is not None:
        if t_span is None or recorded_signals is None or record_interval is None:
            raise ValueError(
                "with a diagram, worst_case_search needs t_span, recorded_signals and record_interval"
            )
        from jaxonomy.simulation import SimulatorOptions
        from jaxonomy.simulation.batch import _pure_patch_context
        from jaxonomy.simulation.trajectory import make_trajectory_recorder

        sim_opts = options if options is not None else SimulatorOptions(enable_autodiff=True)
        # The context first: a diagram's events are known once it has one.
        base = diagram.create_context() if context is None else context
        # Every delay its runs read checked here, at its largest: the runs then trace no host callback for them, an
        # option that keys their programs apart from any run's that checks its delays itself.
        checked = _check_delays(diagram, base, names, box)
        sim_opts = dataclasses.replace(sim_opts, enable_autodiff=True, checked_delays=checked)
        record = make_trajectory_recorder(
            diagram, recorded_signals, t_span, record_interval, sim_opts
        )
        smooth_fn, stand_in = _stand_in(requirement)

        # The context is the programs' argument, not a constant in them: its parameters are inputs, so another version
        # of the same model (its gains changed by a commit) runs the same programs, loaded from a compilation cache
        # rather than compiled again.
        def evaluate(u, ctx):
            run = record(_pure_patch_context(ctx, to_params(u)))
            if is_req:
                true = -requirement.margin(requirement.value(run))
                grad_obj = -requirement.constraint(run) if smooth_fn is None else smooth_fn(run)
            else:
                true = requirement(run)
                grad_obj = true
            return grad_obj, true
    else:
        stand_in = None
        base = None
        if is_req:
            raise TypeError(
                "a Requirement scores a run: pass the diagram (and t_span, "
                "recorded_signals, record_interval), or a callable of the parameters"
            )

        def evaluate(u, ctx):
            v = requirement(to_params(u))
            return v, v

    value_and_grad = jax.jit(jax.value_and_grad(lambda u, ctx: evaluate(u, ctx)[0]))
    both = jax.jit(evaluate)

    def score(u):
        return float(both(jnp.asarray(u), base)[1])

    # 1. Space-filling start in the unit cube.
    from jaxonomy.uq import Uniform, latin_hypercube_sample, quasi_monte_carlo

    unit = {k: Uniform(0.0, 1.0) for k in names}
    if sampler == "lhs":
        s = latin_hypercube_sample(unit, int(n_starts), jax.random.PRNGKey(int(seed)))
    elif sampler == "sobol":
        s = quasi_monte_carlo(unit, int(n_starts), seed=int(seed))
    else:
        raise ValueError(f"sampler must be 'lhs' or 'sobol', got {sampler!r}")
    U = np.stack([np.asarray(s[k], dtype=float) for k in names], axis=1)
    Z = llo + (lhi - llo) * U
    V = np.where(logs, np.exp(Z), Z)
    start_values = np.asarray(jax.vmap(lambda u: both(u, base)[1])(jnp.asarray(U)), dtype=float)
    sims, grads = len(U), 0

    # 2. Projected, normalised gradient ascent from the worst starts, each
    #    step kept only if the true metric rises.
    order = np.argsort(-start_values)[: max(1, min(int(n_refine), len(U)))]
    history, finals = [], []
    for j in order:
        u, f = U[j].copy(), float(start_values[j])
        path = [f]
        alpha = 0.25
        for _ in range(int(steps)):
            _, g = value_and_grad(jnp.asarray(u), base)
            grads += 1
            sims += 1
            g = np.asarray(g, dtype=float)
            if not np.all(np.isfinite(g)) or np.max(np.abs(g)) == 0.0:
                break
            direction = g / np.max(np.abs(g))
            moved = False
            while alpha >= 1e-6:
                trial = np.clip(u + alpha * direction, 0.0, 1.0)
                if np.array_equal(trial, u):
                    break
                ft = score(trial)
                sims += 1
                if ft > f:
                    u, f, moved = trial, ft, True
                    alpha = min(2.0 * alpha, 0.5)
                    break
                alpha *= 0.5
            if not moved:
                break
            path.append(f)
        history.append(path)
        finals.append((f, u))
    f_best, u_best = max(finals, key=lambda fu: fu[0])
    worst = {k: float(v) for k, v in to_params(jnp.asarray(u_best)).items()}

    # 3. The worst point as a run that replays alone.
    member, value, margin = None, None, None
    if diagram is not None:
        from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, estimate_max_major_steps, simulate_batch

        batch_opts = dataclasses.replace(
            sim_opts,
            enable_autodiff=False,
            math_backend="jax",
            max_major_steps=max(
                int(sim_opts.max_major_steps or 0),
                estimate_max_major_steps(diagram, t_span, sim_opts.max_major_step_length),
            ),
        )
        batch = simulate_batch(
            diagram, t_span, {k: jnp.asarray([v]) for k, v in worst.items()}, batch_opts,
            recorded_signals,
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=record_interval
            ),
        )
        row = batch.to_simulation_results(0)
        if is_req:
            value = float(requirement.value(row))
            margin = float(requirement.margin(value))
        else:
            value = float(requirement(row))
        member = batch.member(0, {"value": value})
        sims += 1
    else:
        value = float(f_best)
    return WorstCase(
        params=worst,
        value=value,
        margin=margin,
        violated=None if margin is None else bool(margin < 0.0),
        member=member,
        budget={
            "simulations": int(sims),
            "gradient_calls": int(grads),
            "starts": int(len(U)),
            "refined": int(len(order)),
            "steps": int(steps),
        },
        stand_in=stand_in,
        starts={k: V[:, i] for i, k in enumerate(names)},
        start_values=start_values,
        history=history,
    )
