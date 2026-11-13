# SPDX-License-Identifier: MIT

"""Trade-offs between objectives: the non-dominated designs of a batch, and a
front traced over a design box.

:func:`non_dominated` filters any set of objective values. :func:`pareto_front`
traces a front by the epsilon-constraint method: it minimizes the first
objective with every other held below a level, for a grid of levels between
the objectives' own best values, each by a single-objective optimizer (SLSQP)
with gradients through the simulation. The designs it finds are then run as
one :func:`~jaxonomy.simulation.simulate_batch`, so each point of the front is
a batch member, scored on its own run, that replays alone.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["ParetoFront", "non_dominated", "pareto_front"]


def non_dominated(values, senses: Sequence[str] | None = None) -> np.ndarray:
    """Mask of the rows of ``values`` that no other row dominates.

    Args:
        values: ``(N, M)`` objective values, one row per design.
        senses: ``"min"`` or ``"max"`` per column (default: minimize all).

    A row dominates another when it is no worse in every objective and better
    in at least one. Duplicate rows do not dominate each other.
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 2:
        raise ValueError(f"values must be (N, M); got shape {v.shape}")
    if senses is not None:
        if len(senses) != v.shape[1]:
            raise ValueError("one sense per objective")
        for s in senses:
            if s not in ("min", "max"):
                raise ValueError(f"sense must be 'min' or 'max', got {s!r}")
        v = v * np.where(np.asarray(senses) == "max", -1.0, 1.0)
    no_worse = np.all(v[:, None, :] <= v[None, :, :], axis=2)  # [j, i]: j no worse than i
    better = np.any(v[:, None, :] < v[None, :, :], axis=2)
    dominated = np.any(no_worse & better, axis=0)
    return ~dominated


@dataclasses.dataclass
class ParetoFront:
    """A traced front.

    Attributes:
        objectives: The objective names, the columns of ``values``.
        designs: ``{name: (P,)}`` of the front's points.
        values: ``(P, M)`` objective values, each from its point's own run.
        points: The points as :class:`~jaxonomy.simulation.BatchMember` s
            (``replay()`` runs one alone; ``values`` holds its objectives).
        levels: The constraint level of each point (``nan`` for an end point).
        batch: The batch the points ran in.
        dominated: How many of the optimizers' designs the filter removed.
    """

    objectives: list
    designs: dict
    values: np.ndarray
    points: list
    levels: np.ndarray
    batch: Any
    dominated: int

    def pick(self, rule: Callable[[dict], Any]) -> Any:
        """The point for which ``rule({objective: value})`` is smallest."""
        scores = [rule(dict(zip(self.objectives, row))) for row in self.values]
        return self.points[int(np.argmin(scores))]


def pareto_front(
    objectives: Mapping[str, Callable],
    box: Mapping[str, tuple],
    *,
    diagram,
    t_span,
    recorded_signals,
    record_interval,
    options=None,
    context=None,
    n_points: int = 11,
    start: Mapping[str, float] | None = None,
    maxiter: int = 100,
) -> ParetoFront:
    """Trace the trade-off between objectives over a box of parameters.

    Args:
        objectives: ``{name: f(run) -> scalar}``, each to be minimized, of a
            run recorded every ``record_interval`` seconds (``time``,
            ``outputs``); written with ``jax.numpy`` so it has a gradient.
        box: ``{dot path: (low, high)}``, the design variables.
        diagram, t_span, recorded_signals, record_interval, options, context:
            The run.
        n_points: Levels per constrained objective (the front has up to
            ``n_points ** (M - 1)`` points before filtering).
        start: Where each optimization starts (default: the box's centre).
        maxiter: SLSQP iterations per point.

    Returns:
        A :class:`ParetoFront` whose points are mutually non-dominated batch
        members.
    """
    import scipy.optimize as sciopt

    from jaxonomy.simulation import (
        ResultsMode,
        ResultsOptions,
        SimulatorOptions,
        estimate_max_major_steps,
        simulate_batch,
    )
    from jaxonomy.simulation.batch import _pure_patch_context
    from jaxonomy.simulation.trajectory import make_trajectory_recorder

    names = list(objectives)
    if len(names) < 2:
        raise ValueError("pareto_front needs at least two objectives")
    var = list(box)
    lo = np.array([float(box[k][0]) for k in var])
    hi = np.array([float(box[k][1]) for k in var])
    if np.any(hi <= lo):
        raise ValueError(f"each box entry needs low < high; got {dict(box)}")
    sim_opts = options if options is not None else SimulatorOptions(enable_autodiff=True)
    sim_opts = dataclasses.replace(sim_opts, enable_autodiff=True)
    base = diagram.create_context() if context is None else context
    record = make_trajectory_recorder(diagram, recorded_signals, t_span, record_interval, sim_opts)

    def f(u):  # all objectives at unit-box point u
        params = {k: lo[i] + (hi[i] - lo[i]) * u[i] for i, k in enumerate(var)}
        run = record(_pure_patch_context(base, params))
        return jnp.stack([jnp.asarray(objectives[n](run), dtype=float) for n in names])

    f_jit = jax.jit(f)
    jac = jax.jit(jax.jacrev(f))
    u0 = (
        np.full(len(var), 0.5)
        if start is None
        else np.array([(float(start[k]) - lo[i]) / (hi[i] - lo[i]) for i, k in enumerate(var)])
    )
    bounds = [(0.0, 1.0)] * len(var)

    def solve(j, levels, x0):
        """Minimize objective j with the others below their levels."""
        others = [m for m in range(len(names)) if m != j]
        cons = []
        if levels is not None:
            lv = np.asarray(levels, dtype=float)
            cons = [
                {
                    "type": "ineq",
                    "fun": lambda u: lv - np.asarray(f_jit(u))[others],
                    "jac": lambda u: -np.asarray(jac(u))[others],
                }
            ]
        res = sciopt.minimize(
            lambda u: float(f_jit(u)[j]),
            x0,
            jac=lambda u: np.asarray(jac(u))[j],
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": int(maxiter), "ftol": 1e-12},
        )
        return np.clip(res.x, 0.0, 1.0)

    # The objectives' own best points fix the range of each level.
    anchors = [solve(m, None, u0) for m in range(len(names))]
    anchor_vals = np.array([np.asarray(f_jit(a)) for a in anchors])
    designs_u, levels_used = list(anchors), [np.full(len(names) - 1, np.nan)] * len(anchors)
    ranges = []
    for m in range(1, len(names)):
        best, worst = anchor_vals[m, m], np.max(anchor_vals[:, m])
        ranges.append(np.linspace(worst, best, int(n_points))[1:-1])
    x0 = anchors[0]
    for levels in itertools.product(*ranges):
        x0 = solve(0, levels, x0)
        designs_u.append(x0)
        levels_used.append(np.asarray(levels))

    U = np.array(designs_u)
    params = {k: lo[i] + (hi[i] - lo[i]) * U[:, i] for i, k in enumerate(var)}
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
        diagram, t_span, {k: jnp.asarray(v) for k, v in params.items()}, batch_opts,
        recorded_signals,
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=record_interval),
    )
    values = np.array(
        [[float(objectives[n](batch.to_simulation_results(i))) for n in names] for i in range(len(U))]
    )
    keep = non_dominated(values)
    # Equal rows (two levels landing on one design) are kept once.
    _, first = np.unique(np.round(values, 12), axis=0, return_index=True)
    unique = np.zeros(len(values), dtype=bool)
    unique[first] = True
    keep &= unique
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(values[idx, 0])]
    points = [batch.member(int(i), dict(zip(names, values[i].tolist()))) for i in order]
    return ParetoFront(
        objectives=names,
        designs={k: v[order] for k, v in params.items()},
        values=values[order],
        points=points,
        levels=np.array([levels_used[i] for i in order]),
        batch=batch,
        dominated=int(len(values) - keep.sum()),
    )
