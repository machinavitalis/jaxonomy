# SPDX-License-Identifier: MIT

"""Several designs on one scenario set, scored on the same metrics, ranked.

:func:`bake_off` runs each design (a diagram and the signals to record) as one
:func:`simulate_batch` over the same scenarios (the same parameter values,
addressed by the same dot paths in every design, and the same job seed per
scenario), scores every run with the same metrics, and ranks the designs by a
stated rule. Every cell of the table is a batch member that replays alone.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping

import numpy as np

from .batch import simulate_batch

__all__ = ["BakeOff", "bake_off"]


@dataclasses.dataclass
class BakeOff:
    """The table of a bake-off.

    Attributes:
        designs: Design names, in the order given.
        metrics: Metric names.
        scenarios: ``{path: (S,)}``, the scenario set every design ran.
        values: ``{design: (S, M)}`` metric values, one row per scenario.
        summary: ``{design: {metric: aggregate over the scenarios}}``.
        ranking: Design names, best first.
        rule: The ranking rule, in words.
        batches: ``{design: BatchSimulationResults}``.
    """

    designs: list
    metrics: list
    scenarios: dict
    values: dict
    summary: dict
    ranking: list
    rule: str
    batches: dict

    def rows(self) -> list:
        """One dict per design and scenario: ``design``, ``scenario`` (its
        index), the scenario's values and the metrics."""
        out = []
        for d in self.designs:
            for i in range(self.values[d].shape[0]):
                row = {"design": d, "scenario": i}
                row.update({p: np.asarray(v)[i].item() for p, v in self.scenarios.items()})
                row.update({m: float(self.values[d][i, j]) for j, m in enumerate(self.metrics)})
                out.append(row)
        return out

    def member(self, design: str, scenario: int):
        """Design ``design`` on scenario ``scenario`` as a
        :class:`~jaxonomy.simulation.BatchMember` (``replay()`` runs it alone)."""
        j = int(scenario)
        values = {m: float(self.values[design][j, k]) for k, m in enumerate(self.metrics)}
        return self.batches[design].member(j, values)


def _metric_fn(metric) -> Callable:
    value = getattr(metric, "value", None)  # a jaxonomy.uq.Requirement
    return value if callable(value) else metric


def bake_off(
    designs: Mapping[str, tuple],
    t_span,
    scenarios: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    rank_by: str,
    sense: str = "min",
    aggregate: str = "mean",
    options=None,
    results_options=None,
    seed: int | None = None,
) -> BakeOff:
    """Run several designs on one scenario set and rank them.

    Args:
        designs: ``{name: (diagram, recorded_signals)}``. Each diagram must
            have the parameters the scenarios set, at the same dot paths (a
            reference source named ``ref`` in each, say).
        t_span: ``(t0, tf)`` for every run.
        scenarios: ``{dot path: (S,) values}``: scenario ``i`` sets each path
            to its ``i``-th value, in every design.
        metrics: ``{name: f(run) -> scalar}`` of one run (``time``,
            ``outputs``), or :class:`jaxonomy.uq.Requirement` objects (their
            metric is used).
        rank_by: The metric the ranking reads.
        sense: ``"min"`` (lower is better) or ``"max"``.
        aggregate: How a design's scenarios are combined: ``"mean"`` or
            ``"max"`` (the worst scenario, for ``sense="min"``).
        options, results_options: As for :func:`simulate_batch`; use a fixed
            results grid (``ResultsMode.fixed_interval``) so that every design
            is scored on the same samples.
        seed: Job seed: scenario ``i`` runs with the same member seed in every
            design, so random blocks draw the same streams.

    Returns:
        A :class:`BakeOff`.
    """
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")
    if aggregate not in ("mean", "max"):
        raise ValueError(f"aggregate must be 'mean' or 'max', got {aggregate!r}")
    names = list(metrics)
    if rank_by not in metrics:
        raise ValueError(f"rank_by={rank_by!r} is not one of the metrics {names}")
    fns = {m: _metric_fn(metrics[m]) for m in names}
    values, batches, summary = {}, {}, {}
    for design, (diagram, recorded) in designs.items():
        batch = simulate_batch(
            diagram, t_span, dict(scenarios), options, recorded,
            results_options=results_options, seed=seed,
        )
        batches[design] = batch
        rows = []
        for i in range(batch.size):
            run = batch.to_simulation_results(i)
            rows.append([float(fns[m](run)) for m in names])
        values[design] = np.asarray(rows, dtype=float)
        agg = np.mean if aggregate == "mean" else np.max
        summary[design] = {m: float(agg(values[design][:, j])) for j, m in enumerate(names)}
    key = np.array([summary[d][rank_by] for d in designs])
    order = np.argsort(key if sense == "min" else -key, kind="stable")
    ranking = [list(designs)[i] for i in order]
    n = len(np.asarray(next(iter(scenarios.values()))))
    rule = (
        f"{aggregate} {rank_by} over {n} scenarios, "
        f"{'lowest' if sense == 'min' else 'highest'} first"
    )
    return BakeOff(
        designs=list(designs),
        metrics=names,
        scenarios={p: np.asarray(v) for p, v in scenarios.items()},
        values=values,
        summary=summary,
        ranking=ranking,
        rule=rule,
        batches=batches,
    )
