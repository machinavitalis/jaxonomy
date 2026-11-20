# SPDX-License-Identifier: MIT

"""A scenario run at several tolerances and compared.

:func:`tolerance_convergence` answers "is this result real, or a step-size
artefact?": it runs one model at stepped tolerances, loose to tight, records
the same signals on one fixed grid, and gives each signal's largest change
between successive levels as a fraction of its range in the tighter run.
The tolerances are static options, so each level is a run of its own.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, Sequence

import numpy as np

__all__ = ["ToleranceConvergence", "tolerance_convergence"]


@dataclasses.dataclass
class ToleranceConvergence:
    """The runs of :func:`tolerance_convergence` and what changed between them.

    Attributes:
        tolerances: ``(rtol, atol)`` of each run, loose to tight.
        time: The grid every run was recorded on.
        outputs: Each run's recorded signals, ``{name: array}``, in the
            order of ``tolerances``.
        changes: ``{name: (levels - 1, *shape)}``: for each tightening (from
            level ``k`` to ``k + 1``) and each element of the signal, the
            largest change over the grid as a fraction of that element's
            range in the tighter run (``inf`` where a constant moved).
        results: The :class:`~jaxonomy.simulation.SimulationResults` of each
            run.
    """

    tolerances: list
    time: np.ndarray
    outputs: list
    changes: dict
    results: list

    @property
    def worst(self) -> tuple:
        """``(signal, element, fraction)``: what moves most at the last
        tightening, ``element`` a flat index into the signal."""
        best = None
        for name, change in self.changes.items():
            last = np.ravel(change[-1])
            k = int(np.argmax(last))
            if best is None or last[k] > best[2]:
                best = (name, k, float(last[k]))
        return best

    def converged(self, fraction: float = 0.01) -> bool:
        """Whether every tightening moved every signal by less than
        ``fraction`` of its range."""
        return all(bool(np.all(c < fraction)) for c in self.changes.values())


def _fraction_of_range(loose: np.ndarray, tight: np.ndarray) -> np.ndarray:
    change = np.abs(loose - tight).max(axis=0)
    span = np.ptp(tight, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(span > 0, change / np.where(span > 0, span, 1.0),
                        np.where(change > 0, np.inf, 0.0))


def tolerance_convergence(
    system,
    context,
    t_span,
    recorded_signals: Mapping[str, Any],
    *,
    tolerances: Optional[Sequence[tuple]] = None,
    factor: float = 10.0,
    options=None,
    results_options=None,
) -> ToleranceConvergence:
    """Run ``system`` at stepped tolerances and compare its signals.

    Args:
        system, context, t_span, recorded_signals: As for
            :func:`~jaxonomy.simulate`.
        tolerances: ``(rtol, atol)`` pairs, loose to tight (each no looser
            than the one before, and some tighter). Default: ``options``'
            own and ``factor`` looser and tighter, three levels.
        factor: The step between the default levels.
        options: The :class:`SimulatorOptions` every run takes, with its
            ``rtol`` and ``atol`` replaced by each level's.
        results_options: The grid the runs are compared on. Default: a fixed
            interval of a hundredth of the span (101 rows).

    Returns:
        A :class:`ToleranceConvergence`.
    """
    from .simulator import simulate
    from .types import ResultsMode, ResultsOptions, SimulatorOptions

    options = options if options is not None else SimulatorOptions()
    if tolerances is None:
        rtol, atol = float(options.rtol), float(options.atol)
        tolerances = [(rtol * factor, atol * factor), (rtol, atol), (rtol / factor, atol / factor)]
    tolerances = [(float(r), float(a)) for r, a in tolerances]
    if len(tolerances) < 2:
        raise ValueError("tolerance_convergence: give at least two (rtol, atol) levels.")
    for (r0, a0), (r1, a1) in zip(tolerances, tolerances[1:]):
        if r1 > r0 or a1 > a0 or (r1, a1) == (r0, a0):
            raise ValueError(
                "tolerance_convergence: tolerances run loose to tight, each "
                f"tighter than the one before; got {tolerances}."
            )
    if results_options is None:
        t0, tf = float(t_span[0]), float(t_span[1])
        results_options = ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=(tf - t0) / 100.0
        )

    results, outputs = [], []
    for rtol, atol in tolerances:
        res = simulate(
            system, context, t_span,
            options=dataclasses.replace(options, rtol=rtol, atol=atol),
            results_options=results_options, recorded_signals=dict(recorded_signals),
        )
        results.append(res)
        outputs.append({name: np.asarray(res.outputs[name]) for name in recorded_signals})
    time = np.asarray(results[-1].time)
    for res in results[:-1]:
        if np.shape(res.time) != np.shape(time) or not np.allclose(res.time, time):
            raise ValueError(
                "tolerance_convergence: the runs were recorded on different "
                "instants; give results_options a fixed interval."
            )
    changes = {
        name: np.stack([
            _fraction_of_range(outputs[k][name], outputs[k + 1][name])
            for k in range(len(tolerances) - 1)
        ])
        for name in recorded_signals
    }
    return ToleranceConvergence(
        tolerances=tolerances, time=time, outputs=outputs, changes=changes, results=results
    )
