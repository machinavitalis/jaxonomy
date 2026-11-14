# SPDX-License-Identifier: MIT

"""A robustness campaign over a parameter box: where does the model pass?

:func:`campaign` samples the box (Latin hypercube), runs the members as one
:func:`~jaxonomy.simulation.simulate_batch`, scores each with
:func:`~jaxonomy.uq.pass_rate`, and then locates the pass/fail boundary: each
failing sample is paired with its nearest passing one and each passing sample
with its nearest failing one, and every pair is bisected (one batch per round)
until its bracket is narrower than ``tol``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Mapping

import jax.numpy as jnp
import numpy as np

from .distributions import Uniform
from .requirements import PassRate, pass_rate
from .sampling import latin_hypercube_sample

__all__ = ["BoundaryPoint", "CampaignResult", "campaign"]


@dataclasses.dataclass
class BoundaryPoint:
    """A bracket of the pass/fail boundary.

    Attributes:
        passing: ``{path: value}`` of the bracket's end that passes.
        failing: ``{path: value}`` of the end that fails.
        point: The bracket's midpoint, the boundary's estimate.
        width: The distance between the two ends, in units of the box (each
            axis scaled to ``[0, 1]``).
    """

    passing: dict
    failing: dict
    point: dict
    width: float


@dataclasses.dataclass
class CampaignResult:
    """Result of :func:`campaign`.

    Attributes:
        box: The box, ``{path: (low, high)}``.
        samples: ``{path: (N,) values}`` of the sampled members.
        passed: ``(N,)`` booleans, True where a member passes: the map.
        rate: The :class:`~jaxonomy.uq.PassRate` of the samples (its
            failures replay alone).
        boundary: One :class:`BoundaryPoint` per refined bracket.
        simulations: Runs made, samples and bisection steps together.
    """

    box: dict
    samples: dict
    passed: np.ndarray
    rate: PassRate
    boundary: list
    simulations: int

    def summary(self) -> str:
        lines = [
            f"{int(self.passed.sum())}/{self.passed.size} samples pass; "
            f"{len(self.boundary)} boundary point(s) after {self.simulations} "
            "simulations"
        ]
        for b in self.boundary:
            where = ", ".join(f"{k}={v:.6g}" for k, v in b.point.items())
            lines.append(f"  boundary at {where} (bracket {b.width:.2g} of the box)")
        return "\n".join(lines)


def _passes(diagram, t_span, values, score, kwargs):
    from ..simulation.batch import simulate_batch

    batch = simulate_batch(
        diagram, t_span, {k: jnp.asarray(v) for k, v in values.items()}, **kwargs
    )
    return pass_rate(batch, score)


def campaign(
    diagram,
    box: Mapping[str, tuple],
    score,
    *,
    t_span: tuple,
    n_samples: int,
    key,
    tol: float = 0.01,
    options=None,
    recorded_signals=None,
    results_options=None,
) -> CampaignResult:
    """Sample a box, score every member, and bracket the pass/fail boundary.

    Args:
        diagram: The model.
        box: ``{path: (low, high)}``, the dot paths of the swept parameters
            (as :func:`~jaxonomy.simulation.simulate_batch` takes them).
        score: What a member must meet, in any form :func:`pass_rate`
            takes: a :class:`~jaxonomy.uq.Requirement`, a list of them, or a
            callable taking one member, an object with ``time`` and
            ``outputs`` attributes, and returning True when it passes.
        t_span: ``(t_start, t_stop)`` of every run.
        n_samples: Latin-hypercube samples of the box.
        key: ``jax.random.PRNGKey`` of the sampler.
        tol: The width every boundary bracket is refined below, in units of
            the box (each axis scaled to ``[0, 1]``).
        options, recorded_signals, results_options: Passed to
            ``simulate_batch``; ``recorded_signals`` must hold what ``score``
            reads.

    Returns:
        A :class:`CampaignResult`.
    """
    paths = list(box)
    if not paths:
        raise ValueError("campaign: box must name at least one parameter")
    low = np.array([float(box[p][0]) for p in paths])
    high = np.array([float(box[p][1]) for p in paths])
    if not np.all(high > low):
        raise ValueError(f"campaign: every box axis needs high > low, got {dict(box)}")
    if not tol > 0:
        raise ValueError(f"campaign: tol must be > 0, got {tol}")
    kwargs = dict(
        options=options, recorded_signals=recorded_signals, results_options=results_options
    )

    def native(u):
        return {p: low[i] + u[:, i] * (high[i] - low[i]) for i, p in enumerate(paths)}

    samples = latin_hypercube_sample(
        {p: Uniform(float(low[i]), float(high[i])) for i, p in enumerate(paths)},
        n_samples,
        key,
    )
    rate = _passes(diagram, t_span, samples, score, kwargs)
    passed = np.asarray(rate.mask, dtype=bool)
    simulations = passed.size
    u = np.stack(
        [(np.asarray(samples[p]) - low[i]) / (high[i] - low[i]) for i, p in enumerate(paths)],
        axis=1,
    )

    # Each sample with its nearest neighbour of the other outcome.
    good, bad = np.flatnonzero(passed), np.flatnonzero(~passed)
    pairs = set()
    if good.size and bad.size:
        dist = np.linalg.norm(u[good][:, None, :] - u[bad][None, :, :], axis=2)
        pairs |= {(good[np.argmin(dist[:, j])], bad[j]) for j in range(bad.size)}
        pairs |= {(good[i], bad[np.argmin(dist[i])]) for i in range(good.size)}
    pairs = sorted(pairs)

    boundary = []
    if pairs:
        p_end = u[[i for i, _ in pairs]]
        f_end = u[[j for _, j in pairs]]
        widest = float(np.max(np.linalg.norm(p_end - f_end, axis=1)))
        rounds = 0 if widest < tol else math.floor(math.log2(widest / tol)) + 1
        for _ in range(rounds):  # each halves every bracket
            mid = 0.5 * (p_end + f_end)
            ok = np.asarray(_passes(diagram, t_span, native(mid), score, kwargs).mask, bool)
            simulations += ok.size
            p_end = np.where(ok[:, None], mid, p_end)
            f_end = np.where(ok[:, None], f_end, mid)
        widths = np.linalg.norm(p_end - f_end, axis=1)
        p_val, f_val, m_val = native(p_end), native(f_end), native(0.5 * (p_end + f_end))
        for k in range(len(pairs)):
            boundary.append(
                BoundaryPoint(
                    passing={p: float(p_val[p][k]) for p in paths},
                    failing={p: float(f_val[p][k]) for p in paths},
                    point={p: float(m_val[p][k]) for p in paths},
                    width=float(widths[k]),
                )
            )
    return CampaignResult(
        box={p: (float(low[i]), float(high[i])) for i, p in enumerate(paths)},
        samples={p: np.asarray(samples[p]) for p in paths},
        passed=passed,
        rate=rate,
        boundary=boundary,
        simulations=simulations,
    )
