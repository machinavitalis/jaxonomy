# SPDX-License-Identifier: MIT

"""Parameter-distribution sampling for Monte Carlo / UQ.

Three named samplers:

* :func:`sample_parameters` — draw IID samples from a dict of distributions
  and return a ``param_batches``-shaped dict suitable for
  :func:`jaxonomy.simulate_batch`.
* :func:`latin_hypercube_sample` — Latin Hypercube Sampling (LHS) for
  stratified coverage of the unit cube; recommended over IID for small
  ``n_samples`` and as the input layer for screening methods.
* :func:`latin_hypercube_centered_sample` — *deterministic* LHS counterpart
  that places one sample at the *center* of every stratum (no within-stratum
  jitter; permutation across parameters still requires a key).  Useful for
  reproducible regression fixtures and as the deterministic baseline against
  which the jittered :func:`latin_hypercube_sample` is compared.

Example:

    >>> import jax
    >>> from jaxonomy.uq import sample_parameters, Uniform, Normal
    >>> dists = {"k": Uniform(0.5, 2.0), "tau": Normal(1.0, 0.1)}
    >>> batches = sample_parameters(dists, 256, jax.random.PRNGKey(0))
    >>> batches["k"].shape  # doctest: +SKIP
    (256,)
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .distributions import Distribution

__all__ = [
    "sample_parameters",
    "latin_hypercube_sample",
    "latin_hypercube_centered_sample",
    "ScenarioCoverage",
    "scenario_coverage",
]


# ---------------------------------------------------------------------------
# IID sampling
# ---------------------------------------------------------------------------

def sample_parameters(
    distributions: Mapping[str, Distribution],
    n_samples: int,
    key,
) -> dict[str, jnp.ndarray]:
    """Draw ``n_samples`` IID samples from each distribution.

    Args:
        distributions: Mapping ``param_path -> Distribution``.  Keys are the
            same dot-paths accepted by :func:`jaxonomy.simulate_batch`'s
            ``param_batches`` argument.
        n_samples: Number of samples per parameter.
        key: ``jax.random.PRNGKey``.  A fresh subkey is split per parameter so
            that the marginals are independent.

    Returns:
        Dict ``{param_path: jnp.ndarray of shape (n_samples,)}``.
    """
    if n_samples <= 0:
        raise ValueError(f"sample_parameters: n_samples must be > 0, got {n_samples}")
    if not distributions:
        raise ValueError("sample_parameters: distributions dict must be non-empty.")

    keys = jax.random.split(key, len(distributions))
    return {
        name: dist.sample(k, (n_samples,))
        for k, (name, dist) in zip(keys, distributions.items())
    }


# ---------------------------------------------------------------------------
# Latin Hypercube Sampling
# ---------------------------------------------------------------------------

def latin_hypercube_sample(
    distributions: Mapping[str, Distribution],
    n_samples: int,
    key,
) -> dict[str, jnp.ndarray]:
    """Latin Hypercube samples mapped through each parameter's PPF.

    LHS partitions ``[0, 1]`` into ``n_samples`` equal strata per parameter and
    permutes one sample per stratum, producing more uniform 1-D coverage than
    IID at the same ``n_samples`` — a fixed-cost variance reduction useful for
    Monte Carlo when ``n_samples`` is in the low hundreds.  The PPF then maps
    each stratum into the parameter's native space.

    Args:
        distributions: Mapping ``param_path -> Distribution``.
        n_samples: Number of stratified samples per parameter.
        key: ``jax.random.PRNGKey``.  Used both for jittering within strata
            and for permuting them per parameter.

    Returns:
        Dict ``{param_path: jnp.ndarray of shape (n_samples,)}``.
    """
    if n_samples <= 0:
        raise ValueError(
            f"latin_hypercube_sample: n_samples must be > 0, got {n_samples}"
        )
    if not distributions:
        raise ValueError("latin_hypercube_sample: distributions dict must be non-empty.")

    d = len(distributions)
    keys = jax.random.split(key, 2 * d)
    edges = jnp.linspace(0.0, 1.0, n_samples + 1)
    lower, upper = edges[:-1], edges[1:]

    out: dict[str, jnp.ndarray] = {}
    for i, (name, dist) in enumerate(distributions.items()):
        jitter = jax.random.uniform(keys[i], shape=(n_samples,))
        u = lower + jitter * (upper - lower)
        u = jax.random.permutation(keys[d + i], u)
        out[name] = dist.ppf(u)
    return out


# ---------------------------------------------------------------------------
# Centered Latin Hypercube Sampling (deterministic counterpart)
# ---------------------------------------------------------------------------

def latin_hypercube_centered_sample(
    distributions: Mapping[str, Distribution],
    n_samples: int,
    key=None,
) -> dict[str, jnp.ndarray]:
    """Centered LHS: place one sample at the *center* of every stratum.

    The unit interval ``[0, 1]`` is partitioned into ``n_samples`` equal
    strata and the *midpoint* of each stratum is taken as the sample, giving
    the deterministic point set ``{(i + 0.5) / n_samples : 0 <= i < n}`` per
    parameter.  When ``key`` is provided each parameter's strata are
    independently permuted (the Latin-square property); when ``key=None``
    the strata are kept in increasing order, yielding a fully deterministic
    sample dictionary suitable for regression fixtures.

    Args:
        distributions: Mapping ``param_path -> Distribution``.
        n_samples: Number of stratified samples per parameter.
        key: Optional ``jax.random.PRNGKey``.  If provided, used to permute
            each parameter's stratum ordering independently (preserving the
            Latin-square property at the cost of determinism in ordering).
            If ``None``, samples are returned in monotonically increasing
            stratum order — fully deterministic but no Latin-square jitter
            across parameters.

    Returns:
        Dict ``{param_path: jnp.ndarray of shape (n_samples,)}``.
    """
    if n_samples <= 0:
        raise ValueError(
            "latin_hypercube_centered_sample: n_samples must be > 0, "
            f"got {n_samples}"
        )
    if not distributions:
        raise ValueError(
            "latin_hypercube_centered_sample: distributions dict must be non-empty."
        )

    # Stratum centers: (i + 0.5) / n for i = 0 .. n-1.
    centers = (jnp.arange(n_samples) + 0.5) / n_samples

    if key is None:
        out: dict[str, jnp.ndarray] = {}
        for name, dist in distributions.items():
            out[name] = dist.ppf(centers)
        return out

    keys = jax.random.split(key, len(distributions))
    out = {}
    for k, (name, dist) in zip(keys, distributions.items()):
        u = jax.random.permutation(k, centers)
        out[name] = dist.ppf(u)
    return out


# ---------------------------------------------------------------------------
# Scenario coverage of a sampled box
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ScenarioCoverage:
    """Result of :func:`scenario_coverage`.

    Attributes:
        fraction: ``filled / n_cells``.
        n_cells: Cells of the grid over the box.
        filled: Cells that hold at least one sample.
        cells: Cells along each axis, in the box's order.
        counts: Samples per cell, an array of shape ``cells``.
        empty: Each empty cell as ``{path: (low, high)}``.
        outside: Samples outside the box (counted in no cell).
    """

    fraction: float
    n_cells: int
    filled: int
    cells: tuple
    counts: np.ndarray
    empty: list
    outside: int


def scenario_coverage(
    samples: Mapping[str, jnp.ndarray],
    box: Mapping[str, tuple],
    cells=4,
) -> ScenarioCoverage:
    """How much of a parameter box a sampled campaign covers.

    The measure is grid occupancy: each axis of ``box`` is cut into ``cells``
    equal intervals, and the coverage is the fraction of the resulting cells
    that hold at least one sample. A cell is closed below and open above,
    except along the box's upper bound, which belongs to the last cell. The
    measure depends on the grid: with ``n`` samples at most ``n`` cells fill,
    so pick ``cells`` for the resolution the campaign must show.

    Args:
        samples: ``{path: (N,) values}``, as the samplers here return.
        box: ``{path: (low, high)}``, one entry per axis; every path must
            be in ``samples``.
        cells: Intervals per axis: one int for all, or ``{path: int}``.

    Returns:
        A :class:`ScenarioCoverage`.
    """
    paths = list(box)
    if not paths:
        raise ValueError("scenario_coverage: box must name at least one axis")
    missing = [p for p in paths if p not in samples]
    if missing:
        raise KeyError(f"scenario_coverage: samples have no values for {missing}")
    per_axis = tuple(
        int(cells[p]) if isinstance(cells, Mapping) else int(cells) for p in paths
    )
    if min(per_axis) < 1:
        raise ValueError(f"scenario_coverage: cells must be >= 1, got {per_axis}")

    index, inside = [], None
    for path, k in zip(paths, per_axis):
        low, high = (float(b) for b in box[path])
        if not high > low:
            raise ValueError(
                f"scenario_coverage: box[{path!r}] = {box[path]}: high must exceed low"
            )
        u = (np.asarray(samples[path], dtype=float).reshape(-1) - low) / (high - low)
        ok = (u >= 0.0) & (u <= 1.0)
        inside = ok if inside is None else inside & ok
        index.append(np.clip(np.floor(u * k), 0, k - 1).astype(int))

    counts = np.zeros(per_axis, dtype=int)
    np.add.at(counts, tuple(i[inside] for i in index), 1)
    empty = []
    for cell in itertools.product(*(range(k) for k in per_axis)):
        if counts[cell] == 0:
            bounds = {}
            for path, k, j in zip(paths, per_axis, cell):
                low, high = (float(b) for b in box[path])
                width = (high - low) / k
                bounds[path] = (low + j * width, low + (j + 1) * width)
            empty.append(bounds)
    n_cells = int(np.prod(per_axis))
    filled = int(np.count_nonzero(counts))
    return ScenarioCoverage(
        fraction=filled / n_cells,
        n_cells=n_cells,
        filled=filled,
        cells=per_axis,
        counts=counts,
        empty=empty,
        outside=int(inside.size - np.count_nonzero(inside)),
    )
