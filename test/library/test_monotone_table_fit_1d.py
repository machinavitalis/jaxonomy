# SPDX-License-Identifier: MIT

"""A 1-D table fit constrained monotone along its breakpoints.

``fit_lookup_table_1d(..., monotone="increasing" | "decreasing")`` (and the
pure ``fit_table_1d``) holds every step of the table to one sign exactly,
and is the least-squares table among those that do: it matches an
independent non-negative least squares on the same parametrisation, and,
with every sample on a breakpoint, the isotonic regression of the data.

The data is a saturating valve-flow curve, ``q = 1 - exp(-4 x)``, sampled
with 0.03 of measurement noise: its flat end is where an unconstrained fit
turns back down.
"""

import numpy as np
import pytest
from scipy.optimize import nnls

from jaxonomy import library as lib
from jaxonomy.library.lookup_table import fit_table_1d

pytestmark = pytest.mark.minimal

XP = np.linspace(0.0, 1.0, 21)
NOISE = 0.03
# Agreement with the independent solvers: the solve is a bounded least
# squares that finishes exactly, so the tables agree to round-off.
TABLE_ATOL = 1e-9
RESIDUAL_RTOL = 1e-10


def flow(x):
    return 1.0 - np.exp(-4.0 * x)


def samples(seed, n=300):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    return x, flow(x) + rng.normal(0.0, NOISE, n)


def design(xp, x):
    """Linear-interpolation design, rows of ``(1 - a)`` and ``a`` at the bucket."""
    i = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    a = np.clip((x - xp[i]) / (xp[i + 1] - xp[i]), 0.0, 1.0)
    A = np.zeros((len(x), len(xp)))
    A[np.arange(len(x)), i] += 1.0 - a
    A[np.arange(len(x)), i + 1] += a
    return A


def system(xp, x, y, weights=None, smoothness=0.0):
    A, b = design(xp, x), np.asarray(y, dtype=float)
    if weights is not None:
        A, b = A * np.sqrt(weights)[:, None], b * np.sqrt(weights)
    if smoothness > 0:
        D = np.eye(len(xp) - 1, len(xp), k=1) - np.eye(len(xp) - 1, len(xp))
        A, b = np.vstack([A, np.sqrt(smoothness) * D]), np.concatenate([b, np.zeros(len(xp) - 1)])
    return A, b


def nnls_monotone(A, b, sign):
    """The monotone least-squares table by Lawson-Hanson NNLS: ``yp = cumsum(d)``
    with ``d[0] = p - q`` free and every later step ``sign * d[i] >= 0``."""
    n = A.shape[1]
    T = np.tril(np.ones((n, n)))
    AT = A @ T
    M = np.hstack([AT[:, :1], -AT[:, :1], sign * AT[:, 1:]])
    z, _ = nnls(M, b, maxiter=50 * n)
    return np.cumsum(np.concatenate([[z[0] - z[1]], sign * z[2:]]))


def pava(values, weights):
    """Weighted isotonic (non-decreasing) regression, pool adjacent violators."""
    blocks = []  # [mean, weight, count]
    for v, w in zip(values, weights):
        blocks.append([float(v), float(w), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([[m] * c for m, _, c in blocks])


def table(block):
    return np.asarray(block.parameters["output_array"].get())


def residual(A, b, yp):
    return float(np.sum((A @ yp - b) ** 2))


def test_a_noisy_monotone_curve_fits_monotone_only_when_constrained():
    x, y = samples(11)
    free = table(lib.fit_lookup_table_1d(XP, x, y))
    assert (np.diff(free) < 0).any()     # the repro: the flat end turns down
    held = table(lib.fit_lookup_table_1d(XP, x, y, monotone="increasing"))
    assert (np.diff(held) >= 0).all()    # exactly, no tolerance


@pytest.mark.parametrize("weighted, smoothness", [(False, 0.0), (True, 0.0), (False, 0.05), (True, 0.05)])
def test_the_constrained_fit_is_the_least_squares_monotone_table(weighted, smoothness):
    x, y = samples(11)
    weights = np.random.default_rng(5).uniform(0.5, 2.0, x.size) if weighted else None
    held = np.asarray(fit_table_1d(XP, x, y, weights=weights, smoothness=smoothness, monotone="increasing"))
    A, b = system(XP, x, y, weights, smoothness)
    reference = nnls_monotone(A, b, 1.0)
    assert (np.diff(held) >= 0).all()
    np.testing.assert_allclose(held, reference, rtol=0.0, atol=TABLE_ATOL)
    assert residual(A, b, held) <= residual(A, b, reference) * (1.0 + RESIDUAL_RTOL)
    free = np.asarray(fit_table_1d(XP, x, y, weights=weights, smoothness=smoothness))
    assert residual(A, b, held) >= residual(A, b, free)


def test_samples_on_the_breakpoints_give_the_isotonic_regression():
    rng = np.random.default_rng(3)
    idx = rng.integers(0, XP.size, 400)
    idx[: XP.size] = np.arange(XP.size)          # every breakpoint is measured
    x = XP[idx]
    y = flow(x) + rng.normal(0.0, NOISE, x.size)
    counts = np.bincount(idx, minlength=XP.size)
    means = np.bincount(idx, weights=y, minlength=XP.size) / counts
    assert (np.diff(means) < 0).any()
    held = np.asarray(fit_table_1d(XP, x, y, monotone="increasing"))
    np.testing.assert_allclose(held, pava(means, counts), rtol=0.0, atol=TABLE_ATOL)


def test_a_decreasing_constraint_is_the_mirror_of_an_increasing_one():
    x, y = samples(23)
    down = table(lib.fit_lookup_table_1d(XP, x, -y, monotone="decreasing"))
    up = table(lib.fit_lookup_table_1d(XP, x, y, monotone="increasing"))
    assert (np.diff(down) <= 0).all()
    np.testing.assert_allclose(down, -up, rtol=0.0, atol=TABLE_ATOL)
    A, b = system(XP, x, -y)
    np.testing.assert_allclose(down, nnls_monotone(A, b, -1.0), rtol=0.0, atol=TABLE_ATOL)


def test_clean_monotone_data_gives_the_same_table_either_way():
    x = np.linspace(0.0, 1.0, 400)
    y = flow(x)
    free = table(lib.fit_lookup_table_1d(XP, x, y))
    assert (np.diff(free) > 0).all()
    held = table(lib.fit_lookup_table_1d(XP, x, y, monotone="increasing"))
    np.testing.assert_allclose(held, free, rtol=0.0, atol=TABLE_ATOL)


def test_the_block_classmethod_takes_the_constraint():
    x, y = samples(11)
    block = lib.LookupTable1d.fit_from_data(XP, x, y, monotone="increasing", name="valve")
    assert (np.diff(table(block)) >= 0).all()


def test_an_unknown_rule_is_refused():
    x, y = samples(11)
    with pytest.raises(ValueError, match=r"monotone must be None, 'increasing' or 'decreasing'; got 'up'"):
        lib.fit_lookup_table_1d(XP, x, y, monotone="up")
