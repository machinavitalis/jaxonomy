# SPDX-License-Identifier: MIT

"""Morris screening's signed mean and its bootstrapped intervals.

Beside ``mu_star`` (the mean of the elementary effects' sizes) and ``sigma``,
``morris_screening`` gives ``mu``, their signed mean, so an effect that
lowers the output reads negative. With ``n_bootstrap`` it resamples the
trajectories and gives percentile intervals for ``mu_star`` and ``mu`` at
``ci_level``, as ``sobol_indices`` does for its indices.
"""

import jax
import numpy as np
import pytest

from jaxonomy.uq import Uniform, morris_screening

pytestmark = pytest.mark.minimal

DISTS = {"a": Uniform(0.0, 1.0), "b": Uniform(0.0, 1.0), "c": Uniform(0.0, 1.0)}


def _linear(p):
    return p["a"] + 0.1 * p["b"] - 2.0 * p["c"]


def _interacting(p):
    return p["a"] * p["b"] + 0.5 * p["c"] ** 2


def test_the_signed_mean_reads_the_direction_of_each_effect():
    out = morris_screening(None, None, DISTS, _linear, n_trajectories=10,
                           key=jax.random.PRNGKey(0))
    assert out["a"]["mu"] == pytest.approx(1.0)
    assert out["b"]["mu"] == pytest.approx(0.1)
    assert out["c"]["mu"] == pytest.approx(-2.0)
    assert out["c"]["mu_star"] == pytest.approx(2.0)


def test_a_bootstrap_gives_intervals_that_hold_the_estimates():
    out = morris_screening(None, None, DISTS, _interacting, n_trajectories=40,
                           key=jax.random.PRNGKey(1), n_bootstrap=500, ci_level=0.95)
    for name, entry in out.items():
        for stat in ("mu_star", "mu"):
            lo, hi = entry[f"{stat}_ci"]
            assert lo <= entry[stat] <= hi, (name, stat, entry)
        assert entry["mu_star_ci"][1] > entry["mu_star_ci"][0]  # a real spread


def test_more_trajectories_narrow_the_interval():
    def width(n):
        out = morris_screening(None, None, DISTS, _interacting, n_trajectories=n,
                               key=jax.random.PRNGKey(2), n_bootstrap=400)
        lo, hi = out["a"]["mu_star_ci"]
        return hi - lo
    assert width(160) < width(20)


def test_without_a_bootstrap_there_is_no_interval():
    out = morris_screening(None, None, DISTS, _linear, n_trajectories=5,
                           key=jax.random.PRNGKey(0))
    assert set(out["a"]) == {"mu_star", "mu", "sigma"}


def test_a_ci_level_outside_zero_one_is_refused():
    with pytest.raises(ValueError, match="ci_level"):
        morris_screening(None, None, DISTS, _linear, n_trajectories=5,
                         key=jax.random.PRNGKey(0), n_bootstrap=10, ci_level=1.5)
