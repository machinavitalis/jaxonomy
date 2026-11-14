# SPDX-License-Identifier: MIT

"""``scenario_coverage``: the share of a grid over a parameter box that a
sample set fills."""

import jax
import numpy as np
import pytest

from jaxonomy.uq import (
    ScenarioCoverage,
    Uniform,
    latin_hypercube_sample,
    scenario_coverage,
)

pytestmark = pytest.mark.minimal

BOX = {"a": (0.0, 1.0), "b": (-2.0, 2.0)}


def test_counts_samples_per_cell():
    samples = {
        "a": np.array([0.1, 0.1, 0.6, 1.0, 1.5]),
        "b": np.array([-1.5, -1.0, 0.5, 2.0, 0.0]),
    }
    cov = scenario_coverage(samples, BOX, cells=2)
    assert isinstance(cov, ScenarioCoverage)
    # (0.1, -1.5) and (0.1, -1.0) share cell (0, 0); (0.6, 0.5) is (1, 1);
    # (1.0, 2.0) lies on the box's upper bounds: the last cell, (1, 1);
    # (1.5, 0.0) is outside the box.
    np.testing.assert_array_equal(cov.counts, [[2, 0], [0, 2]])
    assert (cov.n_cells, cov.filled, cov.fraction, cov.outside) == (4, 2, 0.5, 1)
    assert cov.empty == [
        {"a": (0.0, 0.5), "b": (0.0, 2.0)},
        {"a": (0.5, 1.0), "b": (-2.0, 0.0)},
    ]


def test_cells_per_axis():
    samples = {"a": np.array([0.05, 0.95]), "b": np.array([0.0, 0.0])}
    cov = scenario_coverage(samples, BOX, cells={"a": 10, "b": 1})
    assert cov.cells == (10, 1)
    assert cov.filled == 2 and cov.n_cells == 10


def test_a_latin_hypercube_fills_every_row_and_column_of_the_grid():
    dists = {k: Uniform(*b) for k, b in BOX.items()}
    samples = latin_hypercube_sample(dists, 64, jax.random.PRNGKey(3))
    cov = scenario_coverage(samples, BOX, cells=8)
    # 64 strata per axis, 8 to a grid interval
    np.testing.assert_array_equal(cov.counts.sum(axis=0), np.full(8, 8))
    np.testing.assert_array_equal(cov.counts.sum(axis=1), np.full(8, 8))
    assert cov.filled == np.count_nonzero(cov.counts) and cov.outside == 0


def test_refuses_a_box_it_cannot_grid():
    with pytest.raises(KeyError, match="'c'"):
        scenario_coverage({"a": np.zeros(2)}, {"a": (0, 1), "c": (0, 1)})
    with pytest.raises(ValueError, match="high must exceed low"):
        scenario_coverage({"a": np.zeros(2)}, {"a": (1.0, 1.0)})
    with pytest.raises(ValueError, match="cells"):
        scenario_coverage({"a": np.zeros(2)}, {"a": (0.0, 1.0)}, cells=0)
