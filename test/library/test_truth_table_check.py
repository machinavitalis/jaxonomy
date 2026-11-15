# SPDX-License-Identifier: MIT
"""``TruthTable.validate()`` lists the input combinations no row covers and
each combination two or more rows claim, with the rows that claim it."""

from __future__ import annotations

import pytest

from jaxonomy.framework.error import BlockParameterError
from jaxonomy.library import TruthTable

pytestmark = pytest.mark.minimal

T, F, X = True, False, "X"


def _flawed():
    """Misses (F, T, T) and (T, F, T); rows 0, 1 and 2 all claim (T, T, F)."""
    return TruthTable(
        rows=[
            ((T, T, X), 1.0),
            ((T, X, F), 2.0),
            ((X, T, F), 3.0),
            ((F, F, X), 4.0),
        ],
        n_inputs=3,
        default_output=-1.0,
        input_names=("a", "b", "c"),
        name="blk",
    )


def _complete():
    return TruthTable(
        rows=[((T, X, X), 1.0), ((F, T, X), 2.0), ((F, F, T), 3.0), ((F, F, F), 4.0)],
        n_inputs=3,
        default_output=0.0,
        name="blk",
    )


def test_flawed_table_lists_its_gaps_and_the_combinations_rows_share():
    report = _flawed().validate()
    assert report["missing_patterns"] == [(F, T, T), (T, F, T)]
    assert report["overlapping_combinations"] == [((T, T, F), (0, 1, 2))]
    # the keys that were there before are unchanged
    assert report["covered_combinations"] == 6
    assert report["total_combinations"] == 8
    assert report["overlapping_pairs"] == [(0, 1), (0, 2), (1, 2)]


def test_two_rows_claiming_one_combination_are_listed_with_both_indices():
    tt = TruthTable(
        rows=[((T, T), 1.0), ((X, T), 0.5), ((T, F), 0.0), ((F, F), 0.0)],
        n_inputs=2,
        default_output=0.0,
    )
    assert tt.validate()["overlapping_combinations"] == [((T, T), (0, 1))]


def test_complete_disjoint_table_has_no_gaps_and_no_shared_combinations():
    report = _complete().validate()
    assert report["covered_combinations"] == report["total_combinations"] == 8
    assert report["missing_patterns"] == []
    assert report["overlapping_combinations"] == []
    assert report["overlapping_pairs"] == []


def test_strict_modes_still_raise_on_the_flawed_table():
    with pytest.raises(BlockParameterError, match="incomplete"):
        _flawed().validate(strict_completeness=True)
    with pytest.raises(BlockParameterError, match="overlapping"):
        _flawed().validate(strict_disjointness=True)
    # and leave a complete, disjoint table alone
    _complete().validate(strict_completeness=True, strict_disjointness=True)
