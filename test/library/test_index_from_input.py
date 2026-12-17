# SPDX-License-Identifier: MIT

"""Selector and IndexAssignment with the index from a signal (hand-computed)."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal

V = np.array([10.0, 20.0, 30.0, 40.0])
M = np.arange(12.0).reshape(3, 4)


def _out(block, *values, tf=0.1):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    for i, v in enumerate(values):
        c = b.add(library.Constant(np.asarray(v, dtype=float)))
        b.connect(c.output_ports[0], blk.input_ports[i])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.outputs["y"])[-1]


def test_selector_element_row_column():
    assert _out(library.Selector(), V, 2.0) == 30.0
    np.testing.assert_allclose(_out(library.Selector("row"), M, 1.0), M[1])
    np.testing.assert_allclose(_out(library.Selector("column"), M, 3.0), M[:, 3])


def test_selector_with_a_vector_index():
    np.testing.assert_allclose(_out(library.Selector(), V, [3.0, 0.0]), [40.0, 10.0])
    np.testing.assert_allclose(_out(library.Selector("row"), M, [2.0, 0.0]), M[[2, 0]])
    np.testing.assert_allclose(_out(library.Selector("column"), M, [1.0, 2.0]), M[:, [1, 2]])


def test_selector_clips_by_default_and_truncates_a_float():
    assert _out(library.Selector(), V, 9.0) == 40.0
    assert _out(library.Selector(), V, -3.0) == 10.0
    assert _out(library.Selector(), V, 1.9) == 20.0


def test_selector_error_mode_raises():
    with pytest.raises(Exception, match="out of range"):
        _out(library.Selector(out_of_range="error"), V, 4.0)
    assert _out(library.Selector(out_of_range="error"), V, 3.0) == 40.0


def test_selector_rejects_bad_options():
    with pytest.raises(Exception):
        library.Selector(select="diagonal")
    with pytest.raises(Exception):
        library.Selector(out_of_range="wrap")


def test_assignment_element_from_input():
    blk = library.IndexAssignment(index_from="input")
    np.testing.assert_allclose(_out(blk, V, 99.0, 1.0), [10.0, 99.0, 30.0, 40.0])
    blk = library.IndexAssignment(index_from="input")
    np.testing.assert_allclose(_out(blk, V, [1.0, 2.0], [3.0, 0.0]), [2.0, 20.0, 30.0, 1.0])


def test_assignment_row_and_column_from_input():
    want = M.copy()
    want[1, :] = -1.0
    got = _out(library.IndexAssignment(index_from="input", select="row"), M, -1.0, 1.0)
    np.testing.assert_allclose(got, want)

    want = M.copy()
    want[:, 2] = -1.0
    got = _out(library.IndexAssignment(index_from="input", select="column"), M, -1.0, 2.0)
    np.testing.assert_allclose(got, want)


def test_assignment_row_with_static_columns():
    want = M.copy()
    want[2, [0, 3]] = 7.0
    blk = library.IndexAssignment(index_from="input", select="row", cols=[0, 3])
    np.testing.assert_allclose(_out(blk, M, 7.0, 2.0), want)


def test_assignment_clip_and_error():
    got = _out(library.IndexAssignment(index_from="input"), V, 0.0, 9.0)
    np.testing.assert_allclose(got, [10.0, 20.0, 30.0, 0.0])
    with pytest.raises(Exception, match="out of range"):
        _out(library.IndexAssignment(index_from="input", out_of_range="error"), V, 0.0, 9.0)


def test_assignment_static_options_unchanged_and_conflicts_named():
    np.testing.assert_allclose(
        _out(library.IndexAssignment(indices=[0]), V, 5.0), [5.0, 20.0, 30.0, 40.0]
    )
    with pytest.raises(Exception):
        library.IndexAssignment(index_from="input", indices=[0])
    with pytest.raises(Exception):
        library.IndexAssignment(index_from="input", select="row", rows=[0])
