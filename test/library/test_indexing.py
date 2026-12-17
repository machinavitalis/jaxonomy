"""DirectLookupTable and IndexAssignment."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

TABLE = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def _eval(block, *consts):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    for i, c in enumerate(consts):
        src = b.add(library.Constant(c, name=f"c{i}"))
        b.connect(src.output_ports[0], blk.input_ports[i])
    d = b.build()
    return np.asarray(blk.output_ports[0].eval(d.create_context()))


def test_one_index_selects_an_element_of_a_vector():
    assert _eval(library.DirectLookupTable(np.array([10.0, 20.0, 30.0]), name="t"), 1) == 20.0


def test_one_index_selects_a_row_of_a_matrix():
    assert np.allclose(_eval(library.DirectLookupTable(TABLE, name="t"), 1), [4, 5, 6])


def test_two_indices_select_an_element_of_a_matrix():
    assert _eval(library.DirectLookupTable(TABLE, n_indices=2, name="t"), 1, 2) == 6.0


def test_a_sub_table_of_a_3d_table():
    cube = np.arange(24.0).reshape(2, 3, 4)
    got = _eval(library.DirectLookupTable(cube, n_indices=2, name="t"), 1, 2)
    assert np.allclose(got, cube[1, 2])


def test_clip_moves_an_index_to_the_nearest_end():
    blk = lambda: library.DirectLookupTable(np.array([10.0, 20.0, 30.0]), name="t")
    assert _eval(blk(), 7) == 30.0
    assert _eval(blk(), -3) == 10.0


def test_error_raises_on_an_index_out_of_range():
    blk = library.DirectLookupTable(
        np.array([10.0, 20.0, 30.0]), out_of_range="error", name="t"
    )
    assert _eval(blk, 2) == 30.0
    blk = library.DirectLookupTable(
        np.array([10.0, 20.0, 30.0]), out_of_range="error", name="t"
    )
    with pytest.raises(Exception, match="out of range"):
        _eval(blk, 3)


def test_error_raises_inside_a_simulation():
    b = jaxonomy.DiagramBuilder()
    idx = b.add(library.Constant(5, name="i"))
    t = b.add(library.DirectLookupTable(np.array([1.0, 2.0]), out_of_range="error", name="t"))
    b.connect(idx.output_ports[0], t.input_ports[0])
    d = b.build()
    with pytest.raises(Exception, match="out of range"):
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 1.0), recorded_signals={"y": t.output_ports[0]}
        )
        np.asarray(res.outputs["y"])


def test_a_float_index_is_truncated():
    assert _eval(library.DirectLookupTable(np.array([10.0, 20.0, 30.0]), name="t"), 1.0) == 20.0


def test_bad_arguments_are_rejected():
    with pytest.raises(BlockParameterError):
        library.DirectLookupTable(TABLE, out_of_range="wrap")
    with pytest.raises(BlockParameterError):
        library.DirectLookupTable(TABLE, n_indices=3)


def test_assign_into_a_vector():
    got = _eval(
        library.IndexAssignment(indices=[0, 2], name="a"),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([9.0, 8.0]),
    )
    assert np.allclose(got, [9.0, 2.0, 8.0, 4.0])


def test_a_scalar_value_is_written_to_every_chosen_element():
    got = _eval(
        library.IndexAssignment(indices=[1, 3], name="a"), np.zeros(4), 7.0
    )
    assert np.allclose(got, [0.0, 7.0, 0.0, 7.0])


def test_assign_a_block_of_a_matrix():
    got = _eval(
        library.IndexAssignment(rows=[0, 1], cols=[2], name="a"),
        np.zeros((3, 3)),
        np.array([[1.0], [2.0]]),
    )
    want = np.zeros((3, 3))
    want[0, 2], want[1, 2] = 1.0, 2.0
    assert np.allclose(got, want)


def test_assign_a_whole_row_when_cols_is_left_out():
    got = _eval(
        library.IndexAssignment(rows=[1], name="a"), np.zeros((2, 3)), np.array([[1.0, 2.0, 3.0]])
    )
    assert np.allclose(got, [[0, 0, 0], [1, 2, 3]])


def test_assignment_needs_an_index_choice():
    with pytest.raises(BlockParameterError):
        library.IndexAssignment()
    with pytest.raises(BlockParameterError):
        library.IndexAssignment(indices=[0], rows=[0])


def test_index_assignment_rejects_a_scalar_signal_by_name():
    import numpy as np

    b = jaxonomy.DiagramBuilder()
    sig = b.add(library.Constant(1.0))
    val = b.add(library.Constant(2.0))
    blk = b.add(library.IndexAssignment(indices=[0, 2], name="blk"))
    b.connect(sig.output_ports[0], blk.input_ports[0])
    b.connect(val.output_ports[0], blk.input_ports[1])
    d = b.build()
    with pytest.raises(Exception, match="IndexAssignment.*vector signal"):
        d["blk"].output_ports[0].eval(d.create_context())


def test_index_assignment_rejects_a_vector_for_rows_and_cols():
    b = jaxonomy.DiagramBuilder()
    sig = b.add(library.Constant(np.ones(3)))
    val = b.add(library.Constant(2.0))
    blk = b.add(library.IndexAssignment(rows=[0], name="blk"))
    b.connect(sig.output_ports[0], blk.input_ports[0])
    b.connect(val.output_ports[0], blk.input_ports[1])
    d = b.build()
    with pytest.raises(Exception, match="IndexAssignment.*matrix signal"):
        d["blk"].output_ports[0].eval(d.create_context())
