# SPDX-License-Identifier: MIT

"""A scalar fed to a block beside a vector broadcasts, or fails by name."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import ShapeMismatchError

pytestmark = pytest.mark.minimal


def _last(block, values, tf=0.3):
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


def test_unit_delay_vector_start_scalar_input():
    y = _last(library.UnitDelay(0.1, initial_state=np.zeros(3)), [4.0])
    np.testing.assert_allclose(y, [4.0, 4.0, 4.0])


def test_unit_delay_scalar_start_vector_input_is_a_named_error():
    with pytest.raises(ShapeMismatchError):
        _last(library.UnitDelay(0.1, initial_state=0.0), [[4.0, 5.0]])


def test_minmax_scalar_and_vector():
    np.testing.assert_allclose(
        _last(library.MinMax(2, "max"), [1.0, [0.0, 2.0, 3.0]]), [1.0, 2.0, 3.0]
    )
    np.testing.assert_allclose(
        _last(library.MinMax(2, "min"), [1.0, [0.0, 2.0, 3.0]]), [0.0, 1.0, 1.0]
    )


def test_product_scalar_and_vector():
    np.testing.assert_allclose(
        _last(library.Product(2), [2.0, [1.0, 3.0]]), [2.0, 6.0]
    )
    np.testing.assert_allclose(
        _last(library.Product(2, operators="*/"), [[2.0, 6.0], 2.0]), [1.0, 3.0]
    )


def test_matrix_gain_on_scalar_is_elementwise():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(_last(library.Gain(m), [2.0]), 2.0 * m)


def test_comparator_vector_with_scalar():
    y = _last(library.Comparator(operator=">"), [[1.0, 2.0, 3.0], 2.0])
    np.testing.assert_array_equal(y, [False, False, True])
