# SPDX-License-Identifier: MIT

"""MinMax with one input is the extremum over that signal's elements."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _eval(blk, u):
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(np.asarray(u)))
    m = b.add(blk)
    b.connect(src.output_ports[0], m.input_ports[0])
    d = b.build()
    return np.asarray(d[m.name].output_ports[0].eval(d.create_context()))


@pytest.mark.parametrize("op, expected", [("min", -4.0), ("max", 7.0)])
def test_extremum_of_the_elements_of_one_vector(op, expected):
    out = _eval(library.MinMax(1, op), [3.0, -4.0, 7.0, 0.0])
    assert out.shape == () and out == expected


def test_extremum_over_a_matrix_is_over_every_element():
    assert _eval(library.MinMax(1, "max"), [[1.0, 9.0], [4.0, 2.0]]) == 9.0
