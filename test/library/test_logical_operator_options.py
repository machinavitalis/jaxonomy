# SPDX-License-Identifier: MIT

"""LogicalOperator over more than two inputs, one vector, and XNOR."""

import itertools

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _eval(blk, values):
    b = jaxonomy.DiagramBuilder()
    srcs = [b.add(library.Constant(np.asarray(v))) for v in values]
    op = b.add(blk)
    for i, s in enumerate(srcs):
        b.connect(s.output_ports[0], op.input_ports[i])
    d = b.build()
    return np.asarray(d[op.name].output_ports[0].eval(d.create_context()))


# truth of each function over the number of true inputs, 3 inputs
@pytest.mark.parametrize(
    "fn, rule",
    [
        ("and", lambda k, n: k == n),
        ("or", lambda k, n: k > 0),
        ("nand", lambda k, n: k != n),
        ("nor", lambda k, n: k == 0),
        ("xor", lambda k, n: k % 2 == 1),
        ("xnor", lambda k, n: k % 2 == 0),
    ],
)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_each_function_over_n_inputs(fn, rule, n):
    for bits in itertools.product([False, True], repeat=n):
        got = _eval(library.LogicalOperator(fn, n_in=n), list(bits))
        assert bool(got) == rule(sum(bits), n), (fn, bits)


@pytest.mark.parametrize(
    "fn, expected",
    [
        ("and", False), ("or", True), ("nand", True), ("nor", False),
        ("xor", True), ("xnor", False),
    ],
)
def test_one_vector_is_reduced_over_its_elements(fn, expected):
    # [1, 0, 1, 1]: three true elements
    got = _eval(library.LogicalOperator(fn, n_in=1), [[1.0, 0.0, 1.0, 1.0]])
    assert got.shape == () and bool(got) is expected


def test_two_input_default_and_not_are_unchanged():
    assert len(library.LogicalOperator("and").input_ports) == 2
    assert len(library.LogicalOperator("not").input_ports) == 1
    np.testing.assert_array_equal(
        _eval(library.LogicalOperator("xnor"), [[1, 0, 1], [1, 1, 0]]),
        [True, False, False],
    )


def test_one_input_without_the_option_is_refused():
    with pytest.raises(BlockParameterError):
        library.LogicalOperator("and", n_in=1).initialize("and", n_in=None)
