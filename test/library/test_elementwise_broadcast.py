# SPDX-License-Identifier: MIT

"""A 1x1 matrix or a scalar operand spreads over the other operand's shape in
every element-wise block, whichever side it is on (hand-computed)."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal

ONE = np.array([[2.0]])  # 1x1
COL = np.array([[1.0], [3.0]])  # 2x1


def _last(block, values, tf=0.2):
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


@pytest.mark.parametrize("small", [ONE, 2.0], ids=["1x1", "scalar"])
@pytest.mark.parametrize(
    "ops, small_first, expected",
    [
        ("++", True, [[3.0], [5.0]]),
        ("++", False, [[3.0], [5.0]]),
        ("+-", True, [[1.0], [-1.0]]),  # 2 - [1, 3]
        ("+-", False, [[-1.0], [1.0]]),  # [1, 3] - 2
        ("-+", True, [[-1.0], [1.0]]),  # -2 + [1, 3]
        ("-+", False, [[1.0], [-1.0]]),  # -[1, 3] + 2
    ],
)
def test_adder_spreads_a_1x1_over_a_column(small, ops, small_first, expected):
    ins = [small, COL] if small_first else [COL, small]
    np.testing.assert_allclose(_last(library.Adder(2, operators=ops), ins), expected)


def test_adder_three_inputs_with_a_1x1_in_the_middle():
    # [1, 3] - 2 + [10, 10] = [9, 11]
    ten = np.array([[10.0], [10.0]])
    out = _last(library.Adder(3, operators="+-+"), [COL, ONE, ten])
    np.testing.assert_allclose(out, [[9.0], [11.0]])


@pytest.mark.parametrize("small_first", [True, False])
def test_arithmetic_and_the_other_two_input_blocks(small_first):
    def ins(small):
        return [small, COL] if small_first else [COL, small]

    s = 1.0 if small_first else -1.0
    # Arithmetic "+-": a - b
    np.testing.assert_allclose(
        _last(library.Arithmetic(2, operators="+-"), ins(ONE)),
        [[1.0], [-1.0]] if small_first else [[-1.0], [1.0]],
    )
    np.testing.assert_allclose(
        _last(library.Product(2), ins(ONE)), [[2.0], [6.0]]
    )
    np.testing.assert_allclose(
        _last(library.Hypotenuse(), ins(ONE)), np.hypot([[2.0], [2.0]], COL)
    )
    np.testing.assert_allclose(
        _last(library.Atan2(), ins(ONE)),
        np.arctan2(*([[2.0], [2.0]], COL) if small_first else (COL, [[2.0], [2.0]])),
    )
    assert s in (1.0, -1.0)


def test_minmax_of_several_signals_is_element_wise():
    # max([2], [1, 3]) = [2, 3]; min = [1, 2]; either side, 1x1 or scalar
    for small in (ONE, 2.0):
        for ins in ([small, COL], [COL, small]):
            np.testing.assert_allclose(
                _last(library.MinMax(2, "max"), ins), [[2.0], [3.0]]
            )
            np.testing.assert_allclose(
                _last(library.MinMax(2, "min"), ins), [[1.0], [2.0]]
            )


def test_minmax_of_one_signal_is_still_over_its_elements():
    assert _last(library.MinMax(1, "max"), [COL]) == 3.0


def test_arithmetic_without_operators_is_a_named_error():
    with pytest.raises(BlockParameterError, match="needs operators"):
        b = jaxonomy.DiagramBuilder()
        b.add(library.Arithmetic(2))
        b.build().create_context()
