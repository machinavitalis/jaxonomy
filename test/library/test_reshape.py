# SPDX-License-Identifier: MIT

"""Reshape a signal to stated dimensions (hand-computed)."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import BlockParameterError, StaticError

pytestmark = pytest.mark.minimal

M = np.arange(6.0).reshape(2, 3)


def _out(block, value):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    c = b.add(library.Constant(np.asarray(value, dtype=float)))
    b.connect(c.output_ports[0], blk.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.1), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.outputs["y"])[-1]


def test_named_shapes():
    np.testing.assert_allclose(_out(library.Reshape("column"), M), M.reshape(6, 1))
    np.testing.assert_allclose(_out(library.Reshape("row"), M), M.reshape(1, 6))
    np.testing.assert_allclose(_out(library.Reshape("vector"), M), np.arange(6.0))
    np.testing.assert_allclose(_out(library.Reshape("column"), 5.0), [[5.0]])


def test_stated_shape_keeps_row_major_order():
    np.testing.assert_allclose(_out(library.Reshape((3, 2)), M), [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_allclose(_out(library.Reshape((-1, 2)), np.arange(6.0)), M.reshape(3, 2))


def test_wrong_count_is_a_named_error():
    with pytest.raises(StaticError, match="Reshape|shape"):
        _out(library.Reshape((4, 2)), M)
    with pytest.raises(StaticError):
        _out(library.Reshape((-1, 4)), M)


def test_bad_options_are_named_errors():
    with pytest.raises(BlockParameterError):
        library.Reshape("diagonal")
    with pytest.raises(BlockParameterError):
        library.Reshape((-1, -1))
    with pytest.raises(BlockParameterError):
        library.Reshape((0, 3))


@pytest.mark.parametrize("shape", [(3, 2), "column"])
def test_shape_survives_a_saved_model(shape):
    b = jaxonomy.DiagramBuilder()
    c = b.add(library.Constant(M, name="c"))
    r = b.add(library.Reshape(shape, name="r"))
    b.connect(c.output_ports[0], r.input_ports[0])
    model, _ = convert(b.build(name="d"))
    again = load_model(json.loads(json.dumps(model.to_dict()))).diagram["r"]
    assert type(again) is library.Reshape
    expected = M.reshape(3, 2) if shape == (3, 2) else M.reshape(6, 1)
    np.testing.assert_allclose(_out(again, M), expected)
