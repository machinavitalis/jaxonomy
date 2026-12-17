# SPDX-License-Identifier: MIT

"""Sum and product along one dimension of a matrix signal (hand-computed)."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal

M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def _out(block, value=M):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    c = b.add(library.Constant(value))
    b.connect(c.output_ports[0], blk.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.1), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.outputs["y"])[-1]


def test_sum_along_each_axis():
    np.testing.assert_allclose(_out(library.SumOfElements(axis=0)), [5.0, 7.0, 9.0])
    np.testing.assert_allclose(_out(library.SumOfElements(axis=1)), [6.0, 15.0])
    np.testing.assert_allclose(_out(library.SumOfElements(axis=-1)), [6.0, 15.0])


def test_product_along_each_axis():
    np.testing.assert_allclose(_out(library.ProductOfElements(axis=0)), [4.0, 10.0, 18.0])
    np.testing.assert_allclose(_out(library.ProductOfElements(axis=1)), [6.0, 120.0])


def test_no_axis_is_the_whole_signal_as_before():
    assert _out(library.SumOfElements()) == 21.0
    assert _out(library.ProductOfElements()) == 720.0


def test_axis_is_saved_with_the_model():
    b = jaxonomy.DiagramBuilder()
    c = b.add(library.Constant(M, name="c"))
    s = b.add(library.SumOfElements(axis=1, name="s"))
    b.connect(c.output_ports[0], s.input_ports[0])
    model, _ = convert(b.build(name="d"))
    again = load_model(json.loads(json.dumps(model.to_dict()))).diagram["s"]
    assert again.static_parameters["axis"].get() == 1
    np.testing.assert_allclose(_out(again), [6.0, 15.0])
