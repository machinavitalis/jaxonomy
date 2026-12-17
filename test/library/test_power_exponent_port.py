# SPDX-License-Identifier: MIT

"""The exponent of ``Power`` from a port, by an explicit saved option."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _eval(block, *values):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    for i, v in enumerate(values):
        c = b.add(library.Constant(np.asarray(v, dtype=float)))
        b.connect(c.output_ports[0], blk.input_ports[i])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.1), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.outputs["y"])[-1]


def test_option_adds_the_port():
    p = library.Power(exponent_from_port=True)
    assert len(p.input_ports) == 2
    np.testing.assert_allclose(_eval(p, [2.0, 3.0], 3.0), [8.0, 27.0])


def test_exponent_none_is_the_same_and_is_stored_as_the_option():
    p = library.Power(None)
    assert len(p.input_ports) == 2
    assert p.static_parameters["exponent_from_port"].get() is True


def test_value_and_option_together_raise():
    with pytest.raises(BlockParameterError):
        library.Power(2.0, exponent_from_port=True)


def test_a_fixed_exponent_has_one_port():
    p = library.Power(2.0)
    assert len(p.input_ports) == 1
    assert p.static_parameters["exponent_from_port"].get() is False
    np.testing.assert_allclose(_eval(p, 3.0), 9.0)


def test_the_option_survives_a_saved_model():
    b = jaxonomy.DiagramBuilder()
    c = b.add(library.Constant(2.0, name="c"))
    e = b.add(library.Constant(3.0, name="e"))
    p = b.add(library.Power(exponent_from_port=True, name="p"))
    b.connect(c.output_ports[0], p.input_ports[0])
    b.connect(e.output_ports[0], p.input_ports[1])
    d = b.build(name="d")
    model, _ = convert(d)
    document = json.loads(json.dumps(model.to_dict()))
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "p")
    assert node["parameters"]["exponent_from_port"]["value"] == "True"
    again = load_model(document).diagram["p"]
    assert len(again.input_ports) == 2
    assert again.static_parameters["exponent_from_port"].get() is True
