# SPDX-License-Identifier: MIT

"""A block named `false`, `true`, `False` or `null` keeps its name as text
through both loaders (the parameters still read `"false"` as a boolean)."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import (
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal

NAMES = ["false", "true", "False", "True", "null", "None"]


def _doc(name):
    b = jaxonomy.DiagramBuilder()
    c = b.add(library.Constant(1.5, name=name))
    g = b.add(library.Gain(2.0, name="g"))
    b.connect(c.output_ports[0], g.input_ports[0])
    model, _ = convert(b.build(name="d"))
    return json.loads(json.dumps(model.to_dict()))


@pytest.mark.parametrize("loader", [load_model, load_model_strict])
@pytest.mark.parametrize("name", NAMES)
def test_a_block_name_is_always_text(loader, name):
    diagram = loader(_doc(name)).diagram
    block = diagram[name]
    assert block.name == name and isinstance(block.name, str)
    r = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.2),
        recorded_signals={"y": diagram["g"].output_ports[0]},
    )
    assert float(np.asarray(r.outputs["y"])[-1]) == 3.0


def test_a_boolean_parameter_still_reads_from_text():
    from jaxonomy.dashboard.serialization.block_interface import _convert_bools

    assert _convert_bools({"flag": "false", "name": "false"}) == {
        "flag": False,
        "name": "false",
    }
