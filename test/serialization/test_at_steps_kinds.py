# SPDX-License-Identifier: MIT

"""`at_steps` saves to model JSON; a model with no discrete interval loads a
block with no period only when it says it updates at major steps."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _reload(diagram):
    model, _ = convert(diagram)
    return load_model(json.loads(json.dumps(model.to_dict()))).diagram


def _run(diagram):
    r = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 1.0),
        options=SimulatorOptions(max_major_step_length=0.25),
        recorded_signals={"y": diagram["blk"].output_ports[0]},
    )
    return np.asarray(r.outputs["y"])


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: library.ZeroOrderHold(at_steps=True, name="blk"), [0, .25, .5, .75, .75]),
        (
            lambda: library.UnitDelay(initial_state=-1.0, at_steps=True, name="blk"),
            [-1, 0, .25, .5, .5],
        ),
    ],
)
def test_at_steps_blocks_round_trip(make, expected):
    b = jaxonomy.DiagramBuilder()
    clk, blk = b.add(library.Clock()), b.add(make())
    b.connect(clk.output_ports[0], blk.input_ports[0])
    d = b.build(name="d")
    again = _reload(d)
    assert again["blk"].at_steps and again["blk"].dt is None
    for diagram in (d, again):
        np.testing.assert_allclose(_run(diagram), expected, atol=1e-9)


def test_a_block_with_no_sample_time_is_refused_on_load():
    b = jaxonomy.DiagramBuilder()
    clk, blk = b.add(library.Clock()), b.add(library.ZeroOrderHold(0.5, name="blk"))
    b.connect(clk.output_ports[0], blk.input_ports[0])
    model, _ = convert(b.build(name="d"))
    doc = json.loads(json.dumps(model.to_dict()))
    node = next(n for n in doc["diagram"]["nodes"] if n["name"] == "blk")
    node["parameters"].pop("dt")
    doc["configuration"]["sample_time"] = None
    with pytest.raises(Exception, match="no sample time"):
        load_model(doc)
