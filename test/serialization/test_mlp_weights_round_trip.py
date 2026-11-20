# SPDX-License-Identifier: MIT

"""An MLP's weights go into its document in the form the loader reads.

Making a context builds the network and gives the block its parameters; a
document exported then holds them as the flat ``weights`` vector the loader
reads (where it held a parameter the loader drops), so it loads to the same
network and exports to itself, before or after the loaded block's own
context is made.
"""

import json
import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal


def _model():
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(0.5, name="x"))
    mlp = b.add(library.MLP(
        in_size="scalar", out_size="scalar", width_size=3, depth=1, seed=7, name="mlp"))
    b.connect(src.output_ports[0], mlp.input_ports[0])
    return b.build(name="root")


def _dumps(diagram):
    return json.dumps(convert(diagram)[0].to_dict())


def _output(diagram):
    return float(diagram["mlp"].output_ports[0].eval(diagram.create_context()))


@pytest.mark.parametrize("loader", [load_model, load_model_strict], ids=["permissive", "strict"])
@pytest.mark.parametrize("built", [False, True], ids=["unbuilt", "built"])
def test_an_mlp_exports_to_itself_before_or_after_its_context(loader, built):
    # Unbuilt, a seeded block's document holds its seed; built, the weights
    # the seed drew. Either loads, with no parameter dropped, to the same
    # network, and a loaded block exports the document it came from, or,
    # once built itself, the built one.
    reference = _model()
    expected = _output(reference)
    built_doc = _dumps(reference)
    diagram = _model()
    if built:
        diagram.create_context()
    doc = _dumps(diagram)
    assert (doc == built_doc) == built
    for loaded_built in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = loader(json.loads(doc)).diagram
        if loaded_built:
            loaded.create_context()
        assert _dumps(loaded) == (built_doc if loaded_built else doc)
        assert _output(loaded) == expected


@pytest.mark.parametrize("loader", [load_model, load_model_strict], ids=["permissive", "strict"])
def test_the_weights_written_are_the_networks(loader):
    diagram = _model()
    diagram.create_context()
    doc = json.loads(_dumps(diagram))
    node = next(n for n in doc["diagram"]["nodes"] if n["name"] == "mlp")
    assert "mlp_params" not in node["parameters"]
    # Read back as a user does: the loaded block's network has the same parameters.
    loaded = loader(doc).diagram
    loaded.create_context()
    np.testing.assert_array_equal(
        library.nn.mlp_weights(loaded["mlp"].mlp), library.nn.mlp_weights(diagram["mlp"].mlp)
    )
