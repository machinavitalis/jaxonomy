# SPDX-License-Identifier: MIT

"""`MLP(in_size="scalar")` / `MLP(out_size="scalar")`: equinox's spelling for a
scalar input or output.

A scalar output is a shape-``()`` signal that feeds a block expecting a scalar
directly (no ``Demux``), and it is the size-1 network's single output; a scalar
input takes a shape-``()`` signal. Both spellings survive the exporter and both
loaders, including the literal ``weights`` vector.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.library import MLP, Constant, Integrator
from jaxonomy.library.nn import mlp_weights
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

OBS = np.array([0.6, -0.25, 1.5])


def _probe(source_value, **mlp_kwargs):
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(source_value, name="obs"))
    mlp = builder.add(MLP(width_size=5, depth=2, activation_str="tanh", name="net", **mlp_kwargs))
    builder.connect(src.output_ports[0], mlp.input_ports[0])
    return builder.build(name="probe"), mlp


def _node(diagram, name="net"):
    return next(n for n in diagram.nodes if n.name == name)


def _output(diagram):
    context = diagram.create_context()
    return np.asarray(_node(diagram).output_ports[0].eval(context))


def test_scalar_out_size_gives_a_scalar_signal():
    diagram, _ = _probe(OBS, in_size=3, out_size="scalar", seed=3)
    assert _output(diagram).shape == ()


def test_scalar_out_size_feeds_a_scalar_block_without_a_demux():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(OBS, name="obs"))
    mlp = builder.add(MLP(in_size=3, out_size="scalar", width_size=5, depth=2, seed=3, name="net"))
    integ = builder.add(Integrator(0.0, name="integ"))
    builder.connect(src.output_ports[0], mlp.input_ports[0])
    builder.connect(mlp.output_ports[0], integ.input_ports[0])
    diagram = builder.build(name="probe")
    context = diagram.create_context()
    rate = float(mlp.output_ports[0].eval(context))
    results = jaxonomy.simulate(diagram, context, (0.0, 2.0))
    assert np.shape(results.context[integ.system_id].continuous_state) == ()
    np.testing.assert_allclose(results.context[integ.system_id].continuous_state, 2.0 * rate, rtol=1e-6)


def test_scalar_out_size_matches_the_size_one_network_indexed():
    scalar, _ = _probe(OBS, in_size=3, out_size="scalar", seed=11)
    one, _ = _probe(OBS, in_size=3, out_size=1, seed=11)
    single = _output(one)
    assert single.shape == (1,)
    assert _output(scalar) == single[0]


def test_scalar_in_size_takes_a_scalar_signal():
    scalar, _ = _probe(0.4, in_size="scalar", out_size=2, seed=5)
    one, _ = _probe(np.array([0.4]), in_size=1, out_size=2, seed=5)
    out = _output(scalar)
    assert out.shape == (2,)
    np.testing.assert_array_equal(out, _output(one))


def test_scalar_in_and_out_size_together():
    scalar, _ = _probe(0.4, in_size="scalar", out_size="scalar", seed=5)
    one, _ = _probe(np.array([0.4]), in_size=1, out_size=1, seed=5)
    out = _output(scalar)
    assert out.shape == ()
    assert out == _output(one)[0]


def test_scalar_size_takes_the_size_one_weights():
    one, one_block = _probe(OBS, in_size=3, out_size=1, seed=2)
    expected = _output(one)[0]
    flat = mlp_weights(one_block.mlp)
    scalar, scalar_block = _probe(OBS, in_size=3, out_size="scalar", weights=flat.tolist())
    assert _output(scalar) == expected
    assert np.array_equal(mlp_weights(scalar_block.mlp), flat)


def test_an_unknown_size_string_is_refused():
    diagram, _ = _probe(OBS, in_size=3, out_size="vector", seed=0)
    with pytest.raises(Exception, match=r"out_size must be a whole number or \"scalar\""):
        diagram.create_context()


def _document(diagram):
    model, _ = convert(diagram)
    return json.dumps(model.to_dict(), sort_keys=True)


def _parameters_of(text, name="net"):
    return next(n for n in json.loads(text)["diagram"]["nodes"] if n["name"] == name)["parameters"]


@pytest.mark.parametrize("sizes, source", [
    ({"in_size": 3, "out_size": "scalar"}, OBS),
    ({"in_size": "scalar", "out_size": 2}, 0.4),
    ({"in_size": "scalar", "out_size": "scalar"}, 0.4),
])
@pytest.mark.parametrize("loader", [load_model, load_model_strict], ids=["load_model", "load_model_strict"])
def test_scalar_sizes_round_trip_through_the_model_format(sizes, source, loader):
    seeded, seeded_block = _probe(source, seed=9, **sizes)
    expected = _output(seeded)
    flat = mlp_weights(seeded_block.mlp)
    diagram, _ = _probe(source, weights=flat.tolist(), **sizes)
    text = _document(diagram)
    params = _parameters_of(text)
    for key, value in sizes.items():
        if value == "scalar":
            assert params[key] == {"value": "scalar", "is_string": True}

    loaded = loader(json.loads(text)).diagram
    # The reloaded document exports to itself (exported before the network
    # is built, as an initialized block also writes its trained parameters).
    again = _document(loaded)
    assert _document(loader(json.loads(again)).diagram) == again
    assert _parameters_of(again)["weights"] == params["weights"]
    out = _output(loaded)
    assert out.shape == expected.shape
    assert out.tobytes() == expected.tobytes()
    assert np.array_equal(mlp_weights(_node(loaded).mlp), flat)
