# SPDX-License-Identifier: MIT

"""`MLP(weights=...)`: a trained network's parameters as one literal vector.

The weights are the network's parameters exactly (no draw from the seed),
they survive the exporter and the strict loader byte for byte, and two
loads of the same document give the same outputs bit for bit. A document
that names a file for the parameters is refused by the strict loader.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy.dashboard.serialization.from_model_json import StrictLoadError, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.library import MLP, Constant
from jaxonomy.library.nn import mlp_weights
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

OBS = np.array([0.6, -0.25, 1.5])


def _layers(sizes, seed=7, bias=True):
    rng = np.random.default_rng(seed)
    out = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        out.append((rng.normal(size=(n_out, n_in)), rng.normal(size=n_out) if bias else None))
    return out


def _flat(layers):
    parts = []
    for weight, bias in layers:
        parts.append(weight.reshape(-1))
        if bias is not None:
            parts.append(bias)
    return np.concatenate(parts)


def _forward(layers, x, activation=np.tanh):
    h = x
    for n, (weight, bias) in enumerate(layers):
        h = weight @ h + (0.0 if bias is None else bias)
        if n < len(layers) - 1:
            h = activation(h)
    return h


def _diagram(weights, *, width=12, depth=1, **kwargs):
    builder = jaxonomy.DiagramBuilder()
    obs = builder.add(Constant(OBS, name="obs"))
    mlp = builder.add(MLP(in_size=3, out_size=1, width_size=width, depth=depth, activation_str="tanh", weights=weights, name="policy", **kwargs))
    builder.connect(obs.output_ports[0], mlp.input_ports[0])
    return builder.build(name="policy_probe"), mlp


def _output(diagram):
    context = diagram.create_context()
    node = next(n for n in diagram.nodes if n.name == "policy")
    return np.asarray(node.output_ports[0].eval(context))


@pytest.mark.parametrize("depth, bias", [(1, True), (2, True), (2, False)])
def test_weights_are_the_parameters(depth, bias):
    layers = _layers([3] + [12] * depth + [1], bias=bias)
    flat = _flat(layers)
    diagram, mlp = _diagram(flat.tolist(), depth=depth, use_bias=bias, use_final_bias=bias)
    np.testing.assert_allclose(_output(diagram), _forward(layers, OBS), rtol=1e-12, atol=1e-12)
    assert np.array_equal(mlp_weights(mlp.mlp), flat)


def test_weights_draw_nothing(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an MLP with literal weights drew a seed")

    monkeypatch.setattr(np.random, "randint", refuse)
    flat = _flat(_layers([3, 12, 1]))
    diagram, _ = _diagram(flat.tolist())
    assert np.isfinite(_output(diagram)).all()


def test_weights_of_the_wrong_length_are_refused():
    flat = _flat(_layers([3, 12, 1]))
    diagram, _ = _diagram(flat[:-1].tolist())
    with pytest.raises(Exception, match="weights has 60 numbers; this architecture has 61 parameters"):
        diagram.create_context()


def _document(diagram):
    model, _ = convert(diagram)
    return json.dumps(model.to_dict(), sort_keys=True)


def test_weights_round_trip_through_the_strict_loader():
    flat = _flat(_layers([3, 12, 1]))
    diagram, _ = _diagram(flat.tolist())
    text = _document(diagram)
    first = load_model_strict(json.loads(text)).diagram
    second = load_model_strict(json.loads(text)).diagram
    # The loaded document is a fixed point of export and strict load, byte
    # for byte (the first export spells the architecture's integers as
    # given; the loader holds them as floats, as for every MLP).
    loaded = _document(first)
    assert _document(load_model_strict(json.loads(loaded)).diagram) == loaded
    weights_of = lambda doc: next(n for n in json.loads(doc)["diagram"]["nodes"] if n["name"] == "policy")["parameters"]["weights"]  # noqa: E731
    assert weights_of(loaded) == weights_of(text)
    node = next(n for n in first.nodes if n.name == "policy")
    first.create_context()
    assert np.array_equal(mlp_weights(node.mlp), flat)
    # Same weights, same outputs, bit for bit.
    a, b = _output(first), _output(second)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() == _output(diagram).tobytes()


def test_strict_loader_refuses_a_parameter_file():
    flat = _flat(_layers([3, 12, 1]))
    diagram, _ = _diagram(flat.tolist())
    document = json.loads(_document(diagram))
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "policy")
    node["parameters"]["file_name"] = {"value": "/etc/passwd", "is_string": True}
    with pytest.raises(StrictLoadError, match=r"'policy' carries \['file_name'\]"):
        load_model_strict(document)
