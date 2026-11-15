# SPDX-License-Identifier: MIT

"""``load_model_strict(..., kinds=...)``: kinds the caller supplies in code.

A document names a kind; it never says where its constructor lives. The
caller maps extra kind names to constructors, and the strict loader builds
such a node from its literal parameters only, as it does a built-in one.
A supplied name may not shadow a built-in kind, a kind that is neither
built in nor supplied is refused as before, and without ``kinds`` the
loader is unchanged.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model_strict,
    loads_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert

_LITERALS = (str, bool, int, float, list, tuple, np.ndarray, np.generic, type(None))


def _document():
    """A ramp through a gain, with the gain's node renamed to an outside kind."""
    b = DiagramBuilder()
    ramp = b.add(library.Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="ramp"))
    scale = b.add(library.Gain(np.array([2.0, 3.0]), name="scale"))
    b.connect(ramp.output_ports[0], scale.input_ports[0])
    model, _ = convert(b.build(name="supplied"))
    document = json.loads(json.dumps(model.to_dict()))
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "scale")
    node["type"] = "vendor.Scale"
    return document


class _Recorder:
    """A constructor that keeps what it was given."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return library.Gain(kwargs["gain"], name=kwargs["name"])


def _output(ctx, name="scale"):
    d = ctx.diagram
    block = next(n for n in d.nodes if n.name == name)
    res = simulate(d, d.create_context(), (0.0, 1.0), recorded_signals={"y": block.output_ports[0]})
    return np.asarray(res.outputs["y"])[-1]


def test_a_supplied_kind_is_built_and_runs():
    build = _Recorder()
    ctx = load_model_strict(_document(), kinds={"vendor.Scale": build})
    np.testing.assert_allclose(_output(ctx), [2.0, 3.0])
    again = loads_model_strict(json.dumps(_document()), kinds={"vendor.Scale": build})
    np.testing.assert_allclose(_output(again), [2.0, 3.0])
    assert len(build.calls) == 2


def test_a_supplied_kind_gets_nothing_but_literals():
    build = _Recorder()
    load_model_strict(_document(), kinds={"vendor.Scale": build})
    (kwargs,) = build.calls
    assert "block_spec" not in kwargs and "discrete_interval" not in kwargs
    assert kwargs["name"] == "scale"
    for key, value in kwargs.items():
        assert isinstance(value, _LITERALS), (key, type(value))
    np.testing.assert_array_equal(kwargs["gain"], [2.0, 3.0])


def test_a_supplied_kind_takes_literal_parameters_only():
    document = _document()
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "scale")
    node["parameters"]["gain"]["value"] = "__import__('os').getcwd()"
    with pytest.raises(StrictLoadError, match=r"parameter 'gain' of block 'scale' is not a literal"):
        load_model_strict(document, kinds={"vendor.Scale": _Recorder()})


def test_a_supplied_kind_keeps_the_refused_fields_refused():
    document = _document()
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "scale")
    node["parameters"]["file_path"] = {"value": "/etc/hosts", "is_string": True}
    with pytest.raises(StrictLoadError, match=r"carries \['file_path'\]"):
        load_model_strict(document, kinds={"vendor.Scale": _Recorder()})


@pytest.mark.parametrize("name", ["core.Gain", "core.PythonScript", "core.Robot", "acausal.electrical.Resistor"])
def test_a_supplied_name_cannot_shadow_a_built_in_kind(name):
    with pytest.raises(ValueError, match=rf"kinds\[{name!r}\]"):
        load_model_strict(_document(), kinds={name: _Recorder()})


def test_a_kind_neither_built_in_nor_supplied_is_refused():
    with pytest.raises(StrictLoadError, match=r"block 'scale' has kind 'vendor.Scale'.*unknown block kind"):
        load_model_strict(_document())
    with pytest.raises(StrictLoadError, match=r"has kind 'vendor.Scale'"):
        load_model_strict(_document(), kinds={"vendor.Other": _Recorder()})


def test_a_supplied_kind_must_be_callable():
    with pytest.raises(TypeError, match=r"kinds\['vendor.Scale'\]"):
        load_model_strict(_document(), kinds={"vendor.Scale": "jaxonomy.library.Gain"})


def test_without_kinds_the_strict_loader_is_unchanged():
    document = _document()
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "scale")
    node["type"] = "core.Gain"
    plain = load_model_strict(copy.deepcopy(document))
    for ctx in (load_model_strict(copy.deepcopy(document), kinds={}),
                load_model_strict(copy.deepcopy(document), kinds=None)):
        np.testing.assert_array_equal(_output(ctx), _output(plain))


def test_supplied_kinds_do_not_outlive_the_call():
    load_model_strict(_document(), kinds={"vendor.Scale": _Recorder()})
    with pytest.raises(StrictLoadError, match=r"has kind 'vendor.Scale'"):
        load_model_strict(_document())
