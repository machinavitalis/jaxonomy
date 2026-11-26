# SPDX-License-Identifier: MIT
"""An ``Expression`` is written as a ``core.Expression`` node and read back.

The formula is the node's ``expression`` string parameter, its own parameters
are the node's other parameters, and its inputs are the node's input ports.
Exporting, loading (permissively or strictly) and simulating gives the same
outputs; a formula outside the grammar is refused by both loaders, naming the
node and then the syntax and its column, with nothing evaluated.
"""

from __future__ import annotations

import builtins
import copy
import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

_FORMULA = "(3 if b > 0.5 else 1) if a > 0.5 else (2 if b > 0.5 else 0) + k * sin(a)"


def _diagram():
    b = DiagramBuilder()
    a = b.add(library.Pulse(amplitude=1.0, period=2.0, pulse_width=0.5, name="a"))
    c = b.add(library.Pulse(amplitude=1.0, period=4.0, pulse_width=0.5, name="b"))
    code = b.add(
        library.Expression(_FORMULA, input_names=("a", "b"), parameters={"k": 0.25}, name="code")
    )
    b.connect(a.output_ports[0], code.input_ports[0])
    b.connect(c.output_ports[0], code.input_ports[1])
    return b.build(name="root"), code


def _document():
    diagram, _ = _diagram()
    model, _ = convert(diagram)
    return json.loads(json.dumps(model.to_dict()))


def _node(document, name="code"):
    return next(n for n in document["diagram"]["nodes"] if n["name"] == name)


def _outputs(diagram):
    code = next(node for node in diagram.nodes if node.name == "code")
    options = SimulatorOptions(max_major_step_length=0.5)
    results = simulate(
        diagram, diagram.create_context(), (0.0, 4.0), options=options,
        recorded_signals={"y": code.output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["y"])


def test_the_node_holds_the_formula_its_parameters_and_its_inputs():
    node = _node(_document())
    assert node["type"] == "core.Expression"
    assert node["parameters"]["expression"] == {"value": _FORMULA, "is_string": True}
    assert float(node["parameters"]["k"]["value"]) == 0.25
    assert [p["name"] for p in node["inputs"]] == ["a", "b"]
    assert [p["name"] for p in node["outputs"]] == ["out_0"]


@pytest.mark.parametrize("load", [load_model, load_model_strict], ids=["permissive", "strict"])
def test_a_loaded_expression_simulates_as_the_one_exported(load):
    original, _ = _diagram()
    loaded = load(_document()).diagram
    t0, y0 = _outputs(original)
    t1, y1 = _outputs(loaded)
    np.testing.assert_array_equal(t0, t1)
    np.testing.assert_array_equal(y0, y1)


def test_the_strict_loader_accepts_the_kind():
    assert "core.Expression" in block_interface.STRICT_KINDS


_REFUSED = {
    "a + np.pi": ("column 5, Attribute", "an attribute access"),
    "__import__('os').system('true')": ("column 1, Attribute", "an attribute access"),
    "a + c": ("column 5, Name", "'c' is not an input or parameter"),
    "open('x')": ("column 1, Call", "a call to 'open' is not allowed"),
}


@pytest.mark.parametrize("load", [load_model, load_model_strict], ids=["permissive", "strict"])
@pytest.mark.parametrize("text", sorted(_REFUSED))
def test_a_formula_outside_the_grammar_is_refused_naming_the_node_and_column(text, load, monkeypatch):
    where, says = _REFUSED[text]
    document = _document()
    _node(document)["parameters"]["expression"] = {"value": text, "is_string": True}
    calls = []
    for name in ("eval", "exec"):
        real = getattr(builtins, name)

        def recording(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(builtins, name, recording)
    expected = StrictLoadError if load is load_model_strict else BlockParameterError
    with pytest.raises(expected) as exc:
        load(copy.deepcopy(document))
    monkeypatch.undo()
    message = str(exc.value)
    assert "block 'root.code' (core.Expression)" in message or "block 'code' (core.Expression)" in message, message
    assert where in message and says in message, message
    assert exc.value.parameter_name == "expression"
    if load is load_model_strict:
        assert calls == []


def test_a_parameter_that_is_not_a_number_is_refused_by_the_strict_loader():
    document = _document()
    _node(document)["parameters"]["k"] = {"value": "fast", "is_string": True}
    with pytest.raises(StrictLoadError, match="the parameter 'k' is a number"):
        load_model_strict(document)
