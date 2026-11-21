# SPDX-License-Identifier: MIT

"""A model document can carry each port's dtype and shape.

``convert(diagram, port_types=True)`` evaluates every port at the model's
start and writes its value's dtype and shape beside its name (``dtype``,
``shape``), inside groups too, so a tool that reads the document knows a
vector signal from a scalar without running the model. Both loaders read
such a document, and it exports to itself. Without the option a document is
written as before, byte for byte.
"""

import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal

LOADERS = pytest.mark.parametrize(
    "loader", [load_model, load_model_strict], ids=["permissive", "strict"]
)


def _model():
    cell = DiagramBuilder()
    gain = cell.add(library.Gain(gain=3.0, name="gain"))
    cell.export_input(gain.input_ports[0], "force")
    cell.export_output(gain.output_ports[0], "scaled")
    cell = cell.build(name="cell")

    b = DiagramBuilder()
    src = b.add(library.Constant(np.array([1.0, 2.0, 3.0]), name="source"))
    group = b.add(cell)
    x = b.add(library.Integrator(np.zeros(3), name="x"))
    limit = b.add(library.Constant(0.5, name="limit"))
    above = b.add(library.Comparator(operator=">", name="above"))
    b.connect(src.output_ports[0], group.input_ports[0])
    b.connect(group.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], above.input_ports[0])
    b.connect(limit.output_ports[0], above.input_ports[1])
    return b.build(name="root")


def _nodes(doc):
    nodes = {n["name"]: n for n in doc["diagram"]["nodes"]}
    for sub in (doc.get("submodels") or {}).get("diagrams", {}).values():
        nodes.update({n["name"]: n for n in sub["nodes"]})
    return nodes


def _dumps(diagram, **kw):
    return json.dumps(convert(diagram, **kw)[0].to_dict())


def test_each_port_carries_its_dtype_and_shape():
    diagram = _model()
    nodes = _nodes(json.loads(_dumps(diagram, port_types=True)))
    vector = {"dtype": "float64", "shape": [3]}
    for name, side in [("source", "outputs"), ("cell", "inputs"), ("cell", "outputs"),
                       ("x", "inputs"), ("x", "outputs"), ("gain", "inputs"), ("gain", "outputs")]:
        port = nodes[name][side][0]
        assert {k: port.get(k) for k in vector} == vector, (name, side, port)
    above = nodes["above"]["outputs"][0]
    assert (above["dtype"], above["shape"]) == ("bool", [3])
    limit = nodes["limit"]["outputs"][0]
    assert (limit["dtype"], limit["shape"]) == ("float64", [])


def test_a_document_is_written_without_them_by_default():
    diagram = _model()
    for node in _nodes(json.loads(_dumps(diagram))).values():
        for port in node["inputs"] + node["outputs"]:
            assert "dtype" not in port and "shape" not in port


@LOADERS
def test_a_document_with_port_types_loads_and_exports_to_itself(loader):
    diagram = _model()
    doc = _dumps(diagram, port_types=True)
    loaded = loader(json.loads(doc)).diagram
    assert _dumps(loaded, port_types=True) == doc
    assert _dumps(loaded) == _dumps(diagram)
