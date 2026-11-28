# SPDX-License-Identifier: MIT

"""A model document carries its ports' and parameters' units both ways.

A port declared with a unit, and a parameter given one, are written into
the document (``units`` beside the port's name and the parameter's value)
and read back by both loaders, so an imported model's ports have the units
they were drawn with. A document whose model declares no unit is written as
before, byte for byte.
"""

import json
import xml.etree.ElementTree as ET

import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework import LeafSystem
from jaxonomy.framework.parameter import Parameter
from jaxonomy.framework.units import parse_unit
from jaxonomy.library.fmu_export import model_description_xml

pytestmark = pytest.mark.minimal

LOADERS = pytest.mark.parametrize(
    "loader", [load_model, load_model_strict], ids=["permissive", "strict"]
)


def _model(with_units=True):
    b = jaxonomy.DiagramBuilder()
    k = Parameter(2.0, units="V/A") if with_units else 2.0
    src = b.add(library.Constant(1.0, name="current"))
    gain = b.add(library.Gain(k, name="r"))
    x = b.add(library.Integrator(0.0, name="x"))
    b.connect(src.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], x.input_ports[0])
    if with_units:
        gain.input_ports[0].units = parse_unit("A")
        gain.output_ports[0].units = parse_unit("V")
    return b.build(name="root")


def _dumps(diagram):
    return json.dumps(convert(diagram)[0].to_dict())


@LOADERS
def test_port_and_parameter_units_round_trip(loader):
    pytest.importorskip("pint")  # a unit's canonical name comes from pint
    doc = _dumps(_model())
    node = next(n for n in json.loads(doc)["diagram"]["nodes"] if n["name"] == "r")
    assert node["inputs"][0]["units"] == "A" and node["outputs"][0]["units"] == "V"
    # written by its canonical name, which parse_unit reads back
    assert node["parameters"]["gain"]["units"] == parse_unit("V/A").name
    loaded = loader(json.loads(doc)).diagram
    gain = loaded["r"]
    assert gain.input_ports[0].units == parse_unit("A")
    assert gain.output_ports[0].units == parse_unit("V")
    assert gain.dynamic_parameters["gain"].units == parse_unit("V/A")
    assert _dumps(loaded) == doc


def test_a_model_without_units_is_written_without_them():
    doc = json.loads(_dumps(_model(with_units=False)))
    for node in doc["diagram"]["nodes"]:
        assert all("units" not in p for p in node["inputs"] + node["outputs"])
        assert all("units" not in p for p in node["parameters"].values())


def _group(with_units=True):
    """A group drawn with an Inport and an Outport, each with the unit of
    the signal it carries."""
    inner = jaxonomy.DiagramBuilder()
    force = inner.add(library.IOPort(name="force"))
    k = inner.add(library.Gain(0.5, name="k"))
    position = inner.add(library.IOPort(name="position"))
    inner.connect(force.output_ports[0], k.input_ports[0])
    inner.connect(k.output_ports[0], position.input_ports[0])
    if with_units:
        force.output_ports[0].units = parse_unit("N")
        position.input_ports[0].units = parse_unit("m")
    inner.export_input(force.input_ports[0], "force")
    inner.export_output(position.output_ports[0], "position")
    outer = jaxonomy.DiagramBuilder()
    outer.add(inner.build(name="plant"))
    return outer.build(name="root")


def _port_nodes(doc):
    group = next(iter(doc["submodels"]["diagrams"].values()))
    return {n["name"]: n for n in group["nodes"] if n["type"] in ("core.Inport", "core.Outport")}


@LOADERS
def test_a_groups_inport_and_outport_carry_their_units(loader):
    doc = _dumps(_group())
    nodes = _port_nodes(json.loads(doc))
    # on the one port each node shows: the Inport's output, the Outport's input
    assert nodes["force"]["outputs"][0]["units"] == "N"
    assert nodes["position"]["inputs"][0]["units"] == "m"
    plant = loader(json.loads(doc)).diagram["plant"]
    # an Inport or Outport is the identity: its unit is on both its ports,
    # so the group's exported ports carry it
    for name, unit in (("force", "N"), ("position", "m")):
        io = plant[name]
        assert io.input_ports[0].units == parse_unit(unit) == io.output_ports[0].units
    xml = ET.fromstring(model_description_xml(plant, model_name="plant"))
    reals = {sv.get("name"): sv.find("Real") for sv in xml.iter("ScalarVariable")}
    assert reals["force"].get("unit") == "N" and reals["position"].get("unit") == "m"
    assert _dumps(loader(json.loads(doc)).diagram) == doc


def test_a_group_without_units_is_written_without_them():
    for node in _port_nodes(json.loads(_dumps(_group(with_units=False)))).values():
        assert all("units" not in p for p in node["inputs"] + node["outputs"])
