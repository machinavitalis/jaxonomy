# SPDX-License-Identifier: MIT

"""An exported FMU's modelDescription carries its ports' units.

Each input and output variable whose port declares a unit (on the diagram's
port or the block port it exports) has ``unit`` on its ``Real``, and the
unit is defined in ``UnitDefinitions``, which FMI 2.0 places after
``CoSimulation`` and before ``ModelVariables``. A port with no unit has no
``unit`` attribute, and a model with none has no ``UnitDefinitions``.
"""

import xml.etree.ElementTree as ET

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.units import parse_unit
from jaxonomy.library.fmu_export import model_description_xml

pytestmark = pytest.mark.minimal


def _plant(with_units=True):
    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Gain(2.0, name="g"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(g.output_ports[0], x.input_ports[0])
    if with_units:
        g.input_ports[0].units = parse_unit("A")
        g.output_ports[0].units = parse_unit("V")
    b.export_input(g.input_ports[0], "i")
    b.export_output(g.output_ports[0], "v")
    b.export_output(x.output_ports[0], "q")
    return b.build(name="plant")


def _variables(root):
    return {sv.get("name"): sv.find("Real") for sv in root.iter("ScalarVariable")}


def test_port_units_are_written_and_defined():
    root = ET.fromstring(model_description_xml(_plant(), model_name="plant"))
    reals = _variables(root)
    assert reals["i"].get("unit") == "A" and reals["v"].get("unit") == "V"
    assert reals["q"].get("unit") is None
    order = [child.tag for child in root]
    assert order.index("CoSimulation") < order.index("UnitDefinitions") < order.index("ModelVariables")
    assert sorted(u.get("name") for u in root.find("UnitDefinitions")) == ["A", "V"]


def test_a_model_without_units_has_no_unit_definitions():
    root = ET.fromstring(model_description_xml(_plant(with_units=False), model_name="plant"))
    assert root.find("UnitDefinitions") is None
    assert all(r.get("unit") is None for r in _variables(root).values())
