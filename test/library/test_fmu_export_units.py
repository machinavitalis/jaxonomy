# SPDX-License-Identifier: MIT

"""An exported FMU's modelDescription carries its ports' units.

Each input and output variable whose port declares a unit (on the diagram's
port or the block port it exports) has ``unit`` on its ``Real``, and the
unit is defined in ``UnitDefinitions``, which FMI 2.0 places after
``CoSimulation`` and before ``ModelVariables``. A port with no unit has no
``unit`` attribute, and a model with none has no ``UnitDefinitions``.
"""

import xml.etree.ElementTree as ET
from textwrap import dedent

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


def _nested_plant(with_units=True):
    """A group inside the root, its ports exported again; a Constant the
    FMU makes an input."""
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(lib.Gain(0.5, name="k"))
    x = inner.add(lib.Integrator(0.0, name="x"))
    inner.connect(g.output_ports[0], x.input_ports[0])
    if with_units:
        g.input_ports[0].units = parse_unit("A")
        x.output_ports[0].units = parse_unit("m")
    inner.export_input(g.input_ports[0], "i")
    inner.export_output(x.output_ports[0], "x")
    inner.export_output(g.output_ports[0], "v")
    outer = jaxonomy.DiagramBuilder()
    group = outer.add(inner.build(name="group"))
    outer.add(lib.Constant(2.0, units="N" if with_units else None, name="force"))
    outer.export_input(group.input_ports[0], "i")
    outer.export_output(group.output_ports[0], "x")
    outer.export_output(group.output_ports[1], "v")
    return outer.build(name="plant")


def _slave_xml(factory, tmp_path):
    pytest.importorskip("pythonfmu")
    from jaxonomy.library.fmu_slave import JaxonomyDiagramSlave

    class Plant(JaxonomyDiagramSlave):
        DIAGRAM_FACTORY = staticmethod(factory)
        DT = 0.1

    return Plant(instance_name="x", resources=str(tmp_path)).to_xml()


def test_a_built_fmus_variables_name_their_units(tmp_path):
    # the slave build_fmu packs writes the modelDescription: its inputs (an
    # exported port, a Constant) and outputs (two diagrams deep) by unit
    root = _slave_xml(_nested_plant, tmp_path)
    reals = _variables(root)
    assert {n: r.get("unit") for n, r in reals.items()} == {"i": "A", "force": "N", "x": "m", "v": None}
    order = [child.tag for child in root]
    assert order.index("CoSimulation") < order.index("UnitDefinitions") < order.index("ModelVariables")
    assert sorted(u.get("name") for u in root.find("UnitDefinitions")) == ["A", "N", "m"]


def test_a_built_fmu_without_units_has_no_unit_definitions(tmp_path):
    root = _slave_xml(lambda: _nested_plant(with_units=False), tmp_path)
    assert root.find("UnitDefinitions") is None
    assert all(r.get("unit") is None for r in _variables(root).values())


_UNITS_SLAVE = dedent(
    """
    import jaxonomy
    from jaxonomy import library as lib
    from jaxonomy.framework.units import parse_unit
    from jaxonomy.library.fmu_slave import JaxonomyDiagramSlave


    def _plant():
        b = jaxonomy.DiagramBuilder()
        force = b.add(lib.Constant(1.0, units="N", name="force"))
        k = b.add(lib.Gain(0.5, name="k"))
        b.connect(force.output_ports[0], k.input_ports[0])
        k.output_ports[0].units = parse_unit("m")
        b.export_output(k.output_ports[0], "x")
        return b.build(name="plant")


    class Plant(JaxonomyDiagramSlave):
        DIAGRAM_FACTORY = staticmethod(_plant)
        DT = 0.1
    """
).strip()


def test_a_built_fmu_with_units_is_valid_fmi(tmp_path):
    pytest.importorskip("pythonfmu")
    fmpy = pytest.importorskip("fmpy")
    from fmpy.validation import validate_fmu

    from jaxonomy.library.fmu_export import build_fmu

    script = tmp_path / "plant.py"
    script.write_text(_UNITS_SLAVE)
    fmu = str(build_fmu(script, tmp_path / "Plant.fmu"))
    assert validate_fmu(fmu) == []
    md = fmpy.read_model_description(fmu)
    assert {v.name: v.unit for v in md.modelVariables} == {"x": "m", "force": "N"}
    assert sorted(u.name for u in md.unitDefinitions) == ["N", "m"]
