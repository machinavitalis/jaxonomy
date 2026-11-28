# SPDX-License-Identifier: MIT
"""An imported FMU's ports carry the units its variables declare.

``ModelicaFMU`` and ``ModelicaFMUME`` read each input and output variable's
``unit`` (on the variable, or on its declared type) onto its port, in FMI's
spelling (the Modelica grammar: ``N.m``, ``kg.m2``, ``m/s2``, ``s-1``), so a
connection to a port of another unit is refused at build time, as between
any two blocks. A dimensionless ``1``, or no unit, leaves the port without
one; a unit the engine cannot read is named in one warning.

The FMU here is written by the test (C sources, compiled for this host on
load); nothing is downloaded.
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

fmpy = pytest.importorskip("fmpy")

import jaxonomy  # noqa: E402
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.framework.units import parse_unit, UnitMismatchError  # noqa: E402
from jaxonomy.library.fmu_import import fmi_unit  # noqa: E402

from .test_fmu_import_host_binary import _LAG_C, _LAG_XML  # noqa: E402

requires_cc = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="no C compiler (cc) on this host to build an FMU from its sources",
)


@pytest.mark.parametrize(
    "text, spelled",
    [
        ("A", "A"), ("N.m", "N*m"), ("kg.m2", "kg*m**2"), ("m/s2", "m/s**2"),
        ("s-1", "s**-1"), ("W/(m2.K)", "W/(m**2*K)"), ("Ohm", "ohm"),
    ],
)
def test_an_fmi_unit_is_read_in_the_modelica_grammar(text, spelled):
    if "(" in spelled:  # the curated parser has no parentheses; pint does
        pytest.importorskip("pint")
    assert fmi_unit(text) == parse_unit(spelled)


@pytest.mark.parametrize("text", [None, "", "1"])
def test_no_unit_or_a_dimensionless_one_leaves_the_port_without_one(text):
    assert fmi_unit(text) is None


def _lag_fmu_with_units(path: Path, y_unit: str, u_unit: str) -> Path:
    xml = _LAG_XML
    for var, unit in (("y", y_unit), ("u", u_unit)):
        xml = re.sub(
            rf'(<ScalarVariable name="{var}"[^>]*>\s*<Real start="0")/>',
            rf'\1 unit="{unit}"/>', xml,
        )
    assert f'unit="{y_unit}"' in xml and f'unit="{u_unit}"' in xml
    # FMI 2.0 defines each unit used, after CoSimulation, before ModelVariables.
    defined = "".join(f'<Unit name="{u}"/>' for u in sorted({y_unit, u_unit}))
    xml = xml.replace("  <ModelVariables>", f"  <UnitDefinitions>{defined}</UnitDefinitions>\n  <ModelVariables>", 1)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("modelDescription.xml", xml)
        zf.writestr("sources/lag.c", _LAG_C)
    return path


def _port(ports, name):
    return next(p for p in ports if p.name == name)


@pytest.fixture
def fmu_cache(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "fmu-cache"
    monkeypatch.setenv("JAXONOMY_FMU_CACHE_DIR", str(cache))
    return cache


@requires_cc
def test_an_imported_fmus_ports_carry_its_units(tmp_path, fmu_cache):
    fmu = _lag_fmu_with_units(tmp_path / "FirstOrderLag.fmu", "V", "A")
    block = lib.ModelicaFMU(str(fmu), 0.1, name="lag")
    assert _port(block.input_ports, "u").units == parse_unit("A")
    assert _port(block.output_ports, "y").units == parse_unit("V")

    # A source of another unit is refused where it is connected.
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="src"))
    src.output_ports[0].units = parse_unit("s")
    lag = b.add(block)
    with pytest.raises(UnitMismatchError):
        b.connect(src.output_ports[0], lag.input_ports[0])


@requires_cc
def test_a_unit_the_engine_cannot_read_is_named_once(tmp_path, fmu_cache):
    fmu = _lag_fmu_with_units(tmp_path / "FirstOrderLag.fmu", "frob", "A")
    with pytest.warns(UserWarning, match=r"'lag'.*'y'.*'frob'"):
        block = lib.ModelicaFMU(str(fmu), 0.1, name="lag")
    assert _port(block.output_ports, "y").units is None
    assert _port(block.input_ports, "u").units == parse_unit("A")


def test_the_units_jaxonomy_exports_read_back(tmp_path):
    from jaxonomy.library.fmu_export import model_description_xml
    from jaxonomy.library.fmu_import import _fmi_port_units

    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Gain(2.0, name="g"))
    g.input_ports[0].units = parse_unit("A")
    g.output_ports[0].units = parse_unit("N*m")
    b.export_input(g.input_ports[0], "i")
    b.export_output(g.output_ports[0], "tau")
    plant = b.build(name="plant")
    path = tmp_path / "md.xml"
    path.write_text(model_description_xml(plant, model_name="plant"))
    description = fmpy.read_model_description(str(path))
    units = _fmi_port_units("plant", description.modelVariables)
    assert units["i"] == parse_unit("A")
    assert units["tau"] == parse_unit("N*m")
