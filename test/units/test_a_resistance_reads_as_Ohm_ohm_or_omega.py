# SPDX-License-Identifier: MIT

"""A resistance is one unit however it is spelled: ``Ω``, ``ohm`` or ``Ohm``.

``Ohm`` is the spelling of Modelica, FMI and many tools' unit vocabularies,
so a model document or a parameter that names it must read it as the
engine's ``Ω``, alone and inside a compound (``V/Ohm``), with ``pint``
installed or not. The text is parsed by the unit grammar, never evaluated.
"""

import builtins
import json

import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.parameter import Parameter
from jaxonomy.framework.units import ampere, ohm, parse_unit, volt
from jaxonomy.library.fmu_import import fmi_unit

pytestmark = pytest.mark.minimal

SPELLINGS = ["Ω", "ohm", "Ohm"]


@pytest.fixture(params=["pint", "builtin"])
def backend(request, monkeypatch):
    """Parse with pint where it is installed, and with the built-in parser."""
    if request.param == "pint":
        pytest.importorskip("pint")
    else:
        real_import = builtins.__import__

        def no_pint(name, *args, **kwargs):
            if name == "pint" or name.startswith("pint."):
                raise ImportError("pint hidden for this test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_pint)
    return request.param


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_each_spelling_parses_to_the_engines_ohm(backend, spelling):
    assert parse_unit(spelling) == ohm
    assert parse_unit(f"V/{spelling}") == ampere
    assert parse_unit(f"{spelling}*A") == volt
    assert parse_unit(f"{spelling}**2").dims == tuple(2 * d for d in ohm.dims)


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_parameter_in_Ohm_carries_the_engines_ohm(backend, spelling):
    assert Parameter(1e3, units=spelling).units == ohm


@pytest.mark.parametrize("loader", [load_model, load_model_strict], ids=["permissive", "strict"])
def test_a_model_document_in_Ohm_loads_with_its_resistance(backend, loader):
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(0.002, name="current"))
    r = b.add(library.Gain(Parameter(1e3, units="Ω"), name="r"))
    b.connect(src.output_ports[0], r.input_ports[0])
    r.input_ports[0].units = ampere
    r.output_ports[0].units = volt
    doc = json.loads(json.dumps(convert(b.build(name="root"))[0].to_dict()))
    node = next(n for n in doc["diagram"]["nodes"] if n["name"] == "r")
    # a document written by another tool, which spells the resistance Ohm
    node["parameters"]["gain"]["units"] = "Ohm"
    node["outputs"][0]["units"] = "Ohm*A"
    loaded = loader(doc).diagram["r"]
    assert loaded.dynamic_parameters["gain"].units == ohm
    assert loaded.output_ports[0].units == volt


def test_an_fmu_variable_in_Ohm_reads_as_the_engines_ohm(backend):
    assert fmi_unit("Ohm") == ohm
    assert fmi_unit("V/Ohm") == ampere
