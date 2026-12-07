# SPDX-License-Identifier: MIT

"""``isa_atmosphere`` and ``StandardAtmosphere`` against the tabulated
standard atmosphere."""

import json

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.units import parse_unit

pytestmark = pytest.mark.minimal

R_EARTH = 6356766.0  # m, the radius that defines geopotential altitude
G0 = 9.80665  # m/s^2
# The geometric altitude of the 11 km geopotential tropopause.
Z_TROPOPAUSE = R_EARTH * 11000.0 / (R_EARTH - 11000.0)

# U.S. Standard Atmosphere, 1976, metric tables by geometric altitude:
# altitude (m): temperature (K), pressure (Pa), density (kg/m^3), speed of
# sound (m/s), to the figures the tables print.
TABLE = {
    0.0: (288.15, 101325.0, 1.2250, 340.29),
    1000.0: (281.651, 89876.0, 1.1117, 336.43),
    5000.0: (255.676, 54048.0, 0.73643, 320.55),
    11000.0: (216.774, 22699.0, 0.36480, 295.15),
    20000.0: (216.650, 5529.3, 0.088910, 295.07),
}


def _half_a_unit_of_the_fourth_figure(x):
    return 0.5 * 10.0 ** (np.floor(np.log10(abs(x))) - 3)


@pytest.mark.parametrize("altitude", sorted(TABLE))
def test_matches_the_tabulated_values_to_four_figures(altitude):
    air = lib.isa_atmosphere(altitude)
    for name, value, expected in zip(air._fields, air, TABLE[altitude]):
        tolerance = _half_a_unit_of_the_fourth_figure(expected)
        assert abs(float(value) - expected) <= tolerance, (name, float(value))


def test_the_layer_bases_are_the_standards():
    # By geopotential altitude the standard gives 216.65 K and 22 632.1 Pa at
    # 11 km, and 216.65 K and 5474.89 Pa at 20 km.
    for h, pressure in ((11000.0, 22632.1), (20000.0, 5474.89)):
        z = R_EARTH * h / (R_EARTH - h)
        assert float(lib.isa_temperature(z)) == pytest.approx(216.65, abs=1e-9)
        # (the tables' gas constant differs from ISO 2533's in the 7th figure)
        assert float(lib.isa_pressure(z)) == pytest.approx(pressure, rel=1e-5)


def test_the_named_functions_are_the_fields():
    z = jnp.linspace(-1000.0, 20000.0, 8)
    air = lib.isa_atmosphere(z, delta_temperature=-7.0)
    np.testing.assert_array_equal(lib.isa_temperature(z, -7.0), air.temperature)
    np.testing.assert_array_equal(lib.isa_pressure(z), air.pressure)
    np.testing.assert_array_equal(lib.isa_density(z, -7.0), air.density)
    np.testing.assert_array_equal(lib.isa_speed_of_sound(z, -7.0), air.speed_of_sound)


def test_a_temperature_offset_keeps_the_pressure():
    standard, hot = lib.isa_atmosphere(3000.0), lib.isa_atmosphere(3000.0, 15.0)
    assert float(hot.temperature) == pytest.approx(float(standard.temperature) + 15.0)
    assert float(hot.pressure) == float(standard.pressure)
    assert float(hot.density) == pytest.approx(
        float(standard.density * standard.temperature / hot.temperature), rel=1e-12
    )
    assert float(hot.speed_of_sound) == pytest.approx(
        float(np.sqrt(1.4 * 287.05287 * hot.temperature)), rel=1e-12
    )


def test_gradients_are_finite_and_in_hydrostatic_balance():
    altitudes = [
        -2000.0, -1.0, 0.0, 5000.0,
        Z_TROPOPAUSE - 1.0, Z_TROPOPAUSE, Z_TROPOPAUSE + 1.0,
        15000.0, 20000.0, 30000.0,
    ]
    for z in altitudes:
        for f in (
            lib.isa_temperature,
            lib.isa_pressure,
            lib.isa_density,
            lib.isa_speed_of_sound,
        ):
            assert np.isfinite(float(jax.grad(f)(z))), (f.__name__, z)
        # dp/dz = -rho g, with gravity falling off with altitude; the standard
        # day is hydrostatic on both sides of the tropopause.
        gravity = G0 * (R_EARTH / (R_EARTH + z)) ** 2
        assert float(jax.grad(lib.isa_pressure)(z)) == pytest.approx(
            -float(lib.isa_density(z)) * gravity, rel=1e-9
        ), z
    # away from the boundary the other gradients match central differences
    for z in (500.0, 9000.0, 15000.0):
        for f in (lib.isa_temperature, lib.isa_density, lib.isa_speed_of_sound):
            fd = (f(z + 1.0) - f(z - 1.0)) / 2.0
            assert float(jax.grad(f)(z)) == pytest.approx(
                float(fd), rel=1e-6, abs=1e-9
            )


def test_jit_and_vmap_match_a_loop():
    altitudes = jnp.array(sorted(TABLE))
    batched = jax.jit(jax.vmap(lib.isa_atmosphere))(altitudes)
    for i, z in enumerate(sorted(TABLE)):
        one = lib.isa_atmosphere(z)
        for a, b in zip(batched, one):
            assert float(a[i]) == pytest.approx(float(b), rel=1e-14)


def _atmosphere_diagram(altitude, **parameters):
    builder = jaxonomy.DiagramBuilder()
    source = builder.add(lib.Constant(altitude, name="altitude"))
    air = builder.add(lib.StandardAtmosphere(name="air", **parameters))
    builder.connect(source.output_ports[0], air.input_ports[0])
    return builder.build(), air


def test_the_block_outputs_the_function_values():
    diagram, air = _atmosphere_diagram(5000.0, delta_temperature=10.0)
    context = diagram.create_context()
    expected = lib.isa_atmosphere(5000.0, 10.0)
    assert [p.name for p in air.output_ports] == list(expected._fields)
    for port, value in zip(air.output_ports, expected):
        assert float(port.eval(context)) == float(value)


def test_the_block_states_its_units():
    air = lib.StandardAtmosphere()
    assert air.input_ports[0].units == parse_unit("m")
    for port, unit in zip(air.output_ports, ("K", "Pa", "kg/m^3", "m/s")):
        assert port.units == parse_unit(unit), port.name
    assert air.dynamic_parameters["delta_temperature"].units == parse_unit("K")


def test_the_offset_is_a_dynamic_parameter():
    diagram, air = _atmosphere_diagram(0.0)
    context = diagram.create_context()

    def density(delta):
        sub = context[air.system_id].with_parameter("delta_temperature", delta)
        return air.output_ports[2].eval(context.with_subcontext(air.system_id, sub))

    slope = jax.grad(density)(0.0)
    assert float(slope) == pytest.approx(-1.2250 / 288.15, rel=1e-4)


def test_the_block_saves_with_its_units_and_loads_strictly():
    pytest.importorskip("pint")  # units are spelled by name only with pint
    diagram, air = _atmosphere_diagram(5000.0, delta_temperature=10.0)
    document = json.loads(json.dumps(convert(diagram)[0].to_dict()))
    node = {n["name"]: n for n in document["diagram"]["nodes"]}["air"]
    assert node["type"] == "core.StandardAtmosphere"
    assert [port["units"] for port in node["inputs"]] == ["m"]
    assert [port["units"] for port in node["outputs"]] == ["K", "Pa", "kg/m^3", "m/s"]
    assert node["parameters"]["delta_temperature"]["units"] == "K"

    loaded = load_model_strict(document)
    again = loaded.diagram["air"]
    context = loaded.diagram.create_context()
    original = diagram.create_context()
    for port, reloaded in zip(air.output_ports, again.output_ports):
        assert float(reloaded.eval(context)) == float(port.eval(original))


def test_list_blocks_names_the_kind():
    pytest.importorskip("mcp")
    from jaxonomy.mcp.tools.model_tools import list_blocks

    listed = {entry["kind"]: entry for entry in json.loads(list_blocks())["blocks"]}
    assert listed["core.StandardAtmosphere"]["doc"].startswith("The International")
