# SPDX-License-Identifier: MIT

"""``wind_shear``, ``WindShear`` and ``dryden_low_altitude``."""

import json

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.framework.units import parse_unit
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal

KNOT = 1852.0 / 3600.0  # m/s

# ---------------------------------------------------------------------------
# Shear profiles. 10 m/s at 10 m, the wind from the west (blowing east).
# ---------------------------------------------------------------------------

WEST = 1.5 * np.pi
# power law with exponent 1/7: 10 (h / 10)**(1/7)
POWER = {1.0: 7.196857, 10.0: 10.0, 80.0: 13.459002, 300.0: 16.256136}
# logarithmic law with z0 = 0.03 m: 10 ln(h / 0.03) / ln(10 / 0.03)
LOG = {0.5: 4.843074, 10.0: 10.0, 80.0: 13.579601, 300.0: 15.854904}


@pytest.mark.parametrize("law, table", [("power", POWER), ("log", LOG)])
def test_shear_law_values(law, table):
    for height, speed in table.items():
        wind = lib.wind_shear(height, 10.0, from_direction=WEST, law=law)
        np.testing.assert_allclose(wind, [speed, 0.0, 0.0], rtol=2e-7, atol=1e-12)


def test_the_direction_is_the_bearing_the_wind_blows_from():
    # east-north-up: a northerly blows south, an easterly blows west
    for bearing, expected in (
        (0.0, [0.0, -5.0, 0.0]),
        (0.5 * np.pi, [-5.0, 0.0, 0.0]),
        (np.pi, [0.0, 5.0, 0.0]),
        (0.25 * np.pi, [-5.0 / np.sqrt(2), -5.0 / np.sqrt(2), 0.0]),
    ):
        wind = lib.wind_shear(10.0, 5.0, from_direction=bearing)
        np.testing.assert_allclose(wind, expected, atol=1e-12)


@pytest.mark.parametrize("law", ["power", "log"])
def test_zero_at_and_below_the_ground_with_finite_gradients(law):
    heights = [-50.0, -1e-9, 0.0]
    if law == "log":
        heights += [0.01, 0.03]  # up to the roughness length

    def east(height, speed, z_ref, bearing, exponent, z0):
        return lib.wind_shear(height, speed, z_ref, bearing, law, exponent, z0)[0]

    gradient = jax.grad(east, argnums=tuple(range(6)))
    for height in heights:
        args = (height, 10.0, 10.0, WEST, 1.0 / 7.0, 0.03)
        assert float(east(*args)) == 0.0, height
        np.testing.assert_array_equal(np.asarray(gradient(*args)), np.zeros(6))
    # just above the range the value is small and the gradient finite
    above = (1e-9 if law == "power" else 0.031, 10.0, 10.0, WEST, 1.0 / 7.0, 0.03)
    assert 0.0 < float(east(*above)) < 1.0
    assert np.all(np.isfinite(np.asarray(gradient(*above))))


def test_shear_gradient_with_height():
    slope = jax.grad(lambda h, law: lib.wind_shear(h, 10.0, from_direction=WEST, law=law)[0])
    assert float(slope(80.0, "power")) == pytest.approx(13.459002 / (7 * 80.0), rel=1e-6)
    assert float(slope(80.0, "log")) == pytest.approx(
        10.0 / (80.0 * np.log(10.0 / 0.03)), rel=1e-12
    )


@pytest.mark.parametrize("law", ["power", "log"])
def test_shear_jit_and_vmap_match_a_loop(law):
    heights = jnp.array([-1.0, 0.0, 0.5, 10.0, 80.0])
    batched = jax.jit(
        jax.vmap(lambda h: lib.wind_shear(h, 10.0, from_direction=1.0, law=law))
    )(heights)
    loop = [lib.wind_shear(float(h), 10.0, from_direction=1.0, law=law) for h in heights]
    np.testing.assert_allclose(batched, np.stack(loop), rtol=1e-14)
    np.testing.assert_allclose(
        lib.wind_shear(heights, 10.0, from_direction=1.0, law=law), batched, rtol=1e-14
    )


@pytest.mark.parametrize("law", ["power", "log"])
def test_the_block_outputs_the_function_values(law):
    builder = jaxonomy.DiagramBuilder()
    source = builder.add(lib.Constant(80.0, name="height"))
    block = builder.add(
        lib.WindShear(10.0, from_direction=WEST, law=law, name="wind")
    )
    builder.connect(source.output_ports[0], block.input_ports[0])
    context = builder.build().create_context()
    table = POWER if law == "power" else LOG
    np.testing.assert_allclose(
        block.output_ports[0].eval(context), [table[80.0], 0.0, 0.0], rtol=2e-7, atol=1e-12
    )


def test_the_block_states_its_units():
    block = lib.WindShear(10.0)
    assert block.input_ports[0].units == parse_unit("m")
    assert block.output_ports[0].units == parse_unit("m/s")
    for name, unit in (
        ("reference_speed", "m/s"),
        ("reference_height", "m"),
        ("from_direction", "rad"),
        ("roughness_length", "m"),
    ):
        assert block.dynamic_parameters[name].units == parse_unit(unit), name


@pytest.mark.parametrize(
    "kwargs",
    [
        {"law": "linear"},
        {"law": "log", "roughness_length": 0.0},
        {"law": "log", "roughness_length": 12.0},
        {"reference_height": 0.0},
    ],
)
def test_the_block_refuses_a_profile_it_cannot_evaluate(kwargs):
    with pytest.raises(BlockParameterError):
        lib.WindShear(10.0, **kwargs)


# ---------------------------------------------------------------------------
# Low-altitude turbulence. With h in feet and W20 the wind at 20 ft:
#   L_w = h,  L_u = L_v = h / (0.177 + 0.000823 h)^1.2
#   sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4
# ---------------------------------------------------------------------------

# height (m): L_u (m), sigma_u / sigma_w, evaluated from the formulas above
HANDBOOK = {
    3.048: (23.0548, 1.96298),  # 10 ft
    6.096: (43.7659, 1.92914),  # 20 ft
    30.48: (153.9756, 1.71585),  # 100 ft
    152.4: (287.9315, 1.23624),  # 500 ft
    304.8: (304.8, 1.0),  # 1000 ft: isotropic
}


@pytest.mark.parametrize("height", sorted(HANDBOOK))
def test_low_altitude_parameters_at_stated_heights(height):
    length_u, ratio = HANDBOOK[height]
    wind = 30.0 * KNOT  # moderate turbulence
    p = lib.dryden_low_altitude(height, wind)
    assert float(p["length_w"]) == pytest.approx(height, rel=1e-12)
    assert float(p["length_u"]) == pytest.approx(length_u, rel=1e-5)
    assert float(p["length_v"]) == float(p["length_u"])
    assert float(p["sigma_w"]) == pytest.approx(0.1 * wind, rel=1e-12)
    assert float(p["sigma_u"] / p["sigma_w"]) == pytest.approx(ratio, rel=1e-5)
    assert float(p["sigma_v"]) == float(p["sigma_u"])


def test_low_altitude_parameters_hold_their_end_values_outside_the_range():
    for outside, end in ((-5.0, 3.048), (0.0, 3.048), (1000.0, 304.8)):
        a = lib.dryden_low_altitude(outside, 8.0)
        b = lib.dryden_low_altitude(end, 8.0)
        for name in b:
            assert float(a[name]) == float(b[name]), name
        slopes = jax.grad(lambda h: sum(lib.dryden_low_altitude(h, 8.0).values()))
        assert float(slopes(outside)) == 0.0


def test_low_altitude_lengths_suit_the_blocks_spectra():
    """MIL-HDBK-1797 states the same turbulence with 2 L_w = h and L_u = 2 L_v
    and spectra in 2 L; the block's spectra (MIL-F-8785C) take the lengths
    returned here."""
    height_ft, airspeed = 200.0, 30.0
    p = lib.dryden_low_altitude(height_ft * 0.3048, 10.0)
    l_u_1797 = 0.3048 * height_ft / (0.177 + 0.000823 * height_ft) ** 1.2
    lengths_1797 = {"v": l_u_1797 / 2.0, "w": 0.3048 * height_ft / 2.0}
    omega = np.geomspace(1e-2, 1e2, 41)
    for component, length_1797 in lengths_1797.items():
        a = length_1797 * omega / airspeed
        handbook_1797 = (
            2 * length_1797 / (np.pi * airspeed) * (1 + 12 * a**2) / (1 + 4 * a**2) ** 2
        )
        b = float(p[f"length_{component}"]) * omega / airspeed
        block = (
            float(p[f"length_{component}"])
            / (np.pi * airspeed)
            * (1 + 3 * b**2)
            / (1 + b**2) ** 2
        )
        np.testing.assert_allclose(block, handbook_1797, rtol=1e-12)


def test_low_altitude_parameters_jit_and_vmap():
    heights = jnp.array([1.0, 10.0, 100.0, 400.0])
    batched = jax.jit(jax.vmap(lambda h: lib.dryden_low_altitude(h, 8.0)))(heights)
    for i, height in enumerate(heights):
        one = lib.dryden_low_altitude(float(height), 8.0)
        for name in one:
            assert float(batched[name][i]) == pytest.approx(float(one[name]), rel=1e-14)


SAMPLE_TIME, SAMPLES, AIRSPEED = 2.0, 100_000, 30.0  # 55 h of turbulence


def _turbulence(parameters, seed):
    gusts = lib.DrydenTurbulence(
        SAMPLE_TIME, airspeed=AIRSPEED, seed=seed, name="gusts", **parameters
    )
    builder = jaxonomy.DiagramBuilder()
    builder.add(gusts)
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, (SAMPLES - 1) * SAMPLE_TIME),
        options=SimulatorOptions(
            max_major_steps=SAMPLES + 10, buffer_length=SAMPLES + 10
        ),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=SAMPLE_TIME
        ),
        recorded_signals={"v": gusts.output_ports[0]},
    )
    return np.asarray(results.outputs["v"])


def test_a_turbulence_block_built_from_the_parameters():
    p = lib.dryden_low_altitude(30.48, 30.0 * KNOT)
    v = _turbulence(p, seed=11)
    assert v.shape == (SAMPLES, 3)
    # the variance of each component is sigma^2, to 5 %
    sigma = np.array([float(p[f"sigma_{c}"]) for c in "uvw"])
    np.testing.assert_allclose(v.var(axis=0) / sigma**2, 1.0, atol=0.05)
    # and the lengths set the correlation: one sample apart it is exp(-a) for
    # u and (1 - a / 2) exp(-a) for v and w, a = V T / L
    a = AIRSPEED * SAMPLE_TIME / np.array([float(p[f"length_{c}"]) for c in "uvw"])
    expected = np.exp(-a) * np.array([1.0, 1.0 - a[1] / 2, 1.0 - a[2] / 2])
    measured = [np.corrcoef(v[:-1, i], v[1:, i])[0, 1] for i in range(3)]
    np.testing.assert_allclose(measured, expected, atol=0.02)
    np.testing.assert_array_equal(v, _turbulence(p, seed=11))


def test_the_block_saves_with_its_units_and_loads_strictly():
    pytest.importorskip("pint")  # units are spelled by name only with pint
    builder = jaxonomy.DiagramBuilder()
    source = builder.add(lib.Constant(25.0, name="height"))
    block = builder.add(
        lib.WindShear(
            7.5, reference_height=6.096, from_direction=2.5, law="log",
            roughness_length=0.05, name="wind",
        )
    )
    builder.connect(source.output_ports[0], block.input_ports[0])
    diagram = builder.build()
    document = json.loads(json.dumps(convert(diagram)[0].to_dict()))
    node = {n["name"]: n for n in document["diagram"]["nodes"]}["wind"]
    assert node["type"] == "core.WindShear"
    assert [port["units"] for port in node["inputs"]] == ["m"]
    assert [port["units"] for port in node["outputs"]] == ["m/s"]
    units = {name: p.get("units") for name, p in node["parameters"].items()}
    assert units == {
        "law": None, "reference_speed": "m/s", "reference_height": "m",
        "from_direction": "rad", "exponent": None, "roughness_length": "m",
    }

    loaded = load_model_strict(document)
    np.testing.assert_array_equal(
        loaded.diagram["wind"].output_ports[0].eval(loaded.diagram.create_context()),
        block.output_ports[0].eval(diagram.create_context()),
    )


def test_list_blocks_names_the_kind():
    pytest.importorskip("mcp")
    from jaxonomy.mcp.tools.model_tools import list_blocks

    listed = {entry["kind"]: entry for entry in json.loads(list_blocks())["blocks"]}
    assert listed["core.WindShear"]["doc"].startswith("Steady wind")


def test_the_parameters_save_in_a_turbulence_block_document():
    p = lib.dryden_low_altitude(30.48, 15.0)
    builder = jaxonomy.DiagramBuilder()
    builder.add(lib.DrydenTurbulence(0.1, airspeed=20.0, seed=3, name="gusts", **p))
    document = json.loads(json.dumps(convert(builder.build())[0].to_dict()))
    again = load_model_strict(document).diagram["gusts"]
    for name, value in p.items():
        assert float(again.dynamic_parameters[name].get()) == float(value), name
