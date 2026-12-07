# SPDX-License-Identifier: MIT

"""``VonKarmanTurbulence``: its spectra against MIL-F-8785C's von Karman
forms, and its samples against the covariance of the rational filters at
whatever sample time."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, signal

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.units import meter, second
from jaxonomy.library import turbulence
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

KNOT = 1852.0 / 3600.0

# MIL-F-8785C's rational filters, in s L / V: (numerator, denominator, k) of
# sqrt(k L / (pi V)) N / D, highest power first
FILTERS = (
    ([0.25, 1.0], [0.1987, 1.357, 1.0], 2.0),
    ([0.3398, 2.7478, 1.0], [0.1539, 1.9754, 2.9958, 1.0], 1.0),
    ([0.3398, 2.7478, 1.0], [0.1539, 1.9754, 2.9958, 1.0], 1.0),
)


def _filter_psd(w, component, length, airspeed):
    """One-sided PSD at unit intensity of the rational filter, per rad/s."""
    numerator, denominator, k = FILTERS[component]
    s = 1j * w * length / airspeed
    gain = np.polyval(numerator, s) / np.polyval(denominator, s)
    return k * length / (np.pi * airspeed) * np.abs(gain) ** 2


def _filter_covariance(lag, component, length, airspeed):
    """Its autocovariance at ``lag`` seconds, by quadrature of the PSD."""
    arguments = (component, length, airspeed)
    if lag == 0.0:
        return integrate.quad(_filter_psd, 0.0, np.inf, args=arguments, limit=400)[0]
    return integrate.quad(
        _filter_psd, 0.0, np.inf, args=arguments, weight="cos", wvar=lag, limit=400
    )[0]


def _record(block, t_end, sample_time=None, **kwargs):
    builder = jaxonomy.DiagramBuilder()
    builder.add(block)
    diagram = builder.build()
    if sample_time is not None:
        n = int(round(t_end / sample_time)) + 1
        kwargs["options"] = SimulatorOptions(
            max_major_steps=n + 10, buffer_length=n + 10
        )
        kwargs["results_options"] = ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=sample_time
        )
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        recorded_signals={"v": block.output_ports[0]},
        **kwargs,
    )
    return np.asarray(results.outputs["v"])


@pytest.mark.parametrize("sample_time", [0.5, 2.0])
def test_samples_have_the_filters_covariance_whatever_the_sample_time(sample_time):
    """Over 100,000 samples, with the low-altitude parameters at 100 ft."""
    airspeed, samples = 30.0, 100_000
    p = lib.dryden_low_altitude(30.48, 30.0 * KNOT)
    gusts = lib.VonKarmanTurbulence(sample_time, airspeed=airspeed, seed=11, **p)
    v = _record(gusts, (samples - 1) * sample_time, sample_time=sample_time)
    assert v.shape == (samples, 3)
    for i, name in enumerate("uvw"):
        sigma, length = float(p[f"sigma_{name}"]), float(p[f"length_{name}"])
        variance = _filter_covariance(0.0, i, length, airspeed)
        assert v[:, i].var() / (sigma**2 * variance) == pytest.approx(1.0, abs=0.03)
        for lag in (1, 3):
            expected = _filter_covariance(lag * sample_time, i, length, airspeed)
            measured = np.corrcoef(v[:-lag, i], v[lag:, i])[0, 1]
            assert measured == pytest.approx(expected / variance, abs=0.015), (name, lag)
    # the three components are independent
    assert np.abs(np.corrcoef(v.T) - np.eye(3)).max() < 0.03


def test_the_rational_filters_variance_is_a_little_under_sigma_squared():
    """The filters fall as w^-2 where von Karman's spectra fall as w^-5/3."""
    ratios = [_filter_covariance(0.0, i, 100.0, 50.0) for i in range(3)]
    assert ratios == pytest.approx([0.969, 0.962, 0.962], abs=5e-4)


# ---------------------------------------------------------------------------
# MIL-F-8785C's von Karman forms: one-sided, per rad/s, a = 1.339 L w / V
#   u:    sigma^2 (2 L / (pi V)) / (1 + a^2)^(5/6)
#   v, w: sigma^2 (L / (pi V)) (1 + (8/3) a^2) / (1 + a^2)^(11/6)
# ---------------------------------------------------------------------------

SIGMA = (1.5, 1.2, 1.0)  # m/s
LENGTH = (100.0, 100.0, 50.0)  # m
AIRSPEED = 50.0  # m/s
DT = 0.05  # s
N = 2**19  # samples: 7.3 h of turbulence
# Per band, against the von Karman form: the filters are within 5 % of it
# here, and the band averages scatter by a few percent.
PSD_TOL = 0.15


def _von_karman_psd(w, sigma, length, component):
    a2 = (1.339 * length * w / AIRSPEED) ** 2
    if component == 0:
        return sigma**2 * (2 * length / (np.pi * AIRSPEED)) / (1 + a2) ** (5 / 6)
    return (
        sigma**2
        * (length / (np.pi * AIRSPEED))
        * (1 + 8 / 3 * a2)
        / (1 + a2) ** (11 / 6)
    )


def _turbulence(**kwargs):
    arguments = dict(
        airspeed=AIRSPEED,
        sigma_u=SIGMA[0],
        sigma_v=SIGMA[1],
        sigma_w=SIGMA[2],
        length_u=LENGTH[0],
        length_v=LENGTH[1],
        length_w=LENGTH[2],
        seed=7,
        name="gusts",
    )
    return lib.VonKarmanTurbulence(DT, **{**arguments, **kwargs})


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_the_spectrum_matches_the_von_karman_form():
    v = _record(_turbulence(), (N - 1) * DT, sample_time=DT)
    assert v.shape == (N, 3)
    f, p = signal.welch(v, fs=1.0 / DT, nperseg=2**12, axis=0)
    w, p = 2 * np.pi * f, p / (2 * np.pi)  # one-sided, per rad/s
    # five bands from 0.25 to 5 rad/s: w L / V from 0.25 to 10
    edges = np.geomspace(0.25, 5.0, 6)
    for component in range(3):
        for lo, hi in zip(edges[:-1], edges[1:]):
            band = (w >= lo) & (w < hi)
            assert band.sum() >= 6
            expected = _von_karman_psd(
                w[band], SIGMA[component], LENGTH[component], component
            )
            ratio = p[band, component].mean() / expected.mean()
            assert abs(ratio - 1.0) < PSD_TOL, (component, lo, hi, ratio)
        assert np.std(v[:, component]) == pytest.approx(SIGMA[component], rel=0.05)


def test_it_is_seeded_like_the_other_random_blocks():
    a, b, c = (_record(_turbulence(seed=s), 1.0) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    gusts = _turbulence(seed=None)
    assert gusts.output_ports[0].units == meter / second
    # a job seed fixes the stream of a block that has no seed of its own
    builder = jaxonomy.DiagramBuilder()
    builder.add(gusts)
    diagram = builder.build()
    diagram.create_context()
    assert gusts.unseeded
    runs = [
        jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, 1.0),
            seed=42,
            recorded_signals={"v": gusts.output_ports[0]},
        ).outputs["v"]
        for _ in range(2)
    ]
    np.testing.assert_array_equal(runs[0], runs[1])


@pytest.mark.parametrize("a", [1e-9, 1e-5, 1e-2, 0.5, 5.0, 1e3])
def test_a_step_of_any_length_keeps_the_stationary_covariance(a):
    """``a = airspeed * sample_time / length``. A step ``x <- e x + l z`` must
    keep the covariance ``p`` of the states, and a short step must add the
    variance of a Brownian increment to the output."""
    for poles, weights in turbulence._FILTERS:
        p = 1.0 / (poles[:, None] + poles[None, :])
        decay, noise = turbulence._exact_step(jnp.asarray(poles), a)
        decay, noise = np.asarray(decay), np.asarray(noise)
        assert np.all(np.isfinite(noise))
        kept = np.outer(decay, decay) * p + noise @ noise.T
        np.testing.assert_allclose(kept, p, rtol=1e-11)
        if a <= 1e-5:
            added = weights @ noise @ noise.T @ weights
            assert added == pytest.approx(a * weights.sum() ** 2, rel=1e-3)


def test_the_default_lengths_are_those_above_2000_ft():
    gusts = lib.VonKarmanTurbulence(0.1, airspeed=20.0, sigma_u=1, sigma_v=1, sigma_w=1)
    for name in ("length_u", "length_v", "length_w"):
        assert float(gusts.dynamic_parameters[name].get()) == 2500 * 0.3048


def test_gradients_in_intensity_airspeed_and_length():
    gusts = _turbulence()
    builder = jaxonomy.DiagramBuilder()
    builder.add(gusts)
    diagram = builder.build()
    base = diagram.create_context()
    options = SimulatorOptions(
        math_backend="jax", enable_autodiff=True, max_major_steps=100
    )

    def final(values):
        sub = base[gusts.system_id]
        for name, value in values.items():
            sub = sub.with_parameter(name, value)
        context = base.with_subcontext(gusts.system_id, sub)
        results = jaxonomy.simulate(diagram, context, (0.0, 2.0), options=options)
        return jnp.sum(gusts.output_ports[0].eval(results.context))

    values = {
        "sigma_u": jnp.array(1.5),
        "airspeed": jnp.array(AIRSPEED),
        "length_w": jnp.array(50.0),
    }
    gradient = jax.jit(jax.grad(final))(values)
    for name, value in values.items():
        h = 1e-5 * float(value)
        difference = (
            final({**values, name: value + h}) - final({**values, name: value - h})
        ) / (2.0 * h)
        assert float(difference) != 0.0
        assert float(gradient[name]) == pytest.approx(float(difference), rel=1e-5), name

    lengths = jnp.array([25.0, 50.0])
    batched = jax.vmap(lambda L: final({**values, "length_w": L}))(lengths)
    one = [float(final({**values, "length_w": L})) for L in lengths]
    np.testing.assert_allclose(batched, one, rtol=1e-12)


def test_the_block_saves_with_its_units_and_loads_strictly():
    pytest.importorskip("pint")  # units are spelled by name only with pint
    builder = jaxonomy.DiagramBuilder()
    builder.add(_turbulence())
    diagram = builder.build()
    document = json.loads(json.dumps(convert(diagram)[0].to_dict()))
    (node,) = document["diagram"]["nodes"]
    assert node["type"] == "core.VonKarmanTurbulence"
    assert [port["units"] for port in node["outputs"]] == ["m/s"]
    units = {name: p.get("units") for name, p in node["parameters"].items()}
    assert units == {
        "sample_time": "s",
        "airspeed": "m/s",
        **{f"sigma_{c}": "m/s" for c in "uvw"},
        **{f"length_{c}": "m" for c in "uvw"},
        "seed": None,
        "fold_in_batch_index": None,
    }

    loaded = load_model_strict(document).diagram
    final = [
        d["gusts"].output_ports[0].eval(
            jaxonomy.simulate(d, d.create_context(), (0.0, 1.0)).context
        )
        for d in (diagram, loaded)
    ]
    np.testing.assert_array_equal(final[0], final[1])


def test_list_blocks_names_the_kind():
    pytest.importorskip("mcp")
    from jaxonomy.mcp.tools.model_tools import list_blocks

    listed = {entry["kind"]: entry for entry in json.loads(list_blocks())["blocks"]}
    assert listed["core.VonKarmanTurbulence"]["doc"].startswith("Von Karman")
