# SPDX-License-Identifier: MIT

"""``DiscreteGust`` and ``DrydenTurbulence`` against the MIL-F-8785C forms:
the "1 - cosine" discrete gust, and the Dryden power spectral densities."""

import numpy as np
import pytest
from scipy import signal

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.units import meter, second
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal


def _record(block, t_end, **kwargs):
    builder = jaxonomy.DiagramBuilder()
    builder.add(block)
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        recorded_signals={"v": block.output_ports[0]},
        **kwargs,
    )
    return np.asarray(results.time), np.asarray(results.outputs["v"])


# ---------------------------------------------------------------------------
# Discrete gust: v = 0 before it, (Vm/2)(1 - cos(pi x / dm)) over 0 <= x <= dm
# with x = V (t - t0) the distance flown into it, Vm after.
# ---------------------------------------------------------------------------

VM, DM, V, T0 = 5.0, 100.0, 50.0, 1.0  # m/s, m, m/s, s


def test_discrete_gust_follows_the_one_minus_cosine_shape():
    gust = lib.DiscreteGust(amplitude=VM, length=DM, airspeed=V, start_time=T0, name="gust")
    t, v = _record(
        gust,
        5.0,
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.01
        ),
    )
    x = np.clip(V * (t - T0), 0.0, DM)
    expected = 0.5 * VM * (1.0 - np.cos(np.pi * x / DM))
    np.testing.assert_allclose(v, expected, rtol=0.0, atol=1e-12)
    # the handbook's landmarks: nothing before the gust, half of Vm half way
    # in (x = dm / 2 at t0 + 1 s), Vm from x = dm on (t0 + 2 s)
    at = {round(float(ti), 2): float(vi) for ti, vi in zip(t, v)}
    assert at[0.5] == 0.0 and at[T0] == 0.0
    assert at[T0 + 1.0] == pytest.approx(VM / 2, abs=1e-12)
    assert at[T0 + 2.0] == pytest.approx(VM, abs=1e-12)
    assert at[4.5] == VM
    # its slope is continuous (zero at both ends) and peaks at x = dm / 2
    slope = np.gradient(v, t)
    assert slope.max() == pytest.approx(VM * np.pi * V / (2 * DM), rel=1e-3)


def test_discrete_gust_states_its_output_unit():
    gust = lib.DiscreteGust(amplitude=VM, length=DM, airspeed=V)
    assert gust.output_ports[0].units == meter / second


# ---------------------------------------------------------------------------
# Dryden turbulence: one-sided PSDs in temporal frequency w (rad/s), with
# integral sigma^2 over (0, inf):
#   u:    sigma_u^2 (2 L_u / (pi V)) / (1 + (L_u w / V)^2)
#   v, w: sigma^2 (L / (pi V)) (1 + 3 (L w / V)^2) / (1 + (L w / V)^2)^2
# ---------------------------------------------------------------------------

SIGMA = (1.5, 1.2, 1.0)  # m/s
LENGTH = (100.0, 100.0, 50.0)  # m
AIRSPEED = 50.0  # m/s
DT = 0.05  # s
N = 2**19  # samples: 7.3 h of turbulence
# Per band, against the handbook form. Over 20 seeds the band ratios below
# average 1.00 (each within 1 %) and scatter by 1 to 4 % (standard
# deviation, largest in the lowest band): 15 % is four of the largest.
PSD_TOL = 0.15


def _dryden_psd(w, sigma, length, component):
    a = length * w / AIRSPEED
    if component == 0:
        return sigma**2 * (2 * length / (np.pi * AIRSPEED)) / (1 + a**2)
    return sigma**2 * (length / (np.pi * AIRSPEED)) * (1 + 3 * a**2) / (1 + a**2) ** 2


def _turbulence(seed):
    gusts = lib.DrydenTurbulence(
        DT,
        airspeed=AIRSPEED,
        sigma_u=SIGMA[0],
        sigma_v=SIGMA[1],
        sigma_w=SIGMA[2],
        length_u=LENGTH[0],
        length_v=LENGTH[1],
        length_w=LENGTH[2],
        seed=seed,
        name="gusts",
    )
    _, v = _record(
        gusts,
        (N - 1) * DT,
        options=SimulatorOptions(max_major_steps=N + 10, buffer_length=N + 10),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=DT
        ),
    )
    return v


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_dryden_spectrum_matches_the_handbook_form():
    v = _turbulence(seed=7)
    assert v.shape == (N, 3)
    # Welch over segments of 2**12 samples (204.8 s) with half overlap, in
    # five bands from 0.25 to 5 rad/s: below and above the corners V / L
    # (0.5 and 1 rad/s). Aliasing adds under 0.5 % there (Nyquist is
    # 63 rad/s), since the samples are exact.
    f, p = signal.welch(v, fs=1.0 / DT, nperseg=2**12, axis=0)
    w, p = 2 * np.pi * f, p / (2 * np.pi)  # one-sided, per rad/s
    edges = np.geomspace(0.25, 5.0, 6)
    for component in range(3):
        for lo, hi in zip(edges[:-1], edges[1:]):
            band = (w >= lo) & (w < hi)
            assert band.sum() >= 6
            expected = _dryden_psd(w[band], SIGMA[component], LENGTH[component], component)
            ratio = p[band, component].mean() / expected.mean()
            assert abs(ratio - 1.0) < PSD_TOL, (component, lo, hi, ratio)
        # the intensity: the variance of each component is sigma^2
        assert np.std(v[:, component]) == pytest.approx(SIGMA[component], rel=0.05)


def test_dryden_is_seeded_like_the_other_random_blocks():
    a, b, c = _short(seed=1), _short(seed=1), _short(seed=2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    gusts = lib.DrydenTurbulence(DT, airspeed=AIRSPEED, sigma_u=1.0, sigma_v=1.0, sigma_w=1.0)
    assert gusts.output_ports[0].units == meter / second
    # a job seed fixes the stream of a block that has no seed of its own
    builder = jaxonomy.DiagramBuilder()
    builder.add(gusts)
    diagram = builder.build()
    diagram.create_context()
    assert gusts.unseeded
    runs = [
        jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, 1.0), seed=42,
            recorded_signals={"v": gusts.output_ports[0]},
        ).outputs["v"]
        for _ in range(2)
    ]
    np.testing.assert_array_equal(runs[0], runs[1])


def _short(seed):
    gusts = lib.DrydenTurbulence(
        DT, airspeed=AIRSPEED, sigma_u=1.0, sigma_v=1.0, sigma_w=1.0, seed=seed
    )
    return _record(gusts, 1.0)[1]
