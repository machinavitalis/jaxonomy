# SPDX-License-Identifier: MIT

"""Resonances and every loop crossing.

``resonances`` reports each lightly damped mode (natural frequency, damping,
peak gain and its frequency); ``loop_margins`` lists every gain and phase
crossover with its margin.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

# Two inertias joined by a spring and damper, driven by a torque on the first,
# output the second's speed. States [w1, w2, twist].  The flexible mode obeys
# q'' + c (1/m1 + 1/m2) q' + k (1/m1 + 1/m2) q = ..., so its natural frequency
# and damping are known in closed form; the common (rigid) mode is a pole at 0.
M1, M2, K, C = 0.002, 0.003, 20.0, 0.004
WN = np.sqrt(K * (1 / M1 + 1 / M2))
ZETA = C * (1 / M1 + 1 / M2) / (2 * WN)
A_FLEX = np.array([
    [-C / M1, C / M1, -K / M1],
    [C / M2, -C / M2, K / M2],
    [1.0, -1.0, 0.0],
])
B_FLEX, C_FLEX = np.array([[1 / M1], [0.0], [0.0]]), np.array([[0.0, 1.0, 0.0]])


def _flex():
    return lib.LinearizedSystem(
        jnp.asarray(A_FLEX), jnp.asarray(B_FLEX), jnp.asarray(C_FLEX),
        jnp.zeros((1, 1)), operating_point={},
    )


def _gain(A, B, Cm, w):
    return np.abs(Cm @ np.linalg.solve(1j * w * np.eye(A.shape[0]) - A, B))[0, 0]


def test_resonances_report_a_flex_mode_frequency_and_damping():
    modes = lib.resonances(_flex())
    assert len(modes) == 1  # the rigid mode is real
    mode = modes[0]
    assert abs(mode.natural_frequency - WN) / WN < 1e-6
    assert abs(mode.damping - ZETA) < 1e-6
    # The peak: a dense sweep around the mode as the independent check.
    w = np.linspace(0.9 * WN, 1.1 * WN, 200_001)
    mags = np.array([_gain(A_FLEX, B_FLEX, C_FLEX, x) for x in w[::100]])
    k = int(np.argmax(mags)) * 100
    fine = w[max(k - 200, 0): k + 200]
    fine_mags = np.array([_gain(A_FLEX, B_FLEX, C_FLEX, x) for x in fine])
    assert abs(mode.peak_frequency - fine[np.argmax(fine_mags)]) < 2 * (w[1] - w[0])
    assert abs(mode.peak_gain - fine_mags.max()) / fine_mags.max() < 1e-6


def test_resonances_skip_well_damped_modes():
    zeta = 0.6
    lin = lib.LinearizedSystem(
        jnp.array([[0.0, 1.0], [-100.0, -2 * zeta * 10.0]]), jnp.array([[0.0], [100.0]]),
        jnp.array([[1.0, 0.0]]), jnp.zeros((1, 1)), operating_point={},
    )
    assert lib.resonances(lin) == ()
    (mode,) = lib.resonances(lin, max_damping=0.7)
    assert abs(mode.damping - zeta) < 1e-12
    # Above 1/sqrt(2) a second-order mode has no peak: none is invented.
    lin_08 = lib.LinearizedSystem(
        jnp.array([[0.0, 1.0], [-100.0, -16.0]]), jnp.array([[0.0], [100.0]]),
        jnp.array([[1.0, 0.0]]), jnp.zeros((1, 1)), operating_point={},
    )
    (mode,) = lib.resonances(lin_08, max_damping=0.9)
    assert np.isnan(mode.peak_frequency) and np.isnan(mode.peak_gain)


# An integrator times a lightly damped mode: |L| crosses 1 near GAIN and,
# because the mode's peak lifts |L| above 1 again, twice more around WL.
GAIN, WL, ZL = 10.0, 100.0, 0.01


def _loop():
    return lib.LinearizedSystem(
        jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [GAIN, -WL**2, -2 * ZL * WL]]),
        jnp.array([[1.0], [0.0], [0.0]]),
        jnp.array([[0.0, WL**2, 0.0]]), jnp.zeros((1, 1)), operating_point={},
    )


def _L(w):
    s = 1j * np.asarray(w)
    return GAIN / s * WL**2 / (s**2 + 2 * ZL * WL * s + WL**2)


def test_loop_margins_list_every_gain_crossover():
    m = lib.loop_margins(_loop())
    # |L(jw)| = 1 is a cubic in x = w^2.
    x = np.roots([1.0, (4 * ZL**2 - 2) * WL**2, WL**4, -(GAIN**2) * WL**4])
    expected = np.sort(np.sqrt(x[np.abs(x.imag) < 1e-9 * np.abs(x)].real))
    assert expected.size == 3
    np.testing.assert_allclose(m.gain_crossover_frequencies, expected, rtol=1e-8)
    pms = np.remainder(np.degrees(np.angle(_L(expected))), 360.0) - 180.0
    np.testing.assert_allclose(m.phase_margins, pms, atol=1e-6)
    # The phase reaches -180 deg at WL, where 1/|L| is the gain margin.
    np.testing.assert_allclose(m.phase_crossover_frequencies, [WL], rtol=1e-8)
    np.testing.assert_allclose(m.gain_margins, [2 * ZL * WL / GAIN], rtol=1e-6)
    # The single-value fields keep reporting what they reported.
    k = int(np.argmin(np.abs(pms)))
    assert m.gain_crossover_frequency == pytest.approx(expected[k], rel=1e-8)
    assert m.phase_margin == pytest.approx(pms[k], abs=1e-6)
    assert m.gain_margin == pytest.approx(2 * ZL * WL / GAIN, rel=1e-6)


def test_loop_margins_from_data_list_every_gain_crossover():
    w = np.geomspace(1.0, 1000.0, 20_000)
    m = lib.loop_margins((w, _L(w)))
    assert len(m.gain_crossover_frequencies) == 3
    assert len(m.phase_margins) == 3
    assert len(m.phase_crossover_frequencies) == len(m.gain_margins) == 1
