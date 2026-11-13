# SPDX-License-Identifier: MIT

"""A discrete notch inside a continuous loop.

``linearize(..., discrete_blocks="tustin")`` carries a discrete filter such
as ``Notch`` through its continuous equivalent at its sample period instead
of holding it at its operating-point output (still the default).
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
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


DT, NOTCH_BW_HZ, NOTCH_DEPTH = 1e-3, 5.0, 0.99


def _notched_plant(notch_hz):
    b = jaxonomy.DiagramBuilder()
    notch = b.add(lib.Notch(dt=DT, frequency_hz=notch_hz, bandwidth_hz=NOTCH_BW_HZ,
                            depth=NOTCH_DEPTH, initial_state=np.zeros(1), name="notch"))
    plant = b.add(lib.LTISystem(A_FLEX, B_FLEX, C_FLEX, np.zeros((1, 1)), name="plant"))
    b.connect(notch.output_ports[0], plant.input_ports[0])
    b.export_input(notch.input_ports[0], "u")
    b.export_output(plant.output_ports[0], "y")
    d = b.build(name="notched")
    d.input_ports[0].fix_value(jnp.array([0.0]))
    return d, notch


def _notch_response_db(notch, notch_hz, w):
    b0, b1, b2, a1, a2 = (float(c) for c in notch._coeffs(notch_hz, NOTCH_BW_HZ, NOTCH_DEPTH))
    z = np.exp(1j * w * DT)
    return 20 * np.log10(abs((b0 + b1 / z + b2 / z**2) / (1 + a1 / z + a2 / z**2)))


@pytest.mark.parametrize("detune", [1.0, 1.03])
def test_a_loop_with_a_notch_shows_the_notch_cut_at_the_peak(detune):
    (mode,) = lib.resonances(_flex())
    notch_hz = detune * mode.natural_frequency / (2 * np.pi)
    d, notch = _notched_plant(notch_hz)
    with pytest.warns(UserWarning, match="Tustin") as record:
        lin = jaxonomy.linearize(d, d.create_context(), discrete_blocks="tustin")
    assert "notch (Notch, dt=0.001 s" in str(record[0].message)
    w = np.array([mode.peak_frequency])
    cut = float(lib.bode_data(lin, w)["magnitude_db"][0] - lib.bode_data(_flex(), w)["magnitude_db"][0])
    expected = _notch_response_db(notch, notch_hz, w[0])
    assert expected < -10.0  # a real cut, not a pass-through
    assert abs(cut - expected) < 0.1, (cut, expected)


def test_a_notch_is_still_held_by_default():
    (mode,) = lib.resonances(_flex())
    d, _ = _notched_plant(mode.natural_frequency / (2 * np.pi))
    with pytest.warns(UserWarning, match="held at their operating-point output"):
        lin = jaxonomy.linearize(d, d.create_context())
    assert lin.A.shape == (3, 3)
    np.testing.assert_allclose(lin.B, 0.0)


def test_a_unit_delay_becomes_the_bilinear_all_pass():
    dt = 0.01
    b = jaxonomy.DiagramBuilder()
    delay = b.add(lib.UnitDelay(dt=dt, initial_state=np.zeros(1), name="delay"))
    x = b.add(lib.Integrator(np.zeros(1), name="x"))
    b.connect(delay.output_ports[0], x.input_ports[0])
    b.export_input(delay.input_ports[0], "u")
    b.export_output(x.output_ports[0], "y")
    d = b.build(name="delayed")
    d.input_ports[0].fix_value(jnp.array([0.0]))
    with pytest.warns(UserWarning, match=r"delay \(UnitDelay, dt=0.01 s, not prewarped\)"):
        lin = jaxonomy.linearize(d, d.create_context(), discrete_blocks="tustin")
    assert lin.A.shape == (2, 2)
    w = np.array([1.0, 10.0, 100.0])
    s, k = 1j * w, 2.0 / dt
    expected = (k - s) / (k + s) / s  # z^-1 -> (k - s)/(k + s), then 1/s
    got = np.asarray(lib.frequency_response(lin, w).response[:, 0, 0])
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_linearize_rejects_an_unknown_discrete_treatment():
    d, _ = _notched_plant(20.0)
    with pytest.raises(ValueError, match="discrete_blocks"):
        jaxonomy.linearize(d, d.create_context(), discrete_blocks="zoh")
