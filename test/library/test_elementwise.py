# SPDX-License-Identifier: MIT

"""Element-wise blocks, each against a hand-computed value."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _eval(blk, values, port=0):
    b = jaxonomy.DiagramBuilder()
    srcs = [b.add(library.Constant(np.asarray(v))) for v in values]
    op = b.add(blk)
    for i, s in enumerate(srcs):
        b.connect(s.output_ports[0], op.input_ports[i])
    d = b.build()
    return np.asarray(d[op.name].output_ports[port].eval(d.create_context()))


A = [7.0, -7.0, 7.0, -7.0, 6.0, 0.5]
B = [3.0, 3.0, -3.0, -3.0, 3.0, 0.0]


def test_modulus_has_the_sign_of_the_divisor():
    # 7 = 2*3 + 1; -7 = -3*3 + 2; 7 = -3*-3 - 2; -7 = 2*-3 - 1; 6 = 2*3 + 0;
    # a zero divisor leaves the dividend.
    np.testing.assert_allclose(
        _eval(library.Modulus(), [A, B]), [1.0, 2.0, -2.0, -1.0, 0.0, 0.5]
    )


def test_remainder_has_the_sign_of_the_dividend():
    # 7 - 2*3 = 1; -7 + 2*3 = -1; 7 - (-2)*(-3) = 1; -7 - 2*(-3) = -1;
    # 6 - 2*3 = 0; a zero divisor gives NaN.
    got = _eval(library.Remainder(), [A, B])
    np.testing.assert_allclose(got[:5], [1.0, -1.0, 1.0, -1.0, 0.0])
    assert np.isnan(got[5])


def test_hypotenuse():
    np.testing.assert_allclose(
        _eval(library.Hypotenuse(), [[3.0, 5.0, -8.0], [4.0, 12.0, 15.0]]),
        [5.0, 13.0, 17.0],
    )
    # no overflow where squaring would
    assert np.isfinite(_eval(library.Hypotenuse(), [1e200, 1e200]))


def test_complex_conjugate():
    np.testing.assert_allclose(
        _eval(library.ComplexConjugate(), [np.array([3 + 4j, -1j, 2.0])]),
        [3 - 4j, 1j, 2.0],
    )


def test_power_with_the_exponent_from_a_signal():
    np.testing.assert_allclose(
        _eval(library.Power(None), [[2.0, 9.0, 4.0], [3.0, 0.5, -1.0]]),
        [8.0, 3.0, 0.25],
    )
    # a constant exponent keeps one port
    assert len(library.Power(2.0).input_ports) == 1
    assert len(library.Power(None).input_ports) == 2


def test_ten_to_a_power():
    np.testing.assert_allclose(
        _eval(library.Exponent("10"), [[-1.0, 0.0, 2.0, 0.5]]),
        [0.1, 1.0, 100.0, np.sqrt(10.0)],
    )


def test_atan2_quadrants():
    y = [1.0, 1.0, -1.0, -1.0, 0.0, 1.0]
    x = [1.0, -1.0, -1.0, 1.0, -1.0, 0.0]
    np.testing.assert_allclose(
        _eval(library.Atan2(), [y, x]),
        [np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4, np.pi, np.pi / 2],
    )


def test_sine_cosine_outputs():
    ang = [0.0, np.pi / 6, np.pi / 2, np.pi]
    np.testing.assert_allclose(
        _eval(library.SineCosine(), [ang], port=0), [0.0, 0.5, 1.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        _eval(library.SineCosine(), [ang], port=1),
        [1.0, np.sqrt(3) / 2, 0.0, -1.0],
        atol=1e-12,
    )


def test_sign():
    np.testing.assert_array_equal(
        _eval(library.Sign(), [[-2.5, 0.0, 1e-9, 4.0]]), [-1.0, 0.0, 1.0, 1.0]
    )


def test_sign_declares_its_zero_crossing_ahead_of_an_integrator():
    # sign(sin t) over [0, 2 pi]: +1 on [0, pi), -1 after, so x(2 pi) = 0 and
    # x(3 pi / 2) = pi - pi / 2 = pi / 2.
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Sine())
    sg = b.add(library.Sign())
    integ = b.add(library.Integrator(0.0))
    b.connect(src.output_ports[0], sg.input_ports[0])
    b.connect(sg.output_ports[0], integ.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.5 * np.pi),
        recorded_signals={"x": integ.output_ports[0]},
        options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10),
    )
    np.testing.assert_allclose(np.asarray(r.outputs["x"])[-1], np.pi / 2, rtol=1e-5)
