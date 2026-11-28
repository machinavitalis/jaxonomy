# SPDX-License-Identifier: MIT

"""``loop_margins`` and ``bandwidth``: gain, phase and delay margins, their
crossover frequencies, the sensitivity peaks Ms and Mt, and the -3 dB
bandwidth of a SISO loop.

Checked against closed forms, against ``python-control``'s
``stability_margins`` and ``bandwidth``, and on the edge cases: no gain
crossover (infinite phase margin), no phase crossover (infinite gain margin),
an unstable closed loop, a discrete loop whose phase crossover sits exactly at
the Nyquist frequency, and frequency-response data in place of a system.
"""

import dataclasses

import numpy as np
import pytest
import scipy.signal

from jaxonomy.library import (
    FrequencyResponse,
    LinearizedSystem,
    LoopMargins,
    LTISystemDiscrete,
    TransferFunction,
    TransferFunctionDiscrete,
    bode_data,
    bandwidth,
    frequency_response,
    loop_margins,
    nyquist_data,
)


def _linsys(num, den, dt=None):
    A, B, C, D = scipy.signal.tf2ss(num, den)
    return LinearizedSystem(A=A, B=B, C=C, D=D, operating_point={}, dt=dt)


def _cubed_lag(K):
    """K / (s + 1)^3: phase crossover at sqrt(3) where |L| = K / 8."""
    return _linsys([K], [1.0, 3.0, 3.0, 1.0])


def _L(sys, w):
    """Exact SISO response of ``sys`` at the angular frequencies ``w``."""
    return np.asarray(frequency_response(sys, np.atleast_1d(w)).response)[:, 0, 0]


def test_third_order_loop_margins_match_closed_form():
    m = loop_margins(_cubed_lag(4.0))
    wgc = np.sqrt(4.0 ** (2.0 / 3.0) - 1.0)
    pm = 180.0 - 3.0 * np.degrees(np.arctan(wgc))
    assert m.gain_margin == pytest.approx(2.0, rel=1e-10)
    assert m.gain_margin_db == pytest.approx(20 * np.log10(2.0), rel=1e-10)
    assert m.phase_crossover_frequency == pytest.approx(np.sqrt(3.0), rel=1e-10)
    assert m.gain_crossover_frequency == pytest.approx(wgc, rel=1e-10)
    assert m.phase_margin == pytest.approx(pm, abs=1e-8)
    assert m.delay_margin == pytest.approx(np.radians(pm) / wgc, rel=1e-10)
    assert m.closed_loop_stable is True


def test_delay_margin_puts_the_delayed_loop_through_minus_one():
    sys = _cubed_lag(4.0)
    m = loop_margins(sys)
    w = m.gain_crossover_frequency
    delayed = _L(sys, w)[0] * np.exp(-1j * w * m.delay_margin)
    assert abs(delayed + 1.0) < 1e-9


def test_loop_without_phase_crossover_has_infinite_gain_margin():
    m = loop_margins(_linsys([2.0], [1.0, 1.0]))  # phase never reaches -180
    assert m.gain_margin == np.inf
    assert m.gain_margin_db == np.inf
    assert np.isnan(m.phase_crossover_frequency)
    assert m.gain_crossover_frequency == pytest.approx(np.sqrt(3.0), rel=1e-10)
    assert m.phase_margin == pytest.approx(120.0, abs=1e-8)
    assert m.delay_margin == pytest.approx(np.radians(120.0) / np.sqrt(3.0), rel=1e-10)


def test_loop_without_gain_crossover_has_infinite_phase_margin():
    m = loop_margins(_linsys([0.5], [1.0, 1.0]))  # |L| < 1 at every frequency
    assert m.phase_margin == np.inf
    assert m.delay_margin == np.inf
    assert np.isnan(m.gain_crossover_frequency)
    assert m.gain_margin == np.inf
    # |S| = |jw + 1| / |jw + 1.5| rises toward 1 as w -> inf; |T| peaks at DC.
    assert m.sensitivity_peak == pytest.approx(1.0, abs=1e-12)
    assert m.sensitivity_peak_frequency == np.inf
    assert m.complementary_sensitivity_peak == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert m.complementary_sensitivity_peak_frequency == 0.0
    # T = 0.5 / (s + 1.5): 3 dB below its DC gain at 1.5 * sqrt(10^0.3 - 1).
    assert m.bandwidth == pytest.approx(1.5 * np.sqrt(10 ** 0.3 - 1), rel=1e-10)


def test_unstable_closed_loop_has_zero_delay_margin():
    m = loop_margins(_cubed_lag(10.0))  # unstable above K = 8
    assert m.closed_loop_stable is False
    assert m.gain_margin == pytest.approx(0.8, rel=1e-10)
    assert m.phase_margin < 0.0
    assert m.delay_margin == 0.0


def test_integrating_loop_has_unit_dc_complementary_sensitivity():
    wc = 3.0
    m = loop_margins(_linsys([wc], [1.0, 0.0]))  # L = wc / s, T = wc / (s + wc)
    assert m.phase_margin == pytest.approx(90.0, abs=1e-8)
    assert m.gain_crossover_frequency == pytest.approx(wc, rel=1e-10)
    assert m.gain_margin == np.inf
    assert m.complementary_sensitivity_peak == pytest.approx(1.0, rel=1e-12)
    assert m.complementary_sensitivity_peak_frequency == 0.0
    assert m.bandwidth == pytest.approx(wc * np.sqrt(10 ** 0.3 - 1), rel=1e-10)


def test_sensitivity_peaks_match_a_dense_frequency_sweep():
    sys = _linsys([2.0, 1.0], [1.0, 1.4, 1.0, 0.0])  # (2s + 1) / (s (s^2 + 1.4 s + 1))
    m = loop_margins(sys)
    w = np.logspace(-3, 3, 400001)
    L = _L(sys, w)
    S, T = np.abs(1 / (1 + L)), np.abs(L / (1 + L))
    assert m.sensitivity_peak == pytest.approx(S.max(), rel=1e-8)
    assert m.complementary_sensitivity_peak == pytest.approx(T.max(), rel=1e-8)
    assert m.sensitivity_peak_frequency == pytest.approx(w[S.argmax()], rel=1e-4)
    assert m.complementary_sensitivity_peak_frequency == pytest.approx(
        w[T.argmax()], rel=1e-4)


def test_discrete_phase_crossover_at_the_nyquist_frequency_counts():
    # L(z) = 0.5 / (z - 1): L(-1) = -0.25, so the gain can grow 4x before the
    # closed-loop pole z = 1 - 0.5 K reaches z = -1.
    dt = 0.1
    m = loop_margins(_linsys([0.5], [1.0, -1.0], dt=dt))
    assert m.gain_margin == pytest.approx(4.0, rel=1e-12)
    assert m.phase_crossover_frequency == pytest.approx(np.pi / dt, rel=1e-12)
    assert m.closed_loop_stable is True


def test_mimo_loop_is_rejected():
    sys = LinearizedSystem(A=-np.eye(2), B=np.eye(2), C=np.eye(2), D=np.zeros((2, 2)),
                           operating_point={})
    with pytest.raises(ValueError, match="SISO"):
        loop_margins(sys)
    with pytest.raises(ValueError, match="SISO"):
        bandwidth(sys)


def test_unsupported_input_is_rejected():
    with pytest.raises(TypeError, match="LinearizedSystem"):
        loop_margins([1.0, 2.0, 3.0])


def test_result_is_immutable_with_plain_float_fields():
    m = loop_margins(_cubed_lag(4.0))
    assert isinstance(m, LoopMargins)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.gain_margin = 1.0
    per_crossing = (
        "gain_crossover_frequencies", "phase_margins",
        "phase_crossover_frequencies", "gain_margins",
    )
    for f in dataclasses.fields(m):
        value = getattr(m, f.name)
        if f.name in per_crossing:  # one plain float per crossover
            assert type(value) is tuple, f.name
            assert all(type(v) is float for v in value), f.name
            continue
        expected = bool if f.name == "closed_loop_stable" else float
        assert type(value) is expected, f.name


# ---------------------------------------------------------------------------
# Inputs: blocks and frequency-response data.
# ---------------------------------------------------------------------------


def test_transfer_function_blocks_match_linearized_system():
    num, den = [4.0], [1.0, 3.0, 3.0, 1.0]
    ref = loop_margins(_linsys(num, den))
    got = loop_margins(TransferFunction(num, den))
    assert got.gain_margin == pytest.approx(ref.gain_margin, rel=1e-10)
    assert got.phase_margin == pytest.approx(ref.phase_margin, abs=1e-8)
    dt = 0.1
    ref = loop_margins(_linsys([0.5], [1.0, -1.0], dt=dt))
    for block in (TransferFunctionDiscrete(dt, [0.5], [1.0, -1.0]),
                  LTISystemDiscrete([[1.0]], [[1.0]], [[0.5]], [[0.0]], dt)):
        got = loop_margins(block)
        assert got.gain_margin == pytest.approx(ref.gain_margin, rel=1e-10)
        assert got.phase_crossover_frequency == pytest.approx(np.pi / dt, rel=1e-12)


def test_margins_from_frequency_response_data_match_the_system():
    sys = _linsys([2.0, 1.0], [1.0, 1.4, 1.0, 0.0])
    exact = loop_margins(sys)
    w = np.logspace(-2, 2, 4001)
    data = bode_data(sys, w)
    m = loop_margins(data)
    assert m.closed_loop_stable is None
    assert m.phase_margin == pytest.approx(exact.phase_margin, abs=1e-3)
    assert m.gain_crossover_frequency == pytest.approx(
        exact.gain_crossover_frequency, rel=1e-4)
    assert m.delay_margin == pytest.approx(exact.delay_margin, rel=1e-4)
    assert m.sensitivity_peak == pytest.approx(exact.sensitivity_peak, rel=1e-4)
    assert m.complementary_sensitivity_peak == pytest.approx(
        exact.complementary_sensitivity_peak, rel=1e-4)
    assert m.bandwidth == pytest.approx(exact.bandwidth, rel=1e-4)
    third = _cubed_lag(4.0)
    exact = loop_margins(third)
    m = loop_margins(bode_data(third, w))
    assert m.gain_margin == pytest.approx(exact.gain_margin, rel=1e-4)
    assert m.phase_crossover_frequency == pytest.approx(
        exact.phase_crossover_frequency, rel=1e-4)


def test_every_frequency_data_form_gives_the_same_margins():
    sys = _cubed_lag(4.0)
    w = np.logspace(-2, 2, 801)
    fr = frequency_response(sys, w)
    ref = loop_margins(bode_data(sys, w))
    for data in (nyquist_data(sys, w), fr, (w, np.asarray(fr.response)[:, 0, 0])):
        m = loop_margins(data)
        for f in dataclasses.fields(m):
            a, b = getattr(m, f.name), getattr(ref, f.name)
            if b is None:
                assert a is None, f.name
                continue
            assert a == pytest.approx(b, rel=1e-9, nan_ok=True), f.name


def test_frequency_data_must_be_siso_and_sorted():
    w = np.logspace(-1, 1, 50)
    with pytest.raises(ValueError, match="increasing"):
        loop_margins((w[::-1], 1 / (1j * w[::-1])))
    with pytest.raises(ValueError, match="SISO"):
        loop_margins(FrequencyResponse(w, np.ones((50, 2, 1)), None, None))


# ---------------------------------------------------------------------------
# bandwidth.
# ---------------------------------------------------------------------------


def test_bandwidth_edge_cases():
    # First-order lag: 3 dB below DC at sqrt(10^0.3 - 1).
    assert bandwidth(_linsys([1.0], [1.0, 1.0])) == pytest.approx(
        np.sqrt(10 ** 0.3 - 1), rel=1e-10)
    assert bandwidth(_linsys([1.0], [1.0, 1.0]), dbdrop=-6.0) == pytest.approx(
        np.sqrt(10 ** 0.6 - 1), rel=1e-10)
    # Infinite DC gain: undefined, as in python-control.
    assert np.isnan(bandwidth(_linsys([1.0], [1.0, 0.0])))
    # (s + 1.2)/(s + 1) falls from 1.2 only to 1, less than 3 dB: never drops.
    assert bandwidth(_linsys([1.0, 1.2], [1.0, 1.0])) == np.inf
    with pytest.raises(ValueError, match="dbdrop"):
        bandwidth(_linsys([1.0], [1.0, 1.0]), dbdrop=3.0)


# ---------------------------------------------------------------------------
# Cross-check against python-control.
# ---------------------------------------------------------------------------

_LOOPS = {
    "cubed_lag": ([4.0], [1.0, 3.0, 3.0, 1.0], None),
    "pi_on_two_lags": (  # 2 (s + 0.5) / (s (s + 1) (0.2 s + 1))
        list(np.polymul([2.0], [1.0, 0.5])),
        list(np.polymul([1.0, 0.0], np.polymul([1.0, 1.0], [0.2, 1.0]))), None),
    "nonminimum_phase": ([-0.75, 1.5], [1.0, 1.0, 0.0], None),
    "lead_on_double_integrator": ([10.0, 10.0], [0.1, 1.0, 0.0, 0.0], None),
    "unstable_closed_loop": ([10.0], [1.0, 3.0, 3.0, 1.0], None),
    "discrete": ([0.2, 0.1], list(np.polymul([1.0, -1.0], [1.0, -0.6])), 0.1),
}


@pytest.mark.parametrize("name", sorted(_LOOPS))
def test_margins_match_python_control_stability_margins(name):
    control = pytest.importorskip("control")
    num, den, dt = _LOOPS[name]
    m = loop_margins(_linsys(num, den, dt=dt))
    ref_sys = control.tf(num, den) if dt is None else control.tf(num, den, dt)
    gm, pm, sm, wpc, wgc, wms = control.stability_margins(ref_sys, method="poly")
    assert m.gain_margin == pytest.approx(gm, rel=1e-7)
    assert m.phase_margin == pytest.approx(pm, abs=1e-6)
    assert m.phase_crossover_frequency == pytest.approx(wpc, rel=1e-7, nan_ok=True)
    assert m.gain_crossover_frequency == pytest.approx(wgc, rel=1e-7, nan_ok=True)
    # python-control's stability margin is the closest approach of the
    # Nyquist curve to -1, i.e. 1 / Ms when that approach is at finite w.
    assert m.sensitivity_peak == pytest.approx(1.0 / sm, rel=1e-7)
    if dt is not None:
        # python-control searches ω·dt over [0, 2π] and may report the alias
        # 2π/dt - ω of the frequency in [0, π/dt].
        wms = min(wms, 2 * np.pi / dt - wms)
    assert m.sensitivity_peak_frequency == pytest.approx(wms, rel=1e-4)
    cl = control.feedback(ref_sys, 1)
    assert m.closed_loop_stable == bool(
        np.all(np.abs(cl.poles()) < 1) if dt else np.all(cl.poles().real < 0))
    if not m.closed_loop_stable:
        return
    if dt is None and hasattr(control, "bandwidth"):
        ref_bw, tol = control.bandwidth(cl), 1e-7 * control.bandwidth(cl)
    else:
        # python-control's bandwidth evaluates a discrete system at z = jω,
        # not on the unit circle; take the first -3 dB sample of a dense sweep.
        w = np.linspace(0.0, np.pi / dt, 2_000_001)
        T = np.abs(cl(np.exp(1j * w * dt)))
        ref_bw, tol = w[np.argmax(T < abs(cl.dcgain()) * 10 ** (-3 / 20))], w[1]
    assert m.bandwidth == pytest.approx(ref_bw, abs=tol)
    assert bandwidth(_linsys(cl.num[0][0], cl.den[0][0], dt=dt)) == pytest.approx(
        ref_bw, abs=tol)


def test_hidden_state_on_the_axis_leaves_the_margins_of_the_loop_it_sees():
    # x2 integrates x1 but neither drives nor reaches the loop: L(s) = 2/(s + 1).
    hidden = LinearizedSystem(
        A=np.array([[-1.0, 0.0], [1.0, 0.0]]), B=np.array([[2.0], [0.0]]),
        C=np.array([[1.0, 0.0]]), D=np.array([[0.0]]), operating_point={},
    )
    seen = LinearizedSystem(
        A=np.array([[-1.0]]), B=np.array([[2.0]]), C=np.array([[1.0]]),
        D=np.array([[0.0]]), operating_point={},
    )
    m, ref = loop_margins(hidden), loop_margins(seen)
    assert m.closed_loop_stable and ref.closed_loop_stable
    for field in ("phase_margin", "gain_crossover_frequency", "delay_margin",
                  "sensitivity_peak", "complementary_sensitivity_peak", "bandwidth"):
        assert getattr(m, field) == pytest.approx(getattr(ref, field), rel=1e-6), field
    assert m.complementary_sensitivity_peak == pytest.approx(2.0 / 3.0, rel=1e-6)


def test_closed_loop_pole_at_zero_is_still_an_infinite_peak():
    # L(s) = 1/s^2 closed with unity feedback has poles at +-j: |S| is unbounded.
    m = loop_margins(LinearizedSystem(
        A=np.array([[0.0, 1.0], [0.0, 0.0]]), B=np.array([[0.0], [1.0]]),
        C=np.array([[1.0, 0.0]]), D=np.array([[0.0]]), operating_point={},
    ))
    assert not m.closed_loop_stable
    assert m.sensitivity_peak > 1e6
