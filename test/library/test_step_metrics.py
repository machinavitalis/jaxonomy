# SPDX-License-Identifier: MIT

"""``step_metrics``: rise time, settling time, overshoot, peak and
steady-state error from a time array and a value array.

Checked against closed forms (first- and second-order responses), against
``python-control``'s ``step_info`` on the same samples, and on the edge cases
where a hand-rolled version returns a plausible wrong number: a step to a
negative value, a step from a non-zero trim at a non-zero time, a trace that
ends before settling, an unstable or undamped response.
"""

import dataclasses

import numpy as np
import pytest
import scipy.signal

import jaxonomy
from jaxonomy.library import (
    LinearizedSystem,
    LTISystem,
    Step,
    StepMetrics,
    step_metrics,
    step_response,
)


def _linsys(num, den):
    A, B, C, D = scipy.signal.tf2ss(num, den)
    return LinearizedSystem(A=A, B=B, C=C, D=D, operating_point={})


def _first_order(t, tau=1.0, gain=1.0):
    return gain * (1.0 - np.exp(-t / tau))


def test_first_order_step_metrics_match_closed_form():
    t = np.linspace(0.0, 30.0, 60001)
    m = step_metrics(t, _first_order(t, tau=1.5))
    assert m.settled
    assert m.rise_time == pytest.approx(1.5 * np.log(9.0), abs=1e-6)
    assert m.settling_time == pytest.approx(1.5 * np.log(50.0), abs=1e-6)
    assert m.overshoot == 0.0
    assert m.undershoot == 0.0
    assert m.peak_time == pytest.approx(30.0)
    assert m.final_value == pytest.approx(_first_order(30.0, 1.5))
    assert np.isnan(m.steady_state_error)  # no reference given


def test_second_order_overshoot_and_peak_time_match_closed_form():
    zeta, wn = 0.3, 2.0
    t = np.linspace(0.0, 20.0, 40001)
    y = step_response(_linsys([wn**2], [1.0, 2 * zeta * wn, wn**2]), t)
    m = step_metrics(t, y, final_value=1.0)
    wd = wn * np.sqrt(1 - zeta**2)
    assert m.overshoot == pytest.approx(
        100 * np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2)), abs=1e-4)
    assert m.peak_time == pytest.approx(np.pi / wd, abs=1e-3)
    assert m.peak_value == pytest.approx(1 + m.overshoot / 100, abs=1e-8)
    assert m.settled


def test_settling_band_is_configurable():
    t = np.linspace(0.0, 15.0, 30001)
    m = step_metrics(t, _first_order(t), final_value=1.0, settling_band=0.05)
    assert m.settling_time == pytest.approx(np.log(20.0), abs=1e-6)


def test_rise_limits_are_configurable():
    t = np.linspace(0.0, 15.0, 30001)
    m = step_metrics(t, _first_order(t), final_value=1.0, rise_limits=(0.0, 0.632))
    assert m.rise_time == pytest.approx(-np.log(1 - 0.632), abs=1e-6)


def test_step_to_negative_final_value():
    t = np.linspace(0.0, 15.0, 30001)
    m = step_metrics(t, _first_order(t, gain=-2.0))
    assert m.final_value < 0
    assert m.rise_time == pytest.approx(np.log(9.0), abs=1e-4)
    assert m.settling_time == pytest.approx(np.log(50.0), abs=1e-3)
    assert m.overshoot == 0.0
    # An underdamped step to -1: the overshoot is the excursion below -1.
    zeta, wn = 0.3, 2.0
    y = step_response(_linsys([-wn**2], [1.0, 2 * zeta * wn, wn**2]), t)
    m = step_metrics(t, y, final_value=-1.0)
    assert m.overshoot == pytest.approx(
        100 * np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2)), abs=1e-3)
    assert m.peak_value < -1.0


def test_step_from_trim_is_measured_from_step_time_and_initial_value():
    # A recording that sits at 0.5 until t = 1, then steps by +0.25.
    t = np.linspace(0.0, 15.0, 30001)
    y = np.where(t < 1.0, 0.5, 0.5 + 0.25 * _first_order(t - 1.0))
    m = step_metrics(t, y, step_time=1.0)
    assert m.rise_time == pytest.approx(np.log(9.0), abs=1e-4)
    assert m.settling_time == pytest.approx(np.log(50.0), abs=1e-3)
    assert m.overshoot == 0.0
    assert m.final_value == pytest.approx(0.75, abs=1e-6)


def test_steady_state_error_is_reference_minus_final_value():
    # Proportional loop K/(s+1) under unity feedback: y(inf) = K / (1 + K).
    K = 4.0
    t = np.linspace(0.0, 10.0, 20001)
    y = step_response(_linsys([K], [1.0, 1.0 + K]), t)
    m = step_metrics(t, y, reference=1.0)
    assert m.steady_state_error == pytest.approx(1.0 / (1.0 + K), abs=1e-8)


def test_trace_that_ends_before_settling_is_not_settled():
    t = np.linspace(0.0, 2.0, 4001)  # first-order lag cut off at 2 tau
    y = _first_order(t)
    # Final value estimated from the last sample: nothing that depends on it
    # can be trusted, so it is reported as unknown, not as a number.
    m = step_metrics(t, y)
    assert not m.settled
    assert m.settling_time == np.inf
    assert np.isnan(m.rise_time) and np.isnan(m.overshoot)
    assert np.isnan(m.steady_state_error)
    # Final value given: the response never reached 90 % or entered the band.
    m = step_metrics(t, y, final_value=1.0, reference=1.0)
    assert not m.settled
    assert m.settling_time == np.inf
    assert m.rise_time == np.inf
    assert m.overshoot == 0.0
    assert m.steady_state_error == 0.0


def test_estimated_final_value_needs_a_record_twice_the_settling_time():
    # Inside the 2 % band of y(8) from t = 3.90: in band for longer than it
    # took to get there, so the last sample is trusted as the final value.
    t = np.linspace(0.0, 8.0, 16001)
    assert step_metrics(t, _first_order(t)).settled
    # Inside the band of y(6) only from t = 3.80: not long enough to tell a
    # settled response from one still creeping toward its final value.
    t = np.linspace(0.0, 6.0, 12001)
    assert not step_metrics(t, _first_order(t)).settled
    # Given the final value, the same record is settled.
    m = step_metrics(t, _first_order(t), final_value=1.0)
    assert m.settled
    assert m.settling_time == pytest.approx(np.log(50.0), abs=1e-6)


def test_unstable_step_is_not_settled():
    t = np.linspace(0.0, 5.0, 5001)
    y = np.exp(t) - 1.0  # 1/(s - 1): diverges
    m = step_metrics(t, y)
    assert not m.settled
    assert m.settling_time == np.inf
    assert np.isnan(m.overshoot)
    # With the (meaningless) DC gain of 1/(s-1) as final value: still unsettled.
    m = step_metrics(t, y, final_value=-1.0)
    assert not m.settled
    assert m.settling_time == np.inf


def test_undamped_oscillation_never_settles():
    t = np.linspace(0.0, 30.0, 30001)
    y = 1.0 - np.cos(t)
    assert not step_metrics(t, y).settled
    m = step_metrics(t, y, final_value=1.0)
    assert not m.settled
    assert m.settling_time == np.inf
    assert m.overshoot == pytest.approx(100.0, abs=1e-6)


def test_zero_amplitude_step_is_rejected():
    t = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="initial value"):
        step_metrics(t, np.full_like(t, 3.0))


def test_invalid_arguments_are_rejected():
    t = np.linspace(0.0, 1.0, 11)
    y = _first_order(t)
    with pytest.raises(ValueError, match="same number of samples"):
        step_metrics(t, y[:-1])
    with pytest.raises(ValueError, match="non-decreasing"):
        step_metrics(t[::-1], y)
    with pytest.raises(ValueError, match="step_time"):
        step_metrics(t, y, step_time=2.0)
    with pytest.raises(ValueError, match="settling_band"):
        step_metrics(t, y, settling_band=0.0)
    with pytest.raises(ValueError, match="rise_limits"):
        step_metrics(t, y, rise_limits=(0.9, 0.1))
    with pytest.raises(ValueError, match="finite"):
        step_metrics(t, np.where(t > 0.5, np.nan, y))


def test_step_response_output_shape_is_accepted_and_mimo_rejected():
    t = np.linspace(0.0, 10.0, 2001)
    y = step_response(_linsys([1.0], [1.0, 1.0]), t)
    assert y.shape == (t.size, 1, 1)
    assert step_metrics(t, y).rise_time == pytest.approx(np.log(9.0), abs=1e-3)
    with pytest.raises(ValueError, match="one output channel"):
        step_metrics(t, np.ones((t.size, 2, 1)))


def test_result_is_immutable_with_plain_float_fields():
    t = np.linspace(0.0, 10.0, 2001)
    m = step_metrics(t, _first_order(t))
    assert isinstance(m, StepMetrics)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.overshoot = 0.0
    for f in dataclasses.fields(m):
        value = getattr(m, f.name)
        assert type(value) is (bool if f.name == "settled" else float), f.name


def test_metrics_from_a_simulation_recording_match_the_linear_step():
    # The recording comes off the adaptive solver: non-uniform time samples,
    # a step at t = 1, the same plant as the closed-form step response.
    num, den = [4.0], [1.0, 1.2, 4.0]
    builder = jaxonomy.DiagramBuilder()
    A, B, C, D = scipy.signal.tf2ss(num, den)
    plant = builder.add(LTISystem(A, B, C, D, name="plant"))
    src = builder.add(Step(start_value=0.0, end_value=1.0, step_time=1.0, name="u"))
    builder.connect(src.output_ports[0], plant.input_ports[0])
    diagram = builder.build()
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 16.0),
        options=jaxonomy.SimulatorOptions(rtol=1e-10, atol=1e-12,
                                          max_major_step_length=0.01),
        recorded_signals={"y": plant.output_ports[0]},
    )
    rec = step_metrics(np.asarray(res.time), np.asarray(res.outputs["y"]),
                       step_time=1.0, final_value=1.0)
    t = np.linspace(0.0, 15.0, 30001)
    lin = step_metrics(t, step_response(_linsys(num, den), t), final_value=1.0)
    assert rec.settled and lin.settled
    assert rec.rise_time == pytest.approx(lin.rise_time, abs=2e-3)
    assert rec.settling_time == pytest.approx(lin.settling_time, abs=2e-3)
    assert rec.overshoot == pytest.approx(lin.overshoot, abs=1e-3)
    assert rec.peak_time == pytest.approx(lin.peak_time, abs=1e-2)


# ---------------------------------------------------------------------------
# Cross-check against python-control's step_info on the same samples.
# ---------------------------------------------------------------------------

_CROSS_CHECK_SYSTEMS = {
    "first_order": ([1.0], [2.0, 1.0]),
    "underdamped": ([4.0], [1.0, 0.8, 4.0]),
    "nonminimum_phase": ([-1.0, 1.0], [1.0, 1.0, 1.0]),
    "negative_gain": ([-3.0], [1.0, 2.0, 3.0]),
    "third_order": ([1.0], [1.0, 3.0, 3.0, 1.0]),
}


@pytest.mark.parametrize("name", sorted(_CROSS_CHECK_SYSTEMS))
def test_step_metrics_match_python_control_step_info(name):
    # step_info before 0.10 uses np.NaN, which NumPy 2 removed
    control = pytest.importorskip("control", minversion="0.10")
    num, den = _CROSS_CHECK_SYSTEMS[name]
    t = np.linspace(0.0, 40.0, 8001)
    dt = t[1] - t[0]
    y = np.asarray(step_response(_linsys(num, den), t))[:, 0, 0]
    ref = control.step_info(y, t)  # final value: the last sample
    m = step_metrics(t, y)
    assert m.settled
    # step_info snaps each threshold to the first sample past it; step_metrics
    # interpolates between samples, so the two agree to within one sample.
    assert m.rise_time == pytest.approx(ref["RiseTime"], abs=dt)
    assert m.settling_time == pytest.approx(ref["SettlingTime"], abs=dt)
    assert m.overshoot == pytest.approx(ref["Overshoot"], rel=1e-9, abs=1e-12)
    assert m.undershoot == pytest.approx(ref["Undershoot"], rel=1e-9, abs=1e-12)
    assert m.peak_time == pytest.approx(ref["PeakTime"], abs=1e-12)
    assert abs(m.peak_value) == pytest.approx(ref["Peak"], rel=1e-12)
    assert m.final_value == pytest.approx(ref["SteadyStateValue"], rel=1e-12)
