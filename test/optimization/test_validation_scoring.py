# SPDX-License-Identifier: MIT

"""Scoring an identified model on a validation record.

Synthetic first- and second-order plants are sampled exactly (zero-order
hold discretization by scipy, independent of the jaxonomy simulator) under a
random input held between samples, from a known non-zero initial state.

* The true model scores ~100 % fit and recovers the initial state; with
  measurement noise its fit matches the noise level and its residuals pass
  the whiteness test.
* A model with a biased parameter scores the fit an independent linear
  least-squares reference predicts, and fails the whiteness test.
* ``fit_percent``, ``whiteness_test``, ``detrend`` and ``resample`` are
  checked against their definitions.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy.signal import cont2discrete

import jaxonomy
from jaxonomy import DiagramBuilder, SimulatorOptions
from jaxonomy.library import Adder, Gain, Integrator, LTISystem
from jaxonomy.optimization import (
    FreeRunResult,
    WhitenessResult,
    detrend,
    fit_percent,
    free_run,
    resample,
    whiteness_test,
)

TIGHT = SimulatorOptions(rtol=1e-10, atol=1e-12)


@pytest.fixture(autouse=True)
def _quiet_simulator():
    logger = logging.getLogger("jaxonomy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    yield
    logger.setLevel(level)


# ---------------------------------------------------------------------------
# Synthetic plants and their exact sampled responses
# ---------------------------------------------------------------------------


def _first_order(tau=0.5, gain=2.0):
    return (np.array([[-1.0 / tau]]), np.array([[gain / tau]]),
            np.array([[1.0]]), np.array([[0.0]]))


def _second_order(wn=3.0, zeta=0.3):
    return (np.array([[0.0, 1.0], [-wn**2, -2.0 * zeta * wn]]), np.array([[0.0], [wn**2]]),
            np.array([[1.0, 0.0]]), np.array([[0.0]]))


PLANTS = {
    # name: (true matrices, biased matrices, true initial state)
    "first_order": (_first_order(), _first_order(tau=0.75), np.array([1.5])),
    "second_order": (_second_order(), _second_order(wn=3.6), np.array([1.0, -2.0])),
}

TS, N = 0.05, 600


def _record(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) * TS
    return t, rng.standard_normal(N), rng


def _zoh_matrices(sys):
    Ad, Bd, Cd, Dd, _ = cont2discrete(sys, TS, method="zoh")
    return Ad, Bd, Cd, Dd


def _sampled_response(sys, x0, u):
    """y_k = C x_k + D u_k with x_{k+1} = A_d x_k + B_d u_k (exact under ZOH)."""
    Ad, Bd, Cd, Dd = _zoh_matrices(sys)
    x, ys = np.asarray(x0, float), []
    for uk in u:
        ys.append((Cd @ x + Dd[:, 0] * uk)[0])
        x = Ad @ x + Bd[:, 0] * uk
    return np.array(ys)


def _reference_free_run(sys, u, y, window):
    """Linear least-squares initial state over ``window``, then the free run."""
    Ad, _, Cd, _ = _zoh_matrices(sys)
    n = Ad.shape[0]
    y_forced = _sampled_response(sys, np.zeros(n), u)
    O = np.array([(Cd @ np.linalg.matrix_power(Ad, k))[0] for k in range(len(u))])
    x0, *_ = np.linalg.lstsq(O[window], (y - y_forced)[window], rcond=None)
    return y_forced + O @ x0


def _model(sys, name="model"):
    A, B, C, D = sys
    return LTISystem(A=A, B=B, C=C, D=D, name=name)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_validation_scoring_is_exported():
    import jaxonomy.optimization as opt

    for name in ("fit_percent", "free_run", "FreeRunResult", "whiteness_test",
                 "WhitenessResult", "detrend", "resample"):
        assert name in opt.__all__
        assert getattr(opt, name) is not None


# ---------------------------------------------------------------------------
# fit_percent
# ---------------------------------------------------------------------------


def test_fit_percent_matches_its_definition_per_channel():
    y = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]])
    y_hat = y + np.array([[0.1, 0.5], [-0.1, 0.5], [0.2, -0.5], [0.0, -0.5]])
    expected = 100 * (1 - np.linalg.norm(y - y_hat, axis=0)
                      / np.linalg.norm(y - y.mean(axis=0), axis=0))
    np.testing.assert_allclose(fit_percent(y, y_hat), expected, rtol=1e-14)
    # 1-D in, scalar out; a perfect prediction scores 100, the mean scores 0.
    assert fit_percent(y[:, 0], y[:, 0]) == pytest.approx(100.0)
    assert fit_percent(y[:, 0], np.full(4, y[:, 0].mean())) == pytest.approx(0.0)
    assert np.ndim(fit_percent(y[:, 0], y_hat[:, 0])) == 0


def test_fit_percent_of_a_constant_channel_is_nan_with_a_warning():
    y = np.column_stack([np.ones(5), np.arange(5.0)])
    with pytest.warns(UserWarning, match=r"channel\(s\) \[0\] are constant"):
        fit = fit_percent(y, y)
    assert np.isnan(fit[0]) and fit[1] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# free_run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_free_run_true_model_scores_full_fit_and_recovers_initial_state(plant):
    true, _, x0 = PLANTS[plant]
    t, u, _ = _record()
    y = _sampled_response(true, x0, u)
    model = _model(true)

    result = free_run(model, model.create_context(), t, u, y, options=TIGHT)

    assert isinstance(result, FreeRunResult)
    np.testing.assert_allclose(result.initial_state, x0, atol=1e-6)
    np.testing.assert_allclose(result.prediction, y, atol=1e-6)
    assert result.fit > 99.9999
    assert result.init_window == pytest.approx(0.1 * (t[-1] - t[0]))
    np.testing.assert_allclose(np.asarray(result.context.continuous_state), result.initial_state)

    # Default simulator tolerances: still ~100 %.
    assert free_run(model, model.create_context(), t, u, y).fit > 99.9


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_free_run_with_noise_scores_the_noise_level_and_white_residuals(plant):
    true, _, x0 = PLANTS[plant]
    t, u, rng = _record(seed=1)
    noise = 0.05 * rng.standard_normal(N)
    y = _sampled_response(true, x0, u) + noise
    model = _model(true)

    result = free_run(model, model.create_context(), t, u, y)

    # An exact model leaves only the noise: fit = 100 (1 - |e| / |y - mean y|).
    noise_fit = 100 * (1 - np.linalg.norm(noise) / np.linalg.norm(y - y.mean()))
    assert result.fit == pytest.approx(noise_fit, abs=0.1)
    assert result.fit < 99.0  # the noise is visible
    white = whiteness_test(result.residuals)
    assert white.passed, white


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_free_run_biased_model_scores_the_known_lower_fit_and_fails_whiteness(plant):
    true, biased, x0 = PLANTS[plant]
    t, u, rng = _record(seed=2)
    y = _sampled_response(true, x0, u) + 0.05 * rng.standard_normal(N)
    model = _model(biased, name="biased")

    result = free_run(model, model.create_context(), t, u, y, options=TIGHT)

    window = (t - t[0]) <= result.init_window + 1e-9
    expected = fit_percent(y, _reference_free_run(biased, u, y, window))
    assert result.fit == pytest.approx(expected, abs=1e-4)
    true_model = _model(true, name="true")
    true_fit = free_run(true_model, true_model.create_context(), t, u, y).fit
    assert result.fit < true_fit - 10.0
    white = whiteness_test(result.residuals)
    assert not white.passed
    assert white.p_value < 1e-6
    assert 1 in white.lags_outside


def test_free_run_mimo_with_feedthrough_scores_each_channel():
    """Two inputs, two outputs, D != 0: y_k = C x_k + D u_k at each sample."""
    A = np.array([[-1.0, 2.0], [-2.0, -1.0]])
    B = np.array([[1.0, 0.0], [0.5, 2.0]])
    C = np.array([[1.0, 0.0], [0.3, 1.0]])
    D = np.array([[0.2, 0.0], [0.0, -0.4]])
    Ad, Bd, Cd, Dd = _zoh_matrices((A, B, C, D))
    rng = np.random.default_rng(6)
    t = np.arange(N) * TS
    u = rng.standard_normal((N, 2))
    x, y = np.array([0.8, -1.2]), []
    for uk in u:
        y.append(Cd @ x + Dd @ uk)
        x = Ad @ x + Bd @ uk
    y = np.array(y)
    model = LTISystem(A=A, B=B, C=C, D=D, name="mimo")

    result = free_run(model, model.create_context(), t, u, y, options=TIGHT)

    assert result.prediction.shape == (N, 2)
    np.testing.assert_allclose(result.initial_state, [0.8, -1.2], atol=1e-6)
    assert result.fit.shape == (2,) and np.all(result.fit > 99.9999)


def test_free_run_uses_the_parameters_in_the_given_context():
    true, biased, x0 = PLANTS["first_order"]
    t, u, _ = _record()
    y = _sampled_response(true, x0, u)
    model = _model(biased)
    ctx = model.create_context().with_parameters({"A": true[0], "B": true[1]})

    result = free_run(model, ctx, t, u, y, options=TIGHT)

    assert result.fit > 99.9999
    np.testing.assert_allclose(result.initial_state, x0, atol=1e-6)


def _first_order_diagram(name="plant"):
    """dx/dt = (-x + K u) / tau as Integrator + Gain + Adder, x0 = 0."""
    tau, gain = 0.5, 2.0
    b = DiagramBuilder()
    x = b.add(Integrator(0.0, name="x"))
    fb = b.add(Gain(-1.0 / tau, name="fb"))
    gu = b.add(Gain(gain / tau, name="gu"))
    s = b.add(Adder(2, name="sum"))
    b.connect(x.output_ports[0], fb.input_ports[0])
    b.connect(fb.output_ports[0], s.input_ports[0])
    b.connect(gu.output_ports[0], s.input_ports[1])
    b.connect(s.output_ports[0], x.input_ports[0])
    b.export_input(gu.input_ports[0], name="u")
    b.export_output(x.output_ports[0], name="y")
    return b.build(name=name)


def test_free_run_on_a_diagram_model_leaves_the_model_reusable():
    true, _, x0 = PLANTS["first_order"]
    t, u, _ = _record()
    y = _sampled_response(true, x0, u)
    plant = _first_order_diagram()
    # A diagram with an exported input needs a fixed value to make a context.
    plant.input_ports[0].fix_value(0.0)
    ctx = plant.create_context()

    first = free_run(plant, ctx, t, u, y, options=TIGHT)
    np.testing.assert_allclose(first.initial_state, x0, atol=1e-6)
    assert first.fit > 99.9999
    assert plant.parent is None
    assert plant.input_ports[0].is_fixed
    # The estimated context belongs to the model and holds the estimate.
    x_leaf = plant["x"]
    assert float(first.context[x_leaf.system_id].continuous_state) == pytest.approx(x0[0], abs=1e-6)

    second = free_run(plant, ctx, t, u, y, options=TIGHT)
    np.testing.assert_allclose(second.prediction, first.prediction, atol=1e-12)


def test_free_run_on_an_autonomous_model_recovers_initial_state():
    """A damped oscillator with no input: only the initial state explains y."""
    b = DiagramBuilder()
    pos = b.add(Integrator(0.0, name="pos"))
    vel = b.add(Integrator(0.0, name="vel"))
    k = b.add(Gain(-4.0, name="k"))
    c = b.add(Gain(-0.4, name="c"))
    acc = b.add(Adder(2, name="acc"))
    b.connect(vel.output_ports[0], pos.input_ports[0])
    b.connect(pos.output_ports[0], k.input_ports[0])
    b.connect(vel.output_ports[0], c.input_ports[0])
    b.connect(k.output_ports[0], acc.input_ports[0])
    b.connect(c.output_ports[0], acc.input_ports[1])
    b.connect(acc.output_ports[0], vel.input_ports[0])
    b.export_output(pos.output_ports[0], name="y")
    osc = b.build(name="osc")

    sys = (np.array([[0.0, 1.0], [-4.0, -0.4]]), np.zeros((2, 1)),
           np.array([[1.0, 0.0]]), np.zeros((1, 1)))
    t = np.arange(200) * TS
    y = _sampled_response(sys, [0.7, -0.3], np.zeros(200))

    result = free_run(osc, osc.create_context(), t, None, y, options=TIGHT)

    pos_x = float(result.context[pos.system_id].continuous_state)
    vel_x = float(result.context[vel.system_id].continuous_state)
    np.testing.assert_allclose([pos_x, vel_x], [0.7, -0.3], atol=1e-6)
    assert result.fit > 99.9999


def test_free_run_keeps_context_value_of_an_unobservable_state_and_warns():
    sys = (np.diag([-1.0, -2.0]), np.ones((2, 1)), np.array([[1.0, 0.0]]), np.zeros((1, 1)))
    t, u, _ = _record()
    y = _sampled_response(sys, [0.5, 3.0], u)
    model = _model(sys)
    ctx = model.create_context().with_continuous_state(np.array([0.0, -7.0]))

    with pytest.warns(UserWarning, match="determine only 1 of the 2"):
        result = free_run(model, ctx, t, u, y, options=TIGHT)

    np.testing.assert_allclose(result.initial_state, [0.5, -7.0], atol=1e-6)
    assert result.fit > 99.9999


def test_free_run_rejects_repeated_times_and_mismatched_records():
    model = _model(PLANTS["first_order"][0])
    ctx = model.create_context()
    t, u, _ = _record()
    y = np.zeros(N)
    repeated = t.copy()
    repeated[10] = repeated[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        free_run(model, ctx, repeated, u, y)
    with pytest.raises(ValueError, match="y has 599 samples"):
        free_run(model, ctx, t, u, y[:-1])
    with pytest.raises(ValueError, match="pass the input record as u"):
        free_run(model, ctx, t, None, y)
    other = _model(PLANTS["first_order"][0], name="other")
    with pytest.raises(ValueError, match="context was not created by 'model'"):
        free_run(model, other.create_context(), t, u, y)


# ---------------------------------------------------------------------------
# whiteness_test
# ---------------------------------------------------------------------------


def test_whiteness_test_matches_definitions_and_separates_white_from_colored():
    rng = np.random.default_rng(3)
    n = 4000
    white = rng.standard_normal(n)
    colored = np.empty(n)  # AR(1), r_1 = 0.5
    colored[0] = white[0]
    for k in range(1, n):
        colored[k] = 0.5 * colored[k - 1] + white[k]

    res = whiteness_test(np.column_stack([white, colored]), max_lag=10)

    assert isinstance(res, WhitenessResult)
    np.testing.assert_array_equal(res.lags, np.arange(1, 11))
    assert res.band == pytest.approx(1.959963984540054 / np.sqrt(n), rel=1e-12)
    e = colored - colored.mean()
    r = np.array([np.dot(e[k:], e[:-k]) for k in range(1, 11)]) / np.dot(e, e)
    np.testing.assert_allclose(res.autocorrelation[:, 1], r, rtol=1e-12)
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, 11)))
    assert res.ljung_box[1] == pytest.approx(q, rel=1e-12)
    assert res.autocorrelation[0, 1] == pytest.approx(0.5, abs=0.05)
    np.testing.assert_array_equal(res.passed, [True, False])
    assert res.p_value[0] > 0.05 and res.p_value[1] < 1e-12
    assert 1 in res.lags_outside[1]

    # The band and the test follow the stated level.
    loose = whiteness_test(white, max_lag=10, confidence=0.99)
    assert loose.band == pytest.approx(2.5758293035489 / np.sqrt(n), rel=1e-12)
    assert np.ndim(loose.p_value) == 0 and isinstance(loose.lags_outside, list)


def test_whiteness_test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="max_lag must lie in"):
        whiteness_test(np.arange(10.0), max_lag=10)
    with pytest.raises(ValueError, match="confidence must lie in"):
        whiteness_test(np.arange(10.0), max_lag=3, confidence=1.0)
    with pytest.raises(ValueError, match="are constant"):
        whiteness_test(np.ones(10), max_lag=3)


# ---------------------------------------------------------------------------
# detrend and resample
# ---------------------------------------------------------------------------


def test_detrend_removes_constant_and_linear_trends():
    rng = np.random.default_rng(4)
    t = np.sort(rng.uniform(0.0, 10.0, 300))  # irregular sampling
    wiggle = np.sin(3.0 * t)
    y = np.column_stack([4.0 + wiggle, -2.0 + 0.7 * t + wiggle])

    const = detrend(y)
    np.testing.assert_allclose(const.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(const[:, 0], wiggle - wiggle.mean(), atol=1e-12)

    line = detrend(-2.0 + 0.7 * t, kind="linear", t=t)
    np.testing.assert_allclose(line, 0.0, atol=1e-12)
    lin = detrend(y, kind="linear", t=t)
    # What is left is orthogonal to [1, t]: the trend is fully removed.
    X = np.column_stack([np.ones_like(t), t])
    np.testing.assert_allclose(X.T @ lin, 0.0, atol=1e-9)
    assert detrend(y[:, 0]).shape == (300,)
    with pytest.raises(ValueError, match="unknown kind"):
        detrend(y, kind="quadratic")


def test_resample_interpolates_onto_a_uniform_grid():
    rng = np.random.default_rng(5)
    t = np.concatenate([[0.0], np.sort(rng.uniform(0.0, 2.0, 50)), [2.0]])
    y = np.column_stack([3.0 * t - 1.0, -t])

    t_new, y_new = resample(t, y, rate=100.0)  # upsampling: no filter
    np.testing.assert_allclose(t_new, np.arange(201) / 100.0, atol=1e-12)
    np.testing.assert_allclose(y_new, np.column_stack([3.0 * t_new - 1.0, -t_new]), atol=1e-12)

    # Downsampling filters, and a linear trend passes the filter unchanged.
    t_new, y_new = resample(t, y, rate=5.0)
    np.testing.assert_allclose(t_new, np.arange(11) / 5.0, atol=1e-12)
    np.testing.assert_allclose(y_new, np.column_stack([3.0 * t_new - 1.0, -t_new]), atol=1e-9)

    held_t = np.array([0.0, 1.0, 2.0])
    _, held = resample(held_t, np.array([5.0, 6.0, 7.0]), rate=2.0, method="zoh")
    np.testing.assert_array_equal(held, [5.0, 5.0, 6.0, 6.0, 7.0])


def test_resample_filters_content_above_the_new_nyquist_frequency():
    fs, rate = 1000.0, 100.0
    t = np.arange(0.0, 4.0, 1.0 / fs)
    slow = np.sin(2 * np.pi * 2.0 * t)
    y = slow + 0.5 * np.sin(2 * np.pi * 130.0 * t)  # 130 Hz aliases to 30 Hz at 100 Hz

    t_new, filtered = resample(t, y, rate)
    _, aliased = resample(t, y, rate, anti_alias=False)
    target = np.sin(2 * np.pi * 2.0 * t_new)

    assert np.max(np.abs(aliased - target)) > 0.3
    interior = (t_new > 0.2) & (t_new < 3.8)  # away from the edge effects
    assert np.max(np.abs(filtered - target)[interior]) < 1e-4
    assert np.max(np.abs(filtered - target)) < 0.1


def test_resample_rejects_repeated_time_stamps_and_extrapolation():
    with pytest.raises(ValueError, match="sample 2 .* does not come after sample 1"):
        resample(np.array([0.0, 1.0, 1.0, 2.0]), np.arange(4.0), rate=1.0)
    with pytest.raises(ValueError, match="does not extrapolate"):
        resample(np.array([0.0, 1.0, 2.0]), np.arange(3.0), rate=1.0, t_end=3.0)
    with pytest.raises(ValueError, match="too short"):
        resample(np.arange(10.0), np.arange(10.0), rate=0.5)


def test_resample_at_the_records_own_rate_does_not_filter_a_jittered_record():
    rng = np.random.default_rng(3)
    n = 2000
    y = rng.standard_normal(n)
    # 100 Hz stamps whose clock runs a part in 1e9 fast or slow: the median
    # step falls a hair under or over 10 ms, and neither is a downsampling.
    for drift in (1.0 - 1e-9, 1.0 + 1e-9):
        t = np.arange(n) * 0.01 * drift
        t_new, y_new = resample(t, y, 100.0, t_start=t[0], t_end=t[-1])
        np.testing.assert_allclose(y_new, np.interp(t_new, t, y), rtol=0, atol=1e-12)
