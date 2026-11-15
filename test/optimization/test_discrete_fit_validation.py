# SPDX-License-Identifier: MIT

"""A discrete-time identified model: its free run, an output-error refinement
of an equation-error fit, and a validation report on held-out data.

The plant is a DC motor (state: winding current and speed) sampled exactly
at 10 ms under a zero-order-hold voltage, measured with white noise of
about 1 % of full scale on both states. Records are built by the exact
recurrence, independent of the simulator.

* ``free_run`` of an ``LTISystemDiscrete`` reproduces the recurrence from
  an estimated initial state, input sample ``k`` driving step ``k``.
* ``dmdc`` regresses on noisy states and is biased: its free-run residual
  on a second record is coloured. ``refine_output_error`` started from it
  leaves residuals as white as the exact plant's and parameters closer to it.
* ``validation_report`` gives the fit against a target and the whiteness of
  the residuals in one call, per channel and family-wise.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import scipy.linalg

from jaxonomy.library import Gain, LTISystem, LTISystemDiscrete, dmdc, refine_output_error
from jaxonomy.optimization import ValidationReport, free_run, validation_report

TS = 0.01
SIGMA = np.array([0.01, 0.25])  # A, rad/s: 1 % of 1 A and 0.8 % of 30 rad/s


@pytest.fixture(autouse=True)
def _quiet_simulator():
    logger = logging.getLogger("jaxonomy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    yield
    logger.setLevel(level)


def _motor():
    """Exact ZOH discretisation of the DC motor at ``TS``: ``(A, B)``, state ``[i, w]``."""
    R, L, KT, KE, J, b = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001
    Ac = np.array([[-R / L, -KE / L], [KT / J, -b / J]])
    Bc = np.array([[1.0 / L], [0.0]])
    M = scipy.linalg.expm(np.block([[Ac, Bc], [np.zeros((1, 3))]]) * TS)
    return M[:2, :2], M[:2, 2:]


A_TRUE, B_TRUE = _motor()


def _record(seed, n=2000):
    """Binary +-3 V input held for 5 samples; measured states with white noise."""
    rng = np.random.default_rng(seed)
    u = np.repeat(rng.choice([-3.0, 3.0], n // 5 + 1), 5)[:n]
    x, xs = np.zeros(2), []
    for uk in u:
        xs.append(x)
        x = A_TRUE @ x + B_TRUE[:, 0] * uk
    return np.arange(n) * TS, u, np.array(xs) + rng.normal(0.0, 1.0, (n, 2)) * SIGMA


def _model(A, B, C=None, D=None):
    C = np.eye(A.shape[0]) if C is None else C
    D = np.zeros((C.shape[0], B.shape[1])) if D is None else D
    return LTISystemDiscrete(A, B, C, D, TS, name="model")


def _report(A, B, record, C=None, **kwargs):
    model = _model(A, B, C)
    return validation_report(model, model.create_context(), *record, **kwargs)


def _param_error(A, B):
    return max(np.abs(A - A_TRUE).max(), np.abs(B - B_TRUE).max()) / max(
        np.abs(A_TRUE).max(), np.abs(B_TRUE).max()
    )


def test_discrete_fit_validation_is_exported():
    import jaxonomy.library as lib
    import jaxonomy.optimization as opt

    for name in ("refine_output_error", "OutputErrorResult"):
        assert name in lib.__all__
    for name in ("validation_report", "ValidationReport"):
        assert name in opt.__all__


def test_free_run_of_a_discrete_model_recovers_its_initial_state():
    """MIMO with feedthrough: y_k = C x_k + D u_k, x_{k+1} = A x_k + B u_k."""
    rng = np.random.default_rng(0)
    A = np.array([[0.9, 0.05], [-0.1, 0.8]])
    B = np.array([[0.1, 0.0], [0.3, -0.2]])
    C = np.array([[1.0, 0.5], [0.0, 1.0]])
    D = np.array([[0.2, 0.0], [0.0, 0.1]])
    n = 200
    t, u, x0 = np.arange(n) * TS, rng.standard_normal((n, 2)), np.array([1.5, -2.0])
    x, ys = x0.copy(), []
    for uk in u:
        ys.append(C @ x + D @ uk)
        x = A @ x + B @ uk
    ys = np.array(ys)
    model = _model(A, B, C, D)

    run = free_run(model, model.create_context(), t, u, ys)

    np.testing.assert_allclose(run.initial_state, x0, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(run.prediction, ys, rtol=0, atol=1e-9)
    np.testing.assert_allclose(run.fit, [100.0, 100.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(run.context.discrete_state), x0, atol=1e-9)


def test_free_run_of_a_model_without_state_says_so():
    model = Gain(2.0, name="no_state")
    model.input_ports[0].fix_value(0.0)
    t = np.arange(10) * TS
    with pytest.raises(ValueError, match="has no state to estimate"):
        free_run(model, model.create_context(), t, np.ones(10), np.ones(10))


def test_output_error_refinement_removes_the_noise_bias_of_dmdc():
    t, u, Y = _record(5)
    tv, uv, Yv = _record(6)
    eq = dmdc(Y[:-1].T, Y[1:].T, u[None, :-1])

    oe = refine_output_error(eq.A, eq.B, u, Y)

    assert oe.success, oe.message
    # The equation-error fit is biased by the noise on its regressors; the
    # output-error one is within the statistical error of a 20 s record.
    assert _param_error(eq.A, eq.B) > 0.015
    assert _param_error(oe.A, oe.B) < 0.005
    held_out = (tv, uv, Yv)
    biased = _report(eq.A, eq.B, held_out, max_lag=20)
    refined = _report(oe.A, oe.B, held_out, max_lag=20)
    exact = _report(A_TRUE, B_TRUE, held_out, max_lag=20)
    assert np.all(biased.whiteness.p_value < 1e-3)
    assert np.all(refined.white) and np.all(refined.whiteness.p_value > 0.3)
    np.testing.assert_allclose(refined.fit, exact.fit, atol=0.05)
    assert np.all(refined.fit > biased.fit)
    # The residual RMS is the noise level, which the default weights estimate.
    np.testing.assert_allclose(oe.rms, SIGMA, rtol=0.05)


def test_refine_output_error_with_one_measured_output():
    """Only the speed measured (C = [0, 1]), from a stable model a few % off."""
    t, u, Y = _record(7)
    tv, uv, Yv = _record(8)
    C = np.array([[0.0, 1.0]])
    oe = refine_output_error(0.98 * A_TRUE, 1.05 * B_TRUE, u, Y[:, 1], C=C)
    assert oe.success, oe.message
    assert oe.C.shape == (1, 2) and oe.D.shape == (1, 1)
    # A partial C leaves the state basis free, so compare predictions.
    held_out = (tv, uv, Yv[:, 1])
    refined = _report(oe.A, oe.B, held_out, C=C, max_lag=20)
    exact = _report(A_TRUE, B_TRUE, held_out, C=C, max_lag=20)
    assert abs(refined.fit - exact.fit) < 0.1
    assert refined.white


def test_refine_output_error_says_what_it_needs():
    t, u, Y = _record(9, n=50)
    with pytest.raises(ValueError, match="pass C"):
        refine_output_error(A_TRUE, B_TRUE, u, Y[:, 1])
    with pytest.raises(ValueError, match="u must have shape"):
        refine_output_error(A_TRUE, B_TRUE, u[:-1], Y)
    with pytest.raises(ValueError, match="start from a stable fit"):
        refine_output_error(1.5 * A_TRUE, B_TRUE, np.ones(2000), np.ones((2000, 2)))


def test_validation_report_judges_fit_and_whiteness():
    tv, uv, Yv = _record(6)
    model = _model(A_TRUE, B_TRUE)

    report = validation_report(model, model.create_context(), tv, uv, Yv,
                               fit_target=90.0, max_lag=20, confidence=0.95)

    assert isinstance(report, ValidationReport)
    assert report.fit_target == 90.0
    np.testing.assert_array_equal(report.fit_met, [True, True])
    np.testing.assert_array_equal(report.white, report.whiteness.passed)
    assert report.passed
    assert report.whiteness.lags[-1] == 20
    np.testing.assert_allclose(report.fit, report.free_run.fit)

    strict = validation_report(model, model.create_context(), tv, uv, Yv, fit_target=99.0)
    np.testing.assert_array_equal(strict.fit_met, [True, False])
    assert not strict.passed
    assert validation_report(model, model.create_context(), tv, uv, Yv).fit_met is None


def test_validation_report_gives_a_family_wise_verdict_over_its_channels():
    """Two channels each tested at 5 % fail a white residual about one time
    in ten; the family-wise verdict tests each at 2.5 % (Bonferroni)."""
    exact = _report(A_TRUE, B_TRUE, _record(31), max_lag=20)

    np.testing.assert_array_equal(exact.p_value, exact.whiteness.p_value)
    assert exact.family_wise_level == pytest.approx(0.025)
    # On this record the exact plant's current residual has p = 0.046.
    assert 0.025 < exact.p_value[0] < 0.05 < exact.p_value[1]
    assert not exact.passed and exact.family_wise_white
    tight = _report(A_TRUE, B_TRUE, _record(31), max_lag=20, confidence=0.99)
    assert tight.family_wise_level == pytest.approx(0.005) and tight.family_wise_white

    t, u, Y = _record(5)
    eq = dmdc(Y[:-1].T, Y[1:].T, u[None, :-1])
    assert not _report(eq.A, eq.B, _record(6), max_lag=20).family_wise_white


def test_validation_report_on_a_continuous_single_output_model_gives_scalars():
    tau = 0.5
    model = LTISystem(A=np.array([[-1.0 / tau]]), B=np.array([[1.0 / tau]]),
                      C=np.array([[1.0]]), D=np.array([[0.0]]), name="lag")
    model.input_ports[0].fix_value(0.0)
    rng = np.random.default_rng(1)
    n = 400
    t, u = np.arange(n) * 0.05, rng.standard_normal(n)
    a, b = np.exp(-0.05 / tau), 1.0 - np.exp(-0.05 / tau)
    x, ys = 0.7, []
    for uk in u:
        ys.append(x)
        x = a * x + b * uk
    y = np.array(ys) + rng.normal(0.0, 0.01, n)

    report = validation_report(model, model.create_context(), t, u, y, fit_target=80.0)

    assert np.ndim(report.fit) == 0 and isinstance(report.fit_met, bool)
    assert report.fit_met and report.passed, (report.fit, report.whiteness.p_value)
    # One channel: the family-wise verdict is the channel's own.
    assert report.family_wise_level == pytest.approx(0.05) and report.family_wise_white == report.white
