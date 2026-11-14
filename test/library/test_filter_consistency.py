# SPDX-License-Identifier: MIT

"""The Kalman filters report their innovation, its covariance and the state
covariance, and ``innovation_consistency`` turns the first two into a
consistency check (NIS inside its chi-square band, white innovations)."""

import numpy as np
import pytest

import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

# A lightly damped oscillator sampled at 20 Hz, driven by a held random force,
# with a noisy position sensor: the filters' own model, so a filter given the
# true Q and R is consistent.
DT = 0.05
A = np.array([[1.0, DT], [-4.0 * DT, 1.0 - 0.4 * DT]])
G = np.array([[0.5 * DT**2], [DT]])
C = np.array([[1.0, 0.0]])
Q = np.array([[0.5**2]])
R = np.array([[0.05**2]])
X0 = np.array([0.5, 0.0])
P0 = np.diag([0.01, 0.01])
N_SAMPLES = 800

OPTIONS = dict(enable_output_innovation=True, enable_output_state_covariance=True)


def _kalman(name, R=R, **kwargs):
    return lib.KalmanFilter(
        DT, A, np.zeros((2, 1)), C=C, G=G, Q=Q, R=R, x_hat_0=X0, P_hat_0=P0,
        name=name, **kwargs,
    )


def _forward(x, u):
    return jnp.asarray(A) @ x


def _observe(x, u):
    return jnp.asarray(C) @ x


def _run(filters, seed=3):
    """Run ``filters`` on the oscillator; one recorded row per sample."""
    b = jaxonomy.DiagramBuilder()
    w = b.add(lib.RandomNumber(DT, "normal", shape=(1,), name="w"))
    v = b.add(lib.RandomNumber(DT, "normal", name="v"))
    w_scale = b.add(lib.Gain(np.sqrt(Q[0, 0]), name="w_scale"))
    v_scale = b.add(lib.Gain(np.sqrt(R[0, 0]), name="v_scale"))
    plant = b.add(lib.LTISystemDiscrete(
        A, G, C, np.zeros((1, 1)), DT, initialize_states=X0, name="plant"))
    y = b.add(lib.Adder(2, name="y"))
    u = b.add(lib.Constant(jnp.zeros(1), name="u"))
    b.connect(w.output_ports[0], w_scale.input_ports[0])
    b.connect(w_scale.output_ports[0], plant.input_ports[0])
    b.connect(v.output_ports[0], v_scale.input_ports[0])
    b.connect(plant.output_ports[0], y.input_ports[0])
    b.connect(v_scale.output_ports[0], y.input_ports[1])
    signals = {"y": y.output_ports[0]}
    for f in filters:
        b.add(f)
        b.connect(u.output_ports[0], f.input_ports[0])
        b.connect(y.output_ports[0], f.input_ports[1])
        signals[f"{f.name}.x_hat"] = f.output_ports[0]
        for port in ("innovation", "innovation_covariance", "P_hat"):
            signals[f"{f.name}.{port}"] = f.get_output_port(port)
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, N_SAMPLES * DT),
        recorded_signals=signals, seed=seed,
    )
    t = np.asarray(res.time)
    # a discrete diagram records once per tick
    np.testing.assert_allclose(t, DT * np.arange(N_SAMPLES + 1), atol=1e-12)
    return {k: np.asarray(v) for k, v in res.outputs.items()}


def _numpy_kalman(y, R=R):
    """The Kalman recursion the filter documents, on the recorded measurements."""
    x_minus, P_minus = X0.copy(), P0.copy()
    out = {"x_hat": [], "innovation": [], "innovation_covariance": [], "P_hat": []}
    for y_n in y:
        S = C @ P_minus @ C.T + R
        K = P_minus @ C.T @ np.linalg.inv(S)
        nu = np.atleast_1d(y_n) - C @ x_minus
        x_plus = x_minus + K @ nu
        P_plus = (np.eye(2) - K @ C) @ P_minus
        for key, value in zip(out, (x_plus, nu, S, P_plus)):
            out[key].append(value)
        x_minus = A @ x_plus
        P_minus = A @ P_plus @ A.T + G @ Q @ G.T
    return {k: np.array(v) for k, v in out.items()}


def test_filter_outputs_are_off_by_default():
    kf = _kalman("kf")
    ekf = lib.ExtendedKalmanFilter.from_operators(
        DT, _forward, _observe, lambda t: G, lambda t: Q, lambda t: R, X0, P0)
    ukf = lib.UnscentedKalmanFilter.from_operators(
        DT, _forward, _observe, lambda t: G, lambda t: Q, lambda t: R, X0, P0)
    aekf = lib.AugmentedStateEKF(
        DT, 2, 1, lambda x, u, th: _forward(x, u), lambda x, u, th: _observe(x, u),
        lambda t: G, lambda t, x, u, th: Q, np.eye(1), lambda t: R,
        X0, P0, np.zeros(1), np.eye(1))
    assert [p.name for p in kf.output_ports] == ["out_0"]
    assert [p.name for p in ekf.output_ports] == ["out_0"]
    assert [p.name for p in ukf.output_ports] == ["out_0"]
    assert [p.name for p in aekf.output_ports] == ["x_hat", "theta_hat"]
    enabled = _kalman("kf", **OPTIONS)
    assert [p.name for p in enabled.output_ports] == [
        "out_0", "innovation", "innovation_covariance", "P_hat"]


def test_kalman_outputs_equal_a_numpy_recursion():
    out = _run([_kalman("kf", **OPTIONS)])
    ref = _numpy_kalman(out["y"])
    for key in ("x_hat", "innovation", "innovation_covariance", "P_hat"):
        np.testing.assert_allclose(out[f"kf.{key}"], ref[key], rtol=0, atol=1e-12, err_msg=key)


def test_consistency_check_is_the_outputs_and_one_call():
    out = _run([_kalman("kf", **OPTIONS), _kalman("kf_wrong_r", R=R / 100.0, **OPTIONS)])

    check = lib.innovation_consistency(out["kf.innovation"], out["kf.innovation_covariance"])
    lower, upper = check.nis_bounds
    assert lower <= check.nis_mean <= upper and check.consistent
    assert check.white and np.all(check.ljung_box_p >= 0.05)
    assert check.nis.shape == (N_SAMPLES + 1,) and np.all(check.dof == 1)

    # the check has teeth: a filter told the sensor is ten times better than it is fails it
    wrong = lib.innovation_consistency(
        out["kf_wrong_r.innovation"], out["kf_wrong_r.innovation_covariance"])
    assert not wrong.consistent and wrong.nis_mean > wrong.nis_bounds[1]


def test_nonlinear_filters_report_the_kalman_terms_on_a_linear_plant():
    ekf = lib.ExtendedKalmanFilter.from_operators(
        DT, _forward, _observe, lambda t: G, lambda t: Q, lambda t: R, X0, P0,
        name="ekf", **OPTIONS)
    ukf = lib.UnscentedKalmanFilter.from_operators(
        DT, _forward, _observe, lambda t: G, lambda t: Q, lambda t: R, X0, P0,
        name="ukf", **OPTIONS)
    # a parameter that enters neither the dynamics nor the sensor stays out of
    # the state's covariance, so the state block of P_hat is the Kalman one
    aekf = lib.AugmentedStateEKF(
        DT, 2, 1, lambda x, u, th: _forward(x, u), lambda x, u, th: _observe(x, u),
        lambda t: G, lambda t, x, u, th: Q, np.eye(1), lambda t: R,
        X0, P0, np.zeros(1), np.eye(1), name="aekf", **OPTIONS)
    out = _run([_kalman("kf", **OPTIONS), ekf, ukf, aekf])
    for name in ("ekf", "ukf", "aekf"):
        for key in ("innovation", "innovation_covariance"):
            np.testing.assert_allclose(
                out[f"{name}.{key}"], out[f"kf.{key}"], rtol=1e-9, atol=1e-12,
                err_msg=f"{name}.{key}")
    np.testing.assert_allclose(out["ekf.P_hat"], out["kf.P_hat"], rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(out["ukf.P_hat"], out["kf.P_hat"], rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(out["aekf.P_hat"][:, :2, :2], out["kf.P_hat"], rtol=1e-9, atol=1e-15)
    assert out["aekf.P_hat"].shape == (N_SAMPLES + 1, 3, 3)


def test_innovation_consistency_tests_each_channel_on_its_own_samples():
    rng = np.random.default_rng(1)
    n = 4000
    S = np.array([[2.0, 0.6], [0.6, 1.0]])
    nu = rng.multivariate_normal(np.zeros(2), S, size=n)
    covs = np.broadcast_to(S, (n, 2, 2))
    full = lib.innovation_consistency(nu, covs)
    assert full.consistent and full.white and np.all(full.dof == 2)
    np.testing.assert_allclose(full.nis, np.einsum("ni,ij,nj->n", nu, np.linalg.inv(S), nu))

    # channel 1 present every fourth sample: those samples count two channels, the others one
    gaps = nu.copy()
    gaps[np.arange(n) % 4 != 0, 1] = np.nan
    sparse = lib.innovation_consistency(gaps, covs)
    np.testing.assert_array_equal(sparse.dof, np.where(np.arange(n) % 4 == 0, 2, 1))
    alone = nu[:, 0] ** 2 / S[0, 0]
    np.testing.assert_allclose(sparse.nis[1::4], alone[1::4])
    np.testing.assert_allclose(sparse.nis[::4], full.nis[::4])
    assert sparse.consistent and sparse.white

    # a coloured sequence fails the whiteness test
    e = np.zeros(n)
    for k in range(1, n):
        e[k] = 0.5 * e[k - 1] + rng.standard_normal()
    assert not lib.innovation_consistency(e, np.ones(n)).white


def test_a_fixed_gain_filter_refuses_the_outputs():
    with pytest.raises(ValueError, match="InfiniteHorizonKalmanFilter"):
        lib.InfiniteHorizonKalmanFilter(
            DT, A, np.zeros((2, 1)), C=C, G=G, Q=Q, R=R,
            enable_output_innovation=True)
