# SPDX-License-Identifier: MIT

"""A Kalman filter with a validity input leaves a measurement channel out of an
update when its flag drops or its value is NaN, exactly as if the channel's row
of the observation model and of R were removed: sensors at several rates fuse
without a time-dependent R, and a sensor that freezes stops pulling the
estimate."""

import numpy as np
import pytest

import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

# A lightly damped oscillator at 100 Hz, driven by a held random force and
# measured three ways: position at 100 Hz, velocity at 25 Hz, and position
# again, more accurately, at 5 Hz.
DT = 0.01
A = np.array([[1.0, DT], [-4.0 * DT, 1.0 - 0.4 * DT]])
G = np.array([[0.5 * DT**2], [DT]])
Q = np.array([[0.5**2]])
X0 = np.array([0.5, 0.0])
P0 = np.diag([0.01, 0.01])
C3 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
SIGMA = np.array([0.2, 0.05, 0.02])
STRIDE = (1, 4, 20)  # each sensor's period, in filter ticks
R3 = np.diag(SIGMA**2)
OUTPUTS = dict(enable_output_innovation=True, enable_output_state_covariance=True)
FILTERS = ("kf", "ekf", "ukf", "aekf")


def _forward(x, u):
    return jnp.asarray(A) @ x


def _filters(rows, prefix="", **kwargs):
    """The four filters on the oscillator, given the sensor rows ``rows``."""
    C, R = C3[rows], R3[np.ix_(rows, rows)]
    Cj = jnp.asarray(C)
    return {
        f"{prefix}kf": lib.KalmanFilter(
            DT, A, np.zeros((2, 1)), C=C, G=G, Q=Q, R=R, x_hat_0=X0, P_hat_0=P0,
            name=f"{prefix}kf", **kwargs),
        f"{prefix}ekf": lib.ExtendedKalmanFilter.from_operators(
            DT, _forward, lambda x, u: Cj @ x, lambda t: G, lambda t: Q,
            lambda t: R, X0, P0, name=f"{prefix}ekf", **kwargs),
        f"{prefix}ukf": lib.UnscentedKalmanFilter.from_operators(
            DT, _forward, lambda x, u: Cj @ x, lambda t: G, lambda t: Q,
            lambda t: R, X0, P0, name=f"{prefix}ukf", **kwargs),
        f"{prefix}aekf": lib.AugmentedStateEKF(
            DT, 2, 1, lambda x, u, th: _forward(x, u), lambda x, u, th: Cj @ x,
            lambda t: G, lambda t, x, u, th: Q, np.eye(1), lambda t: R,
            X0, P0, np.zeros(1), np.eye(1), name=f"{prefix}aekf", **kwargs),
    }


def _plant(b):
    """The oscillator; returns the port of its state ``[position, velocity]``."""
    w = b.add(lib.RandomNumber(DT, "normal", shape=(1,), seed=7, name="w"))
    w_scale = b.add(lib.Gain(np.sqrt(Q[0, 0]), name="w_scale"))
    plant = b.add(lib.LTISystemDiscrete(
        A, G, np.eye(2), np.zeros((2, 1)), DT, initialize_states=X0, name="plant"))
    b.connect(w.output_ports[0], w_scale.input_ports[0])
    b.connect(w_scale.output_ports[0], plant.input_ports[0])
    return plant.output_ports[0]


def _sensors(b, x, strides=STRIDE):
    """The three sensors, each sampled and held at its own period; returns
    the port of the measurement vector."""
    mux = b.add(lib.Multiplexer(3, name="y"))
    for i, (row, sigma, stride) in enumerate(zip(C3, SIGMA, strides)):
        period = DT * stride
        noise = b.add(lib.RandomNumber(period, "normal", seed=20 + i, name=f"v{i}"))
        true = b.add(lib.FeedthroughBlock(
            lambda s, row=row: jnp.atleast_1d(jnp.dot(row, s)), name=f"true{i}"))
        scale = b.add(lib.Gain(sigma, name=f"scale{i}"))
        total = b.add(lib.Adder(2, name=f"sum{i}"))
        hold = b.add(lib.ZeroOrderHold(period, name=f"sensor{i}"))
        b.connect(x, true.input_ports[0])
        b.connect(noise.output_ports[0], scale.input_ports[0])
        b.connect(true.output_ports[0], total.input_ports[0])
        b.connect(scale.output_ports[0], total.input_ports[1])
        b.connect(total.output_ports[0], hold.input_ports[0])
        b.connect(hold.output_ports[0], mux.input_ports[i])
    return mux.output_ports[0]


def _connect(b, u, filters, y, valid=None):
    signals = {}
    for name, f in filters.items():
        b.add(f)
        b.connect(u, f.input_ports[0])
        b.connect(y, f.input_ports[1])
        if valid is not None:
            b.connect(valid, f.input_ports[2])
        signals[f"{name}.x_hat"] = f.output_ports[0]
        for port in ("innovation", "innovation_covariance", "P_hat"):
            signals[f"{name}.{port}"] = f.get_output_port(port)
    return signals


def _simulate(b, signals, t_end):
    d = b.build()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, t_end), recorded_signals=signals)
    t = np.asarray(res.time)
    # a discrete diagram records once per filter tick
    np.testing.assert_allclose(t, DT * np.arange(len(t)), atol=1e-9)
    return t, {k: np.asarray(v) for k, v in res.outputs.items()}


@pytest.mark.parametrize("dropped", ["flag", "nan"])
def test_a_channel_left_out_equals_the_filter_without_its_row(dropped):
    b = jaxonomy.DiagramBuilder()
    y = _sensors(b, _plant(b), strides=(1, 1, 1))
    u = b.add(lib.Constant(jnp.zeros(1), name="u")).output_ports[0]
    if dropped == "flag":
        valid = b.add(lib.Constant(jnp.array([True, False, True]), name="valid"))
        measured = y
    else:
        valid = b.add(lib.Constant(jnp.array([True, True, True]), name="valid"))
        blank = b.add(lib.FeedthroughBlock(lambda v: v.at[1].set(jnp.nan), name="blank"))
        b.connect(y, blank.input_ports[0])
        measured = blank.output_ports[0]
    pick = b.add(lib.FeedthroughBlock(lambda v: v[jnp.array([0, 2])], name="pick"))
    b.connect(y, pick.input_ports[0])
    signals = _connect(
        b, u, _filters([0, 1, 2], enable_validity=True, **OUTPUTS), measured,
        valid.output_ports[0])
    signals.update(_connect(b, u, _filters([0, 2], prefix="rows02_", **OUTPUTS), pick.output_ports[0]))
    _, out = _simulate(b, signals, 1.0)

    for name in FILTERS:
        ref = f"rows02_{name}"
        for key in ("x_hat", "P_hat"):
            np.testing.assert_allclose(
                out[f"{name}.{key}"], out[f"{ref}.{key}"], rtol=1e-10, atol=1e-13,
                err_msg=f"{name}.{key}")
        nu = out[f"{name}.innovation"]
        assert np.all(np.isnan(nu[:, 1])), name
        np.testing.assert_allclose(nu[:, [0, 2]], out[f"{ref}.innovation"], rtol=1e-10, atol=1e-13)


def test_a_filter_with_every_channel_left_out_only_propagates():
    b = jaxonomy.DiagramBuilder()
    y = _sensors(b, _plant(b))
    u = b.add(lib.Constant(jnp.zeros(1), name="u")).output_ports[0]
    valid = b.add(lib.Constant(jnp.zeros(3, dtype=bool), name="valid"))
    signals = _connect(b, u, _filters([0, 1, 2], enable_validity=True, **OUTPUTS), y,
                       valid.output_ports[0])
    t, out = _simulate(b, signals, 0.5)
    x, P = X0.copy(), P0.copy()
    x_ref, P_ref = [], []
    for _ in t:
        x_ref.append(x)
        P_ref.append(P)
        x, P = A @ x, A @ P @ A.T + G @ Q @ G.T
    for name in FILTERS:
        np.testing.assert_allclose(out[f"{name}.x_hat"], x_ref, rtol=1e-10, atol=1e-13)
        P_hat = out[f"{name}.P_hat"][:, :2, :2]  # the augmented filter's state block
        np.testing.assert_allclose(P_hat, P_ref, rtol=1e-10, atol=1e-13)
        assert np.all(np.isnan(out[f"{name}.innovation"]))


def test_three_rate_fusion_uses_validity_flags():
    """Each sensor's flag is set on the filter ticks it samples on; the filters
    keep one constant R."""
    b = jaxonomy.DiagramBuilder()
    x = _plant(b)
    y = _sensors(b, x)
    u = b.add(lib.Constant(jnp.zeros(1), name="u")).output_ports[0]
    clock = b.add(lib.Clock(name="clock"))
    fresh = b.add(lib.FeedthroughBlock(
        lambda t: jnp.round(t / DT) % jnp.array(STRIDE) == 0, name="fresh"))
    b.connect(clock.output_ports[0], fresh.input_ports[0])
    signals = _connect(b, u, _filters([0, 1, 2], enable_validity=True, **OUTPUTS), y,
                       fresh.output_ports[0])
    signals.update(y=y, valid=fresh.output_ports[0], x=x)
    t, out = _simulate(b, signals, 4.0)

    flags = out["valid"]
    ticks = np.arange(len(t))
    np.testing.assert_array_equal(flags, np.stack([ticks % s == 0 for s in STRIDE], axis=1))

    # the multi-rate Kalman recursion: at each tick, the rows of the sensors that sampled
    x_minus, P_minus = X0.copy(), P0.copy()
    x_ref = []
    for y_n, f_n in zip(out["y"], flags):
        C, R = C3[f_n], R3[np.ix_(f_n, f_n)]
        K = P_minus @ C.T @ np.linalg.inv(C @ P_minus @ C.T + R)
        x_plus = x_minus + K @ (y_n[f_n] - C @ x_minus)
        P_plus = (np.eye(2) - K @ C) @ P_minus
        x_ref.append(x_plus)
        x_minus, P_minus = A @ x_plus, A @ P_plus @ A.T + G @ Q @ G.T
    np.testing.assert_allclose(out["kf.x_hat"], x_ref, rtol=1e-9, atol=1e-12)
    for name in ("ekf", "ukf", "aekf"):
        np.testing.assert_allclose(out[f"{name}.x_hat"], out["kf.x_hat"], rtol=1e-8, atol=1e-11)

    # the fused position beats the best sensor alone, and the innovations of a
    # slow channel are present on its own ticks only
    err = out["kf.x_hat"][:, 0] - out["x"][:, 0]
    assert np.sqrt(np.mean(err[100:] ** 2)) < SIGMA[2]
    nu = out["kf.innovation"]
    np.testing.assert_array_equal(np.isfinite(nu), flags)


def test_a_sensor_that_freezes_and_drops_its_flag_stops_pulling_the_estimate():
    outage = (1.0, 1.5)
    b = jaxonomy.DiagramBuilder()
    x = _plant(b)
    y = _sensors(b, x, strides=(1, 1, 1))
    u = b.add(lib.Constant(jnp.zeros(1), name="u")).output_ports[0]
    position = b.add(lib.FeedthroughBlock(lambda v: v[:1], name="position"))
    b.connect(y, position.input_ports[0])
    # the sensor freezes at its last sample and drops its flag for the outage
    clock = b.add(lib.Clock(name="clock"))
    ok = b.add(lib.FeedthroughBlock(
        lambda t: jnp.atleast_1d((t < outage[0]) | (t >= outage[1])), name="ok"))
    gate = b.add(lib.IfThenElse(name="gate"))
    last = b.add(lib.UnitDelay(DT, jnp.array([X0[0]]), name="last"))
    b.connect(clock.output_ports[0], ok.input_ports[0])
    b.connect(ok.output_ports[0], gate.input_ports[0])
    b.connect(position.output_ports[0], gate.input_ports[1])
    b.connect(last.output_ports[0], gate.input_ports[2])
    b.connect(gate.output_ports[0], last.input_ports[0])

    kw = dict(C=C3[:1], G=G, Q=Q, R=R3[:1, :1], x_hat_0=X0, P_hat_0=P0, **OUTPUTS)
    naive = b.add(lib.KalmanFilter(DT, A, np.zeros((2, 1)), name="naive", **kw))
    aware = b.add(lib.KalmanFilter(DT, A, np.zeros((2, 1)), name="aware", enable_validity=True, **kw))
    for f in (naive, aware):
        b.connect(u, f.input_ports[0])
        b.connect(gate.output_ports[0], f.input_ports[1])
    b.connect(ok.output_ports[0], aware.input_ports[2])
    signals = {"x": x, "y": gate.output_ports[0], "naive": naive.output_ports[0],
               "aware": aware.output_ports[0], "aware.P_hat": aware.get_output_port("P_hat")}
    t, out = _simulate(b, signals, 2.0)

    inside = (t >= outage[0] - 1e-9) & (t < outage[1] - 1e-9)
    rows = np.flatnonzero(inside)
    assert len(rows) == 50 and np.all(out["y"][rows] == out["y"][rows[0] - 1])
    # inside the outage the aware filter only propagates: nothing pulls it
    np.testing.assert_allclose(
        out["aware"][rows], out["aware"][rows - 1] @ A.T, rtol=1e-12, atol=1e-14)
    # and its error stays inside the covariance it reports
    err_aware = out["aware"][:, 0] - out["x"][:, 0]
    err_naive = out["naive"][:, 0] - out["x"][:, 0]
    sigma = np.sqrt(out["aware.P_hat"][:, 0, 0])
    assert np.all(np.abs(err_aware[rows]) <= 3.0 * sigma[rows])
    # while the filter that trusts the frozen value is pulled out of it
    assert np.any(np.abs(err_naive[rows]) > 3.0 * sigma[rows])


def _kinematics():
    """A planar vehicle driven by an IMU, drawn as a diagram: state
    ``[x, y, theta, vx, vy]``, input ``[rate, fx, fy]`` in the body frame,
    output ``[x, y, y]``."""
    b = jaxonomy.DiagramBuilder()
    imu_in = b.add(lib.IOPort(name="imu"))
    y_out = b.add(lib.IOPort(name="y"))
    xs = b.add(lib.Integrator(np.zeros(5), name="xs"))
    state = b.add(lib.Demultiplexer(5, name="state"))
    imu = b.add(lib.Demultiplexer(3, name="imu_channels"))
    b.connect(imu_in.output_ports[0], imu.input_ports[0])
    b.connect(xs.output_ports[0], state.input_ports[0])
    cos = b.add(lib.Trigonometric("cos", name="cos"))
    sin = b.add(lib.Trigonometric("sin", name="sin"))
    b.connect(state.output_ports[2], cos.input_ports[0])
    b.connect(state.output_ports[2], sin.input_ports[0])
    terms = []
    for i, (u, k) in enumerate([(cos, 1), (sin, 2), (sin, 1), (cos, 2)]):
        p = b.add(lib.Product(2, name=f"term{i}"))
        b.connect(u.output_ports[0], p.input_ports[0])
        b.connect(imu.output_ports[k], p.input_ports[1])
        terms.append(p)
    ax = b.add(lib.Adder(2, operators="+-", name="ax"))
    ay = b.add(lib.Adder(2, name="ay"))
    for adder, (p, q) in ((ax, terms[:2]), (ay, terms[2:])):
        b.connect(p.output_ports[0], adder.input_ports[0])
        b.connect(q.output_ports[0], adder.input_ports[1])
    xdot = b.add(lib.Multiplexer(5, name="xdot"))
    sources = [state.output_ports[3], state.output_ports[4], imu.output_ports[0]]
    for i, source in enumerate(sources + [ax.output_ports[0], ay.output_ports[0]]):
        b.connect(source, xdot.input_ports[i])
    b.connect(xdot.output_ports[0], xs.input_ports[0])
    measured = b.add(lib.Multiplexer(3, name="measured"))
    for i, k in enumerate([0, 1, 1]):
        b.connect(state.output_ports[k], measured.input_ports[i])
    b.connect(measured.output_ports[0], y_out.input_ports[0])
    b.export_input(imu_in.input_ports[0], "imu")
    b.export_output(y_out.output_ports[0], "y")
    return b.build(name="kinematics")


def test_a_flag_from_the_time_since_a_slow_tick_compiles_beside_an_ekf():
    """A 5 Hz sensor flagged fresh on the 100 Hz filter ticks within half a
    tick of its last sample, ``t - last_tick < dt / 2``, beside an EKF whose
    plant is a diagram: the model compiles and the flag is set on every 20th
    tick only."""
    slow, n = 0.2, 200
    b = jaxonomy.DiagramBuilder()
    clock = b.add(lib.Clock(name="clock"))
    tick = b.add(lib.DiscreteClock(slow, name="tick"))
    held = b.add(lib.RateTransition(slow, DT, name="tick_held"))
    since = b.add(lib.Adder(2, operators="+-", name="since"))
    half = b.add(lib.Constant(0.5 * DT, name="half"))
    fresh = b.add(lib.Comparator(operator="<", name="fresh"))
    b.connect(tick.output_ports[0], held.input_ports[0])
    b.connect(clock.output_ports[0], since.input_ports[0])
    b.connect(held.output_ports[0], since.input_ports[1])
    b.connect(since.output_ports[0], fresh.input_ports[0])
    b.connect(half.output_ports[0], fresh.input_ports[1])
    valid = b.add(lib.Multiplexer(3, name="valid"))
    for i in range(3):
        b.connect(fresh.output_ports[0], valid.input_ports[i])
    imu = b.add(lib.Constant(np.array([0.01, 0.1, 0.0]), name="imu"))
    fix = b.add(lib.Constant(np.array([0.0, 1.0, 1.0]), name="fix"))
    ekf = b.add(lib.ExtendedKalmanFilter.for_continuous_plant(
        _kinematics(), DT, G_func=np.eye(5), Q_func=np.eye(5) * 1e-6,
        R_func=np.eye(3), x_hat_0=np.zeros(5), P_hat_0=np.eye(5),
        discretized_noise=True, enable_validity=True, name="ekf"))
    b.connect(imu.output_ports[0], ekf.input_ports[0])
    b.connect(fix.output_ports[0], ekf.input_ports[1])
    b.connect(valid.output_ports[0], ekf.input_ports[2])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, n * DT),
        options=jaxonomy.SimulatorOptions(
            max_major_step_length=DT, max_major_steps=4 * n + 100, buffer_length=n + 100),
        results_options=jaxonomy.simulation.ResultsOptions(
            mode=jaxonomy.simulation.ResultsMode.fixed_interval, fixed_results_interval=DT),
        recorded_signals={"x_hat": ekf.output_ports[0], "valid": valid.output_ports[0]})
    t = np.asarray(res.time)
    np.testing.assert_allclose(t, DT * np.arange(n + 1), atol=1e-9)
    flags = np.asarray(res.outputs["valid"])
    expected = (np.arange(n + 1) % 20 == 0)[:, None].repeat(3, axis=1)
    np.testing.assert_array_equal(flags, expected)
    assert np.all(np.isfinite(np.asarray(res.outputs["x_hat"])))
