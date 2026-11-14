# SPDX-License-Identifier: MIT

"""``per_signal_timestamps_mode="ticks"`` records each signal of a
sample-and-hold port once per tick of that port, at the tick: a discrete
Kalman filter in a continuous diagram reads one row per sample, while the
continuous signals keep the solver's steps."""

import numpy as np
import pytest
import scipy.linalg

import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.event import IntegerTime

pytestmark = pytest.mark.minimal

DT = 0.05
T_END = 20.0
N = int(round(T_END / DT))
A = np.array([[0.0, 1.0], [-4.0, -0.4]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
AD = scipy.linalg.expm(A * DT)
BD = np.linalg.solve(A, AD - np.eye(2)) @ B
Q = np.array([[0.25]])
R = np.array([[0.05**2]])
X0 = np.array([0.5, 0.0])
P0 = 0.01 * np.eye(2)
TICKS = "ticks"
# The sample instants on the simulator's integer clock, as it converts them.
SAMPLES = IntegerTime.as_decimal(np.arange(N + 1) * int(IntegerTime.from_decimal(DT)))


def _rig(slow_period=None, seeds=(2, 102)):
    """A mass-spring-damper the solver integrates, driven by a random force,
    a 20 Hz position sensor and a Kalman filter on it; optionally a second,
    slower hold of the sensor. With these seeds the solver ends some steps a
    few ulps before a sample, ahead of its update."""
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem(A, B, np.eye(2), np.zeros((2, 1)), initialize_states=X0, name="plant"))
    force = b.add(lib.WhiteNoise(0.01, noise_power=0.25, shape=(1,), seed=seeds[0], name="force"))
    position = b.add(lib.FeedthroughBlock(lambda s: s[:1], name="position"))
    noise = b.add(lib.RandomNumber(DT, "normal", shape=(1,), seed=seeds[1], name="noise"))
    scale = b.add(lib.Gain(np.sqrt(R[0, 0]), name="scale"))
    total = b.add(lib.Adder(2, name="total"))
    sensor = b.add(lib.ZeroOrderHold(DT, name="sensor"))
    u = b.add(lib.Constant(jnp.zeros(1), name="u"))
    kf = b.add(lib.KalmanFilter(
        DT, AD, BD, C=C, G=BD, Q=Q, R=R, x_hat_0=X0, P_hat_0=P0,
        enable_output_innovation=True, name="kf"))
    b.connect(force.output_ports[0], plant.input_ports[0])
    b.connect(plant.output_ports[0], position.input_ports[0])
    b.connect(noise.output_ports[0], scale.input_ports[0])
    b.connect(position.output_ports[0], total.input_ports[0])
    b.connect(scale.output_ports[0], total.input_ports[1])
    b.connect(total.output_ports[0], sensor.input_ports[0])
    b.connect(u.output_ports[0], kf.input_ports[0])
    b.connect(sensor.output_ports[0], kf.input_ports[1])
    signals = {
        "x": plant.output_ports[0],
        "y": sensor.output_ports[0],
        "x_hat": kf.output_ports[0],
        "innovation": kf.get_output_port("innovation"),
    }
    if slow_period is not None:
        slow = b.add(lib.ZeroOrderHold(slow_period, name="slow"))
        b.connect(sensor.output_ports[0], slow.input_ports[0])
        signals["slow"] = slow.output_ports[0]
    return b.build(), signals


def _simulate(diagram, signals, mode=TICKS, **options):
    return jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, T_END), recorded_signals=signals,
        options=jaxonomy.SimulatorOptions(
            per_signal_timestamps=True, per_signal_timestamps_mode=mode, **options),
    )


def _numpy_kalman(y):
    x_minus, P_minus = X0.copy(), P0.copy()
    x_hat = []
    for y_n in y:
        K = P_minus @ C.T @ np.linalg.inv(C @ P_minus @ C.T + R)
        x_plus = x_minus + K @ (y_n - C @ x_minus)
        P_plus = (np.eye(2) - K @ C) @ P_minus
        x_hat.append(x_plus)
        x_minus = AD @ x_plus
        P_minus = AD @ P_plus @ AD.T + BD @ Q @ BD.T
    return np.array(x_hat)


def test_a_sampled_filter_records_one_row_per_sample_at_the_sample_times():
    diagram, signals = _rig()
    res = _simulate(diagram, signals, buffer_length=40_000)
    # the run recorded steps that end just short of a sample: a tick told
    # from the time alone would take those for it
    t_all = np.asarray(res.time)
    nearest = SAMPLES[np.minimum(np.searchsorted(SAMPLES, t_all), N)]
    assert np.any((nearest > t_all) & (nearest - t_all < 1e-9))
    for name in ("y", "x_hat", "innovation"):
        t = np.asarray(res.time_for(name))
        assert len(res.outputs[name]) == len(t), name
        np.testing.assert_array_equal(t, SAMPLES, err_msg=name)
    # each row is the corrected estimate of its sample: the filter's recursion
    # on the recorded measurements, from the first row on
    np.testing.assert_allclose(
        res.outputs["x_hat"], _numpy_kalman(np.asarray(res.outputs["y"])), rtol=0, atol=1e-12)
    # the solver's own steps are still recorded for the continuous signal
    t_x = np.asarray(res.time_for("x"))
    assert len(t_x) > 3 * N and len(res.outputs["x"]) == len(t_x)


def test_a_signal_is_recorded_at_its_own_rate():
    diagram, signals = _rig(slow_period=0.2)
    res = _simulate(diagram, signals, buffer_length=40_000)
    slow_t = np.asarray(res.time_for("slow"))
    np.testing.assert_allclose(slow_t, 0.2 * np.arange(int(T_END / 0.2) + 1), rtol=0, atol=1e-12)
    # the slow hold samples the sensor on its own ticks
    fast_t = np.asarray(res.time_for("y"))
    every_fourth = np.asarray(res.outputs["y"])[::4]
    np.testing.assert_array_equal(np.asarray(res.outputs["slow"]), every_fourth)
    assert len(fast_t) == N + 1


def test_ticks_do_not_depend_on_the_global_buffer():
    """The run's own buffer overflows and is decimated; the ticks are not."""
    diagram, signals = _rig()
    signals = {k: signals[k] for k in ("y", "x_hat")}
    with pytest.warns(UserWarning, match="recording buffer"):
        res = _simulate(diagram, signals, buffer_length=500)
    assert len(res.time) <= 500
    np.testing.assert_array_equal(res.time_for("x_hat"), SAMPLES)
    np.testing.assert_allclose(
        res.outputs["x_hat"], _numpy_kalman(np.asarray(res.outputs["y"])), rtol=0, atol=1e-12)
