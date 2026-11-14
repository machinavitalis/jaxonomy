# SPDX-License-Identifier: MIT

"""A ``Sensor`` built from datasheet figures has the Allan deviation those
figures predict (IEEE Std 952-1997), and quantises, delays, drops samples and
takes its seed as documented."""

import numpy as np
import pytest

import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal

FLOOR = np.sqrt(2 * np.log(2) / np.pi)  # the Allan floor per unit of bias instability


def _run(sensors, t_end, true_value=None, seed=0):
    """Simulate ``sensors`` measuring ``true_value`` (a block; 0 if None)."""
    b = jaxonomy.DiagramBuilder()
    source = b.add(true_value if true_value is not None else lib.Constant(0.0, name="still"))
    signals = {}
    for s in sensors:
        b.add(s)
        b.connect(source.output_ports[0], s.input_ports[0])
        signals[s.name] = s.output_ports[0]
        signals[f"{s.name}.valid"] = s.get_output_port("valid")
    d = b.build()
    n = int(round(t_end / sensors[0].dt))
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end), recorded_signals=signals, seed=seed,
        options=jaxonomy.SimulatorOptions(buffer_length=n + 10, max_major_steps=2 * n + 10),
    )
    return np.asarray(res.time), {k: np.asarray(v) for k, v in res.outputs.items()}


def _slope(tau, adev):
    return np.polyfit(np.log(tau), np.log(adev), 1)[0]


def test_sensor_allan_deviation_matches_its_datasheet_figures():
    """A gyro at rest, 10 Hz for 20 000 s: the white noise, the bias
    instability and the rate random walk each give their IEEE 952 curve, and
    together their sum. Where the run holds at least 2000 clusters the
    estimate is within 5 % of the prediction, and within 15 % where it holds
    at least 200 (the overlapping estimator scatters by about 2 % and 5 %
    there)."""
    dt, t_end = 0.1, 20000.0
    # deg/s/sqrt(Hz), deg/s, deg/s/sqrt(s): the white noise meets the floor at
    # 1 s and the random walk meets it at 100 s
    N, B, K = 0.01, 0.01 / FLOOR, 0.01 * np.sqrt(3 / 100)
    figures = {
        "white": dict(noise_density=N),
        "bias": dict(bias_instability=B),
        "walk": dict(rate_random_walk=K),
        "all": dict(noise_density=N, bias_instability=B, rate_random_walk=K,
                    quantization_step=1e-4),
    }
    _, out = _run([lib.Sensor(dt, name=k, **f) for k, f in figures.items()], t_end, seed=4)
    predicted = {
        "white": lambda tau: N / np.sqrt(tau),
        "bias": lambda tau: FLOOR * B + 0 * tau,
        "walk": lambda tau: K * np.sqrt(tau / 3),
        "all": lambda tau: np.sqrt(N**2 / tau + (FLOOR * B) ** 2 + K**2 * tau / 3),
    }
    # the flicker model is flat from about 30 samples, the discrete walk is
    # the continuous one from about 5
    shortest = {"white": dt, "bias": 30 * dt, "walk": 5 * dt, "all": dt}
    for name in figures:
        taus = np.geomspace(shortest[name], t_end / 200, 20)
        tau, adev = lib.allan_deviation(out[name], dt, taus)
        error = np.abs(adev / predicted[name](tau) - 1.0)
        many = tau <= t_end / 2000
        assert np.all(error[many] <= 0.05), (name, tau[many], error[many])
        assert np.all(error[~many] <= 0.15), (name, tau[~many], error[~many])

    tau, adev = lib.allan_deviation(out["white"], dt, np.geomspace(dt, 10.0, 10))
    assert abs(_slope(tau, adev) + 0.5) < 0.02
    tau, adev = lib.allan_deviation(out["bias"], dt, np.geomspace(3.0, 100.0, 10))
    assert abs(_slope(tau, adev)) < 0.05
    tau, adev = lib.allan_deviation(out["walk"], dt, np.geomspace(0.5, 100.0, 10))
    assert abs(_slope(tau, adev) - 0.5) < 0.05


def test_sensor_quantizes_to_its_step():
    lsb = 2 * 250.0 / 2**16  # +-250 deg/s over 16 bits
    sensor = lib.Sensor(0.01, noise_density=0.05, quantization_step=lsb, name="adc")
    _, out = _run([sensor], 10.0, true_value=lib.Sine(amplitude=3.0, frequency=2.0))
    codes = out["adc"] / lsb
    np.testing.assert_allclose(codes, np.round(codes), rtol=0, atol=1e-9)
    assert len(np.unique(np.round(codes))) > 100


@pytest.mark.parametrize("latency", [0.0, 0.05])
def test_sensor_delivers_after_its_latency(latency):
    dt, step_at = 0.01, 0.5
    sensor = lib.Sensor(dt, latency=latency, name="s")
    t, out = _run([sensor], 1.0, true_value=lib.Step(0.0, 1.0, step_at))
    ticks = np.isclose(t / dt, np.round(t / dt), atol=1e-6)
    t, y, valid = t[ticks], out["s"][ticks], out["s.valid"][ticks]
    first = t[np.argmax(y > 0.5)]
    assert abs(first - (step_at + latency)) < 1e-9
    # nothing is delivered while the first measurement is in flight
    np.testing.assert_array_equal(valid, t >= latency - 1e-9)


def test_sensor_dropout_holds_the_output_and_drops_the_flag():
    dt, p = 0.01, 0.2
    sensor = lib.Sensor(dt, noise_density=0.1, dropout_probability=p, name="s")
    t, out = _run([sensor], 50.0)
    y, valid = out["s"], out["s.valid"]
    n = len(valid)
    # the fraction lost is p, within four standard deviations of a binomial count
    assert abs(np.mean(~valid) - p) < 4 * np.sqrt(p * (1 - p) / n)
    lost = np.flatnonzero(~valid[1:]) + 1
    np.testing.assert_array_equal(y[lost], y[lost - 1])
    # a delivered sample is new: white noise never repeats a value
    kept = np.flatnonzero(valid[1:]) + 1
    assert np.all(y[kept] != y[kept - 1])


def test_sensor_takes_the_job_seed():
    def run(seed, own=None):
        sensor = lib.Sensor(0.1, noise_density=1.0, bias_instability=0.1, seed=own, name="s")
        return _run([sensor], 5.0, seed=seed)[1]["s"]

    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))
    # a seed of its own wins over the job seed
    np.testing.assert_array_equal(run(3, own=11), run(4, own=11))
    b = jaxonomy.DiagramBuilder()
    still = b.add(lib.Constant(0.0, name="still"))
    sensor = b.add(lib.Sensor(0.1, noise_density=1.0, name="unseeded"))
    b.connect(still.output_ports[0], sensor.input_ports[0])
    d = b.build()
    d.create_context()
    assert jaxonomy.simulation.unseeded_random_blocks(d) == ["unseeded"]


def test_sensor_rejects_a_latency_off_its_sample_grid():
    with pytest.raises(BlockParameterError, match="whole number of sample periods"):
        lib.Sensor(0.01, latency=0.015)


def test_allan_deviation_of_a_white_sequence():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200_000)
    tau, adev = lib.allan_deviation(y, 0.5, [0.5, 5.0, 50.0])
    np.testing.assert_allclose(tau, [0.5, 5.0, 50.0])
    # white samples of variance 1: sigma(tau)^2 = dt / tau
    np.testing.assert_allclose(adev, np.sqrt(0.5 / tau), rtol=0.03)
    # a constant offset does not change it, and channels are independent
    _, both = lib.allan_deviation(np.stack([y, y + 100.0], axis=1), 0.5, [5.0])
    np.testing.assert_allclose(both[0, 0], both[0, 1], rtol=1e-9)
    with pytest.raises(ValueError, match="cluster times"):
        lib.allan_deviation(y, 0.5, [0.1])


def test_a_filter_skips_the_samples_a_sensor_drops():
    dt = 0.01
    A = np.array([[1.0, dt], [-4.0 * dt, 1.0 - 0.4 * dt]])
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystemDiscrete(
        A, np.zeros((2, 1)), np.array([[1.0, 0.0]]), np.zeros((1, 1)), dt,
        initialize_states=np.array([0.5, 0.0]), name="plant"))
    u = b.add(lib.Constant(np.zeros(1), name="u"))
    sensor = b.add(lib.Sensor(
        dt, noise_density=0.002, dropout_probability=0.3, shape=(1,), name="s"))
    kf = b.add(lib.KalmanFilter(
        dt, A, np.zeros((2, 1)), C=np.array([[1.0, 0.0]]), G=np.eye(2),
        Q=1e-6 * np.eye(2), R=np.array([[0.02**2]]), x_hat_0=np.array([0.4, 0.0]),
        P_hat_0=0.1 * np.eye(2), enable_validity=True, name="kf"))
    b.connect(u.output_ports[0], plant.input_ports[0])
    b.connect(plant.output_ports[0], sensor.input_ports[0])
    b.connect(u.output_ports[0], kf.input_ports[0])
    b.connect(sensor.output_ports[0], kf.input_ports[1])
    b.connect(sensor.get_output_port("valid"), kf.input_ports[2])
    d = b.build()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 2.0), seed=1, recorded_signals={
        "x_hat": kf.output_ports[0], "valid": sensor.get_output_port("valid")})
    x_hat = np.asarray(res.outputs["x_hat"])
    valid = np.asarray(res.outputs["valid"])[:, 0]
    # on a lost sample the filter only propagates; on a delivered one it corrects
    lost = np.flatnonzero(~valid[1:]) + 1
    kept = np.flatnonzero(valid[1:]) + 1
    assert 30 < len(lost) < 90
    np.testing.assert_allclose(x_hat[lost], x_hat[lost - 1] @ A.T, rtol=1e-12, atol=1e-14)
    assert np.all(np.abs(x_hat[kept] - x_hat[kept - 1] @ A.T).max(axis=1) > 1e-9)
