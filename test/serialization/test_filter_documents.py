# SPDX-License-Identifier: MIT
"""Nonlinear Kalman filters placed from a model document.

An extended or unscented filter built with ``for_continuous_plant`` on a
``Diagram`` plant, with G, Q and R as arrays, is written with its plant as an
inline sub-diagram of its node; the strict loader builds it back from literals
alone. These tests take two estimation problems all the way through a
document: a battery's state of charge from its terminal voltage (the plant
drawn from library blocks, its input smaller than its process noise), and a
vehicle's pose from an IMU at 100 Hz, a barometer at 25 Hz and a GPS at 5 Hz
(the slow sensors bridged by rate transitions and flagged fresh on the filter
ticks their samples reach it, through the filter's validity input).
"""

from __future__ import annotations

import json
import re

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation import (
    ResultsMode,
    ResultsOptions,
    SimulatorOptions,
    rate_groups,
)

pytestmark = pytest.mark.minimal


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _round_trip(diagram):
    """The document of ``diagram``, the diagram the strict loader builds from
    it, and whether exporting that again gives the same document."""
    model, _ = convert(diagram)
    text = json.dumps(model.to_dict())
    loaded = load_model_strict(json.loads(text)).diagram
    again, _ = convert(loaded)
    return text, loaded, json.dumps(again.to_dict()) == text


def _fixed_grid(dt, t_end, **kwargs):
    n = int(round(t_end / dt))
    return (
        SimulatorOptions(
            max_major_step_length=dt,
            max_major_steps=4 * n + 100,
            buffer_length=n + 100,
            **kwargs,
        ),
        ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=dt),
    )


# --- a battery's state of charge ---------------------------------------------

SOC = np.linspace(0.0, 1.0, 11)
OCV = np.array([3.00, 3.45, 3.58, 3.65, 3.70, 3.76, 3.84, 3.93, 4.03, 4.12, 4.20])
R1, C1 = 0.015, 2000.0  # ohm, farad: a 30 s RC branch
SIG_V = 0.005  # V, the voltage sensor's noise


def _cell(soc0, capacity_ah, rs, name):
    """An equivalent-circuit cell in library blocks: state ``[soc, v_rc]``,
    input the discharge current (scalar), output the terminal voltage. Its
    ports are IOPort blocks, so a group of it keeps their names through a
    document."""
    b = DiagramBuilder()
    current = b.add(library.IOPort(name="current"))
    terminal = b.add(library.IOPort(name="vt"))
    x = b.add(library.Integrator(np.array([soc0, 0.0]), name="x"))
    split = b.add(library.Demultiplexer(2, name="split"))
    dsoc = b.add(library.Gain(-1.0 / (3600.0 * capacity_ah), name="dsoc"))
    decay = b.add(library.Gain(-1.0 / (R1 * C1), name="decay"))
    charge = b.add(library.Gain(1.0 / C1, name="charge"))
    dvrc = b.add(library.Adder(2, name="dvrc"))
    xdot = b.add(library.Multiplexer(2, name="xdot"))
    ocv = b.add(library.LookupTable1d(SOC, OCV, "linear", name="ocv"))
    drop = b.add(library.Gain(rs, name="drop"))
    voltage = b.add(library.Adder(3, operators="+--", name="voltage"))
    b.connect(x.output_ports[0], split.input_ports[0])
    for dest in (dsoc, charge, drop):
        b.connect(current.output_ports[0], dest.input_ports[0])
    b.connect(split.output_ports[1], decay.input_ports[0])
    b.connect(decay.output_ports[0], dvrc.input_ports[0])
    b.connect(charge.output_ports[0], dvrc.input_ports[1])
    b.connect(dsoc.output_ports[0], xdot.input_ports[0])
    b.connect(dvrc.output_ports[0], xdot.input_ports[1])
    b.connect(xdot.output_ports[0], x.input_ports[0])
    b.connect(split.output_ports[0], ocv.input_ports[0])
    b.connect(ocv.output_ports[0], voltage.input_ports[0])
    b.connect(split.output_ports[1], voltage.input_ports[1])
    b.connect(drop.output_ports[0], voltage.input_ports[2])
    b.connect(voltage.output_ports[0], terminal.input_ports[0])
    b.export_input(current.input_ports[0], "current")
    b.export_output(terminal.output_ports[0], "vt")
    return b.build(name=name)


def _soc_estimate(filter_cls, start_error=0.4, **kwargs):
    """A 3.1 Ah cell under a 1 C pulse load, its voltage measured at 1 Hz,
    and a filter on the 3.0 Ah datasheet model started ``start_error``
    too low. The process noise has two channels, the plant one input."""
    b = DiagramBuilder()
    truth = b.add(_cell(0.9, 3.1, 0.022, "truth"))
    load = b.add(library.Pulse(3.0, 0.5, 600.0, name="load"))
    unit = b.add(library.RandomNumber(1.0, "normal", seed=5, name="noise_unit"))
    noise = b.add(library.Gain(SIG_V, name="noise"))
    measured = b.add(library.Adder(2, name="measured"))
    b.connect(load.output_ports[0], truth.input_ports[0])
    b.connect(unit.output_ports[0], noise.input_ports[0])
    b.connect(truth.output_ports[0], measured.input_ports[0])
    b.connect(noise.output_ports[0], measured.input_ports[1])
    estimate = b.add(
        filter_cls.for_continuous_plant(
            _cell(0.5, 3.0, 0.020, "model"),
            1.0,
            G_func=np.eye(2),
            Q_func=np.diag([1e-8, 1e-6]),
            R_func=np.array([[SIG_V**2]]),
            x_hat_0=np.array([0.9 - start_error, 0.0]),
            P_hat_0=np.diag([0.25**2, 0.01]),
            discretization_method="euler",
            discretized_noise=True,
            name="estimate",
            **kwargs,
        )
    )
    b.connect(load.output_ports[0], estimate.input_ports[0])
    b.connect(measured.output_ports[0], estimate.input_ports[1])
    return b.build(name="soc")


def _soc_error(diagram, t_end=1800.0):
    options, results = _fixed_grid(1.0, t_end, rtol=1e-8, atol=1e-10)
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=options,
        results_options=results,
        recorded_signals={
            "soc": diagram["truth"]["x"].output_ports[0],
            "soc_hat": diagram["estimate"].output_ports[0],
        },
    )
    t = np.asarray(res.time)
    error = np.asarray(res.outputs["soc_hat"])[:, 0] - np.asarray(res.outputs["soc"])[:, 0]
    return t, error


@pytest.mark.parametrize(
    "filter_cls", [library.ExtendedKalmanFilter, library.UnscentedKalmanFilter]
)
def test_filter_plant_input_is_sized_by_the_input_not_the_process_noise(filter_cls):
    """The plant's input (a current) has one channel and the process noise
    two; the filter used to size the plant's input by the noise, so a plant
    whose blocks check their shapes refused to build."""
    diagram = _soc_estimate(filter_cls)
    t, error = _soc_error(diagram, t_end=60.0)
    assert np.all(np.isfinite(error))


def test_extended_filter_on_a_drawn_battery_converges_from_a_document():
    """Started 40 % of capacity low, the filter loaded from a document comes
    within 3 % of the truth inside 120 s and stays there for the rest of
    30 minutes, as the filter built in Python does, to the last digit."""
    diagram = _soc_estimate(library.ExtendedKalmanFilter)
    document, loaded, fixed_point = _round_trip(diagram)
    node = next(
        n for n in json.loads(document)["diagram"]["nodes"] if n["name"] == "estimate"
    )
    assert node["type"] == "core.ExtendedKalmanFilter"
    assert fixed_point

    t, error = _soc_error(loaded)
    assert t[np.argmax(np.abs(error) <= 0.03)] <= 120.0
    assert np.max(np.abs(error[t >= 120.0])) <= 0.03
    _, python_error = _soc_error(diagram)
    np.testing.assert_array_equal(error, python_error)


# --- a pose from three sensors at three rates ---------------------------------

G = 9.81
AX, WX = 12.0, 0.25  # m, rad/s: x = AX sin(WX t)
Y0, AY, WY, PY = 30.0, 4.0, 0.35, 0.8  # y = Y0 + AY sin(WY t + PY)
ATH, WTH = 0.12, 0.6  # theta = ATH sin(WTH t)
IMU_DT, BARO_DT, GPS_DT = 0.01, 0.04, 0.2
SIG_GYRO, SIG_ACC, SIG_BARO, SIG_GPS = 0.002, 0.05, 0.4, 1.5


def _true_pose(t):
    """``[x, y, theta, vx, vy]`` of the path at the times ``t``."""
    return np.stack(
        [
            AX * np.sin(WX * t),
            Y0 + AY * np.sin(WY * t + PY),
            ATH * np.sin(WTH * t),
            AX * WX * np.cos(WX * t),
            AY * WY * np.cos(WY * t + PY),
        ],
        axis=-1,
    )


def _path(b):
    """The vehicle's path in sources: its position, altitude, pitch rate and
    the body-frame specific force an accelerometer reads."""
    x = b.add(library.Sine(AX, WX, name="x"))
    y = b.add(library.Sine(AY, WY, PY, Y0, name="y"))
    pitch = b.add(library.Sine(ATH, WTH, name="pitch"))
    rate = b.add(library.Sine(ATH * WTH, WTH, np.pi / 2, name="rate"))
    ax = b.add(library.Sine(-AX * WX**2, WX, name="ax"))
    ay_g = b.add(library.Sine(-AY * WY**2, WY, PY, G, name="ay_g"))
    cos = b.add(library.Trigonometric("cos", name="cos_pitch"))
    sin = b.add(library.Trigonometric("sin", name="sin_pitch"))
    b.connect(pitch.output_ports[0], cos.input_ports[0])
    b.connect(pitch.output_ports[0], sin.input_ports[0])
    terms = []
    for i, (u, v) in enumerate([(cos, ax), (sin, ay_g), (sin, ax), (cos, ay_g)]):
        p = b.add(library.Product(2, name=f"term{i}"))
        b.connect(u.output_ports[0], p.input_ports[0])
        b.connect(v.output_ports[0], p.input_ports[1])
        terms.append(p)
    fx = b.add(library.Adder(2, name="fx"))
    fy = b.add(library.Adder(2, operators="-+", name="fy"))
    for adder, (p, q) in ((fx, terms[:2]), (fy, terms[2:])):
        b.connect(p.output_ports[0], adder.input_ports[0])
        b.connect(q.output_ports[0], adder.input_ports[1])
    position = b.add(library.Multiplexer(2, name="position"))
    force = b.add(library.Multiplexer(2, name="force"))
    for mux, (p, q) in ((position, (x, y)), (force, (fx, fy))):
        b.connect(p.output_ports[0], mux.input_ports[0])
        b.connect(q.output_ports[0], mux.input_ports[1])
    return position.output_ports[0], y.output_ports[0], rate.output_ports[0], force.output_ports[0]


def _sensor(b, source, sigma, dt, shape, name, to_dt=None):
    """``source`` plus seeded noise, sampled every ``dt``; bridged to
    ``to_dt`` by a rate transition when given."""
    unit = b.add(library.RandomNumber(dt, "normal", shape=shape, name=f"{name}_unit"))
    scale = b.add(library.Gain(sigma, name=f"{name}_sigma"))
    total = b.add(library.Adder(2, name=f"{name}_sum"))
    hold = b.add(library.ZeroOrderHold(dt, name=name))
    b.connect(unit.output_ports[0], scale.input_ports[0])
    b.connect(source, total.input_ports[0])
    b.connect(scale.output_ports[0], total.input_ports[1])
    b.connect(total.output_ports[0], hold.input_ports[0])
    if to_dt is None:
        return hold
    bridge = b.add(library.RateTransition(dt, to_dt, name=f"{name}_bridge"))
    b.connect(hold.output_ports[0], bridge.input_ports[0])
    return bridge


def _fresh(b, dt, name):
    """True on the filter tick a new sample at ``dt`` reaches it: the time of
    the sensor's last tick, held at the filter's rate, has just changed."""
    tick = b.add(library.DiscreteClock(dt, name=f"{name}_tick"))
    held = b.add(library.RateTransition(dt, IMU_DT, name=f"{name}_tick_held"))
    previous = b.add(library.UnitDelay(IMU_DT, -1.0, name=f"{name}_tick_before"))
    changed = b.add(library.Comparator(operator="!=", name=f"{name}_fresh"))
    b.connect(tick.output_ports[0], held.input_ports[0])
    b.connect(held.output_ports[0], previous.input_ports[0])
    b.connect(held.output_ports[0], changed.input_ports[0])
    b.connect(previous.output_ports[0], changed.input_ports[1])
    return changed


def _kinematics():
    """The filter's plant: state ``[x, y, theta, vx, vy]`` driven by the IMU
    ``[rate, fx, fy]``; the output ``[x, y, y]`` (GPS x and y, barometer)."""
    b = DiagramBuilder()
    imu_in = b.add(library.IOPort(name="imu"))
    y_out = b.add(library.IOPort(name="y"))
    xs = b.add(library.Integrator(np.zeros(5), name="xs"))
    state = b.add(library.Demultiplexer(5, name="state"))
    imu = b.add(library.Demultiplexer(3, name="imu_channels"))
    b.connect(imu_in.output_ports[0], imu.input_ports[0])
    b.connect(xs.output_ports[0], state.input_ports[0])
    cos = b.add(library.Trigonometric("cos", name="cos"))
    sin = b.add(library.Trigonometric("sin", name="sin"))
    b.connect(state.output_ports[2], cos.input_ports[0])
    b.connect(state.output_ports[2], sin.input_ports[0])
    terms = []
    for i, (u, k) in enumerate([(cos, 1), (sin, 2), (sin, 1), (cos, 2)]):
        p = b.add(library.Product(2, name=f"term{i}"))
        b.connect(u.output_ports[0], p.input_ports[0])
        b.connect(imu.output_ports[k], p.input_ports[1])
        terms.append(p)
    gravity = b.add(library.Constant(G, name="gravity"))
    ax = b.add(library.Adder(2, operators="+-", name="ax"))
    ay = b.add(library.Adder(3, operators="++-", name="ay"))
    b.connect(terms[0].output_ports[0], ax.input_ports[0])
    b.connect(terms[1].output_ports[0], ax.input_ports[1])
    b.connect(terms[2].output_ports[0], ay.input_ports[0])
    b.connect(terms[3].output_ports[0], ay.input_ports[1])
    b.connect(gravity.output_ports[0], ay.input_ports[2])
    xdot = b.add(library.Multiplexer(5, name="xdot"))
    sources = [state.output_ports[3], state.output_ports[4], imu.output_ports[0]]
    sources += [ax.output_ports[0], ay.output_ports[0]]
    for i, source in enumerate(sources):
        b.connect(source, xdot.input_ports[i])
    b.connect(xdot.output_ports[0], xs.input_ports[0])
    measured = b.add(library.Multiplexer(3, name="measured"))
    for i, k in enumerate([0, 1, 1]):
        b.connect(state.output_ports[k], measured.input_ports[i])
    b.connect(measured.output_ports[0], y_out.input_ports[0])
    b.export_input(imu_in.input_ports[0], "imu")
    b.export_output(y_out.output_ports[0], "y")
    return b.build(name="kinematics")


def _pose_fusion():
    b = DiagramBuilder()
    position, altitude, rate, force = _path(b)
    gyro = _sensor(b, rate, SIG_GYRO, IMU_DT, (), "gyro")
    accel = _sensor(b, force, SIG_ACC, IMU_DT, (2,), "accel")
    baro = _sensor(b, altitude, SIG_BARO, BARO_DT, (), "baro", to_dt=IMU_DT)
    gps = _sensor(b, position, SIG_GPS, GPS_DT, (2,), "gps", to_dt=IMU_DT)
    imu = b.add(library.Multiplexer(2, name="imu"))
    aiding = b.add(library.Multiplexer(2, name="aiding"))
    valid = b.add(library.Multiplexer(3, name="valid"))
    b.connect(gyro.output_ports[0], imu.input_ports[0])
    b.connect(accel.output_ports[0], imu.input_ports[1])
    b.connect(gps.output_ports[0], aiding.input_ports[0])
    b.connect(baro.output_ports[0], aiding.input_ports[1])
    gps_fresh, baro_fresh = _fresh(b, GPS_DT, "gps"), _fresh(b, BARO_DT, "baro")
    for i, flag in enumerate([gps_fresh, gps_fresh, baro_fresh]):
        b.connect(flag.output_ports[0], valid.input_ports[i])
    q = np.diag(
        [1e-6, 1e-6, (SIG_GYRO * IMU_DT) ** 2, (SIG_ACC * IMU_DT) ** 2, (SIG_ACC * IMU_DT) ** 2]
    )
    fusion = b.add(
        library.ExtendedKalmanFilter.for_continuous_plant(
            _kinematics(),
            IMU_DT,
            G_func=np.eye(5),
            Q_func=q,
            R_func=np.diag([SIG_GPS**2, SIG_GPS**2, SIG_BARO**2]),
            # 3 m high, 0.05 rad off and at rest while the vehicle moves at 3 m/s
            x_hat_0=np.array([0.0, Y0 + AY * np.sin(PY) + 3.0, 0.05, 0.0, 0.0]),
            P_hat_0=np.diag([4.0, 4.0, 0.01, 9.0, 9.0]),
            discretization_method="euler",
            discretized_noise=True,
            enable_validity=True,
            name="fusion",
        )
    )
    b.connect(imu.output_ports[0], fusion.input_ports[0])
    b.connect(aiding.output_ports[0], fusion.input_ports[1])
    b.connect(valid.output_ports[0], fusion.input_ports[2])
    return b.build(name="pose")


def _pose_run(diagram, t_end=30.0):
    options, results = _fixed_grid(IMU_DT, t_end, check_rate_transitions="error")
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=options,
        results_options=results,
        seed=21,
        recorded_signals={
            "x_hat": diagram["fusion"].output_ports[0],
            "valid": diagram["valid"].output_ports[0],
        },
    )
    return np.asarray(res.time), np.asarray(res.outputs["x_hat"]), np.asarray(res.outputs["valid"])


def test_two_rate_fusion_with_validity_loads_from_a_document():
    """The fusion read back by the strict loader keeps its three rates
    explicit (no crossing without a rate transition), takes each slow fix on
    one filter tick only, and holds the pose within its bounds after 5 s:
    position RMS under 1 m (the GPS alone is about 2.1 m), never worse than
    2 m, pitch RMS under 2 degrees; the same estimate as the Python build."""
    diagram = _pose_fusion()
    _, loaded, fixed_point = _round_trip(diagram)
    assert fixed_point
    assert len(loaded["fusion"].input_ports) == 3

    groups = rate_groups.format_rate_groups(loaded)
    periods = sorted({float(p) for p in re.findall(r"period=([0-9.eE+-]+)", groups)})
    np.testing.assert_allclose(periods, [IMU_DT, BARO_DT, GPS_DT])
    assert rate_groups.detect_rate_mismatches(loaded, on_mismatch="collect") == []

    t_end = 30.0
    t, x_hat, valid = _pose_run(loaded, t_end)
    # past the start, each GPS and barometer sample is taken on one filter
    # tick, never held over
    for channel, dt in ((0, GPS_DT), (2, BARO_DT)):
        flags = valid[2:, channel].astype(bool)
        assert not np.any(flags[1:] & flags[:-1])
        assert round(t_end / dt) <= flags.sum() <= round(t_end / dt) + 2
    truth = _true_pose(t)
    settled = t >= 5.0
    position_error = np.linalg.norm(x_hat[settled, :2] - truth[settled, :2], axis=1)
    assert np.sqrt(np.mean(position_error**2)) < 1.0
    assert position_error.max() < 2.0
    pitch_error = x_hat[settled, 2] - truth[settled, 2]
    assert np.sqrt(np.mean(pitch_error**2)) < np.radians(2.0)

    _, python_x_hat, _ = _pose_run(diagram, t_end)
    np.testing.assert_array_equal(x_hat, python_x_hat)


@pytest.mark.parametrize(
    "filter_cls", [library.ExtendedKalmanFilter, library.UnscentedKalmanFilter]
)
def test_filter_options_survive_a_document(filter_cls):
    """The validity input and the innovation and covariance outputs a filter
    was built with are written with its plant and built again on load."""
    diagram = _soc_estimate(
        filter_cls,
        enable_validity=True,
        enable_output_innovation=True,
        enable_output_state_covariance=True,
    )
    _, loaded, fixed_point = _round_trip(diagram)
    assert fixed_point
    original, again = diagram["estimate"], loaded["estimate"]
    assert len(again.input_ports) == len(original.input_ports) == 3
    assert len(again.output_ports) == len(original.output_ports) > 1
    assert set(again.plant_arguments) == set(original.plant_arguments)
    for name, value in original.plant_arguments.items():
        np.testing.assert_array_equal(again.plant_arguments[name], value)


# --- the blocks the fusion's rates rest on -------------------------------------


@pytest.mark.parametrize(
    "input_dt, output_dt, hold, cls",
    [
        (0.2, 0.05, "zoh", library.ZeroOrderHold),
        (0.2, 0.05, "foh", library.FirstOrderHold),
        (0.05, 0.2, "zoh", library.Decimator),
        (0.05, 0.05, "zoh", library.UnitDelay),
    ],
)
def test_rate_transition_keeps_both_rates_through_a_document(input_dt, output_dt, hold, cls):
    """A rate transition is written as ``core.RateTransition`` with both
    rates and its hold, so the strict loader builds the same bridge, and a
    slow block read by a fast one through it is still no rate mismatch."""
    b = DiagramBuilder()
    source = b.add(library.Sine(name="source"))
    slow = b.add(library.ZeroOrderHold(input_dt, name="slow"))
    bridge = b.add(library.RateTransition(input_dt, output_dt, hold=hold, name="bridge"))
    fast = b.add(library.UnitDelay(output_dt, 0.0, name="fast"))
    b.connect(source.output_ports[0], slow.input_ports[0])
    b.connect(slow.output_ports[0], bridge.input_ports[0])
    b.connect(bridge.output_ports[0], fast.input_ports[0])
    diagram = b.build(name="bridged")
    document, loaded, fixed_point = _round_trip(diagram)
    assert fixed_point
    node = next(n for n in json.loads(document)["diagram"]["nodes"] if n["name"] == "bridge")
    assert node["type"] == "core.RateTransition"
    assert type(loaded["bridge"]) is cls
    assert loaded["bridge"].rate_transition_arguments == diagram["bridge"].rate_transition_arguments
    assert rate_groups.detect_rate_mismatches(loaded, on_mismatch="collect") == []


def test_random_number_keeps_its_period_through_a_document():
    """A random block's period is not a declared parameter; it is written,
    so the loaded block draws at its own rate, not the document's default."""
    b = DiagramBuilder()
    b.add(library.RandomNumber(0.04, "normal", seed=1, name="noise"))
    diagram = b.build(name="noisy")
    _, loaded, fixed_point = _round_trip(diagram)
    assert fixed_point
    runs = []
    for d in (diagram, loaded):
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 0.4),
            recorded_signals={"noise": d["noise"].output_ports[0]},
        )
        runs.append(np.asarray(res.outputs["noise"]))
    np.testing.assert_array_equal(runs[0], runs[1])
    periods = re.findall(r"period=([0-9.eE+-]+)", rate_groups.format_rate_groups(loaded))
    assert [float(p) for p in periods] == [0.04]
