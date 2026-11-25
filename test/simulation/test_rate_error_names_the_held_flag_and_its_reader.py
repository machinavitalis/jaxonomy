# SPDX-License-Identifier: MIT
"""The strict rate check names the crossing that is wrong.

A 100 Hz Kalman filter reading a 5 Hz ``Sensor``'s held ``valid`` flag is a
crossing: the flag is held for 20 of the filter's ticks, so the filter fuses
each fix 20 times. The sensor's own input, a continuous position it samples, is
right; the error names the flag, its reader and both rates, and says to read the
sensor's ``fresh`` flag, made to be read faster. A hold read at another rate is
refused at that reading too, while the list of crossings keeps its input, marked
with the block that reads the hold.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.rate_groups import RateMismatchError, detect_rate_mismatches

pytestmark = pytest.mark.minimal

DT_FILTER, DT_FIX = 0.01, 0.2


def _fusion(fresh_output):
    """A cart's position fixed at 5 Hz into a 100 Hz filter, its validity read
    from the fix's held ``valid`` flag."""
    b = jaxonomy.DiagramBuilder()
    accel = b.add(lib.Sine(amplitude=0.5, frequency=0.4, name="accel"))
    velocity = b.add(lib.Integrator(1.0, name="velocity"))
    position = b.add(lib.Integrator(0.0, name="position"))
    b.connect(accel.output_ports[0], velocity.input_ports[0])
    b.connect(velocity.output_ports[0], position.input_ports[0])
    imu = b.add(lib.Sensor(DT_FILTER, seed=1, name="imu"))
    fix = b.add(lib.Sensor(DT_FIX, seed=2, fresh_output=fresh_output, name="fix"))
    b.connect(accel.output_ports[0], imu.input_ports[0])
    b.connect(position.output_ports[0], fix.input_ports[0])
    fix_at_100hz = b.add(lib.RateTransition(DT_FIX, DT_FILTER, name="fix_at_100hz"))
    b.connect(fix.output_ports[0], fix_at_100hz.input_ports[0])
    A = np.array([[1.0, DT_FILTER], [0.0, 1.0]])
    B = np.array([[0.5 * DT_FILTER**2], [DT_FILTER]])
    kf = b.add(lib.KalmanFilter(
        DT_FILTER, A, B, C=np.array([[1.0, 0.0]]), G=B, Q=np.array([[1.0]]),
        R=np.array([[1.0]]), x_hat_0=np.zeros(2), P_hat_0=np.eye(2),
        enable_validity=True, name="kf",
    ))
    b.connect(imu.output_ports[0], kf.input_ports[0])
    b.connect(fix_at_100hz.output_ports[0], kf.input_ports[1])
    b.connect(fix.get_output_port("valid"), kf.input_ports[2])
    return b.build(name="fusion")


def _strict_error(diagram):
    with pytest.raises(RateMismatchError) as info:
        jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 0.5),
                          options=SimulatorOptions(check_rate_transitions="error"))
    return str(info.value)


@pytest.mark.parametrize("fresh_output", [True, False])
def test_the_error_names_the_held_flag_its_reader_and_both_rates(fresh_output):
    text = _strict_error(_fusion(fresh_output))
    assert "'fix.out[1]'" in text and "'valid'" in text
    assert "'kf.in[2]'" in text
    assert "discrete @ 0.2s" in text and "discrete @ 0.01s" in text
    # Not the sensor's input: sampling the position is what a sensor is for.
    assert "position" not in text


@pytest.mark.parametrize("fresh_output", [True, False])
def test_the_error_says_to_read_the_fresh_flag_instead(fresh_output):
    text = _strict_error(_fusion(fresh_output))
    assert "'fresh'" in text
    assert ("Sensor(fresh_output=True)" in text) is (not fresh_output)


def test_the_list_keeps_the_sensors_input_marked_with_the_flags_reader():
    d = _fusion(True)
    d.create_context()
    found = {(m.src_system_name, m.dst_system_name): m
             for m in detect_rate_mismatches(d, on_mismatch="collect")}
    assert set(found) == {("position", "fix"), ("fix", "kf")}
    assert found["position", "fix"].held_for == "kf"
    assert found["fix", "kf"].held_for is None
    assert found["fix", "kf"].src_port_name == "valid"


def _hold_read_at_another_rate():
    # The plant sampled at 10 ms for a 50 ms controller.
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    hold = b.add(lib.ZeroOrderHold(1e-2, name="hold"))
    ctrl = b.add(lib.PIDDiscrete(dt=5e-2, kp=1.0, ki=0.0, kd=0.0, name="ctrl"))
    out = b.add(lib.ZeroOrderHold(5e-2, name="out"))
    b.connect(plant.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], ctrl.input_ports[0])
    b.connect(ctrl.output_ports[0], out.input_ports[0])
    b.connect(out.output_ports[0], plant.input_ports[0])
    return b.build()


def test_a_hold_read_at_another_rate_is_refused_where_it_is_read():
    text = _strict_error(_hold_read_at_another_rate())
    assert "'hold.out[0]' (discrete @ 0.01s" in text and "'ctrl.in[0]' (discrete @ 0.05s" in text
    assert "plant" not in text


def test_a_hold_read_at_another_rate_keeps_its_input_on_the_list():
    d = _hold_read_at_another_rate()
    d.create_context()
    found = {(m.src_system_name, m.dst_system_name): m
             for m in detect_rate_mismatches(d, on_mismatch="collect")}
    assert set(found) == {("plant", "hold"), ("hold", "ctrl")}
    assert found["plant", "hold"].held_for == "ctrl"
    assert "read by 'ctrl'" in found["plant", "hold"].describe()


def test_an_error_on_unnamed_ports_reads_as_before():
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="src"))
    slow = b.add(lib.ZeroOrderHold(0.1, name="slow"))
    fast = b.add(lib.UnitDelay(0.01, 0.0, name="fast"))
    b.connect(src.output_ports[0], slow.input_ports[0])
    b.connect(slow.output_ports[0], fast.input_ports[0])
    d = b.build()
    d.create_context()
    with pytest.raises(RateMismatchError) as info:
        detect_rate_mismatches(d, on_mismatch="error")
    assert str(info.value) == (
        "Rate mismatch (no RateTransition block inserted): "
        "'slow.out[0]' (discrete @ 0.1s (offset=0.0)) -> "
        "'fast.in[0]' (discrete @ 0.01s (offset=0.0))"
    )
