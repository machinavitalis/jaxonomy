# SPDX-License-Identifier: MIT

"""A recorded output at a grid instant is the output at that instant.

Variable-step tools (Simulink's refine and fixed output times, SUNDIALS'
dense output) compute each output at an instant from the state interpolated to
it and the inputs at it, and never hold a value from the last step.  The
oracle here is a ramped torque into an inertia, with a torque sensor between
them: the sensor reads exactly what the source applies, ``tau(t) = s t``, and
the inertia's speed is ``w(t) = s t^2 / (2 I)``.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import rotational as rot
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

SLOPE = 1.0  # N*m/s
INERTIA = 0.01  # kg*m^2
T_END = 0.5  # s


def _fixed(interval):
    return ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=interval)


def _rig():
    """A ramp into a torque source, a torque sensor, an inertia and a speed sensor."""
    ev = EqnEnv()
    ad = AcausalDiagram()
    inertia = rot.Inertia(
        ev,
        name="inertia",
        I=INERTIA,
        initial_velocity=0.0,
        initial_velocity_fixed=True,
        initial_angle=0.0,
        initial_angle_fixed=True,
    )
    source = rot.TorqueSource(
        ev, name="source", enable_torque_port=True, enable_flange_b=False
    )
    torque = rot.TorqueSensor(ev, name="torque")
    speed = rot.MotionSensor(ev, name="speed", enable_flange_b=False)
    ad.connect(source, "flange_a", torque, "flange_a")
    ad.connect(torque, "flange_b", inertia, "flange")
    ad.connect(inertia, "flange", speed, "flange_a")
    plant = AcausalCompiler(ev, ad)()

    builder = jaxonomy.DiagramBuilder()
    plant = builder.add(plant)
    ramp = builder.add(
        lib.Ramp(start_value=0.0, slope=SLOPE, start_time=0.0, name="ramp")
    )
    builder.connect(ramp.output_ports[0], plant.input_ports[0])
    diagram = builder.build()
    signals = {
        "ramp": ramp.output_ports[0],
        "tau": plant.output_ports[plant.outsym_to_portid[torque.get_sym_by_port_name("tau")]],
        "w": plant.output_ports[plant.outsym_to_portid[speed.get_sym_by_port_name("w_rel")]],
    }
    return diagram, signals


def _run(diagram, signals, results_options=None):
    return jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, T_END),
        options=SimulatorOptions(rtol=1e-9, atol=1e-12),
        recorded_signals=signals,
        results_options=results_options,
    )


@pytest.mark.parametrize("interval", [0.005, 0.001])
def test_a_torque_sensor_equals_its_source_at_every_grid_instant(interval):
    diagram, signals = _rig()
    results = _run(diagram, signals, _fixed(interval))
    t = np.asarray(results.time)
    assert len(t) == round(T_END / interval) + 1
    tau = np.asarray(results.outputs["tau"], dtype=float)
    source = np.asarray(results.outputs["ramp"], dtype=float)
    np.testing.assert_allclose(source, SLOPE * t, atol=1e-12)
    # The sensor is the source, not the source as of the solver's last step.
    np.testing.assert_allclose(tau, source, atol=1e-9, rtol=0)


@pytest.mark.parametrize("interval", [0.005, 0.001])
def test_a_speed_sensor_reads_the_interpolated_state_at_every_grid_instant(interval):
    diagram, signals = _rig()
    results = _run(diagram, signals, _fixed(interval))
    t = np.asarray(results.time)
    w = np.asarray(results.outputs["w"], dtype=float)
    np.testing.assert_allclose(w, SLOPE * t**2 / (2 * INERTIA), atol=1e-6, rtol=1e-6)


def test_a_sensor_is_computed_after_the_block_that_drives_it():
    diagram, signals = _rig()
    diagram.create_context()  # builds the dependency graph the order comes from
    order = [port.name for port in diagram._sorted_output_ports()]
    assert order.index("out_0") < order.index(signals["tau"].name)


@pytest.mark.parametrize("interval", [0.005, 0.001])
def test_a_causal_ramp_into_a_gain_reads_its_instant_on_the_grid(interval):
    builder = jaxonomy.DiagramBuilder()
    ramp = builder.add(lib.Ramp(start_value=0.0, slope=SLOPE, start_time=0.0, name="ramp"))
    gain = builder.add(lib.Gain(3.0, name="gain"))
    builder.connect(ramp.output_ports[0], gain.input_ports[0])
    diagram = builder.build()
    results = _run(
        diagram, {"ramp": ramp.output_ports[0], "gain": gain.output_ports[0]}, _fixed(interval)
    )
    t = np.asarray(results.time)
    np.testing.assert_allclose(np.asarray(results.outputs["gain"], dtype=float), 3.0 * SLOPE * t, atol=1e-12)


def test_the_solvers_own_rows_read_their_instants_too():
    diagram, signals = _rig()
    results = _run(diagram, signals)
    tau = np.asarray(results.outputs["tau"], dtype=float)
    source = np.asarray(results.outputs["ramp"], dtype=float)
    assert len(tau) > 10
    np.testing.assert_allclose(tau, source, atol=1e-9, rtol=0)


@pytest.mark.parametrize("interval", [0.005, None])
def test_a_sensor_of_the_state_alone_closes_a_loop_through_its_input(interval):
    """A speed sensor reads no input, so a loop that feeds it back is not an
    algebraic loop: the output is not ordered after the input it never reads."""
    ev = EqnEnv()
    ad = AcausalDiagram()
    inertia = rot.Inertia(
        ev,
        name="inertia",
        I=INERTIA,
        initial_velocity=1.0,
        initial_velocity_fixed=True,
        initial_angle=0.0,
        initial_angle_fixed=True,
    )
    source = rot.TorqueSource(
        ev, name="source", enable_torque_port=True, enable_flange_b=False
    )
    speed = rot.MotionSensor(ev, name="speed", enable_flange_b=False)
    ad.connect(source, "flange_a", inertia, "flange")
    ad.connect(inertia, "flange", speed, "flange_a")
    plant = AcausalCompiler(ev, ad)()

    builder = jaxonomy.DiagramBuilder()
    plant = builder.add(plant)
    brake = builder.add(lib.Gain(-0.5, name="brake"))
    w_port = plant.output_ports[plant.outsym_to_portid[speed.get_sym_by_port_name("w_rel")]]
    builder.connect(w_port, brake.input_ports[0])
    builder.connect(brake.output_ports[0], plant.input_ports[0])
    diagram = builder.build()

    results = _run(
        diagram,
        {"w": w_port},
        None if interval is None else _fixed(interval),
    )
    t = np.asarray(results.time)
    w = np.asarray(results.outputs["w"], dtype=float)
    np.testing.assert_allclose(w, np.exp(-0.5 / INERTIA * t), atol=1e-6, rtol=1e-6)
