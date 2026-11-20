# SPDX-License-Identifier: MIT
"""Control, noise and container blocks round-trip through the model format.

Each block here is written under its own kind and read back as the same
class with the same parameters: exporting a diagram, loading the document and
exporting again gives the same bytes, the reloaded diagram simulates to the
same trajectory, and the strict loader accepts the document and simulates it
the same way.

A container (``EnabledSubsystem``, ``TriggeredSubsystem``,
``ZeroCrossingTriggeredSubsystem``) is written with its submodel: a stateless
``Diagram`` given as the submodel becomes a sub-diagram of the document, the
way a group's is. A container built from a Python callable has no document
form and its export is refused.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.framework import ZeroCrossingTriggeredSubsystem
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import (
    ContainerExportError,
    PlantExportError,
    convert,
)

from .test_registry_conformance import _pendulum, _pendulum_filter

pytestmark = pytest.mark.minimal


_A = np.array([[0.0, 1.0], [-2.0, -0.5]])
_B = np.array([[0.0], [1.0]])
_C = np.eye(2)
_D = np.zeros((2, 1))
_DT = 0.1


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _plant():
    return library.LTISystem(
        _A, _B, _C, _D, initialize_states=np.array([1.0, 0.0]), name="plant"
    )


def _closed_loop(controller):
    """``controller`` reads the plant state and drives the plant input."""
    b = DiagramBuilder()
    plant = b.add(_plant())
    ctrl = b.add(controller)
    b.connect(plant.output_ports[0], ctrl.input_ports[0])
    b.connect(ctrl.output_ports[0], plant.input_ports[0])
    return b.build(name="root")


def _lqr():
    return _closed_loop(
        library.LinearQuadraticRegulator(_A, _B, np.eye(2), np.eye(1), name="blk")
    )


def _dlqr():
    A_d = np.eye(2) + _DT * _A
    B_d = _DT * _B
    return _closed_loop(
        library.DiscreteTimeLinearQuadraticRegulator(
            A_d, B_d, np.eye(2), np.eye(1), _DT, name="blk"
        )
    )


def _lqg():
    return _closed_loop(
        library.LinearQuadraticGaussian(
            _A, _B, _C, _D,
            Qn=0.1 * np.eye(2), Rn=0.01 * np.eye(2), Qc=np.eye(2), Rc=np.eye(1),
            x_hat_0=np.array([0.5, 0.0]), name="blk",
        )
    )


def _luenberger():
    """The observer reads the plant's input and its first state."""
    A_d = np.eye(2) + _DT * _A
    b = DiagramBuilder()
    u = b.add(library.Sine(amplitude=1.0, frequency=2.0, name="u"))
    plant = b.add(
        library.LTISystem(
            _A, _B, np.array([[1.0, 0.0]]), np.zeros((1, 1)),
            initialize_states=np.array([1.0, 0.0]), name="plant",
        )
    )
    observer = b.add(
        library.Luenberger(
            _DT, A_d, _DT * _B, np.array([[1.0, 0.0]]),
            L=np.array([[0.6], [0.4]]), name="blk",
        )
    )
    b.connect(u.output_ports[0], plant.input_ports[0])
    b.connect(u.output_ports[0], observer.input_ports[0])
    b.connect(plant.output_ports[0], observer.input_ports[1])
    return b.build(name="root")


def _transport_delay():
    b = DiagramBuilder()
    u = b.add(library.Sine(amplitude=1.0, frequency=3.0, name="u"))
    delay = b.add(
        library.TransportDelay(
            0.02, delay_seconds=0.3, initial_output=-0.5, history_length=24,
            name="blk",
        )
    )
    b.connect(u.output_ports[0], delay.input_ports[0])
    return b.build(name="root")


def _pendulum_estimate(cls, **kwargs):
    """A filter estimating the pendulum's state from its torque and angle."""
    b = DiagramBuilder()
    u = b.add(library.Sine(amplitude=0.5, frequency=2.0, name="u"))
    truth = b.add(_pendulum("truth"))
    blk = b.add(_pendulum_filter(cls, **kwargs))
    b.connect(u.output_ports[0], truth.input_ports[0])
    b.connect(u.output_ports[0], blk.input_ports[0])
    b.connect(truth.output_ports[0], blk.input_ports[1])
    return b.build(name="root")


def _mpc(**kwargs):
    pytest.importorskip("osqp")
    model = library.LTISystem(_A, _B, _C, _D, name="model")
    return lambda: _closed_loop(
        library.LinearDiscreteTimeMPC(
            model, np.eye(2), np.eye(1), 10, _DT, np.zeros(2), name="blk", **kwargs
        )
    )


def _pid_2dof():
    b = DiagramBuilder()
    r = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=0.3, name="r"))
    pid = b.add(
        library.PIDController2DOF(
            dt=0.05,
            kp=2.0,
            ki=1.0,
            kd=0.1,
            b=0.5,
            c=0.0,
            filter_type="forward",
            filter_coefficient=10.0,
            output_min=-3.0,
            output_max=3.0,
            anti_windup_method="back_calc",
            name="blk",
        )
    )
    plant = b.add(library.Integrator(initial_state=0.0, name="plant"))
    b.connect(r.output_ports[0], pid.input_ports[0])
    b.connect(plant.output_ports[0], pid.input_ports[1])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="root")


def _pid_external_initial_state():
    b = DiagramBuilder()
    r = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=0.3, name="r"))
    err = b.add(library.Adder(2, operators="+-", name="err"))
    pid = b.add(
        library.PID(
            kp=2.0, ki=1.0, kd=0.1, n=10.0,
            enable_external_initial_state=True, name="blk",
        )
    )
    x0 = b.add(library.Constant(0.3, name="x0"))
    plant = b.add(library.Integrator(initial_state=0.0, name="plant"))
    b.connect(r.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(x0.output_ports[0], pid.input_ports[1])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="root")


def _band_limited_noise():
    b = DiagramBuilder()
    b.add(
        library.BandLimitedNoise(
            sample_time=0.05, tau=0.3, sigma=0.5, mean=1.0, seed=7, name="blk"
        )
    )
    return b.build(name="root")


def _battery_pack():
    """A pack under a current step, with a spread and a resistance per string."""
    b = DiagramBuilder()
    load = b.add(library.Step(start_value=0.0, end_value=20.0, step_time=0.5, name="load"))
    pack = b.add(
        library.BatteryPack(
            6, 3, R=np.array([0.01, 0.012, 0.011]), initial_SOC=0.9,
            capacity_spread=0.05, resistance_spread=0.1, seed=4, name="blk",
        )
    )
    b.connect(load.output_ports[0], pack.input_ports[0])
    return b.build(name="root")


def _submodel(n_inputs):
    """A stateless sub-diagram: ``2 * (u_0 - u_1)``, or ``2 * u_0``."""
    b = DiagramBuilder()
    gain = b.add(library.Gain(2.0, name="gain"))
    if n_inputs == 1:
        b.export_input(gain.input_ports[0], name="u_0")
    else:
        diff = b.add(library.Adder(2, operators="+-", name="diff"))
        b.connect(diff.output_ports[0], gain.input_ports[0])
        b.export_input(diff.input_ports[0], name="u_0")
        b.export_input(diff.input_ports[1], name="u_1")
    b.export_output(gain.output_ports[0], name="y")
    return b.build(name="sub")


def _container(block, gate):
    """``gate`` drives input 0 of ``block``; a sine and a ramp the rest."""
    b = DiagramBuilder()
    blk = b.add(block)
    g = b.add(gate)
    b.connect(g.output_ports[0], blk.input_ports[0])
    sources = [
        library.Sine(amplitude=1.0, frequency=3.0, name="u_0"),
        library.Ramp(slope=0.5, name="u_1"),
    ]
    for port, source in zip(blk.input_ports[1:], sources):
        b.connect(b.add(source).output_ports[0], port)
    return b.build(name="root")


def _enabled(mode, **kwargs):
    pulse = library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.8, name="gate")
    return lambda: _container(
        library.EnabledSubsystem(
            _submodel(2), n_inputs=2, mode=mode, name="blk", **kwargs
        ),
        pulse,
    )


def _integrating_submodel():
    """A sub-diagram with continuous state: ``y = x``, ``x' = u_0 - u_1``."""
    b = DiagramBuilder()
    diff = b.add(library.Adder(2, operators="+-", name="diff"))
    integral = b.add(library.Integrator(0.25, name="integral"))
    b.connect(diff.output_ports[0], integral.input_ports[0])
    b.export_input(diff.input_ports[0], name="u_0")
    b.export_input(diff.input_ports[1], name="u_1")
    b.export_output(integral.output_ports[0], name="y")
    return b.build(name="sub")


def _enabled_integrator(state_mode, mode="reset", **kwargs):
    pulse = library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.8, name="gate")
    return lambda: _container(
        library.EnabledSubsystem(
            _integrating_submodel(), n_inputs=2, mode=mode,
            state_mode=state_mode, name="blk", **kwargs,
        ),
        pulse,
    )


def _triggered():
    pulse = library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.4, name="gate")
    return _container(
        library.TriggeredSubsystem(
            _submodel(1),
            n_inputs=1,
            edge="either",
            sample_period=0.05,
            initial_value=-1.0,
            name="blk",
        ),
        pulse,
    )


def _zero_crossing_triggered():
    trigger = library.Sine(amplitude=1.0, frequency=5.0, name="gate")
    return _container(
        ZeroCrossingTriggeredSubsystem(
            _submodel(2), n_inputs=2, edge="rising", name="blk"
        ),
        trigger,
    )


CASES = {
    "core.LinearQuadraticRegulator": _lqr,
    "core.DiscreteTimeLinearQuadraticRegulator": _dlqr,
    "core.LinearDiscreteTimeMPC": lambda: _mpc()(),
    "core.LinearDiscreteTimeMPC-bounded": lambda: _mpc(
        lbu=-0.5, ubu=0.5, soft_terminal_weight=10.0
    )(),
    "core.ExtendedKalmanFilter": lambda: _pendulum_estimate(
        library.ExtendedKalmanFilter, discretization_method="zoh"
    ),
    "core.UnscentedKalmanFilter": lambda: _pendulum_estimate(
        library.UnscentedKalmanFilter, alpha=0.5, beta=2.0
    ),
    "core.LinearQuadraticGaussian": _lqg,
    "core.Luenberger": _luenberger,
    "core.TransportDelay": _transport_delay,
    "core.PIDController2DOF": _pid_2dof,
    "core.PID-external-initial-state": _pid_external_initial_state,
    "core.BandLimitedNoise": _band_limited_noise,
    "core.BatteryPack": _battery_pack,
    "core.EnabledSubsystem-reset": lambda: _enabled("reset", initial_value=-1.0)(),
    "core.EnabledSubsystem-hold": lambda: _enabled("hold", hold_period=0.05)(),
    "core.EnabledSubsystem-passthrough": lambda: _enabled("passthrough")(),
    "core.EnabledSubsystem-state-hold": lambda: _enabled_integrator("hold")(),
    "core.EnabledSubsystem-state-reset": lambda: _enabled_integrator(
        "reset", mode="hold", hold_period=0.05
    )(),
    "core.EnabledSubsystem-state-free": lambda: _enabled_integrator(
        "free", mode="passthrough"
    )(),
    "core.EnabledSubsystem-state-output": lambda: _enabled_integrator(
        "hold", state_output=True
    )(),
    "core.TriggeredSubsystem": _triggered,
    "core.ZeroCrossingTriggeredSubsystem": _zero_crossing_triggered,
}


def _trajectory(diagram, t_end=2.0):
    ctx = diagram.create_context()
    results = simulate(
        diagram,
        ctx,
        (0.0, t_end),
        recorded_signals={"y": diagram["blk"].output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["y"])


@pytest.mark.parametrize(
    "block_cls",
    [
        library.LinearQuadraticRegulator,
        library.DiscreteTimeLinearQuadraticRegulator,
        library.LinearDiscreteTimeMPC,
        library.ExtendedKalmanFilter,
        library.UnscentedKalmanFilter,
        library.LinearQuadraticGaussian,
        library.Luenberger,
        library.TransportDelay,
        library.PIDController2DOF,
        library.BandLimitedNoise,
        library.BatteryPack,
        library.EnabledSubsystem,
        library.TriggeredSubsystem,
        ZeroCrossingTriggeredSubsystem,
    ],
    ids=lambda cls: cls.__name__,
)
def test_block_class_has_a_kind_the_strict_loader_accepts(block_cls):
    kind = block_interface.kind_for_class(block_cls)
    assert kind == f"core.{block_cls.__name__}"
    assert block_interface.class_for_kind(kind) is block_cls
    assert kind in block_interface.STRICT_KINDS


@pytest.mark.parametrize("case", sorted(CASES))
def test_export_load_export_is_byte_identical_and_simulates_the_same(case):
    diagram = CASES[case]()
    kind = case.split("-")[0]
    first = _dumps(diagram)
    nodes = {n["name"]: n for n in json.loads(first)["diagram"]["nodes"]}
    assert nodes["blk"]["type"] == kind

    reloaded = load_model(json.loads(first)).diagram
    assert type(reloaded["blk"]) is type(diagram["blk"])
    assert _dumps(reloaded) == first

    t0, y0 = _trajectory(diagram)
    t1, y1 = _trajectory(reloaded)
    np.testing.assert_array_equal(t1, t0)
    np.testing.assert_array_equal(y1, y0)

    strict = load_model_strict(json.loads(first)).diagram
    assert _dumps(strict) == first
    t2, y2 = _trajectory(strict)
    np.testing.assert_array_equal(t2, t0)
    np.testing.assert_array_equal(y2, y0)


def test_a_battery_pack_loads_strictly_with_the_same_cells_and_outputs():
    diagram = _battery_pack()
    strict = load_model_strict(json.loads(_dumps(diagram))).diagram
    before, after = diagram["blk"], strict["blk"]
    np.testing.assert_array_equal(after.cell_capacity, before.cell_capacity)
    np.testing.assert_array_equal(after.cell_resistance, before.cell_resistance)

    def outputs(d):
        results = simulate(
            d,
            d.create_context(),
            (0.0, 2.0),
            recorded_signals={
                port.name: port for port in d["blk"].output_ports
            },
        )
        return {k: np.asarray(v) for k, v in results.outputs.items()}

    want, got = outputs(diagram), outputs(strict)
    assert set(want) == {"voltage", "soc", "string_current"}
    for name in want:
        np.testing.assert_array_equal(got[name], want[name])


def _timed_submodel():
    """``2 * u + sin(4 t)``: the submodel reads the time."""
    b = DiagramBuilder()
    gain = b.add(library.Gain(2.0, name="gain"))
    sine = b.add(library.Sine(frequency=4.0, name="sine"))
    add = b.add(library.Adder(2, name="add"))
    b.connect(gain.output_ports[0], add.input_ports[0])
    b.connect(sine.output_ports[0], add.input_ports[1])
    b.export_input(gain.input_ports[0], name="u_0")
    b.export_output(add.output_ports[0], name="y")
    return b.build(name="sub")


def _gated_integral(as_diagram: bool):
    """An EnabledSubsystem on a ramp, integrated; the callable form gets the
    time from a Clock."""
    b = DiagramBuilder()
    if as_diagram:
        blk = b.add(library.EnabledSubsystem(_timed_submodel(), n_inputs=1, name="blk"))
    else:
        blk = b.add(
            library.EnabledSubsystem(
                lambda u, t: 2.0 * u + jnp.sin(4.0 * t), n_inputs=2, name="blk"
            )
        )
        clock = b.add(library.Clock(name="clock"))
        b.connect(clock.output_ports[0], blk.input_ports[2])
    gate = b.add(library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.8, name="gate"))
    ramp = b.add(library.Ramp(slope=0.5, start_time=0.0, name="ramp"))
    integral = b.add(library.Integrator(0.0, name="integral"))
    b.connect(gate.output_ports[0], blk.input_ports[0])
    b.connect(ramp.output_ports[0], blk.input_ports[1])
    b.connect(blk.output_ports[0], integral.input_ports[0])
    return b.build(name="root")


def test_container_submodel_diagram_behaves_as_the_callable():
    for slope in (None, 1.5):  # the diagram as built, and a with_parameters copy
        runs = []
        for as_diagram in (True, False):
            diagram = _gated_integral(as_diagram)
            if slope is not None:
                diagram = diagram.with_parameters({"ramp.slope": slope})
            runs.append(_trajectory(diagram))
        (t0, y0), (t1, y1) = runs
        np.testing.assert_array_equal(t1, t0)
        np.testing.assert_allclose(y1, y0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("state_mode", ["hold", "reset", "free"])
def test_enabled_subsystem_advances_a_submodel_with_continuous_state(state_mode):
    """An Integrator inside the submodel integrates under ``state_mode``:
    held while disabled, reset to its initial value on enable edges, or
    free-running; the output is the submodel's, gated by ``mode``."""
    b = DiagramBuilder()
    blk = b.add(
        library.EnabledSubsystem(
            _integrating_submodel(), n_inputs=2, mode="reset",
            initial_value=-1.0, state_mode=state_mode, name="blk",
        )
    )
    gate = b.add(library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.8, name="gate"))
    one = b.add(library.Constant(1.0, name="one"))
    zero = b.add(library.Constant(0.0, name="zero"))
    b.connect(gate.output_ports[0], blk.input_ports[0])
    b.connect(one.output_ports[0], blk.input_ports[1])
    b.connect(zero.output_ports[0], blk.input_ports[2])
    t, y = _trajectory(b.build(name="root"))

    phase = np.mod(t, 0.8)
    enabled = phase < 0.4
    on_time = 0.4 * np.floor(t / 0.8) + np.minimum(phase, 0.4)
    x = 0.25 + {
        "hold": on_time,
        "reset": np.where(enabled, phase, 0.0),
        "free": t,
    }[state_mode]
    away_from_edges = np.minimum(np.abs(phase - 0.4), np.minimum(phase, 0.8 - phase)) > 1e-6
    expected = np.where(enabled, x, -1.0)
    # A Pulse's edges are not located by the solver (in "hold" no event
    # stops the step there), so the integral is off by what an
    # Integrator fed by the gated input in a plain diagram is (~1.5e-4).
    np.testing.assert_allclose(y[away_from_edges], expected[away_from_edges], atol=1e-3)


def test_enabled_subsystem_state_differentiates():
    """d/dc of the held integral of ``2 c`` over [0, 1], gated on for 0.6 s."""
    options = SimulatorOptions(enable_autodiff=True)

    def final_state(c):
        b = DiagramBuilder()
        blk = b.add(
            library.EnabledSubsystem(
                _integrating_submodel(), n_inputs=2, state_mode="hold", name="blk"
            )
        )
        gate = b.add(library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.8, name="gate"))
        u_0 = b.add(library.Constant(1.0, name="u_0"))
        u_1 = b.add(library.Constant(-1.0, name="u_1"))
        b.connect(gate.output_ports[0], blk.input_ports[0])
        b.connect(u_0.output_ports[0], blk.input_ports[1])
        b.connect(u_1.output_ports[0], blk.input_ports[2])
        diagram = b.build(name="root").with_parameters({"u_0.value": c})
        results = simulate(diagram, diagram.create_context(), (0.0, 1.0), options=options)
        return results.context[diagram["blk"].system_id].continuous_state[0]

    np.testing.assert_allclose(float(jax.grad(final_state)(1.0)), 0.6, rtol=1e-3)


def test_container_submodel_diagram_differentiates_as_the_callable():
    options = SimulatorOptions(enable_autodiff=True)

    def final_integral(as_diagram, slope):
        diagram = _gated_integral(as_diagram).with_parameters({"ramp.slope": slope})
        results = simulate(diagram, diagram.create_context(), (0.0, 2.0), options=options)
        return results.context[diagram["integral"].system_id].continuous_state

    # d/ds of the integral of gate * (2 s t + sin 4t) over [0, 2]: the gate is
    # on over [0, 0.4), [0.8, 1.2) and [1.6, 2), so 0.16 + 0.8 + 1.44
    exact = 2.4
    grads = [
        float(jax.grad(lambda s: final_integral(as_diagram, s))(0.5))
        for as_diagram in (True, False)
    ]
    np.testing.assert_allclose(grads[0], exact, rtol=1e-6)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-5)


def test_infinite_parameter_loads_through_both_loaders():
    """The exporter writes a non-finite float as ``inf``; both loaders read it."""
    b = DiagramBuilder()
    sat = b.add(library.Saturate(upper_limit=np.inf, lower_limit=-np.inf, name="blk"))
    src = b.add(library.Constant(jnp.array(2.0), name="src"))
    b.connect(src.output_ports[0], sat.input_ports[0])
    first = _dumps(b.build(name="root"))
    for load in (load_model, load_model_strict):
        reloaded = load(json.loads(first)).diagram
        assert float(reloaded["blk"].parameters["upper_limit"].get()) == np.inf
        assert float(reloaded["blk"].parameters["lower_limit"].get()) == -np.inf
        assert _dumps(reloaded) == first


@pytest.mark.parametrize(
    "make",
    [
        lambda: library.EnabledSubsystem(lambda u: 2.0 * u, n_inputs=1, name="blk"),
        lambda: library.TriggeredSubsystem(
            lambda u: 2.0 * u, n_inputs=1, sample_period=0.1, name="blk"
        ),
        lambda: ZeroCrossingTriggeredSubsystem(
            lambda u: 2.0 * u, n_inputs=1, name="blk"
        ),
        lambda: library.EnabledSubsystem(
            _submodel(1),
            n_inputs=1,
            state_dynamics=lambda t, x, u: -x + u,
            initial_state=0.0,
            name="blk",
        ),
    ],
    ids=["enabled", "triggered", "zero_crossing", "state_dynamics"],
)
def test_container_with_python_code_refuses_export(make):
    diagram = _container(make(), library.Constant(jnp.array(1.0), name="gate"))
    with pytest.raises(ContainerExportError, match="'blk'"):
        convert(diagram)


@pytest.mark.parametrize(
    "inner, offender, container",
    [
        (
            lambda: library.Integrator(0.0, name="state"),
            "continuous state",
            lambda sub: library.TriggeredSubsystem(
                sub, n_inputs=1, sample_period=0.1, name="blk"
            ),
        ),
        (
            lambda: library.UnitDelay(0.1, initial_state=0.0, name="state"),
            "discrete state",
            lambda sub: library.TriggeredSubsystem(
                sub, n_inputs=1, sample_period=0.1, name="blk"
            ),
        ),
        (
            lambda: library.ZeroOrderHold(0.1, name="state"),
            "periodic",
            lambda sub: library.TriggeredSubsystem(
                sub, n_inputs=1, sample_period=0.1, name="blk"
            ),
        ),
    ],
    ids=["integrator", "unit_delay", "zero_order_hold"],
)
def test_container_refuses_a_submodel_diagram_with_state(inner, offender, container):
    b = DiagramBuilder()
    blk = b.add(inner())
    b.export_input(blk.input_ports[0], name="u_0")
    b.export_output(blk.output_ports[0], name="y")
    sub = b.build(name="sub")
    with pytest.raises(ValueError, match=f"'state'.*{offender}"):
        container(sub)


def test_enabled_subsystem_with_a_stateful_submodel_takes_no_state_dynamics():
    with pytest.raises(ValueError, match="state_dynamics"):
        library.EnabledSubsystem(
            _integrating_submodel(), n_inputs=2,
            state_dynamics=lambda t, x, u0, u1: -x, initial_state=0.0, name="blk",
        )


@pytest.mark.parametrize(
    "make",
    [
        lambda: library.ExtendedKalmanFilter.from_operators(
            0.1, lambda x, u: x, lambda x, u: x[:1],
            lambda t: np.eye(2), lambda t: np.eye(2), lambda t: np.eye(1),
            np.zeros(2), np.eye(2), name="blk",
        ),
        lambda: library.UnscentedKalmanFilter.for_continuous_plant(
            _pendulum(), dt=0.05, G_func=lambda t: np.array([[0.0], [1.0]]),
            Q_func=lambda t: np.array([[0.1]]), R_func=lambda t: np.array([[0.01]]),
            x_hat_0=np.zeros(2), P_hat_0=None, name="blk",
        ),
    ],
    ids=["from_operators", "noise_functions"],
)
def test_filter_from_python_functions_refuses_export(make):
    diagram = _container(make(), library.Constant(jnp.array(0.0), name="gate"))
    with pytest.raises(PlantExportError, match="'blk'"):
        convert(diagram)


def test_strict_loader_refuses_a_filter_without_its_plant():
    document = json.loads(_dumps(CASES["core.ExtendedKalmanFilter"]()))
    blk = next(n for n in document["diagram"]["nodes"] if n["name"] == "blk")
    del document["submodels"]["references"][blk["uuid"]]
    blk["parameters"]["plant_submodel_uuid"] = {"value": "registered", "is_string": True}
    with pytest.raises(StrictLoadError, match="'blk'.*plant"):
        load_model_strict(document)


def test_container_refuses_a_submodel_diagram_with_other_ports():
    with pytest.raises(ValueError, match="2 exported inputs"):
        library.TriggeredSubsystem(
            _submodel(2), n_inputs=1, sample_period=0.1, name="blk"
        )
