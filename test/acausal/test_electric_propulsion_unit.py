# SPDX-License-Identifier: MIT

"""``electric_propulsion_unit``: battery, supply resistance, averaged speed
controller, motor, propeller inertia and propeller as one network, checked
against the unit's own closed forms.

The numbers are of the size of a 10-inch propeller on a 920 rpm/V motor fed
by a quarter of a 3-cell pack; they are illustrative, not a measured unit.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, SimulatorOptions, library
from jaxonomy.acausal import (
    AcausalCompiler,
    AcausalDiagram,
    AcausalModelError,
    EqnEnv,
    electrical as elec,
    propulsion,
    rotational as rot,
)
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation.event_gradient import event_time_gradient
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

D, CT, CQ, RHO = 0.254, 0.1244, 0.00802, 1.225
KF, KM = propulsion.propeller_rotor_constants(CT, CQ, D, RHO)
OCV_SOC = [0.0, 0.1, 0.2, 0.5, 0.8, 1.0]
OCV_VOLTS = [9.6, 10.8, 11.1, 11.4, 11.9, 12.6]
R_BATTERY, R_SUPPLY, R_MOTOR = 0.06, 0.02, 0.142
KT = 60.0 / (2.0 * math.pi * 920.0)
L_MOTOR, J_MOTOR, J_PROP = 2e-5, 1e-5, 2.5e-5

# a quarter of a 2 kg vehicle's weight
HOVER_THRUST = 2.0 * 9.80665 / 4.0
HOVER_SPEED = math.sqrt(HOVER_THRUST / KF)

SIGNALS = ("thrust", "speed", "battery_current", "battery_voltage", "motor_current", "soc")


def _options(**kwargs):
    defaults = dict(
        math_backend="jax",
        ode_solver_method="bdf",
        rtol=1e-8,
        atol=1e-10,
        max_major_steps=2000,
    )
    return SimulatorOptions(**{**defaults, **kwargs})


def _network(
    capacity=1.25,
    soc=1.0,
    polarisation=(0.02, 500.0),
    speed=0.0,
    propeller_inertia=J_PROP,
    soc_port=True,
):
    """The unit, not yet compiled: ``(ev, ad, unit)``."""
    ev, ad = EqnEnv(), AcausalDiagram()
    battery = elec.Battery(
        ev,
        name="battery",
        AH=capacity,
        OCV_soc=OCV_SOC,
        OCV_volts=OCV_VOLTS,
        R=R_BATTERY,
        Rp=polarisation[0],
        Cp=polarisation[1],
        initial_soc=soc,
        initial_soc_fixed=True,
        enable_soc_port=soc_port,
    )
    motor = elec.IdealMotor(
        ev,
        name="motor",
        R=R_MOTOR,
        K=KT,
        L=L_MOTOR,
        J=J_MOTOR,
        initial_velocity=speed,
        initial_velocity_fixed=True,
    )
    propeller = rot.Propeller(ev, name="propeller", D=D, CT=CT, CQ=CQ)
    unit = propulsion.electric_propulsion_unit(
        ev,
        ad,
        battery=battery,
        motor=motor,
        propeller=propeller,
        supply_resistance=R_SUPPLY,
        propeller_inertia=propeller_inertia,
    )
    return ev, ad, unit


def _at_fixed_duty(duty, **kwargs):
    """``duty``: a number, or a block giving the duty signal."""
    ev, ad, unit = _network(**kwargs)
    system = AcausalCompiler(ev, ad)(name="drive")
    builder = DiagramBuilder()
    builder.add(system)
    source = builder.add(
        library.Constant(duty, name="duty") if isinstance(duty, float) else duty
    )
    builder.connect(source.output_ports[0], unit.input_port(system, "duty"))
    return builder.build(), system, unit


def _holding_thrust(cut_off=None, **kwargs):
    """The unit with an integral controller of its thrust, stopping the run
    when the battery voltage falls below ``cut_off``."""
    # the duty that holds HOVER_THRUST on a full battery, near enough
    current = KM * HOVER_SPEED**2 / KT
    volts = R_MOTOR * current + KT * HOVER_SPEED
    duty0 = volts / (OCV_VOLTS[-1] - (R_BATTERY + R_SUPPLY) * 0.65 * current)

    ev, ad, unit = _network(speed=HOVER_SPEED, **kwargs)
    system = AcausalCompiler(ev, ad)(name="drive")
    builder = DiagramBuilder()
    builder.add(system)
    error = builder.add(library.Adder(2, operators="+-", name="error"))
    target = builder.add(library.Constant(HOVER_THRUST, name="target"))
    gain = builder.add(library.Gain(0.3, name="gain"))
    duty = builder.add(library.Integrator(duty0, name="duty"))
    builder.connect(target.output_ports[0], error.input_ports[0])
    builder.connect(unit.output_port(system, "thrust"), error.input_ports[1])
    builder.connect(error.output_ports[0], gain.input_ports[0])
    builder.connect(gain.output_ports[0], duty.input_ports[0])
    builder.connect(duty.output_ports[0], unit.input_port(system, "duty"))
    if cut_off is not None:
        low = builder.add(library.Comparator(operator="<", name="low"))
        limit = builder.add(library.Constant(cut_off, name="cut_off"))
        stop = builder.add(library.Stop(name="stop"))
        builder.connect(unit.output_port(system, "battery_voltage"), low.input_ports[0])
        builder.connect(limit.output_ports[0], low.input_ports[1])
        builder.connect(low.output_ports[0], stop.input_ports[0])
    return builder.build(), system, unit, duty


def _run(diagram, system, unit, tf, signals=SIGNALS, **options):
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, tf),
        options=_options(**options),
        recorded_signals={s: unit.output_port(system, s) for s in signals},
    )
    return results, {s: np.asarray(results.outputs[s]) for s in signals}


def _with_parameters(diagram, system, values):
    context = diagram.create_context()
    sub = context[system.system_id]
    return context.with_subcontext(
        system.system_id, sub.with_parameters({**sub.parameters, **values})
    )


def _steady_speed(duty, ocv, resistance):
    """Where the motor torque balances the propeller's: ``a w^2 + K w = d ocv``
    with ``a = R k_m / K`` and the supply resistance seen through the
    controller, ``R = R_motor + d^2 resistance``."""
    a = (R_MOTOR + duty**2 * resistance) * KM / KT
    return (-KT + np.sqrt(KT**2 + 4.0 * a * duty * ocv)) / (2.0 * a)


def test_rotor_constants():
    k_f, k_m = propulsion.propeller_rotor_constants(CT, CQ, D, 1.0)
    assert k_f == pytest.approx(CT * D**4 / (4.0 * math.pi**2), rel=1e-14)
    assert k_m == pytest.approx(CQ * D**5 / (4.0 * math.pi**2), rel=1e-14)
    assert propulsion.propeller_rotor_constants(CT, CQ, D) == (
        pytest.approx(1.225 * k_f),
        pytest.approx(1.225 * k_m),
    )


def test_steady_state_power_balance_closes():
    # a battery large enough to hold its charge, and a short polarisation
    diagram, system, unit = _at_fixed_duty(0.6, capacity=1e4, polarisation=(1e-3, 100.0))
    _, out = _run(diagram, system, unit, 3.0)
    current, volts = out["battery_current"][-1], out["battery_voltage"][-1]
    motor_current, speed = out["motor_current"][-1], out["speed"][-1]

    assert current == pytest.approx(0.6 * motor_current, rel=1e-9)
    shaft = KM * speed**2 * speed
    losses = R_SUPPLY * current**2 + R_MOTOR * motor_current**2
    assert volts * current == pytest.approx(shaft + losses, rel=1e-6)
    assert out["thrust"][-1] == pytest.approx(KF * speed**2, rel=1e-12)


def test_the_thrust_rise_after_a_duty_step_has_the_linearised_time_constant():
    before, after, at = 0.55, 0.60, 1.0
    step = library.Step(start_value=before, end_value=after, step_time=at, name="duty")
    polarisation = (1e-3, 1.0)  # settles in 1 ms: part of the resistance here
    diagram, system, unit = _at_fixed_duty(step, capacity=1e4, polarisation=polarisation)
    results, out = _run(diagram, system, unit, 1.5, signals=("thrust", "speed"))
    time, thrust = np.asarray(results.time), out["thrust"]

    start, end = np.interp(at, time, thrust), thrust[-1]
    rising = (time >= at) & (time <= at + 0.2)
    reached = start + (1.0 - math.exp(-1.0)) * (end - start)
    measured = np.interp(reached, thrust[rising], time[rising]) - at

    # J dw/dt = K i - k_m w^2, i = (d V - K w) / R
    resistance = R_MOTOR + after**2 * (R_BATTERY + R_SUPPLY + polarisation[0])
    damping = KT**2 / resistance + 2.0 * KM * out["speed"][-1]
    predicted = (J_MOTOR + J_PROP) / damping
    assert measured == pytest.approx(predicted, rel=0.1)


def test_thrust_at_fixed_duty_falls_with_the_state_of_charge():
    duty, polarisation = 0.6, (1e-3, 1.0)
    diagram, system, unit = _at_fixed_duty(duty, capacity=0.2, polarisation=polarisation)
    results, out = _run(diagram, system, unit, 80.0, max_major_step_length=1.0)
    settled = np.asarray(results.time) > 0.5
    soc, thrust = out["soc"][settled], out["thrust"][settled]
    assert soc[0] > 0.95 and soc[-1] < 0.6

    resistance = R_BATTERY + R_SUPPLY + polarisation[0]
    ocv = np.interp(soc, OCV_SOC, OCV_VOLTS)
    predicted = KF * _steady_speed(duty, ocv, resistance) ** 2
    np.testing.assert_allclose(thrust, predicted, rtol=2e-4)
    assert thrust[0] - thrust[-1] == pytest.approx(predicted[0] - predicted[-1], rel=2e-3)
    assert thrust[0] - thrust[-1] > 0.4  # N: the sag is not within the tolerance


def test_a_discharge_at_hover_thrust_runs_to_the_cut_off_voltage():
    cut_off = 10.55
    diagram, system, unit, duty = _holding_thrust(cut_off=cut_off, capacity=0.05)
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 200.0),
        options=_options(max_major_step_length=1.0),
        recorded_signals={
            **{s: unit.output_port(system, s) for s in SIGNALS},
            "duty": duty.output_ports[0],
        },
    )
    out = {k: np.asarray(v) for k, v in results.outputs.items()}

    assert 20.0 < float(results.context.time) < 45.0
    assert out["battery_voltage"][-1] == pytest.approx(cut_off, abs=1e-6)
    assert np.all(out["battery_voltage"] > cut_off - 1e-9)  # no earlier crossing
    assert all(np.all(np.isfinite(v)) for v in out.values())
    np.testing.assert_allclose(out["thrust"], HOVER_THRUST, rtol=0.02)
    assert 0.0 < out["soc"][-1] < 0.3
    # the duty rises as the voltage sags, and keeps a margin
    assert out["duty"][0] < out["duty"][-1] < 0.9


def test_gradients_of_hover_endurance():
    """The end of a run is an event time, which ``jax.grad`` does not follow;
    the implicit-function theorem gives its derivative from the voltage."""
    cut_off, capacity = 10.55, 0.012
    stopping, system, _, _ = _holding_thrust(cut_off=cut_off, capacity=capacity)

    def endurance(values):
        context = _with_parameters(stopping, system, values)
        results = jaxonomy.simulate(
            stopping, context, (0.0, 100.0), options=_options(max_major_step_length=1.0)
        )
        return float(results.context.time)

    values = {"battery_R": R_BATTERY, "propeller_D": D}
    end = endurance(values)
    assert 5.0 < end < 12.0

    # the same unit without the stop, to differentiate the voltage at ``end``
    running, open_system, unit, _ = _holding_thrust(capacity=capacity)
    voltage = unit.output_port(open_system, "battery_voltage")

    def voltage_at(time, params):
        context = _with_parameters(running, open_system, params)
        results = jaxonomy.simulate(
            running,
            context,
            (0.0, time),
            options=_options(enable_autodiff=True, max_major_step_length=1.0),
        )
        return voltage.eval(results.context)

    params = {k: jnp.array(v) for k, v in values.items()}
    step = 0.01  # s
    slope = (voltage_at(end, params) - voltage_at(end - step, params)) / step
    assert slope < 0.0
    gradient = event_time_gradient(
        lambda t, v, p: v - cut_off,
        lambda t, v, p: slope,
        end,
        lambda p: voltage_at(end, p),
        params,
    )

    for name, value in values.items():
        h = 1e-3 * value
        difference = (
            endurance({**values, name: value + h}) - endurance({**values, name: value - h})
        ) / (2.0 * h)
        assert float(gradient[name]) == pytest.approx(difference, rel=3e-3), name
    # more resistance ends the flight sooner; at a given thrust a larger
    # propeller turns slower and lasts longer
    assert gradient["battery_R"] < 0.0 < gradient["propeller_D"]


@pytest.mark.parametrize("end", [8.5, 17.25, 20.0])
def test_gradients_of_the_currents_match_finite_differences(end):
    """A current is an algebraic unknown of the network: its gradient runs the
    adjoint from a seed on algebraic rows only. Past 10 s, the parameters'
    quadratures once failed the backward solve's first error test at every
    step size, at up to half the end times (17.25 s and 20 s among them)."""
    running, system, unit, _ = _holding_thrust(capacity=0.012)
    values = {"battery_R": R_BATTERY, "propeller_D": D}
    for signal in ("battery_current", "motor_current"):
        port = unit.output_port(system, signal)

        def current(params, autodiff=True):
            context = _with_parameters(running, system, params)
            results = jaxonomy.simulate(
                running,
                context,
                (0.0, end),
                options=_options(enable_autodiff=autodiff, max_major_step_length=1.0),
            )
            return port.eval(results.context)

        gradient = jax.grad(current)({k: jnp.array(v) for k, v in values.items()})
        for name, value in values.items():
            h = 1e-3 * value
            difference = (
                float(current({**values, name: value + h}, False))
                - float(current({**values, name: value - h}, False))
            ) / (2.0 * h)
            assert float(gradient[name]) == pytest.approx(difference, rel=1e-3), (signal, name, end)


def test_the_start_solves_the_network_at_the_duty_it_is_given():
    """The supply's duty is an input clipped to [0, 1]: the network's start is
    solved at the integrator's duty, not at the clip's value when compiled."""
    running, system, _, duty = _holding_thrust(capacity=0.012)
    context = running.create_context()
    assert float(context[duty.system_id].continuous_state) == pytest.approx(0.56, abs=0.01)
    residual = np.asarray(system.eval_time_derivatives(context))[system.n_ode :]
    assert np.max(np.abs(residual)) < 1e-9


@pytest.mark.parametrize(
    "end, rtol, atol, max_step",
    [
        (8.0, 1e-9, 1e-11, 1.0),
        (8.0, 1e-9, 1e-11, None),
        (32.0, 1e-8, 1e-10, 1.0),
        (32.0, 1e-8, 1e-10, None),
    ],
)
def test_the_voltage_gradient_holds_at_tight_tolerances_and_long_runs(
    end, rtol, atol, max_step
):
    """Smaller steps and longer runs cross more steps the adjoint must start
    consistent with the network's constraint."""
    running, system, unit, _ = _holding_thrust(capacity=0.012)
    port = unit.output_port(system, "battery_voltage")
    values = {"battery_R": R_BATTERY, "propeller_D": D}
    step_length = {} if max_step is None else {"max_major_step_length": max_step}

    def voltage(params, autodiff=True):
        context = _with_parameters(running, system, params)
        options = _options(
            rtol=rtol,
            atol=atol,
            max_major_steps=20000,
            enable_autodiff=autodiff,
            **step_length,
        )
        results = jaxonomy.simulate(running, context, (0.0, end), options=options)
        return port.eval(results.context)

    gradient = jax.grad(voltage)({k: jnp.array(v) for k, v in values.items()})
    for name, value in values.items():
        h = 1e-3 * value
        difference = (
            float(voltage({**values, name: value + h}, False))
            - float(voltage({**values, name: value - h}, False))
        ) / (2.0 * h)
        assert math.isfinite(difference), name
        assert float(gradient[name]) == pytest.approx(difference, rel=3e-4), name


def test_without_a_separate_propeller_inertia():
    diagram, system, unit = _at_fixed_duty(
        0.6, propeller_inertia=None, capacity=1e4, polarisation=(1e-3, 100.0)
    )
    assert unit.propeller_inertia is None
    _, out = _run(diagram, system, unit, 1.0, signals=("speed",))
    both = _at_fixed_duty(0.6, capacity=1e4, polarisation=(1e-3, 100.0))
    _, with_inertia = _run(*both, 1.0, signals=("speed",))
    # the inertia sets the transient, not where it ends
    assert out["speed"][-1] == pytest.approx(with_inertia["speed"][-1], rel=1e-6)


def test_signals_the_unit_does_not_have_are_refused():
    ev, ad, unit = _network(soc_port=False)
    system = AcausalCompiler(ev, ad)(name="drive")
    for signal in ("soc", "torque"):
        with pytest.raises(KeyError, match=signal):
            unit.output_port(system, signal)
    with pytest.raises(KeyError, match="density"):
        unit.input_port(system, "density")


def test_a_part_without_the_chain_s_ports_is_refused():
    ev, ad = EqnEnv(), AcausalDiagram()
    with pytest.raises(AcausalModelError, match="motor.*'pos'"):
        propulsion.electric_propulsion_unit(
            ev,
            ad,
            battery=elec.Battery(ev, name="battery"),
            motor=rot.Inertia(ev, name="flywheel"),
            propeller=rot.Propeller(ev, name="propeller"),
            supply_resistance=0.02,
        )


def test_a_unit_reloads_from_its_model_document_and_simulates_the_same():
    diagram, system, unit = _at_fixed_duty(0.6)
    model, _ = convert(diagram)
    text = json.dumps(model.to_dict())
    kinds = {node["type"] for node in json.loads(text)["diagram"]["nodes"]}
    assert {"acausal.electrical.AveragedChopper", "acausal.rotational.Propeller"} <= kinds

    reloaded = load_model(json.loads(text)).diagram
    (again,) = [n for n in reloaded.nodes if isinstance(n, type(system))]

    def final_state(diagram, system):
        results = jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, 0.2), options=_options()
        )
        return np.asarray(results.context[system.system_id].continuous_state)

    np.testing.assert_array_equal(
        final_state(reloaded, again), final_state(diagram, system)
    )


def test_a_document_with_half_a_propeller_table_is_refused():
    model, _ = convert(_at_fixed_duty(0.6)[0])
    document = json.loads(json.dumps(model.to_dict()))
    (node,) = [
        n
        for n in document["diagram"]["nodes"]
        if n["type"] == "acausal.rotational.Propeller"
    ]
    node["parameters"]["J_table"] = {"value": "[0.0, 0.5]"}
    with pytest.raises(Exception, match="together"):
        load_model(document)


_CHILD = """
import numpy as np
from test.acausal.test_electric_propulsion_unit import _at_fixed_duty, _run
results, out = _run(*_at_fixed_duty(0.6), 0.2)
print(np.asarray(results.time).tobytes().hex()[-64:])
for name in sorted(out):
    print(name, out[name].tobytes().hex()[-64:], len(out[name]))
"""


def test_the_unit_simulates_to_the_same_bits_in_every_process():
    root = Path(__file__).resolve().parents[2]

    def run(seed):
        env = {
            **os.environ,
            "PYTHONHASHSEED": str(seed),
            "PYTHONPATH": str(root),
            "JAX_PLATFORMS": "cpu",
        }
        done = subprocess.run(
            [sys.executable, "-c", _CHILD],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip().splitlines()[-(len(SIGNALS) + 1) :]

    first = run(0)
    assert len(first) == len(SIGNALS) + 1
    assert run(1) == first
    assert run(7) == first
