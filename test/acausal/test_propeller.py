# SPDX-License-Identifier: MIT

"""The acausal ``Propeller``: thrust and torque from its coefficients, as a
load on a shaft, with density and airspeed from signals, and differentiable
in its diameter and coefficients."""

import math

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
    propulsion,
    rotational as rot,
)
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

D, CT, CQ, RHO = 0.254, 0.1244, 0.00802, 1.225
KF, KM = propulsion.propeller_rotor_constants(CT, CQ, D, RHO)

_OPTS = SimulatorOptions(
    math_backend="jax", ode_solver_method="bdf", rtol=1e-8, atol=1e-10
)


def _compile(ev, ad, inputs=()):
    """Compile ``ad`` and drive its causal ``inputs``, a sequence of
    ``(component, port, value)``, with constants."""
    system = AcausalCompiler(ev, ad)(name="net")
    builder = DiagramBuilder()
    builder.add(system)
    for component, port, value in inputs:
        source = builder.add(library.Constant(float(value), name=f"{port}_in"))
        index = system.insym_to_portid[component.get_sym_by_port_name(port)]
        builder.connect(source.output_ports[0], system.input_ports[index])
    return builder.build(), system


def _port(system, component, name):
    return system.output_ports[system.outsym_to_portid[component.get_sym_by_port_name(name)]]


def _final(diagram, system, outputs, tf=0.01):
    """The values of ``{label: (component, port)}`` at ``tf``."""
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, tf),
        options=_OPTS,
        recorded_signals={k: _port(system, *v) for k, v in outputs.items()},
    )
    return {k: float(np.asarray(results.outputs[k])[-1]) for k in outputs}


def _flywheel(ev, speed):
    """A flywheel heavy enough to keep ``speed`` over the run."""
    return rot.Inertia(
        ev, name="flywheel", I=1e9, initial_velocity=speed, initial_velocity_fixed=True
    )


def _driven(speed, density=None, airspeed=None, **propeller):
    """A propeller turned at ``speed`` by a flywheel, through a torque sensor;
    returns thrust and the torque the propeller takes."""
    ev, ad = EqnEnv(), AcausalDiagram()
    drive = _flywheel(ev, speed)
    torque = rot.TorqueSensor(ev, name="torque")
    prop = rot.Propeller(
        ev,
        name="prop",
        enable_density_port=density is not None,
        enable_airspeed_port=airspeed is not None,
        **{"D": D, "CT": CT, "CQ": CQ, **propeller},
    )
    ad.connect(drive, "flange", torque, "flange_a")
    ad.connect(torque, "flange_b", prop, "flange")
    inputs = []
    if density is not None:
        inputs.append((prop, "density", density))
    if airspeed is not None:
        inputs.append((prop, "airspeed", airspeed))
    diagram, system = _compile(ev, ad, inputs)
    return _final(diagram, system, {"thrust": (prop, "thrust"), "torque": (torque, "tau")})


@pytest.mark.parametrize("speed", [500.0, -500.0])
def test_thrust_and_torque_follow_the_coefficients(speed):
    n = speed / (2.0 * math.pi)
    out = _driven(speed)
    assert out["thrust"] == pytest.approx(CT * RHO * n**2 * D**4, rel=1e-12)
    # the torque opposes rotation: the drive gives it with the sign of the speed
    assert out["torque"] == pytest.approx(CQ * RHO * n * abs(n) * D**5, rel=1e-12)
    # the same, per rad/s
    assert out["thrust"] == pytest.approx(KF * speed**2, rel=1e-12)
    assert out["torque"] == pytest.approx(KM * speed * abs(speed), rel=1e-12)


def test_the_torque_goes_smoothly_through_zero_speed():
    for speed in (-1e-3, 0.0, 1e-3):
        out = _driven(speed)
        assert out["torque"] == pytest.approx(KM * speed * abs(speed), rel=1e-9, abs=0)
        assert out["thrust"] == pytest.approx(KF * speed**2, rel=1e-12, abs=0)


def test_shaft_power_is_2_pi_n_q():
    """With ``CQ = CP / (2 pi)``, torque times speed is ``CP rho n^3 D^5``."""
    cp, speed = 0.0504, 550.0
    n = speed / (2.0 * math.pi)
    torque = _driven(speed, CQ=cp / (2.0 * math.pi))["torque"]
    assert torque * speed == pytest.approx(cp * RHO * n**3 * D**5, rel=1e-12)
    assert torque * speed == pytest.approx(2.0 * math.pi * n * torque, rel=1e-12)


def test_thrust_and_torque_are_linear_in_the_density_from_the_port():
    sea, thin = _driven(500.0, density=RHO), _driven(500.0, density=0.9)
    assert sea["thrust"] == pytest.approx(_driven(500.0)["thrust"], rel=1e-12)
    for key in ("thrust", "torque"):
        assert thin[key] / sea[key] == pytest.approx(0.9 / RHO, rel=1e-12)


J_TABLE = [0.0, 0.2, 0.4, 0.6]
CT_TABLE = [0.12, 0.095, 0.06, 0.01]
CQ_TABLE = [0.0076, 0.0072, 0.0060, 0.0040]


@pytest.mark.parametrize(
    "speed, airspeed",
    [(500.0, 0.0), (500.0, 4.0), (-500.0, 4.0), (500.0, 7.3), (500.0, 40.0), (500.0, -3.0)],
)
def test_coefficient_tables_are_read_at_the_advance_ratio(speed, airspeed):
    n = speed / (2.0 * math.pi)
    advance = airspeed / (abs(n) * D)  # 0 to far beyond the table's end
    out = _driven(
        speed, airspeed=airspeed, J_table=J_TABLE, CT_table=CT_TABLE, CQ_table=CQ_TABLE
    )
    ct = np.interp(advance, J_TABLE, CT_TABLE)
    cq = np.interp(advance, J_TABLE, CQ_TABLE)
    assert out["thrust"] == pytest.approx(ct * RHO * n**2 * D**4, rel=1e-10)
    assert out["torque"] == pytest.approx(cq * RHO * n * abs(n) * D**5, rel=1e-10)


def test_a_tabulated_propeller_at_rest_gives_zero_not_nan():
    out = _driven(0.0, airspeed=5.0, J_table=J_TABLE, CT_table=CT_TABLE, CQ_table=CQ_TABLE)
    assert out == {"thrust": 0.0, "torque": 0.0}


def test_the_airspeed_parameter_stands_in_for_the_port():
    tables = dict(J_table=J_TABLE, CT_table=CT_TABLE, CQ_table=CQ_TABLE)
    from_port = _driven(500.0, airspeed=4.0, **tables)["thrust"]
    ev, ad = EqnEnv(), AcausalDiagram()
    drive = _flywheel(ev, 500.0)
    prop = rot.Propeller(ev, name="prop", D=D, airspeed=4.0, **tables)
    ad.connect(drive, "flange", prop, "flange")
    diagram, system = _compile(ev, ad)
    from_parameter = _final(diagram, system, {"thrust": (prop, "thrust")})["thrust"]
    assert from_parameter == pytest.approx(from_port, rel=1e-12)
    assert from_parameter < _driven(500.0, **tables)["thrust"]


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"J_table": J_TABLE}, "together"),
        ({"enable_airspeed_port": True}, "airspeed port"),
        (
            {"J_table": [0.0, 0.4, 0.2, 0.6], "CT_table": CT_TABLE, "CQ_table": CQ_TABLE},
            "increasing",
        ),
        (
            {
                "J_table": jnp.array([0.0, 0.4, 0.2, 0.6]),
                "CT_table": jnp.array(CT_TABLE),
                "CQ_table": jnp.array(CQ_TABLE),
            },
            "increasing",
        ),
    ],
)
def test_an_inconsistent_propeller_is_refused(arguments, message):
    with pytest.raises(AcausalModelError, match=message):
        rot.Propeller(EqnEnv(), name="prop", **arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"enable_density_port": True},
        {
            "J_table": J_TABLE,
            "CT_table": CT_TABLE,
            "CQ_table": CQ_TABLE,
            "enable_airspeed_port": True,
        },
    ],
)
def test_the_propeller_s_units_balance(arguments):
    assert rot.Propeller(EqnEnv(), name="prop", **arguments).check_units() == ()


def _spun_up(torque=0.08):
    """A constant torque on an inertia and the propeller, from rest."""
    ev, ad = EqnEnv(), AcausalDiagram()
    source = rot.TorqueSource(ev, name="source", tau=torque, enable_flange_b=False)
    inertia = rot.Inertia(
        ev, name="inertia", I=3e-5, initial_velocity=0.0, initial_velocity_fixed=True
    )
    prop = rot.Propeller(ev, name="prop", D=D, CT=CT, CQ=CQ)
    speed = rot.MotionSensor(ev, name="speed", enable_flange_b=False)
    ad.connect(source, "flange_a", inertia, "flange")
    ad.connect(inertia, "flange", prop, "flange")
    ad.connect(inertia, "flange", speed, "flange_a")
    diagram, system = _compile(ev, ad)
    return diagram, system, prop, speed


def test_a_torque_on_an_inertia_settles_where_the_load_balances_it():
    torque = 0.08
    diagram, system, prop, speed = _spun_up(torque)
    out = _final(
        diagram, system, {"w": (speed, "w_rel"), "thrust": (prop, "thrust")}, tf=3.0
    )
    steady = math.sqrt(torque / KM)
    assert out["w"] == pytest.approx(steady, rel=1e-6)
    # torque = k_m w^2, so thrust = k_f w^2 = (CT / CQ) torque / D
    assert out["thrust"] == pytest.approx(CT / CQ * torque / D, rel=1e-6)


def test_jit_vmap_and_gradients_in_diameter_and_coefficients():
    torque = 0.08
    diagram, system, prop, _ = _spun_up(torque)
    thrust = _port(system, prop, "thrust")
    base = diagram.create_context()
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="bdf",
        rtol=1e-8,
        atol=1e-10,
        enable_autodiff=True,
    )

    def settled_thrust(values):
        sub = base[system.system_id]
        sub = sub.with_parameters({**sub.parameters, **values})
        context = base.with_subcontext(system.system_id, sub)
        results = jaxonomy.simulate(diagram, context, (0.0, 3.0), options=options)
        return thrust.eval(results.context)

    values = {"prop_D": jnp.array(D), "prop_CT": jnp.array(CT), "prop_CQ": jnp.array(CQ)}
    value, grads = jax.jit(jax.value_and_grad(settled_thrust))(values)
    exact = CT / CQ * torque / D
    assert float(value) == pytest.approx(exact, rel=1e-6)
    closed_form = {"prop_D": -exact / D, "prop_CT": exact / CT, "prop_CQ": -exact / CQ}
    for name, expected in closed_form.items():
        step = 1e-4 * float(values[name])
        difference = (
            settled_thrust({**values, name: values[name] + step})
            - settled_thrust({**values, name: values[name] - step})
        ) / (2.0 * step)
        assert float(grads[name]) == pytest.approx(float(difference), rel=1e-4)
        assert float(grads[name]) == pytest.approx(expected, rel=1e-4)

    diameters = jnp.array([0.20, D, 0.30])
    swept = jax.vmap(lambda d: settled_thrust({**values, "prop_D": d}))(diameters)
    np.testing.assert_allclose(swept, CT / CQ * torque / np.asarray(diameters), rtol=1e-6)
