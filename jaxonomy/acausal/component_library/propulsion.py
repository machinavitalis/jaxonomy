# SPDX-License-Identifier: MIT

"""Electric propulsion: a battery-to-thrust unit wired from existing
components, and propeller coefficients as rotor constants."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..error import AcausalModelError
from .electrical import (
    AveragedChopper,
    CurrentSensor,
    Ground,
    Resistor,
    VoltageSensor,
)
from .rotational import Inertia, MotionSensor, Propeller

__all__ = [
    "PropulsionUnit",
    "electric_propulsion_unit",
    "propeller_rotor_constants",
]


def propeller_rotor_constants(CT, CQ, D, density=1.225):
    """The constants of ``thrust = k_f * w**2`` and ``torque = k_m * w**2``.

    Args:
        CT, CQ: Thrust and torque coefficients, with ``n`` in rev/s:
            ``T = CT*density*n**2*D**4``, ``Q = CQ*density*n**2*D**5``.
        D: Diameter, m.
        density: Air density, kg/m^3; sea level by default.

    Returns:
        ``(k_f, k_m)`` in N*s^2/rad^2 and N*m*s^2/rad^2, for ``w`` in rad/s:
        ``k_f = CT*density*D**4/(4*pi**2)``,
        ``k_m = CQ*density*D**5/(4*pi**2)``.
    """
    per_rev = density / (4.0 * math.pi**2)
    return CT * per_rev * D**4, CQ * per_rev * D**5


@dataclass(frozen=True)
class PropulsionUnit:
    """The components of one :func:`electric_propulsion_unit`, and where its
    signals are on the compiled system.

    Signals in: ``"duty"``, and ``"density"`` and ``"airspeed"`` when the
    propeller has those ports. Signals out: ``"thrust"`` (N), ``"speed"``
    (rad/s), ``"battery_current"`` (A, positive discharging),
    ``"battery_voltage"`` (V, at the battery's terminals),
    ``"motor_current"`` (A), and ``"soc"`` when the battery has an
    ``enable_soc_port`` output.
    """

    battery: object
    supply_resistance: Resistor
    controller: AveragedChopper
    motor: object
    propeller_inertia: Inertia | None
    propeller: Propeller
    supply_current: CurrentSensor
    motor_current: CurrentSensor
    terminal_voltage: VoltageSensor
    speed_sensor: MotionSensor
    ground: Ground

    def input_port(self, system, signal: str):
        """The input port of the compiled ``system`` that takes ``signal``."""
        sources = {
            "duty": self.controller,
            "density": self.propeller,
            "airspeed": self.propeller,
        }
        sym = self._symbol(sources, signal, signal)
        return system.input_ports[system.insym_to_portid[sym]]

    def output_port(self, system, signal: str):
        """The output port of the compiled ``system`` that gives ``signal``."""
        sources = {
            "thrust": (self.propeller, "thrust"),
            "speed": (self.speed_sensor, "w_rel"),
            "battery_current": (self.supply_current, "i"),
            "battery_voltage": (self.terminal_voltage, "v"),
            "motor_current": (self.motor_current, "i"),
            "soc": (self.battery, "soc"),
        }
        component, port = sources.get(signal, (None, None))
        sym = self._symbol({signal: component}, signal, port)
        return system.output_ports[system.outsym_to_portid[sym]]

    @staticmethod
    def _symbol(sources, signal, port):
        component = sources.get(signal)
        sym = None if component is None else component.get_sym_by_port_name(port)
        if sym is None:
            raise KeyError(f"this propulsion unit has no signal {signal!r}")
        return sym


def electric_propulsion_unit(
    ev,
    ad,
    *,
    battery,
    motor,
    propeller,
    supply_resistance: float,
    propeller_inertia: float | None = None,
    name: str = "unit",
) -> PropulsionUnit:
    """Wire a battery, a speed controller, a motor and a propeller into ``ad``.

    The chain is::

        battery -> supply resistance -> AveragedChopper (duty) -> motor
                -> propeller inertia -> propeller

    with current, voltage and speed sensors, and the negative terminals of
    the battery and both sides of the chopper on one ground.

    Args:
        ev: The network's equation environment.
        ad: The network (:class:`AcausalDiagram`) the unit is added to.
        battery: A source with pins ``p`` and ``n``, such as
            ``electrical.Battery``.
        motor: A motor with ports ``pos``, ``neg`` and ``shaft``, such as
            ``electrical.IdealMotor``; its ``J`` is the motor's rotor
            inertia, and its ``initial_velocity`` starts the shaft.
        propeller: A :class:`~.rotational.Propeller`.
        supply_resistance: Resistance of the wiring and the controller
            between battery and chopper, ohm.
        propeller_inertia: Inertia of the propeller and hub, kg*m^2; None
            when the motor's ``J`` already includes it.
        name: Prefix of the names of the components this function adds.

    Returns:
        The :class:`PropulsionUnit`. Compile ``ad``, then connect a duty
        signal in [0, 1] to ``unit.input_port(system, "duty")``.
    """
    for role, component, ports in (
        ("battery", battery, ("p", "n")),
        ("motor", motor, ("pos", "neg", "shaft")),
        ("propeller", propeller, ("flange",)),
    ):
        missing = [p for p in ports if p not in component.ports]
        if missing:
            raise AcausalModelError(
                message=f"electric_propulsion_unit {name!r}: the {role} "
                f"{component.name!r} has no port {missing[0]!r}"
            )

    unit = PropulsionUnit(
        battery=battery,
        supply_resistance=Resistor(
            ev, name=f"{name}_supply_resistance", R=supply_resistance
        ),
        controller=AveragedChopper(ev, name=f"{name}_controller"),
        motor=motor,
        propeller_inertia=(
            None
            if propeller_inertia is None
            else Inertia(ev, name=f"{name}_propeller_inertia", I=propeller_inertia)
        ),
        propeller=propeller,
        supply_current=CurrentSensor(ev, name=f"{name}_supply_current"),
        motor_current=CurrentSensor(ev, name=f"{name}_motor_current"),
        terminal_voltage=VoltageSensor(ev, name=f"{name}_terminal_voltage"),
        speed_sensor=MotionSensor(ev, name=f"{name}_speed", enable_flange_b=False),
        ground=Ground(ev, name=f"{name}_ground"),
    )
    chopper = unit.controller

    ad.connect(battery, "p", unit.supply_current, "p")
    ad.connect(unit.supply_current, "n", unit.supply_resistance, "p")
    ad.connect(unit.supply_resistance, "n", chopper, "p1")
    ad.connect(chopper, "p2", unit.motor_current, "p")
    ad.connect(unit.motor_current, "n", motor, "pos")
    ad.connect(motor, "neg", chopper, "n2")
    for negative in (chopper, "n1"), (chopper, "n2"), (unit.ground, "p"):
        ad.connect(battery, "n", *negative)
    ad.connect(unit.terminal_voltage, "p", battery, "p")
    ad.connect(unit.terminal_voltage, "n", battery, "n")

    if unit.propeller_inertia is None:
        ad.connect(motor, "shaft", propeller, "flange")
    else:
        ad.connect(motor, "shaft", unit.propeller_inertia, "flange")
        ad.connect(unit.propeller_inertia, "flange", propeller, "flange")
    ad.connect(motor, "shaft", unit.speed_sensor, "flange_a")
    return unit
