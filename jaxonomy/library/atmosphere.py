# SPDX-License-Identifier: MIT

"""The International Standard Atmosphere up to 20 km: temperature, pressure,
density and speed of sound of dry air against altitude (ISO 2533; below 32 km
the U.S. Standard Atmosphere, 1976, is the same).

Altitude is geometric height above mean sea level, in metres. The standard's
layers are laid out in geopotential altitude ``H = r0 z / (r0 + z)``, ``r0 =
6356766 m``, which the functions compute: a temperature lapse of 6.5 K/km
from sea level to ``H = 11 km``, constant 216.65 K above it.

The layers cover -2 km to 20 km. The functions do not refuse an altitude
outside that range: below sea level the lapse continues, and above 20 km the
isothermal layer does, though the standard's temperature rises again there.

``delta_temperature`` is a non-standard day (ISA + delta): it is added to the
temperature at every altitude while the pressure stays the standard day's,
and density and speed of sound follow from the two.
"""

from __future__ import annotations

from functools import wraps
from typing import NamedTuple

from ..backend import numpy_api as npa
from ..framework import LeafSystem, parameters
from ..framework.units import parse_unit

__all__ = [
    "AtmosphereState",
    "StandardAtmosphere",
    "isa_atmosphere",
    "isa_density",
    "isa_pressure",
    "isa_speed_of_sound",
    "isa_temperature",
]

# Defining values of ISO 2533.
_T0 = 288.15  # sea-level temperature, K
_P0 = 101325.0  # sea-level pressure, Pa
_LAPSE = -0.0065  # temperature gradient to the tropopause, K/m
_H_TROPOPAUSE = 11000.0  # geopotential altitude, m
_G0 = 9.80665  # standard gravity, m/s^2
_R_AIR = 287.05287  # specific gas constant of dry air, J/(kg K)
_GAMMA = 1.4  # ratio of specific heats
_R_EARTH = 6356766.0  # radius for geopotential altitude, m


class AtmosphereState(NamedTuple):
    """The air at one altitude: temperature (K), pressure (Pa), density
    (kg/m^3) and speed of sound (m/s)."""

    temperature: npa.ndarray
    pressure: npa.ndarray
    density: npa.ndarray
    speed_of_sound: npa.ndarray


def _standard_day(altitude):
    """Standard temperature (K) and pressure (Pa) at a geometric altitude."""
    z = npa.asarray(altitude)
    h = _R_EARTH * z / (_R_EARTH + z)
    # The part of h inside the gradient layer; the rest is isothermal. One
    # expression for both keeps every branch finite, value and gradient.
    h_gradient = npa.where(h < _H_TROPOPAUSE, h, _H_TROPOPAUSE)
    t = _T0 + _LAPSE * h_gradient
    p = (
        _P0
        * (t / _T0) ** (-_G0 / (_LAPSE * _R_AIR))
        * npa.exp(-_G0 * (h - h_gradient) / (_R_AIR * t))
    )
    return t, p


def isa_atmosphere(altitude, delta_temperature=0.0) -> AtmosphereState:
    """The standard atmosphere at a geometric altitude above mean sea level.

    Args:
        altitude: Geometric height above mean sea level, m. A scalar or an
            array; the results have its shape.
        delta_temperature: Temperature offset from the standard day, K, at
            unchanged pressure.

    Returns:
        :class:`AtmosphereState`: temperature (K), pressure (Pa), density
        (kg/m^3) and speed of sound (m/s).
    """
    t_standard, pressure = _standard_day(altitude)
    temperature = t_standard + delta_temperature
    return AtmosphereState(
        temperature=temperature,
        pressure=pressure,
        density=pressure / (_R_AIR * temperature),
        speed_of_sound=npa.sqrt(_GAMMA * _R_AIR * temperature),
    )


def isa_temperature(altitude, delta_temperature=0.0):
    """Air temperature, K; arguments as :func:`isa_atmosphere`."""
    return isa_atmosphere(altitude, delta_temperature).temperature


def isa_pressure(altitude):
    """Air pressure, Pa, at a geometric altitude (m). It does not depend on
    the day's temperature offset."""
    return _standard_day(altitude)[1]


def isa_density(altitude, delta_temperature=0.0):
    """Air density, kg/m^3; arguments as :func:`isa_atmosphere`."""
    return isa_atmosphere(altitude, delta_temperature).density


def isa_speed_of_sound(altitude, delta_temperature=0.0):
    """Speed of sound, m/s; arguments as :func:`isa_atmosphere`."""
    return isa_atmosphere(altitude, delta_temperature).speed_of_sound


def _parameter_units(**units):
    """Give a block's declared parameters their units. Goes above
    ``@parameters``, which declares them as the constructor returns."""

    def decorate(init):
        @wraps(init)
        def init_with_units(self, *args, **kwargs):
            init(self, *args, **kwargs)
            declared = {**self.static_parameters, **self.dynamic_parameters}
            for name, unit in units.items():
                if name in declared and declared[name].units is None:
                    declared[name].units = parse_unit(unit)

        return init_with_units

    return decorate


class StandardAtmosphere(LeafSystem):
    """The International Standard Atmosphere up to 20 km.

    Temperature, pressure, density and speed of sound of the air at an
    altitude, as :func:`isa_atmosphere` gives them (see the module docstring
    for the layers and the range).

    Input ports:
        (0) ``altitude``: geometric height above mean sea level, m.

    Output ports:
        (0) ``temperature``: K.
        (1) ``pressure``: Pa.
        (2) ``density``: kg/m^3.
        (3) ``speed_of_sound``: m/s.

    Parameters:
        delta_temperature: Temperature offset from the standard day, K, at
            unchanged pressure (ISA + delta).
    """

    @_parameter_units(delta_temperature="K")
    @parameters(dynamic=["delta_temperature"])
    def __init__(self, delta_temperature=0.0, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port(name="altitude", units=parse_unit("m"))
        for name, callback, unit in (
            ("temperature", self._temperature, "K"),
            ("pressure", self._pressure, "Pa"),
            ("density", self._density, "kg/m^3"),
            ("speed_of_sound", self._speed_of_sound, "m/s"),
        ):
            self.declare_output_port(
                callback,
                name=name,
                units=parse_unit(unit),
                prerequisites_of_calc=[self.input_ports[0].ticket],
                requires_inputs=True,
            )

    def _temperature(self, _time, _state, altitude, **params):
        return isa_temperature(altitude, params["delta_temperature"])

    def _pressure(self, _time, _state, altitude, **_params):
        return isa_pressure(altitude)

    def _density(self, _time, _state, altitude, **params):
        return isa_density(altitude, params["delta_temperature"])

    def _speed_of_sound(self, _time, _state, altitude, **params):
        return isa_speed_of_sound(altitude, params["delta_temperature"])
