# SPDX-License-Identifier: MIT

"""Steady wind with a shear profile, and the low-altitude turbulence
parameters of MIL-F-8785C. SI units throughout.

Wind is the air's velocity in the world frame, m/s, at the vehicle's
position: a vehicle model subtracts it from its own velocity to get the
velocity relative to the air. The world frame here is east-north-up (``x``
east, ``y`` north, ``z`` up); in north-east-down the same vector is
``[v_north, v_east, v_down] = [w[1], w[0], -w[2]]``. Height is height above
ground.
"""

from __future__ import annotations

from ..backend import numpy_api as npa
from ..framework import LeafSystem, parameters
from ..framework.error import BlockParameterError
from ..framework.units import parse_unit
from .atmosphere import _parameter_units

__all__ = ["WindShear", "wind_shear", "dryden_low_altitude"]

_LAWS = ("power", "log")
_FOOT = 0.3048  # m


def wind_shear(
    height,
    reference_speed,
    reference_height=10.0,
    from_direction=0.0,
    law="power",
    exponent=1.0 / 7.0,
    roughness_length=0.03,
):
    """The steady wind at a height above ground, by a shear law.

    The wind is horizontal, its speed ``V`` given by

    * ``law="power"``: ``V = reference_speed * (height / reference_height)
      ** exponent``;
    * ``law="log"``: ``V = reference_speed * ln(height / roughness_length) /
      ln(reference_height / roughness_length)``, and zero from the roughness
      length down.

    At and below the ground (``height <= 0``) it is zero, with a zero
    gradient.

    Args:
        height: Height above ground, m.
        reference_speed: Wind speed at ``reference_height``, m/s.
        reference_height: Height of the reference speed, m (> 0, and above
            ``roughness_length`` for the logarithmic law).
        from_direction: Compass bearing the wind blows *from*, rad clockwise
            from north: 0 is a northerly (it blows south), ``pi / 2`` an
            easterly.
        law: ``"power"`` or ``"log"``.
        exponent: Exponent of the power law, dimensionless. The default 1/7
            is the usual one for neutral air over flat open ground.
        roughness_length: Roughness length ``z0`` of the logarithmic law, m
            (> 0). The default 0.03 m is that of open grassland.

    Returns:
        The world-frame wind velocity ``[east, north, up]``, m/s, in the last
        axis; the vertical component is zero.
    """
    if law not in _LAWS:
        raise ValueError(f"law must be one of {_LAWS}, got {law!r}")
    height = npa.asarray(height)
    lowest = 0.0 if law == "power" else roughness_length
    above = height > lowest
    # Below the law's range a harmless height stands in, so that neither the
    # value nor the gradient of the unused branch is infinite.
    h = npa.where(above, height, reference_height)
    if law == "power":
        profile = (h / reference_height) ** exponent
    else:
        profile = npa.log(h / roughness_length) / npa.log(
            reference_height / roughness_length
        )
    speed = npa.where(above, reference_speed * profile, 0.0)
    east = -speed * npa.sin(from_direction)
    north = -speed * npa.cos(from_direction)
    return npa.stack([east, north, npa.zeros_like(east)], axis=-1)


def _known(value):
    """``value`` as a float where it is a plain number, else None (a traced
    or batched value is not checked)."""
    try:
        return float(value)
    except Exception:
        return None


class WindShear(LeafSystem):
    """Steady wind with a power-law or logarithmic shear profile.

    The block form of :func:`wind_shear`, which gives the two laws. The
    output is the world-frame (east-north-up) wind velocity.

    Input ports:
        (0) ``height``: height above ground, m.

    Output ports:
        (0) ``wind``: ``[east, north, up]``, m/s.

    Parameters:
        reference_speed: Wind speed at ``reference_height``, m/s.
        reference_height: Height of the reference speed, m (> 0).
        from_direction: Compass bearing the wind blows from, rad clockwise
            from north.
        law: ``"power"`` or ``"log"``.
        exponent: Exponent of the power law, dimensionless.
        roughness_length: Roughness length of the logarithmic law, m (> 0,
            below ``reference_height``).
    """

    @_parameter_units(
        reference_speed="m/s",
        reference_height="m",
        from_direction="rad",
        roughness_length="m",
    )
    @parameters(
        static=["law"],
        dynamic=[
            "reference_speed",
            "reference_height",
            "from_direction",
            "exponent",
            "roughness_length",
        ],
    )
    def __init__(
        self,
        reference_speed,
        reference_height=10.0,
        from_direction=0.0,
        law="power",
        exponent=1.0 / 7.0,
        roughness_length=0.03,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if law not in _LAWS:
            raise BlockParameterError(
                f"WindShear: law must be one of {_LAWS}, got {law!r}",
                system=self,
                parameter_name="law",
            )
        self._law = law
        floor = _known(roughness_length) if law == "log" else 0.0
        if floor is not None:
            if law == "log" and not floor > 0.0:
                raise BlockParameterError(
                    f"WindShear: roughness_length must be > 0, got {floor}",
                    system=self,
                    parameter_name="roughness_length",
                )
            z_ref = _known(reference_height)
            if z_ref is not None and not z_ref > floor:
                raise BlockParameterError(
                    f"WindShear: reference_height must be above {floor} m, "
                    f"got {z_ref}",
                    system=self,
                    parameter_name="reference_height",
                )
        self.declare_input_port(name="height", units=parse_unit("m"))
        self.declare_output_port(
            self._wind,
            name="wind",
            units=parse_unit("m/s"),
            prerequisites_of_calc=[self.input_ports[0].ticket],
            requires_inputs=True,
        )

    def _wind(self, _time, _state, height, **params):
        return wind_shear(height, law=self._law, **params)


def dryden_low_altitude(height, wind_speed_6m):
    """Dryden scale lengths and intensities of the low-altitude turbulence
    model of MIL-F-8785C, for :class:`~jaxonomy.library.DrydenTurbulence`.

    With ``h`` the height above ground in feet and ``W20`` the wind speed at
    20 ft (6 m)::

        L_w = h                      L_u = L_v = h / (0.177 + 0.000823 h)**1.2
        sigma_w = 0.1 W20            sigma_u = sigma_v
                                             = sigma_w / (0.177 + 0.000823 h)**0.4

    The model holds from 10 ft to 1000 ft (3.048 m to 304.8 m); a height
    outside that range takes the value at the nearer end. At 1000 ft the
    turbulence is isotropic. The handbook's ``u`` component lies along the
    mean horizontal wind and ``w`` is vertical.

    MIL-F-8785C gives its von Karman form the same low-altitude lengths and
    intensities, so they are
    :class:`~jaxonomy.library.VonKarmanTurbulence`'s arguments too.

    The scale lengths are those of the spectra ``DrydenTurbulence`` uses,
    MIL-F-8785C's. MIL-HDBK-1797 writes the lateral and vertical spectra in
    ``2 L``, so the same turbulence has ``L_v`` and ``L_w`` half these there
    (``2 L_w = h``, ``2 L_v = L_u``): pass the values returned here to the
    block as they are.

    References: MIL-F-8785C, *Military Specification: Flying Qualities of
    Piloted Airplanes* (1980), low-altitude turbulence; MIL-HDBK-1797,
    *Flying Qualities of Piloted Aircraft* (1997).

    Args:
        height: Height above ground, m.
        wind_speed_6m: Mean wind speed at 6 m (20 ft) above ground, m/s. The
            handbook's light, moderate and severe turbulence correspond to
            15, 30 and 45 knots (7.7, 15.4 and 23.1 m/s).

    Returns:
        A dict of ``sigma_u``, ``sigma_v``, ``sigma_w`` (m/s) and
        ``length_u``, ``length_v``, ``length_w`` (m)::

            DrydenTurbulence(0.05, airspeed=20.0, seed=1,
                             **dryden_low_altitude(100.0, 7.7))
    """
    h = npa.clip(npa.asarray(height) / _FOOT, 10.0, 1000.0)
    k = 0.177 + 0.000823 * h
    length_horizontal = _FOOT * h / k**1.2
    sigma_w = 0.1 * wind_speed_6m * npa.ones_like(k)
    sigma_horizontal = sigma_w / k**0.4
    return {
        "sigma_u": sigma_horizontal,
        "sigma_v": sigma_horizontal,
        "sigma_w": sigma_w,
        "length_u": length_horizontal,
        "length_v": length_horizontal,
        "length_w": _FOOT * h,
    }
