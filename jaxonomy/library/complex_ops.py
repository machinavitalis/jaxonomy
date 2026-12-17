"""Conversions between real and complex signals."""

from __future__ import annotations

from ..backend import numpy_api as npa
from ..framework import LeafSystem
from .generic import ReduceBlock

__all__ = [
    "RealImagToComplex",
    "ComplexToRealImag",
    "MagnitudeAngleToComplex",
    "ComplexToMagnitudeAngle",
]


def _real_imag_to_complex(inputs):
    re, im = inputs
    return npa.asarray(re) + 1j * npa.asarray(im)


def _magnitude_angle_to_complex(inputs):
    mag, ang = inputs
    mag, ang = npa.asarray(mag), npa.asarray(ang)
    return mag * (npa.cos(ang) + 1j * npa.sin(ang))


class RealImagToComplex(ReduceBlock):
    """Build a complex signal from its real and imaginary parts.

    Input ports:
        (0) The real part.
        (1) The imaginary part.  Must broadcast against the real part.

    Output ports:
        (0) The complex signal ``re + 1j * im``.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _real_imag_to_complex, **kwargs)


class MagnitudeAngleToComplex(ReduceBlock):
    """Build a complex signal from its magnitude and angle.

    Input ports:
        (0) The magnitude.
        (1) The angle, in radians.  Must broadcast against the magnitude.

    Output ports:
        (0) The complex signal ``magnitude * exp(1j * angle)``.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _magnitude_angle_to_complex, **kwargs)


class ComplexToRealImag(LeafSystem):
    """Split a complex signal into its real and imaginary parts.

    Input ports:
        (0) The complex signal.

    Output ports:
        (0) The real part.
        (1) The imaginary part.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        ticket = [self.input_ports[0].ticket]
        self.declare_output_port(
            self._real, name="real", prerequisites_of_calc=ticket
        )
        self.declare_output_port(
            self._imag, name="imag", prerequisites_of_calc=ticket
        )

    def _real(self, _time, _state, u, **_params):
        return npa.real(u)

    def _imag(self, _time, _state, u, **_params):
        return npa.imag(u)


class ComplexToMagnitudeAngle(LeafSystem):
    """Split a complex signal into its magnitude and angle.

    Input ports:
        (0) The complex signal.

    Output ports:
        (0) The magnitude ``|z|``.
        (1) The angle ``arg z`` in radians, in ``(-pi, pi]``.  At ``z = 0`` the
            angle is 0 and its gradient is undefined.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        ticket = [self.input_ports[0].ticket]
        self.declare_output_port(
            self._magnitude, name="magnitude", prerequisites_of_calc=ticket
        )
        self.declare_output_port(
            self._angle, name="angle", prerequisites_of_calc=ticket
        )

    def _magnitude(self, _time, _state, u, **_params):
        return npa.abs(u)

    def _angle(self, _time, _state, u, **_params):
        return npa.arctan2(npa.imag(u), npa.real(u))
