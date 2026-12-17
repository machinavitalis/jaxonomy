# SPDX-License-Identifier: MIT

"""Element-wise functions of one or two signals.

Every block acts elementwise and broadcasts its two inputs as NumPy does.
"""

from __future__ import annotations

from ..backend import numpy_api as npa
from ..framework import LeafSystem
from ._primitives_common import is_discontinuity
from .generic import FeedthroughBlock, ReduceBlock

__all__ = [
    "Modulus",
    "Remainder",
    "Hypotenuse",
    "ComplexConjugate",
    "Atan2",
    "SineCosine",
    "Sign",
]


def _modulus(inputs):
    a, b = (npa.asarray(x) for x in inputs)
    # The divisor is swapped for 1 where it is zero so that neither the
    # value nor a gradient picks up a NaN from the division.
    zero = b == 0
    return npa.where(zero, a, npa.mod(a, npa.where(zero, 1, b)))


def _remainder(inputs):
    a, b = (npa.asarray(x) for x in inputs)
    zero = b == 0
    return npa.where(zero, npa.nan, npa.fmod(a, npa.where(zero, 1, b)))


def _hypot(inputs):
    return npa.hypot(*inputs)


def _atan2(inputs):
    return npa.arctan2(*inputs)


class Modulus(ReduceBlock):
    """Modulus after division, with the sign of the divisor.

    ``y = u0 - u1 * floor(u0 / u1)``, as Python's ``%`` and ``numpy.mod``:
    ``mod(-1, 3) = 2``, ``mod(1, -3) = -2``, and ``y`` lies in ``[0, u1)`` for a
    positive divisor.  Where ``u1 = 0`` the output is ``u0``.  Compare
    :class:`Remainder`.

    Input ports:
        (0) The dividend.
        (1) The divisor.  Must broadcast against the dividend.

    Output ports:
        (0) The modulus.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _modulus, **kwargs)


class Remainder(ReduceBlock):
    """Remainder after division, with the sign of the dividend.

    ``y = u0 - u1 * trunc(u0 / u1)``, as C's ``fmod`` and ``numpy.fmod``:
    ``rem(-1, 3) = -1``, ``rem(1, -3) = 1``, and ``|y| < |u1|``.  Where
    ``u1 = 0`` the output is NaN.  Compare :class:`Modulus`.

    Input ports:
        (0) The dividend.
        (1) The divisor.  Must broadcast against the dividend.

    Output ports:
        (0) The remainder.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _remainder, **kwargs)


class Hypotenuse(ReduceBlock):
    """The Euclidean norm of two signals: ``y = sqrt(u0**2 + u1**2)``.

    Computed without intermediate overflow or underflow, and with a gradient
    that is finite away from the origin.

    Input ports:
        (0), (1) The two legs.  Must broadcast against each other.

    Output ports:
        (0) The hypotenuse.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _hypot, **kwargs)


class Atan2(ReduceBlock):
    """The four-quadrant arctangent ``y = atan2(u0, u1)`` of ``u0 / u1``.

    The first input is the ordinate (the sine side), the second the abscissa
    (the cosine side).  The output is in ``[-pi, pi]``, in radians:
    ``atan2(1, 1) = pi / 4``, ``atan2(1, -1) = 3 pi / 4``,
    ``atan2(-1, -1) = -3 pi / 4``.  ``atan2(0, 0)`` is 0.

    Input ports:
        (0) The ordinate ``y``.
        (1) The abscissa ``x``.  Must broadcast against ``y``.

    Output ports:
        (0) The angle.
    """

    def __init__(self, **kwargs):
        super().__init__(2, _atan2, **kwargs)


class ComplexConjugate(FeedthroughBlock):
    """The complex conjugate ``y = conj(u)``; a real input passes unchanged.

    Input ports:
        (0) The signal.

    Output ports:
        (0) The conjugate.
    """

    def __init__(self, **kwargs):
        super().__init__(npa.conj, **kwargs)


class Sign(FeedthroughBlock):
    """The sign of the input: -1, 0 or 1, in the input's dtype.

    ``sign(0) = 0``.  A zero-crossing event is declared where the input
    crosses zero, when the output feeds a continuous-time block.  The
    derivative is zero everywhere it exists.

    Input ports:
        (0) The signal.

    Output ports:
        (0) ``-1`` where ``u < 0``, ``0`` where ``u = 0`` and ``1`` where
            ``u > 0``.
    """

    def __init__(self, **kwargs):
        super().__init__(npa.sign, **kwargs)

    def _crossing(self, _time, _state, u, **_params):
        return u

    def initialize_static_data(self, context):
        if not self.has_zero_crossing_events and is_discontinuity(self.output_ports[0]):
            self.declare_zero_crossing(self._crossing, direction="crosses_zero")
        return super().initialize_static_data(context)


class SineCosine(LeafSystem):
    """The sine and cosine of an angle, computed together.

    Input ports:
        (0) The angle, in radians.

    Output ports:
        (0) ``sin(u)``.
        (1) ``cos(u)``.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        ticket = [self.input_ports[0].ticket]
        self.declare_output_port(self._sin, name="sin", prerequisites_of_calc=ticket)
        self.declare_output_port(self._cos, name="cos", prerequisites_of_calc=ticket)

    def _sin(self, _time, _state, u, **_params):
        return npa.sin(u)

    def _cos(self, _time, _state, u, **_params):
        return npa.cos(u)
