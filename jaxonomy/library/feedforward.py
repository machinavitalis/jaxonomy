# SPDX-License-Identifier: MIT

"""Model-based feedforward: a plant's inverse driven by a smooth reference.

A feedback loop follows a moving reference only as fast as its bandwidth
allows. Feedforward supplies the input the plant needs to follow the
reference, ``u_ff = G(s)^-1 r``, outside the loop, so the loop's margins are
untouched and feedback only corrects what the model gets wrong.

For a plant ``G = N(s) / D(s)`` of relative degree ``d``, the inverse
``D(s) / N(s)`` is improper: it needs the reference and its first ``d``
derivatives. :class:`ModelInverseFeedforward` splits it as
``D = Q N + R``: a polynomial ``Q(s)`` of degree ``d`` acting on the
derivatives, and a strictly proper filter ``R(s) / N(s)``, stable when the
plant's zeros are. :class:`SmoothTrajectory` supplies ``[r, r', ..., r^(n)]``
for a point-to-point move. With ``filter_time_constant`` the block takes the
reference alone and applies the proper ``G^-1 / (tau s + 1)^d`` instead.

A plant with a zero in the closed right half plane (non-minimum phase), or
on the imaginary axis, has no stable inverse: the block refuses it and names
the zero.
"""

from __future__ import annotations

from math import comb

import jax.numpy as jnp
import numpy as np

from ..framework import LeafSystem, parameters

__all__ = ["ModelInverseFeedforward", "SmoothTrajectory"]


def _smoothstep(k: int) -> np.ndarray:
    """Coefficients (highest power first) of the degree 2k+1 polynomial s(t)
    with s(0) = 0, s(1) = 1 and derivatives 1..k zero at both ends."""
    coeffs = np.zeros(2 * k + 2)
    for j in range(k + 1):
        coeffs[k + 1 + j] = comb(k + j, j) * comb(2 * k + 1, k - j) * (-1) ** j
    return coeffs[::-1]


class SmoothTrajectory(LeafSystem):
    """A smooth point-to-point move and its derivatives.

    Goes from ``start`` to ``end`` in ``duration`` seconds from ``t_start``,
    along the polynomial whose first ``smoothness`` derivatives are zero at
    both ends (``smoothness=2``: the minimum-jerk quintic). Holds ``start``
    before and ``end`` after.

    Output port:
        (0) ``[r, r', ..., r^(n_derivatives)]``, shape ``(n_derivatives + 1,)``.

    Args:
        start, end: The two positions (dynamic parameters).
        duration: Seconds the move takes (dynamic).
        t_start: When it starts (dynamic).
        n_derivatives: How many derivatives to output. Derivatives above
            ``smoothness`` jump at the ends of the move.
        smoothness: Derivatives continuous at the ends (default 2).
    """

    @parameters(dynamic=["start", "end", "duration", "t_start"], static=["n_derivatives", "smoothness"])
    def __init__(self, start=0.0, end=1.0, duration=1.0, t_start=0.0, n_derivatives=2, smoothness=2, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        n, k = int(n_derivatives), int(smoothness)
        if n < 0 or k < 1:
            raise ValueError("n_derivatives must be >= 0 and smoothness >= 1")
        poly = _smoothstep(k)
        self._derivs = []
        for _ in range(n + 1):
            self._derivs.append(poly)
            poly = np.polyder(poly) if poly.size > 1 else np.zeros(1)
        self._n = n
        self.declare_output_port(self._output, requires_inputs=False, name="out_0")

    def _output(self, time, state, **params):
        start, end = params["start"], params["end"]
        T, t0 = params["duration"], params["t_start"]
        tau = jnp.clip((time - t0) / T, 0.0, 1.0)
        inside = (time >= t0) & (time <= t0 + T)
        out = []
        for i, poly in enumerate(self._derivs):
            v = jnp.polyval(jnp.asarray(poly), tau) * (end - start) / T**i
            out.append(start + v if i == 0 else jnp.where(inside, v, 0.0))
        return jnp.stack(out)


def _plant_polynomials(plant):
    """``(num, den)`` of a SISO plant, highest power first."""
    if isinstance(plant, tuple) and len(plant) == 2:
        num, den = plant
    elif hasattr(plant, "_num") and hasattr(plant, "_den"):  # TransferFunction block
        num, den = plant._num, plant._den
    else:
        from scipy import signal

        if hasattr(plant, "create_context") and not hasattr(plant, "A"):
            plant.create_context()
        A, B, C, D = (np.atleast_2d(np.asarray(getattr(plant, k), dtype=float)) for k in "ABCD")
        if B.shape[1] != 1 or C.shape[0] != 1:
            raise ValueError(
                f"a feedforward inverts a single-input single-output plant; this one has "
                f"{B.shape[1]} inputs and {C.shape[0]} outputs"
            )
        num, den = signal.ss2tf(A, B, C, D)
        num = num[0]
    num = np.trim_zeros(np.atleast_1d(np.asarray(num, dtype=float)), "f")
    den = np.trim_zeros(np.atleast_1d(np.asarray(den, dtype=float)), "f")
    # ss2tf leaves rounding-level leading coefficients: drop them.
    scale = np.max(np.abs(num)) if num.size else 0.0
    while num.size > 1 and abs(num[0]) <= 1e-12 * scale:
        num = num[1:]
    if num.size == 0 or not np.any(num):
        raise ValueError("the plant's transfer function is zero: it has no inverse")
    return num, den


class ModelInverseFeedforward(LeafSystem):
    """The input a linear plant model needs to follow a reference.

    ``u_ff = G(s)^-1 r`` for the plant ``G = N / D``, split as a polynomial in
    the reference's derivatives plus a stable proper filter (see the module).
    Sum ``u_ff`` onto the controller's output, outside the feedback path, so
    the loop transfer and its margins do not change.

    Input port:
        (0) ``[r, r', ..., r^(d)]``, ``d`` the plant's relative degree (from
            :class:`SmoothTrajectory` with ``n_derivatives=d``); with
            ``filter_time_constant``, the reference ``r`` alone.

    Output port:
        (0) The feedforward input ``u_ff``.

    Args:
        plant: A SISO plant model: a ``TransferFunction`` or ``LTISystem``
            block, a ``LinearizedSystem``, or ``(num, den)`` coefficients
            (highest power of ``s`` first).
        filter_time_constant: ``None`` (default) for the exact inverse fed by
            the derivatives; ``tau`` for ``G^-1 / (tau s + 1)^d`` fed by
            ``r`` alone.
        operating_point: ``(y0, u0)`` when the model is a linearization about
            an operating point (its output ``y0`` and input ``u0`` there):
            ``u_ff = u0 + G^-1 (r - y0)``, which keeps the operating point's
            input that a model in deviation variables leaves out.

    Attributes:
        relative_degree: ``d``.
        zeros: The plant's zeros (all in the open left half plane).

    Raises:
        ValueError: a zero with a non-negative real part, named, since the
            inverse would be unstable; a plant that is not SISO.
    """

    def __init__(self, plant, filter_time_constant=None, operating_point=None, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        from scipy import signal

        num, den = _plant_polynomials(plant)
        zeros = np.roots(num) if num.size > 1 else np.zeros(0)
        bad = [z for z in zeros if z.real >= -1e-12 * max(1.0, abs(z))]
        if bad:
            shown = ", ".join(f"{complex(z):.6g}" for z in bad)
            raise ValueError(
                f"ModelInverseFeedforward {name!r}: the plant has a zero at {shown}, "
                "in the right half plane or on the imaginary axis (non-minimum "
                "phase); its inverse is unstable. Invert the minimum-phase part "
                "of the model and leave that zero out."
            )
        d = den.size - num.size
        if d < 0:
            raise ValueError("the plant model is improper (more zeros than poles)")
        self.relative_degree = d
        self.zeros = zeros
        self.filter_time_constant = filter_time_constant
        y0, u0 = (0.0, 0.0) if operating_point is None else map(float, operating_point)
        self._y0, self._u0 = y0, u0
        self.declare_static_parameters(
            num=num,
            den=den,
            filter_time_constant=filter_time_constant,
            operating_point=None if operating_point is None else (y0, u0),
        )

        if filter_time_constant is None:
            q, rem = np.polydiv(den, num)
            q = np.concatenate([np.zeros(d + 1 - q.size), q])  # length d + 1
            # u = sum_i q_i r^(i) + (rem / num) r
            self._q = q[::-1] / 1.0  # coefficient of r^(i) at index i
            rem = np.trim_zeros(rem, "f") if np.any(rem) else np.zeros(1)
            if num.size > 1 and np.any(rem):
                A, B, C, D = signal.tf2ss(rem, num)
            else:
                A = B = C = D = None
            n_in = d + 1
        else:
            tau = float(filter_time_constant)
            if not tau > 0:
                raise ValueError("filter_time_constant must be positive")
            lag = np.array([1.0])
            for _ in range(d):
                lag = np.polymul(lag, [tau, 1.0])
            A, B, C, D = signal.tf2ss(den, np.polymul(num, lag))
            self._q = None
            n_in = 1
        self._n_in = n_in
        self._abcd = None if A is None or np.size(A) == 0 else tuple(
            jnp.asarray(np.atleast_2d(m), dtype=float) for m in (A, B, C, D)
        )

        self.declare_input_port(name="reference")
        if self._abcd is not None:
            n = self._abcd[0].shape[0]
            self.declare_continuous_state(shape=(n,), ode=self._ode, default_value=jnp.zeros(n))
        self.declare_output_port(
            self._output, requires_inputs=True, prerequisites_of_calc=[self.input_ports[0].ticket]
        )

    def _r(self, z):
        """The input in deviation from the operating point's output."""
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        if z.shape[0] != self._n_in:
            raise ValueError(
                f"ModelInverseFeedforward {self.name!r} takes {self._n_in} input "
                f"value(s) ([r, r', ...] up to the relative degree {self.relative_degree}); "
                f"got {z.shape[0]}"
            )
        return z.at[0].add(-self._y0)

    def _ode(self, time, state, z, **params):
        A, B, _, _ = self._abcd
        x = state.continuous_state
        return A @ x + B[:, 0] * self._r(z)[0]

    def _output(self, time, state, z, **params):
        z = self._r(z)
        u = jnp.asarray(self._u0)
        if self._q is not None:
            u = u + jnp.dot(jnp.asarray(self._q), z)
        if self._abcd is not None:
            _, _, C, D = self._abcd
            x = state.continuous_state
            u = u + (C @ x)[0] + D[0, 0] * z[0]
        return u
