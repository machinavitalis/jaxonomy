# SPDX-License-Identifier: MIT

"""Von Karman turbulence of MIL-F-8785C: rational shaping filters, stepped
exactly.

The von Karman spectra have no finite state-space form. The filters here are
the usual rational approximations of them, of order 2 for ``u`` and order 3
for ``v`` and ``w``, with real poles, so that each filter is a sum of
first-order lags driven by one white noise and its step over any interval is
known in closed form.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..framework import LeafSystem, parameters
from ..framework.error import BlockParameterError
from ..framework.units import parse_unit
from ..lazy_loader import LazyLoader
from ._primitives_common import prng_key
from .atmosphere import _parameter_units
from .sources import _maybe_fold_in_batch_axis

if TYPE_CHECKING:
    import jax
    import jax.numpy as jnp

    from ..backend.typing import Array
else:
    jax = LazyLoader("jax", globals(), "jax")
    jnp = LazyLoader("jnp", globals(), "jax.numpy")

__all__ = ["VonKarmanTurbulence"]


def _lags(numerator, denominator, k):
    """The poles ``-lambda`` and weights ``c`` of ``sqrt(k) N / D`` written as
    ``sum c_i / (s + lambda_i)``, for a ``D`` with distinct real roots."""
    roots = np.real(np.roots(denominator))
    residues = np.polyval(numerator, roots) / np.polyval(np.polyder(denominator), roots)
    return -roots, np.sqrt(k) * residues


# The rational approximations of MIL-F-8785C's forms, in s L / V, highest
# power first: sigma sqrt(k L / (pi V)) N / D
_U = _lags([0.25, 1.0], [0.1987, 1.357, 1.0], 2.0)
_VW = _lags([0.3398, 2.7478, 1.0], [0.1539, 1.9754, 2.9958, 1.0], 1.0)
# (poles, weights) of u, v and w; their states lie one after another
_FILTERS = (_U, _VW, _VW)
_SLICES = (slice(0, 2), slice(2, 5), slice(5, 8))
_STATES = 8


def _cholesky_semidefinite(q):
    """The lower-triangular ``l`` with ``l @ l.T == q`` for a positive
    semidefinite ``q`` that round-off may leave slightly indefinite: a pivot
    no larger than round-off is taken as zero, with its column."""
    n = q.shape[0]
    tolerance = 64.0 * jnp.finfo(q.dtype).eps
    low = jnp.zeros_like(q)
    for j in range(n):
        pivot = q[j, j] - jnp.sum(low[j, :j] ** 2)
        keep = pivot > tolerance * q[j, j]
        diagonal = jnp.sqrt(jnp.where(keep, pivot, 1.0))
        low = low.at[j, j].set(jnp.where(keep, diagonal, 0.0))
        for i in range(j + 1, n):
            rest = q[i, j] - jnp.sum(low[i, :j] * low[j, :j])
            low = low.at[i, j].set(jnp.where(keep, rest / diagonal, 0.0))
    return low


def _exact_step(poles, a):
    """The step ``x <- decay * x + noise @ z`` of the lags ``dx_i = -lambda_i
    x_i dtau + dW`` (one ``W`` for all) over ``tau = a``, ``z`` standard
    normal: ``decay_i = exp(-lambda_i a)`` and ``noise noise^T`` has entries
    ``(1 - exp(-(lambda_i + lambda_j) a)) / (lambda_i + lambda_j)``."""
    rates = poles[:, None] + poles[None, :]
    covariance = -jnp.expm1(-rates * a) / rates
    return jnp.exp(-poles * a), _cholesky_semidefinite(covariance)


class _VonKarmanState(NamedTuple):
    """PRNG key, and the lags' states at unit intensity: two of ``u``, three
    of ``v``, three of ``w``."""

    key: "Array"
    x: "Array"


class VonKarmanTurbulence(LeafSystem):
    """Von Karman turbulence of MIL-F-8785C: three gust velocity components.

    The handbook's one-sided power spectral densities in temporal frequency
    ``w`` (rad/s) are, with ``V`` the airspeed and ``a = 1.339 L w / V``::

        Phi_u(w) = sigma_u^2 (2 L_u / (pi V)) / (1 + a^2)^(5/6)
        Phi_v(w) = sigma_v^2 (L_v / (pi V)) (1 + (8/3) a^2) / (1 + a^2)^(11/6)
        Phi_w(w) = sigma_w^2 (L_w / (pi V)) (1 + (8/3) a^2) / (1 + a^2)^(11/6)

    The block shapes white noise with their rational approximations, with
    ``T = L / V``::

        H_u(s) = sigma_u sqrt(2 T / pi)
                 (1 + 0.25 T s) / (1 + 1.357 T s + 0.1987 (T s)^2)
        H_v(s) = sigma_v sqrt(T / pi)
                 (1 + 2.7478 T s + 0.3398 (T s)^2)
                 / (1 + 2.9958 T s + 1.9754 (T s)^2 + 0.1539 (T s)^3)

    and ``H_w`` as ``H_v`` with ``sigma_w`` and ``L_w``. Their spectra are
    within 5 % of the von Karman forms up to ``w L / V = 10``; they are 19 %
    (``u``) and 10 % (``v``, ``w``) low at 30, and fall as ``w^-2`` beyond
    where the von Karman forms fall as ``w^-5/3``. So the variance of the
    samples is ``0.969 sigma^2`` (``u``) and ``0.962 sigma^2`` (``v``,
    ``w``).

    The components are independent. The filters are stepped every
    ``sample_time`` with their exact discrete-time update, so the samples have
    the covariance of the filtered continuous processes whatever
    ``sample_time`` is; the output holds between samples. A run starts from
    the stationary distribution (no spin-up).

    The scale lengths and intensities are the caller's. The default lengths
    are the handbook's above 2000 ft, 2500 ft = 762 m; below 1000 ft it gives
    the von Karman and Dryden forms the same lengths and intensities, which
    :func:`~jaxonomy.library.dryden_low_altitude` returns as this block's
    arguments.

    References: MIL-F-8785C, *Military Specification: Flying Qualities of
    Piloted Airplanes* (1980), von Karman form of the random turbulence
    model.

    Input ports:
        None.

    Output ports:
        (0) ``[u, v, w]``: the longitudinal, lateral and vertical gust
            velocities, m/s.

    Parameters:
        sample_time: Period of the samples, s (> 0).
        airspeed: The vehicle's airspeed ``V``, m/s (> 0).
        sigma_u, sigma_v, sigma_w: Turbulence intensities, m/s.
        length_u, length_v, length_w: Scale lengths, m (> 0), as MIL-F-8785C
            defines them (MIL-HDBK-1797 writes ``v`` and ``w`` in ``2 L``).
        seed: Integer seed of the PRNG key. If ``None``, a 32-bit seed is
            drawn from ``numpy.random``, or derived from the job seed of
            ``simulate(..., seed=N)``.
        fold_in_batch_index: A stream of its own in each member of a batch,
            as for :class:`UniformRandomNumber`. The default ``False`` gives
            every member the same stream.
    """

    @_parameter_units(
        sample_time="s",
        airspeed="m/s",
        sigma_u="m/s",
        sigma_v="m/s",
        sigma_w="m/s",
        length_u="m",
        length_v="m",
        length_w="m",
    )
    @parameters(
        static=["sample_time", "seed", "fold_in_batch_index"],
        dynamic=[
            "airspeed",
            "sigma_u",
            "sigma_v",
            "sigma_w",
            "length_u",
            "length_v",
            "length_w",
        ],
    )
    def __init__(
        self,
        sample_time: float,
        airspeed: float,
        sigma_u: float,
        sigma_v: float,
        sigma_w: float,
        length_u: float = 762.0,
        length_v: float = 762.0,
        length_w: float = 762.0,
        seed: int = None,
        fold_in_batch_index: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not float(sample_time) > 0.0:
            raise BlockParameterError(
                f"VonKarmanTurbulence: sample_time must be > 0, got {sample_time}",
                system=self,
                parameter_name="sample_time",
            )
        self._sample_time = float(sample_time)
        index = self.declare_output_port(self._output, period=sample_time, offset=0.0)
        self.output_ports[index].units = parse_unit("m/s")
        self.declare_periodic_update(self._update, period=sample_time, offset=0.0)

    def initialize(
        self,
        sample_time: float = None,
        airspeed: float = None,
        sigma_u: float = None,
        sigma_v: float = None,
        sigma_w: float = None,
        length_u: float = 762.0,
        length_v: float = 762.0,
        length_w: float = 762.0,
        seed: int = None,
        fold_in_batch_index: bool = False,
    ):
        self._fold_in_batch_index = bool(fold_in_batch_index)
        self.unseeded = seed is None
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1, dtype=np.int64))
        self.declare_discrete_state(
            default_value=self.rng_state_for_seed(seed), as_array=False
        )

    def rng_state_for_seed(self, seed: int):
        """The discrete state this block starts from when seeded with ``seed``:
        a draw of the filters' stationary distribution."""
        key, subkey = jax.random.split(prng_key(seed))
        z = jax.random.normal(subkey, (_STATES,))
        states = []
        for (poles, _), part in zip(_FILTERS, _SLICES):
            stationary = 1.0 / (poles[:, None] + poles[None, :])
            states.append(jnp.asarray(np.linalg.cholesky(stationary)) @ z[part])
        return _VonKarmanState(key=key, x=jnp.concatenate(states))

    def _output(self, _time, state, *_inputs, **parameters):
        x = state.discrete_state.x
        return jnp.stack(
            [
                parameters[f"sigma_{name}"] * jnp.dot(jnp.asarray(weights), x[part])
                for name, (_, weights), part in zip("uvw", _FILTERS, _SLICES)
            ]
        )

    def _update(self, _time, state, *_inputs, **parameters):
        key, subkey = jax.random.split(state.discrete_state.key)
        subkey = _maybe_fold_in_batch_axis(
            jax.random, subkey, self._fold_in_batch_index
        )
        z = jax.lax.stop_gradient(jax.random.normal(subkey, (_STATES,)))
        x = state.discrete_state.x
        states = []
        for name, (poles, _), part in zip("uvw", _FILTERS, _SLICES):
            a = parameters["airspeed"] * self._sample_time / parameters[f"length_{name}"]
            decay, noise = _exact_step(jnp.asarray(poles), a)
            states.append(decay * x[part] + noise @ z[part])
        return _VonKarmanState(key=key, x=jnp.concatenate(states))
