# SPDX-License-Identifier: MIT

"""Requirement metrics of a recorded trajectory, written so that ``jax.grad``,
``jax.jit`` and ``jax.vmap`` go through them.

:func:`step_metrics` reports a step response for a person to read: it checks
its input, decides whether the trace has settled and returns Python floats.
These functions compute the same quantities with ``jax.numpy`` on arrays, so a
requirement on a trajectory recorded by
:func:`jaxonomy.simulation.record_trajectory` can be an optimizer's objective
or constraint, and the same function scores the rows of a batch.

The conventions are :func:`step_metrics`': a step from ``initial_value`` (the
first sample by default) to ``final_value``; overshoot in percent of the step
amplitude; the settling time is when the response enters the band of
``±band`` times the amplitude around ``final_value`` for good, measured from
the first sample, with the crossing interpolated linearly between samples.
``final_value`` is required here: a requirement states what the response
should reach.

Each function takes the sample times ``t`` (shape ``(K,)``) and values ``y``
(shape ``(K,)``, or ``(K, 1)``).
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = [
    "band_excursion",
    "iae",
    "ise",
    "overshoot",
    "peak",
    "settling_time",
    "TRAJECTORY_METRICS",
]


def _column(y):
    y = jnp.asarray(y)
    return y.reshape(y.shape[0], -1)[:, 0] if y.ndim > 1 else y


def _trapezoid(t, f):
    t = jnp.asarray(t)
    return jnp.sum(0.5 * (f[1:] + f[:-1]) * (t[1:] - t[:-1]))


def _normalized(y, final_value, initial_value):
    y = _column(y)
    y0 = y[0] if initial_value is None else initial_value
    return (y - y0) / (final_value - y0)


def overshoot(t, y, final_value, initial_value=None):
    """Percent of the step amplitude beyond ``final_value`` (0 if none)."""
    d = _normalized(y, final_value, initial_value)
    return 100.0 * jnp.maximum(jnp.max(d) - 1.0, 0.0)


def settling_time(t, y, final_value, band=0.02, initial_value=None):
    """Seconds from the first sample until the response stays inside
    ``±band`` of the step amplitude around ``final_value``; ``inf`` when the
    last sample is outside the band, 0 when no sample is.

    Differentiable wherever the last band crossing falls between two samples
    (its time is interpolated from them)."""
    t = jnp.asarray(t)
    d = _normalized(y, final_value, initial_value)
    n = d.shape[0]
    outside = jnp.abs(d - 1.0) > band
    idx = jnp.arange(n)
    k = jnp.max(jnp.where(outside, idx, -1))
    k_safe = jnp.clip(k, 0, n - 2)
    d0, d1 = d[k_safe], d[k_safe + 1]
    edge = jnp.where(d0 > 1.0, 1.0 + band, 1.0 - band)
    step = d1 - d0
    step = jnp.where(step == 0.0, 1.0, step)
    t_cross = t[k_safe] + (edge - d0) / step * (t[k_safe + 1] - t[k_safe])
    t_in = jnp.where(k < 0, t[0], jnp.where(k >= n - 1, jnp.inf, t_cross))
    return t_in - t[0]


def band_excursion(t, y, final_value, after, initial_value=None):
    """Largest ``|y - final_value|``, in step amplitudes, from ``after``
    seconds past the first sample to the end (the response interpolated
    linearly, as :func:`settling_time` does).

    ``settling_time(...) <= after`` exactly when this is at most ``band``.
    Unlike the settling time, which jumps when the last excursion moves from
    one oscillation peak to the previous one, this is continuous in the
    parameters and finite for a response that never settles: the form an
    optimizer can hold a settling requirement in."""
    t = jnp.asarray(t)
    d = _normalized(y, final_value, initial_value)
    t_after = t[0] + after
    at = jnp.interp(t_after, t, d)
    late = jnp.where(t >= t_after, jnp.abs(d - 1.0), 0.0)
    return jnp.maximum(jnp.max(late), jnp.abs(at - 1.0))


def peak(t, y, reference=0.0):
    """Largest ``|y - reference|`` over the trajectory."""
    return jnp.max(jnp.abs(_column(y) - reference))


def iae(t, y, reference=0.0):
    """Integral of ``|y - reference|`` over time (trapezoidal)."""
    return _trapezoid(t, jnp.abs(_column(y) - reference))


def ise(t, y, reference=0.0):
    """Integral of ``(y - reference)**2`` over time (trapezoidal)."""
    return _trapezoid(t, (_column(y) - reference) ** 2)


#: The metrics a :class:`jaxonomy.uq.Requirement` can name.
TRAJECTORY_METRICS = {
    "overshoot": overshoot,
    "settling_time": settling_time,
    "peak": peak,
    "iae": iae,
    "ise": ise,
}
