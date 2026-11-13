# SPDX-License-Identifier: MIT

"""A recorded trajectory that ``jax.grad`` can see.

``simulate`` refuses to record with ``enable_autodiff=True``: its reverse-mode
rule differentiates the final context only. :func:`record_trajectory` gets a
differentiable recording another way. It advances the simulator from one grid
instant to the next (``Simulator.advance_to``, which carries the custom
reverse-mode rule) inside a ``jax.lax.scan``, and evaluates the recorded ports
on the context at each instant. Each sample is then a function of the
parameters through the same differentiable path as a final context, so an
objective or constraint can be any function of the samples: an overshoot, a
settling time, an integral of the error, a residual against measured data.

Every interval of the grid is a major step boundary, as with
``ResultsMode.fixed_interval`` in ``simulate``.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections import OrderedDict
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..framework import ContextBase, SystemBase
from ..framework.port import OutputPort
from .simulator import Simulator
from .types import SimulatorOptions

__all__ = ["Trajectory", "record_trajectory", "trajectory_grid"]


class Trajectory(NamedTuple):
    """Samples of recorded signals on a fixed time grid.

    Attributes:
        time: The grid, shape ``(K,)``: ``t0 + k * interval`` up to ``tf``.
        outputs: ``{name: array}``, each with ``K`` rows.
        context: The context at ``tf``.
        shortfall: The most any interval fell short of its end, in seconds:
            0 unless an interval needed more major steps than its bound
            (``max_major_steps_per_interval``), when the samples after it are
            early. :func:`record_trajectory` raises in that case.
    """

    time: Any
    outputs: dict
    context: Any
    shortfall: Any = 0.0


def trajectory_grid(t_span, interval) -> np.ndarray:
    """The instants :func:`record_trajectory` samples: ``t0 + k * interval``
    for every ``k`` with the instant at most ``tf`` (to a relative 1e-9 of the
    interval)."""
    t0, tf = float(t_span[0]), float(t_span[1])
    interval = float(interval)
    if not interval > 0.0:
        raise ValueError(f"interval must be positive, got {interval}")
    if not tf > t0:
        raise ValueError(f"t_span must end after it starts, got {(t0, tf)}")
    n = int(np.floor((tf - t0) / interval + 1e-9))
    return t0 + interval * np.arange(n + 1)


def _interval_step_bound(system, interval, max_major_step_length):
    """Major steps one grid interval may take: one, plus each discrete update
    and each step-length cap that falls in it, plus room for a few zero
    crossings, doubled. Under autodiff every interval runs its bound in full,
    so it is sized for one interval, not taken from the whole horizon's."""
    n = 1
    events = system.periodic_events
    if events.has_events:
        periods = jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(
                lambda e: e.period, events, is_leaf=lambda e: hasattr(e, "period")
            )
        )
        shortest = min(float(p) for p in periods) if periods else np.inf
        if np.isfinite(shortest) and shortest > 0:
            n += int(np.ceil(interval / shortest)) + 1
    if max_major_step_length is not None:
        n += int(np.ceil(interval / float(max_major_step_length)))
    if system.zero_crossing_events.has_events:
        n += 8
    return 2 * n


def _segment_options(system, options, interval, max_major_steps_per_interval=None):
    """Options for one interval: autodiff on unless the caller turned it off,
    and a step bound sized for one interval of the grid."""
    if options is None:
        options = SimulatorOptions(enable_autodiff=True)
    bound = max_major_steps_per_interval or _interval_step_bound(
        system, float(interval), options.max_major_step_length
    )
    return dataclasses.replace(
        options,
        max_major_steps=int(bound),
        recorded_signals=None,
        save_time_series=False,
    )


# Recorders already built, so that a second fit of the same model traces its
# simulation once: the jitted recorder is the same function object, whose trace
# JAX keeps. Keyed as ``simulate``'s kernel cache keys a run (the system, every
# option, the recorded ports, the integer-time scale, the static-parameter
# epoch), plus the grid.
_RECORDERS: "OrderedDict" = OrderedDict()
_RECORDERS_MAXSIZE = 32


def _recorder_key(system, recorded_signals, t_span, interval, options):
    from .simulator import _simulate_cache_key

    key = _simulate_cache_key(
        system, dataclasses.replace(options, recorded_signals=recorded_signals), t_span, None
    )
    if key is None:
        return None
    try:
        key = (float(t_span[0]), float(t_span[1]), float(interval), *key)
        hash(key)
    except (TypeError, ValueError):
        return None
    return key


def make_trajectory_recorder(
    system, recorded_signals, t_span, interval, options=None, max_major_steps_per_interval=None
):
    """Build the recorder once and return ``record(context) -> Trajectory``.

    Use this inside an objective that is called many times (an optimizer's
    loop): the simulator is built here, not on every call. ``record`` is a
    jitted pure function of the context, so it can be differentiated and
    vmapped, and a recorder for the same model, signals, grid and options is
    reused, traced once.
    """
    seg = _segment_options(system, options, interval, max_major_steps_per_interval)
    key = _recorder_key(system, recorded_signals, t_span, interval, seg)
    if key is not None:
        entry = _RECORDERS.get(key)
        if entry is not None and entry[0]() is system:
            _RECORDERS.move_to_end(key)
            return entry[1]
    record = _build_recorder(system, recorded_signals, t_span, interval, seg)
    if key is not None:
        _RECORDERS[key] = (weakref.ref(system), record)
        while len(_RECORDERS) > _RECORDERS_MAXSIZE:
            _RECORDERS.popitem(last=False)
    return record


def _build_recorder(system, recorded_signals, t_span, interval, seg_options):
    for name, port in recorded_signals.items():
        if not isinstance(port, OutputPort):
            raise TypeError(
                f"recorded_signals[{name!r}] must be an OutputPort, got {type(port).__name__}"
            )
    grid = trajectory_grid(t_span, interval)
    tf = float(t_span[1])
    tail = tf - grid[-1] > 1e-9 * float(interval)
    sim = Simulator(system, options=seg_options)
    names = list(recorded_signals)
    ports = [recorded_signals[k] for k in names]

    def sample(context):
        return tuple(jnp.asarray(p.eval(context)) for p in ports)

    def record(context):
        context = context.with_time(grid[0])
        first = sample(context)

        def step(ctx, t):
            ctx = sim.advance_to(t, ctx).context
            return ctx, (sample(ctx), t - ctx.time)

        shortfall = jnp.zeros(())
        if grid.size > 1:
            context, (rest, short) = jax.lax.scan(step, context, jnp.asarray(grid[1:]))
            rows = [
                jnp.concatenate([v0[None], v], axis=0) for v0, v in zip(first, rest)
            ]
            shortfall = jnp.max(short)
        else:
            rows = [v0[None] for v0 in first]
        if tail:
            end = sim.advance_to(tf, context).context
            shortfall = jnp.maximum(shortfall, tf - end.time)
            context = end
        return Trajectory(
            time=jnp.asarray(grid),
            outputs=dict(zip(names, rows)),
            context=context,
            shortfall=shortfall,
        )

    return jax.jit(record)


def record_trajectory(
    system: SystemBase,
    context: ContextBase,
    t_span: tuple[float, float],
    recorded_signals: dict[str, OutputPort],
    interval: float,
    options: SimulatorOptions | None = None,
    max_major_steps_per_interval: int | None = None,
) -> Trajectory:
    """Simulate ``system`` and record ``recorded_signals`` every ``interval``
    seconds, differentiably.

    Unlike ``simulate(..., recorded_signals=...)``, the samples are
    differentiable: ``jax.grad`` of any function of them with respect to
    parameters set on ``context`` works, as does ``jax.vmap``. Each sample is
    the port's value at that instant, before any discrete update scheduled
    exactly then (as a context advanced to that time holds it).

    Args:
        system: The diagram or block to simulate.
        context: Its initial context (parameters set on it are what a
            gradient is taken with respect to).
        t_span: ``(t0, tf)``.
        recorded_signals: ``{name: output port}``.
        interval: The grid spacing in seconds; samples at ``t0 + k * interval``
            up to ``tf``, and the returned context is at ``tf``.
        options: ``SimulatorOptions``. ``enable_autodiff`` defaults to True.
            Its ``max_major_steps`` is not used: each interval has its own
            bound.
        max_major_steps_per_interval: The major steps one interval may take.
            By default one, plus each discrete update and step-length cap in
            the interval, plus eight for zero crossings when the model has
            any, doubled. Raise it for a model with more events per interval.

    Returns:
        A :class:`Trajectory`: ``time``, ``outputs`` and the final ``context``.

    Example::

        traj = record_trajectory(loop, ctx, (0.0, 2.0), {"y": plant.output_ports[0]}, 0.01)
        overshoot = jnp.max(traj.outputs["y"]) - 1.0
    """
    record = make_trajectory_recorder(
        system, recorded_signals, t_span, interval, options, max_major_steps_per_interval
    )
    traj = record(context)
    try:
        short = float(traj.shortfall)
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        short = 0.0  # under a transformation: the caller reads traj.shortfall
    if short > 1e-9 * float(interval):
        raise RuntimeError(
            f"record_trajectory: an interval of {interval} s fell {short:.3g} s "
            "short of its end: it needed more major steps (discrete updates or zero "
            "crossings) than its bound. Pass a larger max_major_steps_per_interval."
        )
    return traj
