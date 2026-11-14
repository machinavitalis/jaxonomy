# SPDX-License-Identifier: MIT

"""Where and why a run's ODE steps collapsed, and the step-size profile.

The adaptive solver's state carries a small record of its steps
(:class:`~jaxonomy.backend._jax.ode_solver_impl.StepStats`), counted in
windows of ``WINDOW_STEPS`` (50) accepted steps: the simulator runs its step
loop a window at a time and folds each window into the record between them,
so an accepted step only increments a counter. A window has collapsed when its
steps average under ``COLLAPSE_FRACTION`` (1e-6) of their major step (capped by
``max_minor_step_size``), or under ``STRADDLE_FRACTION`` (1e-3) of it with at
least as many rejected steps as accepted: the solver straddling a
discontinuity. The record keeps the longest run of collapsed windows, with a
snapshot of the state part-way through it, and the steps forced at
``min_minor_step_size`` with their error above tolerance. The early-stop
report reads it after the run and diagnoses a run of ``COLLAPSE_STEPS`` (1000)
steps or more at the snapshot,

- *stiff* when the fastest decaying mode of the Jacobian times the run's mean
  step is at least 1 (the explicit solver is held at its stability limit),
- *chattering* when the right-hand side is discontinuous there and the
  switching state's derivative points back at the discontinuity from both
  sides (a sliding mode the solver straddles step after step),
- a *discontinuity* when it is discontinuous otherwise,

and reports it only then: short steps that a smooth, non-stiff model needs
for accuracy are not a collapse. The state whose error estimate limits the
steps is found from one Dopri5 trial step at the snapshot. The window is
window-granular: a run starts where its first collapsed window does, at most
one window, under 1/20 of the major step, before the steps collapsed.

:func:`step_size_profile` re-runs a model with every accepted step recorded
(time, length, the state whose error estimate limited it), so the window can
be plotted; ``SimulatorOptions(record_step_sizes=True)`` records the same on
``SimulationResults.step_sizes`` of an ordinary run. Recording is off by
default and costs a host callback per step when on.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import jax

if TYPE_CHECKING:
    from ..framework import ContextBase, SystemBase

__all__ = [
    "COLLAPSE_FRACTION",
    "COLLAPSE_STEPS",
    "WINDOW_STEPS",
    "STRADDLE_FRACTION",
    "MinStep",
    "StepCollapse",
    "StepSizeProfile",
    "step_size_profile",
]

# Defined in the solver backend, which tracks them.
from ..backend._jax.ode_solver_impl import (  # noqa: E402
    COLLAPSE_FRACTION, COLLAPSE_STEPS, STRADDLE_FRACTION, WINDOW_STEPS,
)

# Above this many continuous states the Jacobian is not formed: the diagnosis
# then probes the limiting state only and does not test for stiffness.
_MAX_STATES = 200


@dataclasses.dataclass(frozen=True)
class StepCollapse:
    """A window where the solver's steps collapsed.

    Attributes:
        start, end: the time window.
        n_steps: accepted steps in the window, counted in windows of
            ``WINDOW_STEPS``.
        mean_step: their mean length.
        rejected: steps rejected in the window.
        states: labels (``block.field``, ``block[i]`` or ``block``) of the
            states whose error estimate limited the steps.
        blocks: name paths of the blocks those states belong to.
        cause: ``"stiff"``, ``"chattering"`` or ``"discontinuity"``.
        detail: one sentence on the evidence for the cause.
    """

    start: float
    end: float
    n_steps: int
    mean_step: float
    rejected: int
    states: tuple
    blocks: tuple
    cause: str
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class MinStep:
    """Steps accepted at ``min_minor_step_size`` with their error above
    tolerance: the solution there does not meet ``rtol`` / ``atol``."""

    step: float  # min_minor_step_size
    count: int
    first: float  # start time of the first such step
    last: float  # end time of the last
    states: tuple = ()
    blocks: tuple = ()


@dataclasses.dataclass(frozen=True)
class StepSizeProfile:
    """Every accepted ODE step of a run.

    Attributes:
        time: start time of each step.
        step: its length.
        limiting: index into ``state_names`` of the state whose error estimate
            was largest relative to its tolerance on that step (``-1`` where
            the solver does not report it, as for BDF).
        state_names: label of each component of the flat continuous state.
    """

    time: np.ndarray
    step: np.ndarray
    limiting: np.ndarray
    state_names: tuple

    def limiting_names(self) -> np.ndarray:
        """``state_names`` of the limiting state of each step (``""`` if
        unknown)."""
        names = np.asarray(self.state_names + ("",), dtype=object)
        return names[np.where(self.limiting >= 0, self.limiting, len(self.state_names))]


class StepSizeRecorder:
    """Host-side accumulator for :func:`step_size_profile` (fed by a
    ``jax.debug.callback`` per accepted step)."""

    def __init__(self):
        self.rows = []

    def reset(self):
        self.rows = []

    def update(self, t0, t1, limit) -> None:
        t0, t1, limit = np.asarray(t0), np.asarray(t1), np.asarray(limit)
        # Under vmap the callback sees the batch; keep the first element.
        self.rows.append((float(t0.ravel()[0]), float(t1.ravel()[0]), int(limit.ravel()[0])))

    def finalize(self, state_names) -> StepSizeProfile:
        rows = np.asarray(sorted(set(self.rows)), dtype=float).reshape(-1, 3)
        rows = rows[rows[:, 1] > rows[:, 0]]
        return StepSizeProfile(
            time=rows[:, 0],
            step=rows[:, 1] - rows[:, 0],
            limiting=rows[:, 2].astype(int),
            state_names=tuple(state_names),
        )


def step_size_profile(
    system: "SystemBase",
    context: "ContextBase",
    t_span,
    options=None,
    **simulate_kwargs,
) -> StepSizeProfile:
    """Run ``system`` from ``context`` over ``t_span`` and return every
    accepted ODE step: start time, length and limiting state.

    Re-runs the model with ``SimulatorOptions(record_step_sizes=True)``, so the
    default path records nothing; pass the run's own ``options`` to profile the
    same run. Plot ``profile.step`` against ``profile.time`` on a log scale to
    see where the steps collapse.
    """
    from .simulator import simulate
    from .types import SimulatorOptions

    options = dataclasses.replace(
        options if options is not None else SimulatorOptions(),
        record_step_sizes=True,
    )
    results = simulate(system, context, t_span, options=options, **simulate_kwargs)
    return results.step_sizes


# ---------------------------------------------------------------------------
# State labels
# ---------------------------------------------------------------------------


def _block_name(leaf) -> str:
    try:
        return leaf.name_path_str
    except Exception:
        return str(getattr(leaf, "name", leaf))


def _path_label(path) -> str:
    out = ""
    for key in path:
        if isinstance(key, jax.tree_util.GetAttrKey):
            out += f".{key.name}"
        elif isinstance(key, jax.tree_util.DictKey):
            out += f".{key.key}"
        elif isinstance(key, jax.tree_util.SequenceKey):
            out += f"[{key.idx}]"
        else:
            out += str(key)
    return out


def state_labels(system, context) -> list:
    """``(block, label)`` for every component of the flat continuous state:
    ``block.field`` for a named-tuple or dict state, ``block[i]`` for an
    array element, ``block`` for a scalar state."""
    from ..framework.context import DiagramContext

    if isinstance(context, DiagramContext):
        by_id = {leaf.system_id: leaf for leaf in system.leaf_systems}
        subs = [(by_id.get(s.system_id), s) for s in context.continuous_subcontexts]
    else:
        subs = [(system, context)]
    labels = []
    for leaf, sub in subs:
        block = _block_name(leaf) if leaf is not None else "?"
        for path, value in jax.tree_util.tree_flatten_with_path(sub.continuous_state)[0]:
            prefix = _path_label(path)
            # A single-array state may sit in a one-element container.
            if prefix in ("[0]", ".0") and len(jax.tree.leaves(sub.continuous_state)) == 1:
                prefix = ""
            n = int(np.size(value))
            for i in range(n):
                index = f"[{i}]" if n > 1 else ""
                labels.append((block, f"{block}{prefix}{index}"))
    return labels


def _short(label: str, block: str) -> str:
    """``state v of block coulomb_friction`` from ``coulomb_friction.v``."""
    rest = label[len(block):]
    if not rest:
        return f"the state of block {block}"
    return f"state {rest.lstrip('.')} of block {block}"


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------


def _flat_rhs(system, context):
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from ..backend._jax.ode_solver_impl import _StableUnravel

    unravel = _StableUnravel(context.continuous_state)

    def f(y, t):
        ctx = context.with_time(t).with_continuous_state(unravel(jnp.asarray(y)))
        return ravel_pytree(system.eval_time_derivatives(ctx.refresh_port_cache()))[0]

    return f


# Dormand-Prince 5(4): stage nodes, stage weights, and the difference of the
# fifth- and fourth-order weights (the error estimate).
_DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0)
_DP_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
)
_DP_B = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)
_DP_E = (
    35 / 384 - 1951 / 21600, 0.0, 500 / 1113 - 22642 / 50085,
    125 / 192 - 451 / 720, -2187 / 6784 + 12231 / 42400, 11 / 84 - 649 / 6300,
    -1 / 60,
)


def _limiting(f, y, t, h, options) -> int:
    """The state whose error estimate is largest relative to its tolerance
    on a Dopri5 trial step of length ``h`` from ``(y, t)`` (evaluated
    eagerly: nothing is compiled)."""
    y = np.asarray(y, dtype=float)
    k = []
    for c, a in zip(_DP_C, _DP_A):
        yi = y + h * sum((aj * kj for aj, kj in zip(a, k)), np.zeros_like(y))
        k.append(np.asarray(f(yi, t + c * h), dtype=float))
    y1 = y + h * sum(b * kj for b, kj in zip(_DP_B, k))
    k.append(np.asarray(f(y1, t + h), dtype=float))
    err = h * sum(e * kj for e, kj in zip(_DP_E, k))
    tol = options.atol + options.rtol * np.maximum(np.abs(y), np.abs(y1))
    with np.errstate(all="ignore"):
        ratio = np.abs(err) / tol
    return int(np.argmax(np.where(np.isfinite(ratio), ratio, np.inf)))


def _classify(system, options, f, y, t, h, limit):
    """``(cause, detail, state index)`` at ``(y, t)`` for steps of about
    ``h``, or ``(None, "", limit)`` if the model is smooth and not stiff."""
    import jax.numpy as jnp

    y = np.asarray(y, dtype=float)
    t = float(t)
    f0 = np.asarray(f(jnp.asarray(y), t), dtype=float)
    n = y.size
    J = None
    if n <= _MAX_STATES:
        J = np.asarray(jax.jacfwd(f)(jnp.asarray(y), t), dtype=float)
        if np.isfinite(J).all():
            rate = float(np.max(-np.linalg.eigvals(J).real, initial=0.0))
            if rate * h >= 1.0:
                return (
                    "stiff",
                    f"the model is stiff there: its fastest decaying mode has a "
                    f"rate of {rate:.3g} 1/s, so an explicit solver is stable "
                    f"only for steps under about {3.3 / rate:.3g} s",
                    limit,
                )
    # Probe for a discontinuity across the limiting state, then the others.
    probe = range(n) if J is not None else [limit]
    for j in sorted(probe, key=lambda j: j != limit):
        d = 10.0 * abs(f0[j]) * h + 1e-9 * (1.0 + abs(y[j]))
        lo, hi = y.copy(), y.copy()
        lo[j] -= d
        hi[j] += d
        f_lo = np.asarray(f(jnp.asarray(lo), t), dtype=float)
        f_hi = np.asarray(f(jnp.asarray(hi), t), dtype=float)
        jump = np.abs(f_hi - f_lo)
        predicted = 2 * d * (np.abs(J[:, j]) if J is not None else 0.0)
        scale = np.maximum(np.abs(f_hi), np.abs(f_lo))
        broken = jump > np.maximum(10.0 * predicted, 1e-3 * scale) + 1e-300
        if not broken.any():
            continue
        i = limit if broken[limit] else int(np.argmax(jump / np.maximum(scale, 1e-300)))
        if f_lo[j] > 0 > f_hi[j]:
            return (
                "chattering",
                f"its derivative switches sign across {{state_{j}}} = {y[j]:.3g}, "
                f"a discontinuous right-hand side (sign(), a comparison, a "
                f"lookup without a zero-crossing event) that drives the state "
                f"back onto the switch from both sides, so every step "
                f"straddles it",
                i,
            )
        return (
            "discontinuity",
            f"the derivative of {{state_{i}}} jumps across {{state_{j}}} = "
            f"{y[j]:.3g}, with no zero-crossing event to stop the solver there",
            i,
        )
    return None, "", limit


def _fill(detail: str, labels) -> str:
    for j, (block, label) in enumerate(labels):
        detail = detail.replace(f"{{state_{j}}}", label)
    return detail


def _remedy(cause: str) -> str:
    if cause == "stiff":
        return (
            "Use ode_solver_method='bdf' (or 'auto', which picks BDF for a "
            "stiff model)."
        )
    if cause == "chattering":
        return (
            "Model the switch with a zero-crossing event (a Relay, or "
            "declare_zero_crossing), which the simulator then holds on its "
            "switching surface once it chatters (SimulatorOptions.sliding_mode), "
            "or smooth it (e.g. tanh(v / eps) for sign(v))."
        )
    return (
        "Declare a zero-crossing event at the switch (declare_zero_crossing) "
        "so the solver stops there, or smooth the switch."
    )


def _concrete(tree) -> bool:
    return not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(tree))


def diagnose_steps(system, options, context, stats) -> tuple:
    """``(StepCollapse or None, MinStep or None)`` from the solver's step
    record, diagnosed in ``context`` (for the discrete state and modes)."""
    if stats is None or context is None or not _concrete(stats.i):
        return None, None
    from ..backend._jax.ode_solver_impl import BEST_N, N_FORCED, RUN_N

    i = np.asarray(stats.i)
    if int(i[N_FORCED]) == 0 and max(int(i[BEST_N]), int(i[RUN_N])) * WINDOW_STEPS < COLLAPSE_STEPS:
        return None, None  # nothing to report: a run that succeeds stops here
    s = stats.view()
    labels = state_labels(system, context)
    f = _flat_rhs(system, context)

    def named(i):
        if 0 <= i < len(labels):
            return (labels[i][1],), (labels[i][0],)
        return (), ()

    min_step = None
    if int(s.n_forced) > 0:
        hmin = float(options.min_minor_step_size or 0.0)
        try:
            i = _limiting(f, s.forced_y, float(s.forced_t0), hmin, options)
        except Exception:
            i = -1
        states, blocks = named(i)
        min_step = MinStep(
            step=hmin, count=int(s.n_forced), first=float(s.forced_t0),
            last=float(s.forced_t1), states=states, blocks=blocks,
        )
    run = s.best if int(s.best.n) >= int(s.run.n) else s.run
    collapse = None
    if int(run.n) * WINDOW_STEPS >= COLLAPSE_STEPS:
        start, end = float(run.t0), float(run.t1)
        try:
            h = float(run.h_at)
            limit = _limiting(f, run.y, float(run.t_at), h, options)
            cause, detail, i = _classify(
                system, options, f, run.y, float(run.t_at), h, limit
            )
        except Exception:
            cause, detail, i = None, "", -1
        if cause is not None:
            n_steps = int(run.n) * WINDOW_STEPS
            states, blocks = named(i)
            collapse = StepCollapse(
                start=start, end=end, n_steps=n_steps,
                mean_step=(end - start) / n_steps, rejected=int(run.rej),
                states=states, blocks=blocks, cause=cause,
                detail=_fill(detail, labels),
            )
    return collapse, min_step


def _fmt(t: float) -> str:
    return f"{t:.8g}"


def collapse_text(c: StepCollapse) -> str:
    """The report's sentences for a collapse, starting ``steps collapsed``."""
    who = (
        f" The error estimate of {_short(c.states[0], c.blocks[0])} limited "
        f"the steps." if c.states else ""
    )
    return (
        f"steps collapsed from t = {_fmt(c.start)} s to t = {_fmt(c.end)} s: "
        f"some {c.n_steps} steps of {c.mean_step:.3g} s on average, with "
        f"{c.rejected} more rejected.{who} The likely cause is "
        f"{'that ' + c.detail if c.cause == 'stiff' else c.cause + ': ' + c.detail}. "
        f"{_remedy(c.cause)}"
    )


def min_step_text(m: MinStep, options) -> str:
    """The report's sentences for steps forced at the minimum step."""
    who = (
        f" The error estimate of {_short(m.states[0], m.blocks[0])} was above "
        f"tolerance there." if m.states else ""
    )
    return (
        f"The ODE solver was held at its minimum step (min_minor_step_size="
        f"{m.step:g}) from t = {_fmt(m.first)} s to t = {_fmt(m.last)} s: "
        f"{m.count} {'step was' if m.count == 1 else 'steps were'} accepted "
        f"there with an error above rtol={options.rtol}, atol={options.atol}."
        f"{who} Lower min_minor_step_size "
        f"or leave it unset, or use ode_solver_method='bdf' for a stiff model."
    )
