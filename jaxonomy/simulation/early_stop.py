# SPDX-License-Identifier: MIT

"""The early-stop report: why a simulation did not give a trustworthy answer.

``simulate`` checks, after the compiled kernel returns, whether the run

- stopped because the ODE solver could not meet its tolerances at any
  representable step size (``reason="step_size"``),
- carried a continuous state that went non-finite (``"non_finite"``),
- ran out of major steps before the end of the horizon
  (``"max_major_steps"``), possibly because zero-crossing events consumed
  them (chattering or Zeno behaviour), or
- reached the horizon with a mode whose exit condition already holds, so a
  switching was frozen or dropped on the way (``"switching"``),
- accepted steps at ``min_minor_step_size`` with their error above tolerance
  (``"min_step"``), or
- reached the horizon through a window where its steps collapsed, because the
  model is stiff there or its right-hand side is discontinuous
  (``"step_collapse"``; see :mod:`jaxonomy.simulation.step_sizes`).

Each case ends in one :class:`EarlyStopWarning` (a ``UserWarning``, so
existing filters apply, and ``warnings.simplefilter("error",
EarlyStopWarning)`` turns it into an exception) and in an :class:`EarlyStop`
record on ``SimulationResults.early_stop`` carrying the same facts.

The kernel contributes three things: the solver's last finite state and its
``failed`` flag (``backend/_jax``), and per-event firing counts
(:class:`EventStats`) carried through the major-step loop. Everything else is
computed here, host-side, once per run.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import numpy as np
import jax
import jax.numpy as jnp

from .step_sizes import collapse_text, diagnose_steps, min_step_text

if TYPE_CHECKING:
    from ..framework import ContextBase, SystemBase
    from .types import SimulatorOptions

__all__ = [
    "EarlyStop",
    "EarlyStopWarning",
    "EventBurst",
]


class EarlyStopWarning(UserWarning):
    """A simulation stopped short of its horizon or returned a suspect result.

    The same facts are on ``SimulationResults.early_stop``.
    """


@dataclasses.dataclass(frozen=True)
class EventBurst:
    """Firings of one zero-crossing event during a run."""

    block: str  # name path of the block that owns the event
    event: Optional[str]  # the event's declared name, if any
    count: int
    first: float  # time of the first firing
    last: float  # time of the last firing


@dataclasses.dataclass(frozen=True)
class EarlyStop:
    """Why a run did not give a trustworthy answer up to its horizon.

    Attributes:
        reason: ``"step_size"``, ``"non_finite"``, ``"max_major_steps"``,
            ``"switching"``, ``"min_step"``, ``"step_collapse"``, or
            ``"no_progress"`` (the run never left its start time).
        time: the time up to which the solution is valid: where the run
            stopped, or the last time the state was finite.
        horizon: the requested end time.
        blocks: name paths of the blocks involved.
        signal: for ``"non_finite"``, the first signal upstream of the state
            that was non-finite at the last finite state (``"block.port"``),
            if evaluating the diagram there found one; for a state that
            overflowed, the largest signal upstream of it, the first to
            overflow.
        events: the zero-crossing events that fired, busiest first.
        message: the text of the warning.
        collapse: a :class:`~jaxonomy.simulation.step_sizes.StepCollapse`
            when the solver's steps collapsed in a window (with any reason).
        min_step: a :class:`~jaxonomy.simulation.step_sizes.MinStep` when
            steps were accepted at ``min_minor_step_size`` above tolerance.
    """

    reason: str
    time: float
    horizon: float
    blocks: tuple = ()
    signal: Optional[str] = None
    events: tuple = ()
    message: str = ""
    collapse: Optional[Any] = None
    min_step: Optional[Any] = None


class EventLog(NamedTuple):
    """Firing times kept on the device: one row per event that fired, in order.

    ``SimulatorOptions.record_event_times`` reads this once after the run
    instead of calling the host from the kernel: a host callback is an
    effect, and a kernel with one cannot use JAX's C++ dispatch path.
    """

    time: Any  # float[capacity], the firing time of each row
    index: Any  # int32[capacity], the index of the event that fired
    n: Any  # int32[], rows written; rows past ``capacity`` were dropped

    @classmethod
    def initial(cls, capacity: int) -> "EventLog":
        return cls(
            time=jnp.full((int(capacity),), jnp.inf),
            index=jnp.full((int(capacity),), -1, dtype=jnp.int32),
            n=jnp.zeros((), dtype=jnp.int32),
        )

    def update(self, fired, time) -> "EventLog":
        k = fired.astype(jnp.int32)
        # each fired event gets the next row; the rest go out of range and
        # are dropped by the scatter, as are rows past the capacity
        row = jnp.where(fired, self.n + jnp.cumsum(k, dtype=jnp.int32) - 1,
                        self.time.shape[0])
        return EventLog(
            time=self.time.at[row].set(time, mode="drop"),
            index=self.index.at[row].set(
                jnp.arange(fired.shape[0], dtype=jnp.int32), mode="drop"
            ),
            n=self.n + jnp.sum(k, dtype=jnp.int32),
        )

    def firing_times(self, n_events: int) -> tuple[dict, int]:
        """``({event_index: times}, firings)`` from a concrete log; ``firings``
        counts every row written, including the ones dropped."""
        n = int(self.n)
        kept = min(n, int(np.shape(self.time)[0]))
        time = np.asarray(self.time)[:kept]
        index = np.asarray(self.index)[:kept]
        return {i: time[index == i].astype(float) for i in range(n_events)}, n


class EventStats(NamedTuple):
    """Per-event firing counts carried through the major-step loop."""

    count: Any  # int32[n_events]
    first: Any  # float[n_events], time of the first firing (inf if none)
    last: Any  # float[n_events], time of the last firing (-inf if none)
    n_steps: Any  # int32[], major steps taken
    log: Any = None  # EventLog when the firing times are recorded

    @classmethod
    def initial(cls, n_events: int, log_capacity: int = 0) -> "EventStats":
        n = max(int(n_events), 1)
        return cls(
            count=jnp.zeros((n,), dtype=jnp.int32),
            first=jnp.full((n,), jnp.inf),
            last=jnp.full((n,), -jnp.inf),
            n_steps=jnp.zeros((), dtype=jnp.int32),
            log=EventLog.initial(log_capacity) if log_capacity > 0 else None,
        )

    def update(self, fired, time) -> "EventStats":
        n_steps = self.n_steps + 1
        if fired is None:
            return self._replace(n_steps=n_steps)
        fired = jnp.asarray(fired, dtype=jnp.bool_).reshape(self.count.shape)
        t = jnp.asarray(time, dtype=self.first.dtype)
        return EventStats(
            count=self.count + fired.astype(jnp.int32),
            first=jnp.where(fired & (self.count == 0), t, self.first),
            last=jnp.where(fired, t, self.last),
            n_steps=n_steps,
            log=None if self.log is None else self.log.update(fired, t),
        )


def stop_facts(sim_state) -> dict:
    """The in-kernel facts the report needs, as a small pytree."""
    from ..library.state_machine import unsettled_charts

    solver_state = sim_state.ode_solver_state
    leaves = jax.tree.leaves(sim_state.context.continuous_state)
    finite = (
        jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))
        if leaves
        else jnp.asarray(True)
    )
    return {
        "reason": sim_state.step_end_reason,
        "time": sim_state.context.time,
        "finite": finite,
        "failed": getattr(solver_state, "failed", False),
        "dt": getattr(solver_state, "dt", None),
        "y_finite": getattr(solver_state, "y_finite", None),
        "t_finite": getattr(solver_state, "t_finite", None),
        "event_stats": sim_state.event_stats,
        "sliding": sim_state.sliding,
        "steps": getattr(solver_state, "steps", None),
        "unsettled": unsettled_charts(sim_state.context),
    }


# ---------------------------------------------------------------------------
# Host-side diagnosis
# ---------------------------------------------------------------------------


def _is_concrete(tree) -> bool:
    return not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(tree))


def _fmt(t: float) -> str:
    return f"{t:.8g}"


def _leaf_name(system, leaf) -> str:
    try:
        return leaf.name_path_str
    except Exception:
        return str(getattr(leaf, "name", leaf))


def _continuous_leaves(system, context):
    """``(leaf, leaf_context)`` for every leaf with continuous state, in the
    order of ``context.continuous_state``."""
    from ..framework.context import DiagramContext

    if isinstance(context, DiagramContext):
        leaves = {leaf.system_id: leaf for leaf in system.leaf_systems}
        return [
            (leaves.get(sub.system_id), sub) for sub in context.continuous_subcontexts
        ]
    return [(system, context)] if context.has_continuous_state else []


def _flat(x) -> np.ndarray:
    leaves = jax.tree.leaves(x)
    if not leaves:
        return np.zeros(0)
    return np.concatenate([np.ravel(np.asarray(l, dtype=float)) for l in leaves])


def _state_rows(system, context):
    """Flat-state row ranges per continuous leaf: ``[(leaf, start, stop)]``."""
    rows, start = [], 0
    for leaf, sub in _continuous_leaves(system, context):
        n = _flat(sub.continuous_state).size
        rows.append((leaf, start, start + n))
        start += n
    return rows


def _with_flat_state(context, y_flat, t):
    from ..backend._jax.ode_solver_impl import _StableUnravel

    unravel = _StableUnravel(context.continuous_state)
    return context.with_time(t).with_continuous_state(unravel(jnp.asarray(y_flat)))


# A finite state above this has overflowed, not been poisoned by a solver.
_OVERFLOWING = 1e150


def _signal_values(system, context):
    """Every leaf output's name and largest magnitude in ``context``:
    ``{(leaf id, port index): (name, max |value|)}`` (``inf`` or ``nan`` for a
    non-finite one)."""
    from ..framework.diagram import Diagram

    leaves = system.leaf_systems if isinstance(system, Diagram) else [system]
    values = {}
    for leaf in leaves:
        for i, port in enumerate(leaf.output_ports):
            try:
                arr = np.asarray(port.eval(context))
            except Exception:
                continue
            if not np.issubdtype(arr.dtype, np.number) or arr.size == 0:
                continue
            with np.errstate(invalid="ignore"):
                size = float(np.max(np.abs(arr.astype(float))))
            values[(leaf.system_id, i)] = (f"{_leaf_name(system, leaf)}.{port.name}", size)
    return values


def _upstream_signals(system, state_leaf):
    """Leaf outputs upstream of ``state_leaf``, nearest first, each with the
    leaf outputs feeding its own block: ``[(key, input keys)]``."""
    from ..framework.diagram import Diagram
    from ..framework.flatten import leaf_connections

    if not isinstance(system, Diagram):
        return []
    feeds = {}
    for (in_sys, in_idx), (out_sys, out_idx) in leaf_connections(system):
        feeds[(in_sys.system_id, in_idx)] = (out_sys, out_idx)

    def inputs_of(leaf):
        return [
            feeds[(leaf.system_id, i)]
            for i in range(len(leaf.input_ports))
            if (leaf.system_id, i) in feeds
        ]

    frontier, seen, found = list(inputs_of(state_leaf)), set(), []
    while frontier:
        out_sys, out_idx = frontier.pop(0)
        key = (out_sys.system_id, out_idx)
        if key in seen:
            continue
        seen.add(key)
        found.append((key, [(s.system_id, i) for s, i in inputs_of(out_sys)]))
        frontier.extend(inputs_of(out_sys))
    return found


def _upstream_origin(system, state_leaf, values):
    """The first non-finite signal upstream of ``state_leaf``: the non-finite
    output nearest the source (one whose own block's inputs are finite)."""
    def bad(key):
        return key in values and not np.isfinite(values[key][1])

    upstream = [(k, ins) for k, ins in _upstream_signals(system, state_leaf) if bad(k)]
    for key, ins in reversed(upstream):
        if not any(bad(k) for k in ins):
            return values[key][0]
    return values[upstream[-1][0]][0] if upstream else None


def _largest_upstream(system, state_leaf, values):
    """The largest signal upstream of ``state_leaf``: as the state grows, the
    first to overflow."""
    sizes = [
        values[k] for k, _ in _upstream_signals(system, state_leaf) if k in values
    ]
    return max(sizes, key=lambda nv: nv[1]) if sizes else None


def _fastest_states(system, context, options, k=1):
    """Leaves whose state changes fastest relative to its tolerance at
    ``context`` — the ones that limit the step size."""
    try:
        xdot = _flat(system.eval_time_derivatives(context))
        x = _flat(context.continuous_state)
    except Exception:
        return []
    if xdot.size == 0 or xdot.size != x.size:
        return []
    scale = options.atol + options.rtol * np.abs(x)
    with np.errstate(all="ignore"):
        score = np.where(np.isfinite(xdot), np.abs(xdot) / scale, np.inf)
    names = []
    for leaf, start, stop in sorted(
        _state_rows(system, context), key=lambda r: -np.max(score[r[1]:r[2]])
    ):
        if stop > start and leaf is not None:
            names.append(_leaf_name(system, leaf))
        if len(names) >= k:
            break
    return names


def _event_bursts(system, stats) -> tuple:
    if stats is None:
        return ()
    count = np.asarray(stats.count)
    if not count.any():
        return ()  # no event fired: the common case, without the event lookup
    first, last = np.asarray(stats.first), np.asarray(stats.last)
    events = system.zero_crossing_events.events
    leaves = {leaf.system_id: leaf for leaf in getattr(system, "leaf_systems", None) or [system]}
    bursts = []
    for i, ev in enumerate(events):
        if i >= count.size or count[i] == 0:
            continue
        leaf = leaves.get(ev.system_id, system)
        bursts.append(
            EventBurst(
                block=_leaf_name(system, leaf),
                event=getattr(ev, "name", None),
                count=int(count[i]),
                first=float(first[i]),
                last=float(last[i]),
            )
        )
    return tuple(sorted(bursts, key=lambda b: -b.count))


def _per_block(bursts):
    """Merge the bursts of one block (a relay's two events) into one."""
    merged = {}
    for b in bursts:
        m = merged.get(b.block)
        merged[b.block] = (
            b if m is None else dataclasses.replace(
                m, count=m.count + b.count, first=min(m.first, b.first),
                last=max(m.last, b.last), event=None,
            )
        )
    return sorted(merged.values(), key=lambda b: -b.count)


def _is_relay(system, block_name) -> bool:
    from ..library.logic import Relay

    for leaf in getattr(system, "leaf_systems", None) or [system]:
        if _leaf_name(system, leaf) == block_name:
            return isinstance(leaf, Relay)
    return False


def _chattered(burst, horizon) -> bool:
    """Several switchings packed into an instant: a sliding mode the event
    detection cannot follow, as opposed to switching at the model's pace."""
    if burst.count < 3:
        return False
    return (burst.last - burst.first) / (burst.count - 1) < 1e-6 * max(horizon, 1e-300)


def _inconsistent_modes(system, context, bursts, horizon):
    """Blocks that chattered during the run and end in a mode whose exit guard
    is already past its threshold: the switching was frozen or dropped."""
    fired = {b.block for b in _per_block(bursts) if _chattered(b, horizon)}
    if not fired:
        return []
    try:
        context = context.refresh_port_cache() if hasattr(context, "refresh_port_cache") else context
        events = system.determine_active_guards(context).events
    except Exception:
        return []
    leaves = {leaf.system_id: leaf for leaf in getattr(system, "leaf_systems", None) or [system]}
    found = []
    for ev in events:
        if ev.active_mode is None:
            continue
        name = _leaf_name(system, leaves.get(ev.system_id, system))
        if name not in fired:
            continue
        try:
            active = bool(np.asarray(ev.event_data.active))
            g = float(np.asarray(ev.guard(context)))
        except Exception:
            continue
        past = (
            (ev.direction == "positive_then_non_positive" and g < 0.0)
            or (ev.direction == "negative_then_non_negative" and g > 0.0)
        )
        if active and past and np.isfinite(g):
            found.append((name, g))
    return found


def _window(b) -> str:
    return f"{b.count} zero-crossings in {b.last - b.first:.3g} s from t={_fmt(b.first)}"


def _switch_blocks(system) -> set:
    """Blocks with a relay-type switch, which ``sliding_mode`` can hold on
    its switching surface."""
    from .sliding_mode import find_switch_pairs

    try:
        return {p.block for p in find_switch_pairs(system)}
    except Exception:
        return set()


def _slid_blocks(system, facts) -> set:
    """Blocks the run held on their switching surface."""
    from .sliding_mode import find_switch_pairs

    state = facts.get("sliding")
    if state is None:
        return set()
    entries = np.asarray(state.entries)
    return {
        p.block for i, p in enumerate(find_switch_pairs(system))
        if i < entries.size and entries[i] > 0
    }


def _remedy(system, options, bursts) -> str:
    tips = []
    if getattr(options, "sliding_mode", None) is False and any(
        b.block in _switch_blocks(system) for b in bursts
    ):
        tips.append(
            "leave SimulatorOptions(sliding_mode=...) at its default, None (the "
            "switch then follows the sliding motion its switching averages to)"
        )
    if any(_is_relay(system, b.block) for b in bursts):
        tips.append(
            "give the relay hysteresis (on_threshold above off_threshold)"
        )
    if not getattr(options, "zeno_protection_enabled", False):
        tips.append("set SimulatorOptions(zeno_protection_enabled=True)")
    if len(tips) > 2:
        return ", ".join(tips[:-1]) + ", or " + tips[-1]
    return " or ".join(tips)


def diagnose(
    system: "SystemBase",
    options: "SimulatorOptions",
    t_span,
    final_context: Optional["ContextBase"],
    facts: dict,
    initial_context: Optional["ContextBase"] = None,
) -> Optional[EarlyStop]:
    """Build the early-stop report from the kernel's facts, or ``None``."""
    if _finished_normally(t_span, facts):
        return None
    report = _diagnose(system, options, t_span, final_context, facts)
    try:
        collapse, min_step = diagnose_steps(
            system, options,
            final_context if final_context is not None else initial_context,
            facts.get("steps"),
        )
    except Exception:
        collapse, min_step = None, None
    if collapse is None and min_step is None:
        return report
    extra = []
    if min_step is not None:
        extra.append(min_step_text(min_step, options))
    if collapse is not None:
        extra.append("Its " + collapse_text(collapse))
    if report is None:
        tf = float(t_span[1])
        t_end = float(np.asarray(facts["time"]))
        blocks = tuple(dict.fromkeys(
            (min_step.blocks if min_step is not None else ())
            + (collapse.blocks if collapse is not None else ())
        ))
        if min_step is not None:
            head = (
                f"Simulation reached t={_fmt(t_end)} but its solution does not "
                f"meet the tolerances after t = {_fmt(min_step.first)} s."
            )
            return EarlyStop(
                "min_step", min_step.first, tf, blocks,
                message=" ".join([head] + extra), collapse=collapse,
                min_step=min_step,
            )
        msg = f"Simulation reached t={_fmt(t_end)} but its " + collapse_text(collapse)
        return EarlyStop(
            "step_collapse", t_end, tf, blocks, message=msg, collapse=collapse,
        )
    return dataclasses.replace(
        report, message=_insert(report.message, " ".join(extra)),
        collapse=collapse, min_step=min_step,
    )


def _finished_normally(t_span, facts) -> bool:
    """Whether the facts leave nothing to report: the run reached its horizon
    (or stopped at a terminal event) with a finite state, no event fired and
    its steps neither collapsed nor were forced. Reads only these scalars, so
    a run that succeeds pays little for the report."""
    if not _is_concrete(facts["time"]):
        return True  # traced: nothing to read (as ``_diagnose``)
    if bool(np.asarray(facts["failed"])) or not bool(np.asarray(facts["finite"])):
        return False
    tf = float(t_span[1])
    if (
        float(np.asarray(facts["time"])) < tf - 1e-9 * max(1.0, abs(tf))
        and int(np.asarray(facts["reason"])) != 4
    ):
        return False
    stats = facts.get("event_stats")
    if stats is not None and np.asarray(stats.count).any():
        return False
    steps = facts.get("steps")
    if steps is not None:
        from ..backend._jax.ode_solver_impl import (
            BEST_N, COLLAPSE_STEPS, N_FORCED, RUN_N, WINDOW_STEPS,
        )

        i = np.asarray(steps.i)
        if int(i[N_FORCED]) or max(int(i[BEST_N]), int(i[RUN_N])) * WINDOW_STEPS >= COLLAPSE_STEPS:
            return False
    return True


def _insert(message: str, extra: str) -> str:
    """``extra`` after the specific part of ``message``, before its generic
    hints (``" Also: ..."``)."""
    head, sep, hints = message.partition(" Also: ")
    return f"{head} {extra}" + (sep + hints if sep else "")


def _diagnose(system, options, t_span, final_context, facts) -> Optional[EarlyStop]:
    # The facts come out of one kernel: concrete together or traced together.
    if not _is_concrete(facts["time"]):
        return None
    t0, tf = float(t_span[0]), float(t_span[1])
    t_end = float(np.asarray(facts["time"]))
    failed = bool(np.asarray(facts["failed"]))
    finite = bool(np.asarray(facts["finite"]))
    reason_code = int(np.asarray(facts["reason"]))
    stats = facts.get("event_stats")
    bursts = _event_bursts(system, stats)
    t_finite = facts.get("t_finite")
    t_finite = float(np.asarray(t_finite)) if t_finite is not None else None
    method = str(getattr(options, "ode_solver_method", "auto"))
    horizon = f"of the horizon {_fmt(tf)}"

    if failed:
        # The state is NaN from the stop on: attribute the stop at the last
        # state that was still finite.
        at = final_context
        if final_context is not None and facts.get("y_finite") is not None and t_finite is not None:
            try:
                at = _with_flat_state(final_context, np.asarray(facts["y_finite"]), t_finite)
            except Exception:
                at = final_context
        blocks = tuple(_fastest_states(system, at, options)) if at is not None else ()
        who = f", limited by the state of {', '.join(blocks)}" if blocks else ""
        dt = facts.get("dt")
        dt_txt = f" (last step {float(np.asarray(dt)):.3g} s)" if dt is not None else ""
        msg = (
            f"Simulation stopped at t={_fmt(t_end)} {horizon}: the ODE solver "
            f"could not advance{dt_txt}{who}. No step above the spacing of "
            f"floating-point numbers at t met rtol={options.rtol}, "
            f"atol={options.atol}, or the steps that did stopped making "
            f"progress. The solution is probably singular there (a division by "
            f"a state that reaches zero, a finite-time blow-up): check the model "
            f"near t={_fmt(t_end)}."
        )
        return EarlyStop("step_size", t_end, tf, blocks, message=msg)

    if not finite:
        return _diagnose_nonfinite(system, options, final_context, facts, t_finite, tf, method)

    if t_end < tf - 1e-9 * max(1.0, abs(tf)) and reason_code != 4:
        if t_end <= t0:
            msg = (
                f"Simulation did not advance from t={_fmt(t0)} toward the "
                f"horizon {_fmt(tf)}."
            )
            return EarlyStop("no_progress", t_end, tf, message=msg)
        n_steps = (
            int(np.asarray(stats.n_steps)) if stats is not None
            else int(getattr(options, "max_major_steps", 0) or 0)
        )
        budget = getattr(options, "max_major_steps", None)
        frac = (t_end - t0) / (tf - t0) if tf > t0 else 1.0
        need = int(np.ceil(n_steps / frac)) if frac > 0 else None
        msg = (
            f"Simulation stopped at t={_fmt(t_end)} {horizon}: the major-step "
            f"budget ran out (max_major_steps={budget}, {n_steps} steps taken)."
        )
        blocks = ()
        per_block = _per_block(bursts)
        busy = [b for b in per_block if b.count >= max(1, n_steps // 4)]
        if busy:
            blocks = tuple(b.block for b in busy)
            parts = "; ".join(f"{b.block}: {_window(b)}" for b in busy)
            msg += (
                f" Zero-crossing events consumed the steps ({parts}): the "
                f"switching is chattering or accumulating (Zeno). To finish "
                f"the run, {_remedy(system, options, busy)}."
            )
        elif need:
            msg += (
                f" At this rate the horizon needs about {need} major steps; "
                f"set SimulatorOptions(max_major_steps=...) accordingly."
            )
        return EarlyStop(
            "max_major_steps", t_end, tf, blocks, events=bursts, message=msg
        )

    if final_context is not None and bursts:
        slid = _slid_blocks(system, facts)
        stuck = [
            (name, g) for name, g in
            _inconsistent_modes(system, final_context, bursts, tf - t0)
            if name not in slid
        ]
        if stuck:
            blocks = tuple(dict.fromkeys(name for name, _ in stuck))
            per_block = {b.block: b for b in _per_block(bursts)}
            frozen = getattr(options, "zeno_protection_enabled", False)
            how = "frozen by zeno_protection_enabled" if frozen else "dropped"
            parts = "; ".join(
                f"{name} ended in a mode whose exit guard is {g:.4g} past its "
                f"threshold, after {_window(per_block[name])}"
                for name, g in stuck
                if name in per_block
            )
            last = max(per_block[n].last for n in blocks if n in per_block)
            msg = (
                f"Simulation reached t={_fmt(t_end)} but a switching was {how} "
                f"({parts}); the result after t={_fmt(last)} does not follow the "
                f"model's switching rule."
            )
            if any(_is_relay(system, b) for b in blocks):
                msg += (
                    " A zero-hysteresis relay in a feedback loop chatters; give "
                    "it hysteresis (on_threshold above off_threshold)."
                )
            if getattr(options, "sliding_mode", None) is False and (
                set(blocks) & _switch_blocks(system)
            ):
                msg += (
                    " To follow the sliding motion the switching averages to, "
                    "leave SimulatorOptions(sliding_mode=...) at its default, None."
                )
            return EarlyStop(
                "switching", last, tf, blocks, events=bursts, message=msg
            )
    return None


def _diagnose_nonfinite(system, options, final_context, facts, t_finite, tf, method):
    blocks, signal = (), None
    solver = method.lower()
    if solver in ("auto", "default"):
        solver = "bdf" if getattr(system, "has_mass_matrix", False) else "dopri5"
    if solver == "stiff":
        solver = "bdf"
    rows_ctx = final_context
    if final_context is not None:
        blocks = tuple(
            _leaf_name(system, leaf)
            for leaf, sub in _continuous_leaves(system, final_context)
            if leaf is not None and not np.isfinite(_flat(sub.continuous_state)).all()
        )
    y_finite = facts.get("y_finite")
    last_ctx = None
    if final_context is not None and y_finite is not None and t_finite is not None:
        try:
            last_ctx = _with_flat_state(final_context, np.asarray(y_finite), t_finite)
        except Exception:
            last_ctx = None
    adaptive_gave_up = False
    growth = None  # (state size, largest upstream signal, its size)
    if last_ctx is not None:
        values = _signal_values(system, last_ctx)
        bad = {k for k, (_, v) in values.items() if not np.isfinite(v)}
        state_leaves = [
            leaf for leaf, _ in _continuous_leaves(system, rows_ctx)
            if leaf is not None and _leaf_name(system, leaf) in blocks
        ]
        for leaf in state_leaves:
            signal = _upstream_origin(system, leaf, values)
            if signal:
                break
        y_max = float(np.max(np.abs(np.asarray(y_finite, dtype=float)), initial=0.0))
        if signal is None and not bad and y_max > _OVERFLOWING:
            # The state was finite but huge: it overflowed on the next step,
            # and the largest signal upstream of it went first.
            for leaf in state_leaves:
                largest = _largest_upstream(system, leaf, values)
                if largest is not None:
                    growth = (y_max, *largest)
                    signal = largest[0]
                    break
            else:
                growth = (y_max, None, None)
        if signal is None and not bad and solver == "bdf":
            # Nothing was non-finite at the last finite state and the state
            # was nowhere near overflowing: BDF gave up at its step-size floor
            # and set the state to NaN.
            try:
                xdot = _flat(system.eval_time_derivatives(last_ctx))
                y_max = float(np.max(np.abs(np.asarray(y_finite)), initial=0.0))
                adaptive_gave_up = bool(np.isfinite(xdot).all()) and y_max < _OVERFLOWING
            except Exception:
                adaptive_gave_up = False
    when = (
        f"after t={_fmt(t_finite)} of the horizon {_fmt(tf)}"
        if t_finite is not None else f"before the horizon {_fmt(tf)}"
    )
    owner = f" of {', '.join(blocks)}" if blocks else ""
    if adaptive_gave_up:
        msg = (
            f"Simulation stopped being valid {when}: the ODE solver could not "
            f"meet rtol={options.rtol}, atol={options.atol} at any step size "
            f"above the floating-point floor and set the state{owner} to NaN. "
            f"The solution is probably singular there (a division by a state "
            f"that reaches zero, a finite-time blow-up)."
        )
        reason = "step_size"
    else:
        msg = f"Simulation ended with a non-finite continuous state{owner}: it went non-finite {when}."
        if growth is not None:
            msg += (
                f" The state was growing without bound (|x| reached "
                f"{growth[0]:.3g}) and overflowed"
            )
            msg += (
                f"; the largest signal upstream of it, the first to overflow, is "
                f"{growth[1]} ({growth[2]:.3g})." if growth[1] else "."
            )
        elif signal:
            msg += (
                f" At the last finite state, the first non-finite signal "
                f"upstream of it is {signal}."
            )
        reason = "non_finite"
    hints = []
    if solver == "bdf" and not getattr(options, "bdf_nonfinite_diagnostics", False):
        hints.append(
            "rerun with SimulatorOptions(bdf_nonfinite_diagnostics=True) for "
            "the collapsed step size and the offending state rows"
        )
    if getattr(system, "has_mass_matrix", False) and not getattr(options, "dae_initial_projection", False):
        hints.append(
            "for a DAE, an inconsistent algebraic initial state is a common "
            "cause (set dae_initial_projection=True)"
        )
    if hints:
        msg += " Also: " + "; ".join(hints) + "."
    return EarlyStop(
        reason, t_finite if t_finite is not None else float("nan"), tf,
        blocks, signal=signal, message=msg,
    )


def diagnose_quietly(system, options, t_span, final_context, facts,
                     initial_context=None):
    """:func:`diagnose`, or ``None`` when the diagnosis itself fails: it
    never breaks a finished run."""
    try:
        return diagnose(
            system, options, t_span, final_context, facts,
            initial_context=initial_context,
        )
    except Exception:
        return None


_DIAGNOSE = object()


def report_early_stop(system, options, t_span, final_context, facts,
                      initial_context=None, report=_DIAGNOSE):
    """Diagnose the run and emit one :class:`EarlyStopWarning`; return the
    :class:`EarlyStop` record (or ``None`` for a healthy run). ``report`` is
    the run's diagnosis when the caller has it already.

    Raises the error of a state chart whose transitions never settled."""
    from ..library.state_machine import raise_if_unsettled

    raise_if_unsettled(system, facts.get("unsettled"))
    if report is _DIAGNOSE:
        report = diagnose_quietly(
            system, options, t_span, final_context, facts,
            initial_context=initial_context,
        )
    if report is not None:
        # report_early_stop <- simulate <- remap_simulation_errors <- caller
        warnings.warn(report.message, EarlyStopWarning, stacklevel=4)
    return report
