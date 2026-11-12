# SPDX-License-Identifier: MIT

"""Sliding motion of a chattering switch (``SimulatorOptions(sliding_mode=True)``).

A relay-type switch (a block whose two zero-crossing transitions only change
its mode, A to B and back) in a feedback loop with no hysteresis chatters:
once the state reaches the switching surface, each mode's vector field points
back across it, and the event detection switches at every step without
advancing time. The answer the switch averages to is Filippov's sliding
motion: the state stays on the surface ``s(x, t) = 0`` and moves with the
convex combination of the two vector fields that keeps it there,

    f = (1 - lam) f_A + lam f_B,    lam = s'_A / (s'_A - s'_B),

where ``s'_M`` is the rate of change of ``s`` along ``f_M`` (Filippov,
*Differential Equations with Discontinuous Righthand Sides*, 1988, §4; Utkin's
equivalent control gives the same motion when the switch acts linearly).
``lam`` is the fraction of time the switch spends in mode B.

With the option on, a switch starts sliding when it switches at a point where
its two transitions share the surface (no hysteresis: the reverse guard is
within what the state travels in ``SimulatorOptions.zeno_tolerance`` seconds)
and both vector fields point at it (``s'_A > 0 > s'_B``, Filippov's test for
sliding as opposed to crossing). The simulator then integrates the sliding
motion with the switch's own events masked, and releases the switch when
``lam`` leaves ``[0, 1]`` (localized on the step's dense output, as an event
is) or when the state is off the surface by more than it travels in
``zeno_tolerance`` (an input stepped, say), in the mode whose region the state
moves into. Each switch is blended on its own, with the other switches in
their held modes: exact for one switch, and for several that act on separate
states.

The switch's recorded output keeps the value of the mode it is held in; the
fraction of time in each mode is on ``SimulationResults.sliding``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import numpy as np
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from ..framework import SystemBase

__all__ = ["SlidingMode", "SlidingModes", "find_switch_pairs", "make_sliding_modes"]

_DIRECTIONS = ("negative_then_non_negative", "positive_then_non_positive")


@dataclasses.dataclass(frozen=True)
class SlidingMode:
    """A switch the simulator held on its switching surface.

    Attributes:
        block: name path of the switching block.
        modes: ``(A, B)``, the two modes it switches between (names when the
            block defines them, as a relay's ``"OFF"`` and ``"ON"``).
        start: the first time it started sliding.
        end: the last time it stopped sliding, or ``None`` if it was still
            sliding at the end of the run.
        duration: the total time it spent sliding.
        entries: how many times it started sliding.
        duty: the fraction of time in mode ``B`` (Filippov's ``lam``) when it
            was last evaluated: a zero-hysteresis relay's average duty cycle.
    """

    block: str
    modes: tuple
    start: float
    end: Optional[float]
    duration: float
    entries: int
    duty: float


class SwitchPair(NamedTuple):
    """Two mode-only transitions of one block, A to B and back (static)."""

    leaf_id: Any
    block: str
    i_ab: int  # global index of the A -> B event
    i_ba: int
    mode_a: int
    mode_b: int
    sign: float  # s = sign * guard_AB is negative in mode A's region


class _Weight(NamedTuple):
    f_a: Any
    f_b: Any
    lam: Any  # Filippov weight of mode B (continued smoothly past [0, 1])
    holds: Any  # both fields point at the surface
    s: Any  # signed distance (guard) to the surface, negative on A's side
    near: Any  # how far from the surface (in guard units) still counts as on it
    ds_a: Any
    ds_b: Any


class SlidingState(NamedTuple):
    """Per-switch sliding state carried through the major-step loop."""

    active: Any  # bool[P]
    entered: Any  # float[P], first time sliding started (inf if never)
    left: Any  # float[P], last time sliding stopped (-inf if never)
    entries: Any  # int32[P]
    duration: Any  # float[P], total time spent sliding
    duty: Any  # float[P], lam at the last evaluation


def _leaves(system):
    return list(getattr(system, "leaf_systems", None) or [system])


def _block_name(leaf) -> str:
    try:
        return leaf.name_path_str
    except Exception:
        return str(getattr(leaf, "name", leaf))


def find_switch_pairs(system: "SystemBase") -> tuple:
    """The relay-type switches of ``system``: each block's pairs of mode-only
    transitions ``A -> B`` and ``B -> A`` with opposite one-sided guards."""
    pairs, offset = [], 0
    for leaf in _leaves(system):
        n_events = len(getattr(leaf, "_zero_crossing_events", ()))
        events = getattr(leaf, "_zero_crossing_events", ())
        switches = getattr(leaf, "_mode_switches", ())
        used = set()
        for i, a, b in switches:
            if i in used or a == b:
                continue
            for j, b2, a2 in switches:
                if j in used or j == i or b2 != b or a2 != a:
                    continue
                d_ab, d_ba = events[i].direction, events[j].direction
                if d_ab not in _DIRECTIONS or d_ba not in _DIRECTIONS or d_ab == d_ba:
                    continue
                sign = 1.0 if d_ab == "negative_then_non_negative" else -1.0
                pairs.append(
                    SwitchPair(leaf.system_id, _block_name(leaf), offset + i,
                               offset + j, int(a), int(b), sign)
                )
                used.update((i, j))
                break
        offset += n_events
    return tuple(pairs)


def make_sliding_modes(system, options) -> Optional["SlidingModes"]:
    """The sliding-mode treatment ``options`` asks for, or ``None``."""
    if not getattr(options, "sliding_mode", False):
        return None
    if getattr(options, "enable_autodiff", False):
        raise ValueError(
            "SimulatorOptions(sliding_mode=True) does not support "
            "enable_autodiff=True: the reverse-mode adjoint does not follow a "
            "switch held on its switching surface. Differentiate with "
            "forward mode (diff_mode='forward'), or give the switch hysteresis."
        )
    if getattr(options, "math_backend", "jax") != "jax" or not getattr(
        options, "enable_tracing", True
    ):
        raise ValueError(
            "SimulatorOptions(sliding_mode=True) needs the JAX backend with "
            "enable_tracing=True: the sliding motion takes the guard's rate of "
            "change with jax.jvp."
        )
    sliding = SlidingModes(
        system, getattr(options, "zeno_tolerance", 1e-6), options.rtol, options.atol
    )
    return sliding if sliding.pairs else None


class SlidingModes:
    """The sliding-mode treatment for one simulator: static switch data and
    the traced functions the major- and minor-step loops call."""

    def __init__(self, system: "SystemBase", window: float, rtol=1e-6, atol=1e-8):
        self.system = system
        self.window = float(window)
        self.rtol, self.atol = float(rtol), float(atol)
        self.pairs = find_switch_pairs(system)
        events = system.zero_crossing_events.events
        self.n_events = len(events)
        # A smooth residual, where the event has one, is what the guard's
        # rate of change is taken from.
        self._guards = tuple(
            ev.grad_guard if getattr(ev, "grad_guard", None) is not None else ev.guard
            for ev in events
        )
        leaves = {leaf.system_id: leaf for leaf in _leaves(system)}
        self._mode_names = []
        for p in self.pairs:
            enum = getattr(type(leaves.get(p.leaf_id)), "State", None)
            try:
                names = (enum(p.mode_a).name, enum(p.mode_b).name)
            except Exception:
                names = (p.mode_a, p.mode_b)
            self._mode_names.append(names)

    def initial(self) -> SlidingState:
        n = max(len(self.pairs), 1)
        return SlidingState(
            active=jnp.zeros((n,), dtype=jnp.bool_),
            entered=jnp.full((n,), jnp.inf),
            left=jnp.full((n,), -jnp.inf),
            entries=jnp.zeros((n,), dtype=jnp.int32),
            duration=jnp.zeros((n,)),
            duty=jnp.full((n,), jnp.nan),
        )

    # -- the Filippov weight ------------------------------------------------

    @staticmethod
    def _with_mode(context, pair, mode):
        sub = context[pair.leaf_id]
        mode = jnp.asarray(mode, dtype=jnp.asarray(sub.mode).dtype)
        return context.with_subcontext(pair.leaf_id, sub.with_mode(mode))

    def _weight(self, func, unravel, y, t, context, pair) -> "_Weight":
        """The two vector fields and the Filippov weight of mode B at
        ``(y, t)``, with the guard's signed distance and rates."""
        ctx_a = self._with_mode(context, pair, pair.mode_a)
        ctx_b = self._with_mode(context, pair, pair.mode_b)
        f_a, f_b = func(y, t, ctx_a), func(y, t, ctx_b)
        guard = self._guards[pair.i_ab]
        t = jnp.asarray(t, dtype=y.dtype)

        def s_of(ctx):
            def s(yy, tt):
                c = ctx.with_time(tt).with_continuous_state(unravel(yy))
                return pair.sign * jnp.asarray(guard(c.refresh_port_cache()), dtype=yy.dtype)
            return s

        s, pullback = jax.vjp(s_of(ctx_a), y, t)
        g_y, g_t = pullback(jnp.ones_like(s))
        ds_a = jnp.dot(g_y, f_a.astype(y.dtype)) + g_t
        ds_b = jnp.dot(g_y, f_b.astype(y.dtype)) + g_t
        # The solver's tolerance in the guard's units: how far from the
        # surface a localized switching, or the sliding motion, may land.
        tol = jnp.sum(jnp.abs(g_y) * (self.atol + self.rtol * jnp.abs(y)))
        denom = ds_a - ds_b
        # The ratio is smooth through a release (lam reaching 0 or 1), so the
        # step that crosses one integrates a smooth field and the release is
        # localized on its dense output, as an event is.
        lam = jnp.clip(ds_a / jnp.where(denom != 0, denom, 1.0), -1.0, 2.0)
        near = jnp.maximum(
            self.window * jnp.maximum(jnp.abs(ds_a), jnp.abs(ds_b)), 10.0 * tol
        )
        return _Weight(f_a, f_b, lam, (ds_a > 0) & (ds_b < 0), s, near, ds_a, ds_b)

    @staticmethod
    def _stays(holds, s, near):
        return holds & (jnp.abs(s) <= near)

    # -- the minor-step loop -------------------------------------------------

    def rhs(self, func, unravel, context, state: SlidingState):
        """The ODE right-hand side with each sliding switch's two vector
        fields blended, ``func(y, t, context)`` otherwise."""

        def f(y, t):
            base = func(y, t, context)
            out = base
            for p, pair in enumerate(self.pairs):
                def blend(_, pair=pair):
                    w = self._weight(func, unravel, y, t, context, pair)
                    return w.f_a + w.lam.astype(w.f_a.dtype) * (w.f_b - w.f_a) - base

                out = out + jax.lax.cond(
                    state.active[p], blend, lambda _: jnp.zeros_like(base), None
                )
            return out

        return f

    def must_leave(self, func, unravel, y, t, context, state: SlidingState):
        """Whether a sliding switch has to be released at ``(y, t)``."""
        leave = jnp.asarray(False)
        for p, pair in enumerate(self.pairs):
            def check(_, pair=pair):
                w = self._weight(func, unravel, y, t, context, pair)
                return ~self._stays(w.holds, w.s, w.near)

            leave = leave | jax.lax.cond(
                state.active[p], check, lambda _: jnp.asarray(False), None
            )
        return leave

    def localize_release(self, func, unravel, solver, solver_state, context,
                         state: SlidingState, *, n_bisect: int):
        """Move the end of the step that released a switch back to the
        release, bisecting the step's dense output ``n_bisect`` times, and
        restart the solver there. Returns the solver state and context."""
        from jax.flatten_util import ravel_pytree

        def leaves_at(t):
            t = jnp.asarray(t, dtype=solver_state.t.dtype)
            y = ravel_pytree(solver_state.eval_interpolant(t))[0]
            return self.must_leave(func, unravel, y, t, context, state)

        def body(_, bounds):
            lo, hi = bounds
            mid = lo + (hi - lo) / 2
            out = leaves_at(mid)
            return jnp.where(out, lo, mid), jnp.where(out, mid, hi)

        lo = jnp.asarray(solver_state.t_prev, dtype=solver_state.t.dtype)
        _, t_rel = jax.lax.fori_loop(0, n_bisect, body, (lo, solver_state.t))
        context = context.with_time(t_rel).with_continuous_state(
            solver_state.eval_interpolant(t_rel)
        )
        from ..backend._jax.ode_solver_impl import keep_steps

        return keep_steps(solver_state, solver.initialize(context)), context

    def event_mask(self, state: SlidingState):
        """Per-event mask of the events of the switches that are sliding."""
        mask = jnp.zeros((max(self.n_events, 1),), dtype=jnp.bool_)
        for p, pair in enumerate(self.pairs):
            mask = mask.at[pair.i_ab].set(state.active[p])
            mask = mask.at[pair.i_ba].set(state.active[p])
        return mask

    # -- the major-step loop -------------------------------------------------

    @staticmethod
    def unravel(context):
        """Flat state vector to ``context``'s continuous-state pytree."""
        from ..backend._jax.ode_solver_impl import _StableUnravel

        return _StableUnravel(context.continuous_state)

    def _flat(self, context):
        from jax.flatten_util import ravel_pytree

        y, _ = ravel_pytree(context.continuous_state)
        return y, self.unravel(context)

    def begin_step(self, func, context, state: SlidingState):
        """Release the sliding switches whose motion no longer holds at the
        start of a major step, each in the mode whose region the state moves
        into. Returns the context and the new state."""
        y, unravel = self._flat(context)
        t = context.time
        active, left, duty = state.active, state.left, state.duty
        for p, pair in enumerate(self.pairs):
            def evaluate(_, pair=pair):
                w = self._weight(func, unravel, y, t, context, pair)
                return w.lam, w.holds, w.s, w.near, (w.ds_a > 0) & (w.ds_b >= 0)

            nan = jnp.asarray(jnp.nan, dtype=y.dtype)
            lam, holds, s, near, b_leaves = jax.lax.cond(
                active[p], evaluate,
                lambda _: (nan, jnp.asarray(True), jnp.zeros_like(nan),
                           jnp.ones_like(nan), jnp.asarray(False)),
                None,
            )
            leave = active[p] & ~self._stays(holds, s, near)
            # Off the surface: the mode of the side the state is on. On it:
            # B if A's field still points at the surface and B's no longer
            # does (lam reached 1), A otherwise (lam reached 0).
            off = jnp.abs(s) > near
            to_b = jnp.where(off, s > 0, b_leaves)
            sub = context[pair.leaf_id]
            mode = jnp.asarray(sub.mode)
            new_mode = jnp.where(
                leave, jnp.where(to_b, pair.mode_b, pair.mode_a), mode
            ).astype(mode.dtype)
            context = context.with_subcontext(pair.leaf_id, sub.with_mode(new_mode))
            left = left.at[p].set(jnp.where(leave, t, left[p]))
            duty = duty.at[p].set(jnp.where(active[p], jnp.clip(lam, 0.0, 1.0), duty[p]))
            active = active.at[p].set(active[p] & ~leave)
        return context, state._replace(active=active, left=left, duty=duty)

    def end_step(self, func, context, state: SlidingState, fired, t_start):
        """Account for the major step that just ended at ``context.time``, and
        start sliding each switch that switched there onto a sliding surface:
        both transitions' guards at zero (no hysteresis) and both vector
        fields pointing at it (Filippov's test for sliding, as opposed to
        crossing)."""
        t_end = context.time
        y, unravel = self._flat(context)
        active = state.active
        duration = state.duration + jnp.where(active, t_end - t_start, 0.0)
        entered, entries, duty = state.entered, state.entries, state.duty
        fired = jnp.asarray(fired, dtype=jnp.bool_)
        for p, pair in enumerate(self.pairs):
            switched = (fired[pair.i_ab] | fired[pair.i_ba]) & ~active[p]

            def evaluate(_, pair=pair):
                w = self._weight(func, unravel, y, t_end, context, pair)
                c = context.with_time(t_end).with_continuous_state(unravel(y))
                s_ba = pair.sign * self._guards[pair.i_ba](self._with_mode(
                    c, pair, pair.mode_b).refresh_port_cache())
                shared = jnp.abs(w.s - s_ba) <= w.near
                return w.lam, self._stays(w.holds, w.s, w.near) & shared

            nan = jnp.asarray(jnp.nan, dtype=y.dtype)
            lam, ok = jax.lax.cond(
                switched, evaluate, lambda _: (nan, jnp.asarray(False)), None
            )
            enter = switched & ok
            active = active.at[p].set(active[p] | enter)
            entered = entered.at[p].set(jnp.where(enter, jnp.minimum(entered[p], t_end), entered[p]))
            entries = entries.at[p].add(enter.astype(entries.dtype))
            duty = duty.at[p].set(jnp.where(enter, jnp.clip(lam, 0.0, 1.0), duty[p]))
        return SlidingState(active, entered, state.left, entries, duration, duty)

    # -- after the run ---------------------------------------------------------

    def records(self, state: Optional[SlidingState]) -> tuple:
        """One :class:`SlidingMode` per switch that slid, from the final state."""
        if state is None or not self.pairs:
            return ()
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(state)):
            return ()
        s = jax.tree.map(np.asarray, state)
        out = []
        for p, pair in enumerate(self.pairs):
            if int(s.entries[p]) == 0:
                continue
            still = bool(s.active[p])
            duration = float(s.duration[p])
            out.append(
                SlidingMode(
                    block=pair.block,
                    modes=self._mode_names[p],
                    start=float(s.entered[p]),
                    end=None if still else float(s.left[p]),
                    duration=duration,
                    entries=int(s.entries[p]),
                    duty=float(s.duty[p]),
                )
            )
        return tuple(out)
