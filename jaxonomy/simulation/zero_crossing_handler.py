# SPDX-License-Identifier: MIT

"""Zero-crossing event handling, decoupled from ODE integration.

This module extracts guard-related logic from the monolithic Simulator class,
providing a clean interface for:
  - Evaluating guard functions at interval boundaries
  - Checking if guards have triggered
  - Localizing zero-crossings via bisection
  - Applying reset maps after zero-crossing events
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from .types import GuardIsolationData
from ..framework import IntegerTime
from jaxonomy import backend

if TYPE_CHECKING:
    from ..framework import SystemBase, ContextBase
    from ..framework.event import EventCollection


class ZeroCrossingHandler:
    """Manages zero-crossing event detection, localization, and handling.

    This class encapsulates the guard evaluation and bisection logic that was
    previously embedded inline in the Simulator. It is a stateless service
    that the Simulator delegates to, preserving compatibility with JAX tracing
    and custom VJP rules.

    Args:
        system: The system being simulated.
        zc_bisection_loop_count: Number of bisection iterations for localizing
            zero-crossing events.
    """

    def __init__(
        self,
        system: "SystemBase",
        zc_bisection_loop_count: int,
        lower_triangular_discrete_update: bool = False,
        bisection_early_exit: bool = False,
    ):
        self.system = system
        self.zc_bisection_loop_count = zc_bisection_loop_count
        self.bisection_early_exit = bisection_early_exit
        self.lower_triangular_discrete_update = lower_triangular_discrete_update

    def evaluate_guards(self, context: "ContextBase") -> "EventCollection":
        """Determine which zero-crossing guards are active for the current state.

        Delegates to ``system.determine_active_guards``.

        Args:
            context: The current simulation context (should have refreshed port cache).

        Returns:
            EventCollection with guard activity flags set.
        """
        return self.system.determine_active_guards(context)

    def record_interval_start(
        self, events: "EventCollection", context: "ContextBase"
    ) -> "EventCollection":
        """Record guard function values at the start of an integration interval.

        Args:
            events: The current zero-crossing event collection.
            context: The context at the start of the interval.

        Returns:
            Updated EventCollection with ``w0`` values recorded.
        """
        return guard_interval_start(events, context)

    def record_interval_end(
        self, events: "EventCollection", context: "ContextBase"
    ) -> "EventCollection":
        """Record guard function values at the end of an integration interval.

        Args:
            events: The current zero-crossing event collection.
            context: The context at the end of the interval.

        Returns:
            Updated EventCollection with ``w1`` values recorded.
        """
        return guard_interval_end(events, context)

    def check_triggered(
        self, events: "EventCollection", context: "ContextBase"
    ) -> "EventCollection":
        """Determine which guards have triggered by comparing start/end values.

        Records the interval-end guard values and then checks the sign change
        against the direction rule for each event.

        Args:
            events: EventCollection with ``w0`` already recorded.
            context: The context at the end of the interval.

        Returns:
            Updated EventCollection with ``triggered`` flags set.
        """
        return determine_triggered_guards(events, context)

    def handle_events(
        self, events: "EventCollection", context: "ContextBase"
    ) -> "ContextBase":
        """Apply reset maps for triggered zero-crossing events.

        Delegates to ``system.handle_zero_crossings``.

        Args:
            events: EventCollection with triggered flags set.
            context: The current context.

        Returns:
            Updated context after reset maps have been applied.
        """
        return self.system.handle_zero_crossings(events, context)

    def localize(
        self, solver_state, context_tf, zc_events, int_t0, int_t1, bracket=False
    ):
        """Localize zero-crossing events via bisection search.

        Uses the ODE solver's dense interpolant to narrow down the time interval
        containing the earliest zero-crossing event.

        Args:
            solver_state: Current ODE solver state (provides interpolant).
            context_tf: Context at the end of the ODE step.
            zc_events: EventCollection with triggered flags set.
            int_t0: Integer time at the start of the interval.
            int_t1: Integer time at the end of the interval.
            bracket: Also return the integer time of the bracket's left end,
                the last instant found before the crossing.

        Returns:
            tuple: (context_at_zc, updated_zc_events) after bisection, and
            the bracket's left end when ``bracket`` is set.
        """
        _body_fun = partial(_bisection_step_fun, solver_state)
        carry = GuardIsolationData(int_t0, int_t1, zc_events, context_tf)
        bounds = (0, self.zc_bisection_loop_count)
        if self.bisection_early_exit:
            # Once the integer interval has length 1 the midpoint is its left
            # end, where the guards are not triggered, so every further step
            # returns the carry unchanged; stop there.  (A while loop is not
            # reverse-differentiable, so autodiff keeps the fixed count.)
            # A step longer than 2**count ticks goes on past the count, so the
            # crossing lands on the first tick its guard has crossed at, not
            # up to the bracket's width after the instant the model means.
            def _cond(c):
                i, d = c
                return (i < _bisection_cap(bounds[1])) & (
                    d.zc_after_time - d.zc_before_time > 1
                )

            def _body(c):
                i, d = c
                return i + 1, _body_fun(i, d)

            _, search_data = backend.while_loop(_cond, _body, (bounds[0], carry))
        else:
            search_data = backend.fori_loop(*bounds, _body_fun, carry)
        if bracket:
            return search_data.context, search_data.guards, search_data.zc_before_time
        return search_data.context, search_data.guards

    def localize_in_time(self, context_tf, zc_events, int_t0, int_t1):
        """Localize zero-crossing events by bisection on time alone.

        For a system without continuous state, where no ODE step bounds the
        interval: without this, an event on a time-driven signal would fire
        at the end of the major step. The guards are evaluated at each
        midpoint time with the (empty) continuous state held.

        Returns:
            tuple: (context_at_zc, updated_zc_events, int_time_before_zc,
            int_time_at_zc), the last two bracketing the crossing.
        """
        _body_fun = partial(
            _bisection_step_fun, _HeldContinuousState(context_tf.continuous_state)
        )
        carry = GuardIsolationData(int_t0, int_t1, zc_events, context_tf)
        bounds = (0, self.zc_bisection_loop_count)
        if self.bisection_early_exit:
            # Same early exit, and the same narrowing to one tick, as
            # `localize`.
            def _cond(c):
                i, d = c
                return (i < _bisection_cap(bounds[1])) & (
                    d.zc_after_time - d.zc_before_time > 1
                )

            def _body(c):
                i, d = c
                return i + 1, _body_fun(i, d)

            _, search_data = backend.while_loop(_cond, _body, (bounds[0], carry))
        else:
            search_data = backend.fori_loop(*bounds, _body_fun, carry)
        return (
            search_data.context,
            search_data.guards,
            search_data.zc_before_time,
            search_data.zc_after_time,
        )

    def check_after_reset(
        self,
        before: "ContextBase",
        after: "ContextBase",
        handled: "EventCollection",
    ) -> tuple["ContextBase", "EventCollection"]:
        """Fire the events that the reset maps just applied make cross.

        A reset changes a mode or a state without time advancing, so a guard
        downstream of it (a relay whose input another block's switch drives
        past its threshold) can jump across zero between two readings of it.
        Each guard is read just before and just after the resets of
        ``handled``, as :meth:`check_after_discrete_update` does around a
        discrete update; an event that crossed in its direction fires now,
        with its reset map. Only events of other blocks than the ones whose
        resets ran are fired: the jump reaches them through a port. A block's
        own events (a second guard on the state its reset just set, the exit
        of its Zeno hold) see its reset as their start, as before.

        Returns:
            ``(context, events)``: the context after these resets, and
            ``handled`` with ``triggered`` also set for the events fired here.
        """
        after = after.refresh_port_cache()
        events = self.evaluate_guards(after)
        events = self.record_interval_start(events, before.refresh_port_cache())
        events = self.check_triggered(events, after)

        import jax.numpy as jnp

        reset_ran = {}
        for done in jax.tree_util.tree_leaves(handled, is_leaf=_is_zc_event):
            fired = jnp.asarray(done.event_data.triggered, dtype=bool)
            ran = reset_ran.get(done.system_id)
            reset_ran[done.system_id] = fired if ran is None else ran | fired

        def _other_blocks(event):
            ran = reset_ran.get(event.system_id)
            if ran is None:
                return event
            return dataclasses.replace(
                event,
                event_data=dataclasses.replace(
                    event.event_data,
                    triggered=event.event_data.triggered & jnp.logical_not(ran),
                ),
            )

        def _either(done, event):
            return dataclasses.replace(
                done,
                event_data=dataclasses.replace(
                    done.event_data,
                    triggered=done.event_data.triggered | event.event_data.triggered,
                ),
            )

        events = jax.tree_util.tree_map(_other_blocks, events, is_leaf=_is_zc_event)
        context = self.handle_events(events, after)
        return context, jax.tree_util.tree_map(
            _either, handled, events, is_leaf=_is_zc_event
        )

    def check_after_discrete_update(
        self, context: "ContextBase", timed_events: "EventCollection"
    ) -> tuple["ContextBase", bool]:
        """Handle zero-crossings that may be triggered by a discrete update.

        Evaluates guards before and after the discrete update, checks for
        triggers, and applies any reset maps.

        Args:
            context: The current context.
            timed_events: The collection of active timed events.

        Returns:
            tuple: (updated_context, terminate_early).
        """
        system = self.system

        context = context.refresh_port_cache()
        zc_events = self.evaluate_guards(context)

        # Record guard values at interval start
        zc_events = self.record_interval_start(zc_events, context)

        # Handle periodic discrete updates
        context = system.handle_discrete_update(
            timed_events, context,
            topological_order=self.lower_triangular_discrete_update,
        )

        # Record guard values after discrete update and check triggers
        context = context.refresh_port_cache()
        zc_events = self.record_interval_end(zc_events, context)
        zc_events = self.check_triggered(zc_events, context)
        terminate_early = zc_events.has_active_terminal

        # Handle any triggered events
        context = self.handle_events(zc_events, context)

        return context, terminate_early


# ---------------------------------------------------------------------------
# Module-level helper functions (unchanged from original simulator.py)
# ---------------------------------------------------------------------------

import dataclasses

import jax

from ..framework import ZeroCrossingEvent
from ..backend import cond


def _is_zc_event(x):
    return isinstance(x, ZeroCrossingEvent)


def _bisection_cap(count):
    """Iterations an early-exit bisection may take: its count, or as many as
    halve any interval of the integer clock to one tick, whichever is more."""
    import numpy as np

    return max(int(count), np.iinfo(IntegerTime.dtype).bits)


def _record_guard_values(
    events: "EventCollection", context: "ContextBase", key: str
) -> "EventCollection":
    """Store the current values of guard functions in the event data.

    The "key" can either be ``"w0"`` or ``"w1"`` to indicate whether the recorded
    values correspond to the start or end of the interval.
    """

    def _update(event: ZeroCrossingEvent):
        return dataclasses.replace(
            event,
            event_data=dataclasses.replace(
                event.event_data,
                **{key: event.guard(context)},
            ),
        )

    return jax.tree_util.tree_map(_update, events, is_leaf=_is_zc_event)


# Convenient partial functions for the two valid values of ``key``.
guard_interval_start = partial(_record_guard_values, key="w0")
guard_interval_end = partial(_record_guard_values, key="w1")


def determine_triggered_guards(
    events: "EventCollection", context: "ContextBase"
) -> "EventCollection":
    """Determine which zero-crossing events are triggered.

    Evaluates the guard functions at the end of the interval and compares the
    sign of the values to the sign at the beginning, using the "direction" rule
    for each individual event.
    """
    events = guard_interval_end(events, context)

    def _update(event: ZeroCrossingEvent):
        return dataclasses.replace(
            event,
            event_data=dataclasses.replace(
                event.event_data,
                triggered=event.should_trigger(),
            ),
        )

    return jax.tree_util.tree_map(_update, events, is_leaf=_is_zc_event)


class _HeldContinuousState:
    """Stands in for an ODE solution when there is no continuous state."""

    def __init__(self, continuous_state):
        self._continuous_state = continuous_state

    def eval_interpolant(self, _time):
        return self._continuous_state


def _bisection_step_fun(step_sol, i, carry: GuardIsolationData):
    """Perform one step of bisection to localize a zero-crossing event.

    See the original implementation in ``simulator.py`` for full algorithmic
    details.
    """
    int_time_mid = (
        carry.zc_before_time + (carry.zc_after_time - carry.zc_before_time) // 2
    )
    time_mid = IntegerTime.as_decimal(int_time_mid)

    import jax.numpy as jnp
    leaves = jax.tree.leaves(carry.context.continuous_state)
    dtype = leaves[0].dtype if leaves else jnp.empty(0).dtype
    time_mid = jnp.asarray(time_mid, dtype=dtype)
    context_mid = carry.context.with_time(time_mid)
    states_mid = step_sol.eval_interpolant(time_mid)
    context_mid = context_mid.with_continuous_state(states_mid)
    context_mid = context_mid.refresh_port_cache()
    guards_mid = determine_triggered_guards(carry.guards, context_mid)

    carry_first_half = GuardIsolationData(
        carry.zc_before_time,
        int_time_mid,
        guards_mid,
        context_mid,
    )

    carry_second_half = GuardIsolationData(
        int_time_mid,
        carry.zc_after_time,
        carry.guards,
        carry.context,
    )

    # The bracket's left end is untriggered by construction; a guard within
    # rounding of zero may read otherwise there, which must not collapse the
    # bracket onto it (a crossing at the step's start: no progress).
    return cond(
        guards_mid.has_triggered & (int_time_mid > carry.zc_before_time),
        lambda: carry_first_half,
        lambda: carry_second_half,
    )
