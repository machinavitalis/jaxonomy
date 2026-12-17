"""Detect a signal crossing a level."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.error import BlockParameterError

__all__ = ["CrossingDetector"]

_DIRECTIONS = {
    "rising": "negative_then_non_negative",
    "falling": "positive_then_non_positive",
    "either": "crosses_zero",
}


class CrossingDetector(LeafSystem):
    """Flag the instant a signal crosses an offset, and count the crossings.

    The crossing is located by the engine's zero-crossing handling, so the
    flag is raised at the time the signal reaches the offset, not at the next
    step.  ``crossed`` reads true at that instant and false at any later time
    until the next crossing; ``count`` and ``last_time`` keep the history.

    Input ports:
        (0) The signal (scalar).

    Output ports:
        (0) ``crossed``: true at the instant of a crossing (boolean).
        (1) ``count``: the number of crossings so far (integer).
        (2) ``last_time``: the time of the latest crossing, or `-inf` if there
            has been none.

    Parameters:
        offset:
            The level the signal is compared against.
        direction:
            "rising" (from below the offset to at or above it), "falling" (from
            above it to at or below it) or "either".

    Events:
        An event is triggered at each crossing in the chosen direction.

    Notes:
        A crossing is found between two steps of the simulation.  When the
        signal comes from a source and no block has continuous state, the
        steps are as long as the run unless `max_major_step_length` in the
        simulator options bounds them, so set it to resolve the signal.
    """

    class DiscreteStateType(NamedTuple):
        count: int
        last_time: float

    @parameters(dynamic=["offset"], static=["direction"])
    def __init__(self, offset=0.0, direction="either", **kwargs):
        super().__init__(**kwargs)
        if direction not in _DIRECTIONS:
            raise BlockParameterError(
                message=f"CrossingDetector direction must be one of "
                f"{sorted(_DIRECTIONS)}, got {direction!r}.",
                system=self,
                parameter_name="direction",
            )
        self.declare_input_port(name="u")
        self.declare_discrete_state(
            default_value=self.DiscreteStateType(count=0, last_time=-np.inf),
            as_array=False,
        )
        self._ports = [
            self.declare_output_port(None, name="crossed"),
            self.declare_output_port(None, name="count"),
            self.declare_output_port(None, name="last_time"),
        ]

    def initialize(self, offset, direction):
        outputs = (self._crossed, self._count, self._last_time)
        for port, func in zip(self._ports, outputs):
            self.configure_output_port(
                port,
                func,
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
            )
        self.declare_zero_crossing(
            guard=self._guard,
            reset_map=self._record,
            name="crossing",
            direction=_DIRECTIONS[direction],
        )

    def _guard(self, _time, _state, u, **params):
        return npa.reshape(u - params["offset"], ())

    def _record(self, time, state, *_inputs, **_params):
        xd = state.discrete_state
        return state.with_discrete_state(
            self.DiscreteStateType(count=xd.count + 1, last_time=time)
        )

    def _crossed(self, time, state, *_inputs, **_params):
        return state.discrete_state.last_time == time

    def _count(self, _time, state, *_inputs, **_params):
        return state.discrete_state.count

    def _last_time(self, _time, state, *_inputs, **_params):
        return state.discrete_state.last_time
