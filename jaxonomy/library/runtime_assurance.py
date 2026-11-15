# SPDX-License-Identifier: MIT

"""Runtime assurance: run a primary controller inside a safe set, with a fallback.

:class:`RuntimeAssurance` is the switch of a simplex architecture. It passes
a primary controller's command (a learned policy, an aggressive design)
while a monitor finds the system well inside a safe set, hands over to a
fallback controller's command as the system nears the edge of that set, and
hands back once it is safely inside again.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters

__all__ = ["RuntimeAssurance", "Takeover"]

_PRIMARY, _FALLBACK = 0, 1


class Takeover(NamedTuple):
    """One stretch of a run on the fallback controller."""

    start: float  # when the fallback took over
    end: float | None  # when the primary resumed, or None if it never did


class RuntimeAssurance(LeafSystem):
    """Switch between a primary and a fallback controller on a safe-set monitor.

    The safe set is ``{x : h(x) >= 0}``, for a function ``h`` of the
    monitored signal ``x``, or the box ``lower <= x <= upper`` (then ``h(x)``
    is the smallest distance of a component of ``x`` to its bounds). The
    monitor works on a margin on ``h``, not a look-ahead: the fallback takes
    over at the first instant ``h(x) <= margin``, while the system is still
    inside the set, and the primary resumes at the first instant
    ``h(x) >= margin + hysteresis``. Both switches are events, located in
    time; a run that starts with ``h(x) <= margin`` starts on the fallback.
    The outputs follow the rule itself, not only the mode the last event
    left: at the instant of a switch they already give the new controller's
    command, so a block that samples them then (a hold at ``t = 0``, or at
    a sample time a switch falls on) samples that one.

    Whether the set is then never left depends on the fallback and the
    margin: ``h`` and ``margin`` should leave the fallback room to act (for
    a moving system, the stopping distance belongs in ``h``).

    Input ports:
        (0) The primary controller's command.
        (1) The fallback controller's command.
        (2) The monitored signal ``x``.

    Output ports:
        (0) The command of the active controller.
        (1) ``fallback``: 1.0 while the fallback is active, else 0.0. Record
            it and pass it to :meth:`takeovers` for the list of takeovers.

    Parameters:
        h: ``h(x) -> scalar``, non-negative inside the safe set; JAX-traceable.
        lower: Lower bounds of the box (instead of ``h``), ``-inf`` for none.
        upper: Upper bounds of the box (instead of ``h``), ``inf`` for none.
        margin: How close to the edge of the set (in ``h``) the fallback
            takes over.
        hysteresis: How far above ``margin`` (in ``h``) the primary resumes;
            positive, so the two switches cannot chatter.
    """

    @parameters(dynamic=["margin", "hysteresis"])
    def __init__(
        self,
        h: Callable | None = None,
        lower=None,
        upper=None,
        margin: float = 0.0,
        hysteresis: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        boxed = lower is not None or upper is not None
        if (h is None) == (not boxed):
            raise ValueError(
                f"RuntimeAssurance {self.name!r}: give the safe set as h or as "
                "lower/upper bounds, not both or neither"
            )
        if not hysteresis > 0:
            raise ValueError(
                f"RuntimeAssurance {self.name!r}: hysteresis must be positive, "
                f"got {hysteresis}"
            )
        if boxed:
            self.declare_dynamic_parameter(
                "lower", -np.inf if lower is None else np.asarray(lower, dtype=float)
            )
            self.declare_dynamic_parameter(
                "upper", np.inf if upper is None else np.asarray(upper, dtype=float)
            )
        self._h = h
        self.declare_input_port(name="primary")
        self.declare_input_port(name="fallback")
        self.declare_input_port(name="x")
        self.declare_default_mode(_PRIMARY)
        self.declare_zero_crossing(
            self._take_over_guard,
            start_mode=_PRIMARY,
            end_mode=_FALLBACK,
            direction="non_negative",
            name="take_over",
        )
        self.declare_zero_crossing(
            self._hand_back_guard,
            start_mode=_FALLBACK,
            end_mode=_PRIMARY,
            direction="non_negative",
            name="hand_back",
        )
        self.declare_output_port(
            self._command,
            name="command",
            requires_inputs=[0, 1, 2],
            prerequisites_of_calc=[
                self.input_ports[0].ticket,
                self.input_ports[1].ticket,
                self.input_ports[2].ticket,
                DependencyTicket.mode,
            ],
        )
        self.declare_output_port(
            self._fallback_active,
            name="fallback",
            requires_inputs=[2],
            prerequisites_of_calc=[self.input_ports[2].ticket, DependencyTicket.mode],
        )

    def safe_set_margin(self, x, **params):
        """``h(x)``: non-negative inside the safe set."""
        if self._h is not None:
            return npa.reshape(npa.asarray(self._h(x)), ())
        x = npa.asarray(x)
        lower = npa.broadcast_to(params["lower"], npa.shape(x))
        upper = npa.broadcast_to(params["upper"], npa.shape(x))
        return npa.min(npa.minimum(x - lower, upper - x))

    def _take_over_guard(self, time, state, *inputs, **params):
        return params["margin"] - self.safe_set_margin(inputs[2], **params)

    def _hand_back_guard(self, time, state, *inputs, **params):
        h = self.safe_set_margin(inputs[2], **params)
        return h - (params["margin"] + params["hysteresis"])

    def _on_fallback(self, mode, x, **params):
        """Whether the fallback is in charge: in the mode the last switch
        left, unless the rule switches away from it at this instant (the
        event that sets the mode comes after the periodic updates at the
        same time, such as a hold's first sample)."""
        h = self.safe_set_margin(x, **params)
        return npa.where(
            mode == _FALLBACK,
            h < params["margin"] + params["hysteresis"],
            h <= params["margin"],
        )

    def _command(self, time, state, primary, fallback, x, **params):
        return npa.where(self._on_fallback(state.mode, x, **params), fallback, primary)

    def _fallback_active(self, time, state, *inputs, **params):
        return npa.where(self._on_fallback(state.mode, inputs[2], **params), 1.0, 0.0)

    @staticmethod
    def takeovers(time, fallback) -> list[Takeover]:
        """Each takeover in a run: ``time`` and the recorded ``fallback`` output.

        A takeover starts at the first recorded time the flag is set and ends
        at the first recorded time it is clear again.
        """
        t = np.asarray(time)
        on = np.asarray(fallback).reshape(-1) > 0.5
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
        starts, ends = edges[::2], edges[1::2]
        return [
            Takeover(float(t[s]), float(t[e]) if e < t.size else None)
            for s, e in zip(starts, ends)
        ]
