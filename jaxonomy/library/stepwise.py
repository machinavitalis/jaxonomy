# SPDX-License-Identifier: MIT

"""Blocks that update once per major step of the simulation, not at a period."""

from __future__ import annotations

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.error import BlockParameterError, ErrorCollector
from ._primitives_common import check_state_type

__all__ = ["Memory", "Merge"]


class Memory(LeafSystem):
    """Hold the input as it was at the previous major step of the simulation.

    The block has no sample time.  At the start of every major step it stores
    its input, and over that step its output is the value stored at the step
    before, or `initial_value` over the first step.  A major step is the span between two
    events (a timed update of another block, a zero-crossing, the end of the
    run) or `max_major_step_length`, so **the result depends on the step
    sequence the run takes**: the same model gives different outputs under a
    different `max_major_step_length`, with other blocks' sample times added,
    or (without a fixed `max_major_step_length`) when a zero-crossing is
    located: with one, the steps stay on the grid `t0 + k h` and a crossing
    stores nothing off it.  The ODE solver's own internal steps
    within a major step are not counted.  Use `UnitDelay` when the delay must
    be a fixed time.

    On a run with a fixed `max_major_step_length = h` and nothing else
    ending a step, the output is `initial_value` at `t0` and `u(t0 + (k-1) h)`
    at `t0 + k h`.  The sample recorded at the end of the run, which starts no
    step, shows the output of the last step.  Building a
    previous-value comparison or an edge detector from this block (compare the
    input with the output) tests the signal against the previous major step.

    Input ports:
        (0) The input signal.

    Output ports:
        (0) The input at the previous major step.

    Parameters:
        initial_value:
            The output before the first step has stored anything, and the shape
            of the state.  A scalar input is broadcast to a vector
            `initial_value`.  Default 0.0.
    """

    @parameters(dynamic=["initial_value"])
    def __init__(self, initial_value=0.0, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        self._output_port_idx = self.declare_output_port()

    def initialize(self, initial_value):
        self.declare_step_update(self._update)
        self.configure_output_port(
            self._output_port_idx,
            self._output,
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=initial_value,
        )

    def reset_default_values(self, initial_value):
        # State: [value held for the interval, value stored at this step].
        v = npa.asarray(initial_value)
        self.declare_discrete_state(default_value=npa.stack([v, v]))
        self.configure_output_port_default_value(self._output_port_idx, v)

    def _update(self, _time, state, u, **_params):
        xd = npa.asarray(state.discrete_state)
        new = npa.broadcast_to(npa.asarray(u, dtype=xd.dtype), xd.shape[1:])
        return npa.stack([xd[1], new])

    def _output(self, _time, state, **_params):
        return state.discrete_state[0]

    def check_types(self, context, error_collector: ErrorCollector = None):
        inp = npa.asarray(self.eval_input(context))
        held = npa.asarray(context[self.system_id].discrete_state)[0]
        if inp.ndim == 0 and held.ndim > 0:
            inp = npa.broadcast_to(inp, held.shape)
        check_state_type(
            self, inp_data=inp.astype(held.dtype), state_data=held,
            error_collector=error_collector,
        )


class Merge(LeafSystem):
    """Merge several conditionally executed signals into one output that holds.

    Each of the `n_in` signals comes with a flag that says whether its source
    ran in this step (the enable of an `EnabledSubsystem`, the trigger of a
    `TriggeredSubsystem`, or any boolean).  The output is the signal of the
    flagged inputs, and when none is flagged it holds the value it had.  The
    held value is stored at the start of every major step, as in `Memory`, so
    the hold depends on the step sequence of the run: a signal flagged only
    between two major steps is seen while it is flagged and lost after.  If
    several are flagged, the one with the highest index wins.

    Input ports:
        (0 .. n_in-1) The signals `u_0 .. u_{n-1}`.
        (n_in .. 2 n_in-1) The flags `run_0 .. run_{n-1}`, boolean or numeric
            (non-zero is true).

    Output ports:
        (0) The merged signal.

    Parameters:
        n_in:
            The number of signals to merge.
        initial_output:
            The output until a flagged signal arrives, and the shape of the
            output.  Default 0.0.
    """

    @parameters(static=["n_in"], dynamic=["initial_output"])
    def __init__(self, n_in, initial_output=0.0, **kwargs):
        super().__init__(**kwargs)
        if int(n_in) < 1:
            raise BlockParameterError(
                message=f"Merge needs at least one input, got n_in={n_in}.",
                system=self,
                parameter_name="n_in",
            )
        self.n_in = int(n_in)
        for i in range(self.n_in):
            self.declare_input_port(name=f"u_{i}")
        for i in range(self.n_in):
            self.declare_input_port(name=f"run_{i}")
        self._output_port_idx = self.declare_output_port()

    def initialize(self, n_in, initial_output):
        self.declare_step_update(self._update)
        self.configure_output_port(
            self._output_port_idx,
            self._output,
            requires_inputs=True,
            prerequisites_of_calc=[DependencyTicket.xd]
            + [p.ticket for p in self.input_ports],
            default_value=initial_output,
        )

    def reset_default_values(self, initial_output):
        self.declare_discrete_state(default_value=npa.asarray(initial_output))
        self.configure_output_port_default_value(
            self._output_port_idx, npa.asarray(initial_output)
        )

    def _merged(self, state, inputs):
        held = npa.asarray(state.discrete_state)
        out = held
        for i in range(self.n_in):
            u = npa.broadcast_to(npa.asarray(inputs[i], dtype=held.dtype), held.shape)
            out = npa.where(npa.asarray(inputs[self.n_in + i]) != 0, u, out)
        return out

    def _update(self, _time, state, *inputs, **_params):
        return self._merged(state, inputs)

    def _output(self, _time, state, *inputs, **_params):
        return self._merged(state, inputs)
