"""Collect samples into frames, and spread frames back into samples."""

from __future__ import annotations

from typing import NamedTuple

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.error import BlockParameterError

__all__ = ["Buffer", "Unbuffer"]


class Buffer(LeafSystem):
    """Collect samples into frames of a set size and overlap.

    The block samples its input every `dt`.  Once `frame_size` samples have
    arrived it emits a frame of the latest `frame_size` samples, oldest first,
    and then a new frame every `frame_size - overlap` samples, so consecutive
    frames share `overlap` samples.  A frame is held until the next, and
    `valid` is true for the one sample period after each new frame.

    Input ports:
        (0) The signal to sample, of shape `signal_shape`.

    Output ports:
        (0) The latest frame, shape `(frame_size, *signal_shape)`; `initial_value`
            before the first one.
        (1) `valid`: true after the sample that completed a new frame.

    Parameters:
        frame_size:
            The number of samples in a frame.
        overlap:
            How many samples a frame shares with the previous one, from 0
            (default) to `frame_size - 1`.
        dt:
            The sampling period.
        signal_shape:
            The shape of one sample; `()` (default) for a scalar.
        initial_value:
            What the frame reads before the first one, and what the first
            frame's unfilled positions would read.  Default zeros.
    """

    class DiscreteStateType(NamedTuple):
        window: object
        frame: object
        count: int
        valid: bool

    @parameters(
        static=["frame_size", "overlap", "dt", "signal_shape"],
        dynamic=["initial_value"],
    )
    def __init__(
        self,
        frame_size,
        overlap=0,
        dt=1.0,
        signal_shape=(),
        initial_value=0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not 0 <= overlap < frame_size:
            raise BlockParameterError(
                message="Buffer: overlap must satisfy 0 <= overlap < "
                f"frame_size, got overlap={overlap}, frame_size={frame_size}.",
                system=self,
                parameter_name="overlap",
            )
        self.dt = dt
        self.declare_input_port(name="u")
        self._update_idx = self.declare_periodic_update()
        self._frame_port = self.declare_output_port(None, name="frame")
        self._valid_port = self.declare_output_port(None, name="valid")

    def initialize(self, frame_size, overlap, dt, signal_shape, initial_value):
        window = npa.broadcast_to(
            npa.asarray(initial_value, dtype=float), (frame_size, *signal_shape)
        )
        self.declare_discrete_state(
            default_value=self.DiscreteStateType(
                window=window, frame=window, count=0, valid=False
            ),
            as_array=False,
        )
        hop = frame_size - overlap

        def _update(_time, state, u, **_params):
            xd = state.discrete_state
            window = npa.concatenate(
                [xd.window[1:], npa.reshape(u, (1, *signal_shape))], axis=0
            )
            count = xd.count + 1
            emit = (count >= frame_size) & ((count - frame_size) % hop == 0)
            frame = npa.where(emit, window, xd.frame)
            return self.DiscreteStateType(
                window=window, frame=frame, count=count, valid=emit
            )

        self.configure_periodic_update(
            self._update_idx, _update, period=dt, offset=0.0
        )
        self.configure_output_port(
            self._frame_port,
            lambda _t, state, *_i, **_p: state.discrete_state.frame,
            prerequisites_of_calc=[DependencyTicket.xd],
            requires_inputs=False,
        )
        self.configure_output_port(
            self._valid_port,
            lambda _t, state, *_i, **_p: state.discrete_state.valid,
            prerequisites_of_calc=[DependencyTicket.xd],
            requires_inputs=False,
        )


class Unbuffer(LeafSystem):
    """Spread a frame of samples into one sample per period.

    Every `frame_size` periods of `dt` the block takes the frame on its input,
    and over the next `frame_size` periods its output steps through the
    frame's samples, first to last.  The output therefore lags the input
    frame by up to one frame.

    Input ports:
        (0) The frame, shape `(frame_size, *signal_shape)`.

    Output ports:
        (0) One sample of the frame, shape `signal_shape`.

    Parameters:
        frame_size:
            The number of samples in a frame.
        dt:
            The output sample period.
        signal_shape:
            The shape of one sample; `()` (default) for a scalar.
        initial_value:
            The output before the first frame is taken.  Default zeros.
    """

    class DiscreteStateType(NamedTuple):
        frame: object
        position: int
        sample: object

    @parameters(
        static=["frame_size", "dt", "signal_shape"], dynamic=["initial_value"]
    )
    def __init__(self, frame_size, dt=1.0, signal_shape=(), initial_value=0.0, **kwargs):
        super().__init__(**kwargs)
        if frame_size < 1:
            raise BlockParameterError(
                message=f"Unbuffer: frame_size must be at least 1, got {frame_size}.",
                system=self,
                parameter_name="frame_size",
            )
        self.dt = dt
        self.declare_input_port(name="frame")
        self._update_idx = self.declare_periodic_update()
        self._out = self.declare_output_port(None, name="out_0")

    def initialize(self, frame_size, dt, signal_shape, initial_value):
        start = npa.asarray(initial_value, dtype=float) + npa.zeros(signal_shape)
        self.declare_discrete_state(
            default_value=self.DiscreteStateType(
                frame=npa.broadcast_to(start, (frame_size, *signal_shape)),
                position=0,
                sample=start,
            ),
            as_array=False,
        )

        def _update(_time, state, frame_in, **_params):
            xd = state.discrete_state
            frame = npa.where(xd.position == 0, npa.asarray(frame_in), xd.frame)
            return self.DiscreteStateType(
                frame=frame,
                position=(xd.position + 1) % frame_size,
                sample=frame[xd.position],
            )

        self.configure_periodic_update(
            self._update_idx, _update, period=dt, offset=0.0
        )
        self.configure_output_port(
            self._out,
            lambda _t, state, *_i, **_p: state.discrete_state.sample,
            prerequisites_of_calc=[DependencyTicket.xd],
            requires_inputs=False,
        )
