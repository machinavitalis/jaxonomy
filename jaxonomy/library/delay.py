# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..framework import LeafSystem, DependencyTicket, parameters
from ..backend import numpy_api as npa

def _gate(block, old, shifted, fresh, inputs):
    """Hold ``old`` while disabled; refill with ``fresh`` on reset (priority)."""
    out = shifted
    if block.enable_idx is not None:
        out = npa.where(npa.asarray(inputs[block.enable_idx], dtype=bool), out, old)
    if block.reset_idx is not None:
        out = npa.where(npa.asarray(inputs[block.reset_idx], dtype=bool), fresh, out)
    return out


class ShiftRegister(LeafSystem):
    """
    Fixed-length shift register delay line.
    
    Delays an input signal by exactly n_steps discrete 
    timesteps. Output at time t is the input value from 
    n_steps timesteps ago: ``y(k dt) = u((k - n_steps) dt)``, and
    ``initial_value`` before that, so ``u(0)`` first appears at
    ``n_steps * dt``.

    With ``enable_reset`` the delay line is refilled with
    ``initial_value`` at the sample where the reset input is true; the
    output shows it from the next sample.  With ``enable_enable`` the
    line shifts only at samples where the enable input is true and holds
    otherwise.  Reset takes priority over enable.
    
    Parameters:
        n_steps (int): Number of steps to delay. 
            STATIC — set at construction, cannot be changed 
            at runtime. Must be >= 1.
        signal_shape (tuple): Shape of each signal frame.
            Use () for scalar, (3,) for 3-vector, etc.
        initial_value (array-like): Value to fill the buffer 
            with before any input has been received.
            Default: zeros.
        dt (float): Discrete update interval in seconds.
        enable_reset (bool): Add a reset input; default False.
        enable_enable (bool): Add an enable input; default False.
    
    Ports:
        Input[0] "u": signal to delay, shape=signal_shape
        Input "reset": boolean, if ``enable_reset``
        Input "enable": boolean, if ``enable_enable``
            (in that order, after "u")
        Output[0] "y": delayed signal, shape=signal_shape
    """
    
    @parameters(
        static=[
            "n_steps", "signal_shape", "enable_reset", "enable_enable",
            "dt", "initial_value",
        ]
    )
    def __init__(
        self, 
        n_steps: int, 
        signal_shape: tuple = (), 
        initial_value=None, 
        dt: float = 0.01, 
        enable_reset: bool = False,
        enable_enable: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dt = dt
        self.enable_reset = enable_reset
        self.enable_enable = enable_enable
        self.n_steps = n_steps
        self.signal_shape = signal_shape
        
        if initial_value is None:
            self.initial_value = npa.zeros(signal_shape)
        else:
            self.initial_value = npa.array(initial_value)

        self.input_idx = self.declare_input_port()
        self.reset_idx = (
            self.declare_input_port(name="reset") if enable_reset else None
        )
        self.enable_idx = (
            self.declare_input_port(name="enable") if enable_enable else None
        )
        self._periodic_update_idx = self.declare_periodic_update()
        self._output_port_idx = self.declare_output_port()

    def initialize(
        self, n_steps, signal_shape, enable_reset=False, enable_enable=False,
        dt=None, initial_value=None,
    ):
        buffer = npa.broadcast_to(self.initial_value, (n_steps, *signal_shape))
        self.declare_discrete_state(default_value=buffer)
        
        self.configure_periodic_update(
            self._periodic_update_idx, 
            self._update, 
            period=self.dt, 
            offset=0.0
        )
        
        self.configure_output_port(
            self._output_port_idx,
            self._output,
            period=self.dt,
            offset=0.0,
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=buffer[-1],
        )

    def _update(self, _time, state, *inputs, **_params):
        u = inputs[self.input_idx]
        old = state.discrete_state
        buffer = npa.roll(old, shift=1, axis=0)
        buffer = buffer.at[0].set(u)
        return _gate(
            self, old, buffer,
            npa.broadcast_to(self.initial_value, old.shape), inputs,
        )

    def _output(self, _time, state, **_params):
        return state.discrete_state[-1]


class MaskedDelayBuffer(LeafSystem):
    """
    Delay buffer where the delay length can be set at 
    runtime (up to max_steps).
    
    Like ShiftRegister, but allows the delay to be specified 
    as an input signal. Uses masking (not dynamic indexing) 
    for JAX compatibility.  The delay read is clipped to
    ``[1, max_steps]``; before that many samples have arrived the output is
    ``initial_value``.  ``enable_reset`` and ``enable_enable`` add the reset
    and enable inputs of ShiftRegister, with the same meaning.
    
    Parameters:
        max_steps (int): Maximum possible delay. STATIC.
        signal_shape (tuple): Shape of each signal frame.
        initial_value (array-like): Fill value before input arrives.
            Default: zeros.
        dt (float): Discrete update interval.
        enable_reset (bool): Add a reset input; default False.
        enable_enable (bool): Add an enable input; default False.
    
    Ports:
        Input[0] "u": signal to delay
        Input[1] "delay_steps": integer scalar, 
            0 < delay_steps <= max_steps
        Input "reset": boolean, if ``enable_reset``
        Input "enable": boolean, if ``enable_enable``
            (in that order, after "delay_steps")
        Output[0] "y": delayed signal
    """
    
    @parameters(
        static=[
            "max_steps", "signal_shape", "enable_reset", "enable_enable",
            "dt", "initial_value",
        ]
    )
    def __init__(
        self, 
        max_steps: int, 
        signal_shape: tuple = (), 
        dt: float = 0.01, 
        initial_value=None,
        enable_reset: bool = False,
        enable_enable: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dt = dt
        self.max_steps = max_steps
        self.signal_shape = signal_shape
        self.enable_reset = enable_reset
        self.enable_enable = enable_enable
        self.initial_value = (
            npa.zeros(signal_shape)
            if initial_value is None
            else npa.array(initial_value)
        )

        self.input_u_idx = self.declare_input_port()
        self.input_delay_idx = self.declare_input_port()
        self.reset_idx = (
            self.declare_input_port(name="reset") if enable_reset else None
        )
        self.enable_idx = (
            self.declare_input_port(name="enable") if enable_enable else None
        )
        
        self._periodic_update_idx = self.declare_periodic_update()
        self._output_port_idx = self.declare_output_port()

    def initialize(
        self, max_steps, signal_shape, enable_reset=False, enable_enable=False,
        dt=None, initial_value=None,
    ):
        buffer = npa.broadcast_to(self.initial_value, (max_steps, *signal_shape))
        self.declare_discrete_state(default_value=buffer)
        
        self.configure_periodic_update(
            self._periodic_update_idx, 
            self._update, 
            period=self.dt, 
            offset=0.0
        )
        
        self.configure_output_port(
            self._output_port_idx,
            self._output,
            period=self.dt,
            offset=0.0,
            requires_inputs=True,
            prerequisites_of_calc=[
                DependencyTicket.xd, 
                self.input_ports[self.input_delay_idx].ticket
            ],
        )

    def _update(self, _time, state, *inputs, **_params):
        u = inputs[self.input_u_idx]
        old = state.discrete_state
        buffer = npa.roll(old, shift=1, axis=0)
        buffer = buffer.at[0].set(u)
        return _gate(
            self, old, buffer,
            npa.broadcast_to(self.initial_value, old.shape), inputs,
        )

    def _output(self, _time, state, *inputs, **_params):
        delay_steps = npa.clip(inputs[self.input_delay_idx], 1, self.max_steps)
        buffer = state.discrete_state
        
        mask = npa.arange(self.max_steps) == (delay_steps - 1)
        axes = tuple(range(1, 1 + len(self.signal_shape)))
        if axes:
            mask = npa.expand_dims(mask, axis=axes)
            
        return npa.sum(buffer * mask, axis=0)
