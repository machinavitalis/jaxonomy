"""A second-order integrator with limits on position and velocity."""

from __future__ import annotations

import numpy as np

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.error import BlockParameterError

__all__ = ["SecondOrderIntegrator"]


class SecondOrderIntegrator(LeafSystem):
    """Integrate an acceleration twice, to a velocity and a position.

    ```
        x'' = a            (position x, velocity v = x')
    ```

    Either state may be limited.  A velocity at a limit stays there while the
    acceleration pushes further out.  A position at a limit stays there, and
    the velocity into the limit is set to zero when it is reached, as for a
    mass against a hard stop; the velocity then follows an acceleration that
    points away from it.  Each limit is located as a zero-crossing event.

    Input ports:
        (0) The acceleration.  Same shape as the initial position.

    Output ports:
        (0) The position.
        (1) The velocity.

    Parameters:
        initial_position, initial_velocity:
            The states at the start.  Scalars or arrays of one shape.
        position_lower, position_upper:
            Limits on the position; None (default) leaves a side unlimited.
        velocity_lower, velocity_upper:
            Limits on the velocity; None (default) leaves a side unlimited.
    """

    @parameters(
        dynamic=[
            "initial_position",
            "initial_velocity",
            "position_lower",
            "position_upper",
            "velocity_lower",
            "velocity_upper",
        ]
    )
    def __init__(
        self,
        initial_position=0.0,
        initial_velocity=0.0,
        position_lower=None,
        position_upper=None,
        velocity_lower=None,
        velocity_upper=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        for lo, hi, what in (
            (position_lower, position_upper, "position"),
            (velocity_lower, velocity_upper, "velocity"),
        ):
            if lo is not None and hi is not None and not np.all(lo <= hi):
                raise BlockParameterError(
                    message=f"SecondOrderIntegrator: {what}_lower must not "
                    f"exceed {what}_upper.",
                    system=self,
                    parameter_name=f"{what}_lower",
                )
        self._has = {
            "position_lower": position_lower is not None,
            "position_upper": position_upper is not None,
            "velocity_lower": velocity_lower is not None,
            "velocity_upper": velocity_upper is not None,
        }
        self.declare_input_port(name="acceleration")
        self._state_idx = self.declare_continuous_state()
        self._position_port = self.declare_output_port(None, name="position")
        self._velocity_port = self.declare_output_port(None, name="velocity")

    def _initial(self, initial_position, initial_velocity):
        x0 = npa.asarray(initial_position, dtype=float)
        v0 = npa.asarray(initial_velocity, dtype=float) + npa.zeros_like(x0)
        return npa.stack([x0 + npa.zeros_like(v0), v0])

    def initialize(
        self,
        initial_position,
        initial_velocity,
        position_lower=None,
        position_upper=None,
        velocity_lower=None,
        velocity_upper=None,
    ):
        self.configure_continuous_state(
            self._state_idx,
            ode=self._ode,
            default_value=self._initial(initial_position, initial_velocity),
            prerequisites_of_calc=[self.input_ports[0].ticket],
        )
        self.configure_output_port(
            self._position_port,
            self._position,
            prerequisites_of_calc=[DependencyTicket.xc],
            requires_inputs=False,
        )
        self.configure_output_port(
            self._velocity_port,
            self._velocity,
            prerequisites_of_calc=[DependencyTicket.xc],
            requires_inputs=False,
        )

        def guard(index, name, sign):
            # sign * (state - limit) crosses zero upward when the limit is hit
            def _guard(_time, state, *_inputs, **params):
                return sign * (state.continuous_state[index] - params[name])

            return _guard

        def stop(index, name, upper):
            # the velocity into a position limit is lost on reaching it
            def _reset(_time, state, *_inputs, **params):
                xv = state.continuous_state
                v = xv[1]
                v = npa.minimum(v, 0.0) if upper else npa.maximum(v, 0.0)
                x = params[name] + npa.zeros_like(xv[0])
                return state.with_continuous_state(npa.stack([x, v]))

            return _reset

        for name, upper in (
            ("position_lower", False),
            ("position_upper", True),
        ):
            if self._has[name]:
                self.declare_zero_crossing(
                    guard=guard(0, name, 1.0 if upper else -1.0),
                    reset_map=stop(0, name, upper),
                    name=name,
                    direction="negative_then_non_negative",
                )
        for name, upper in (
            ("velocity_lower", False),
            ("velocity_upper", True),
        ):
            if self._has[name]:
                self.declare_zero_crossing(
                    guard=guard(1, name, 1.0 if upper else -1.0),
                    name=name,
                    direction="negative_then_non_negative",
                )

    def reset_default_values(self, **dynamic_parameters):
        self.configure_continuous_state_default_value(
            self._state_idx,
            default_value=self._initial(
                dynamic_parameters["initial_position"],
                dynamic_parameters["initial_velocity"],
            ),
        )

    def _ode(self, _time, state, a, **params):
        x, v = state.continuous_state[0], state.continuous_state[1]
        xdot, vdot = v, a
        if self._has["velocity_upper"]:
            vdot = npa.where((v >= params["velocity_upper"]) & (vdot > 0), 0.0, vdot)
        if self._has["velocity_lower"]:
            vdot = npa.where((v <= params["velocity_lower"]) & (vdot < 0), 0.0, vdot)
        if self._has["position_upper"]:
            at = x >= params["position_upper"]
            xdot = npa.where(at & (xdot > 0), 0.0, xdot)
            vdot = npa.where(at & (vdot > 0), 0.0, vdot)
        if self._has["position_lower"]:
            at = x <= params["position_lower"]
            xdot = npa.where(at & (xdot < 0), 0.0, xdot)
            vdot = npa.where(at & (vdot < 0), 0.0, vdot)
        return npa.stack([xdot, vdot + npa.zeros_like(xdot)])

    def _clipped(self, value, lower, upper, params):
        lo = params[lower] if self._has[lower] else -np.inf
        hi = params[upper] if self._has[upper] else np.inf
        return npa.clip(value, lo, hi)

    def _position(self, _time, state, *_inputs, **params):
        return self._clipped(
            state.continuous_state[0], "position_lower", "position_upper", params
        )

    def _velocity(self, _time, state, *_inputs, **params):
        return self._clipped(
            state.continuous_state[1], "velocity_lower", "velocity_upper", params
        )
