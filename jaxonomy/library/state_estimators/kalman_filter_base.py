# SPDX-License-Identifier: MIT

"""Base class for discrete-time Kalman Filters and its variants"""

from abc import ABC, abstractmethod
from typing import NamedTuple

import jax.numpy as jnp

from jaxonomy.backend import numpy_api as npa

from ...framework import LeafSystem, DependencyTicket


def leave_out_invalid(valid, y, residual, S, cross):
    """Leave the measurement channels that are not valid out of a correct step.

    A channel is valid where its flag in ``valid`` is set and its measurement
    in ``y`` is not NaN. An invalid channel's residual is set to 0, its row and
    column of the innovation covariance ``S`` to those of the identity, and its
    column of the state-measurement cross covariance ``cross`` (``P H'`` for a
    linearised filter) to 0. Its column of the gain ``cross S^-1`` is then 0,
    so the update is the one computed without that channel's rows of the
    observation model and of ``R``, and fixed shapes are kept for tracing.

    Returns ``(valid, residual, S, cross)``, ``valid`` a boolean per channel.
    """
    valid = jnp.logical_and(
        jnp.broadcast_to(jnp.asarray(valid, dtype=bool), residual.shape),
        jnp.logical_not(jnp.isnan(y)),
    )
    m = valid.astype(S.dtype)
    residual = jnp.where(valid, residual, 0.0)
    S = S * jnp.outer(m, m) + jnp.diag(1.0 - m)
    return valid, residual, S, cross * m


class KalmanFilterBase(LeafSystem, ABC):
    """
    Base class for discrete-time Kalman Filters and its variants.

    ```
                        +----------------------------+
    --- u[n] --->-------|                            |
                        |  Kalman Filter or variant  |----->--- x_hat[n] ---
    --- y[n] --->------+|                            |
                        +----------------------------+
    ```

    The filter starts with a guess `x_hat_0` of the state vector `x` and a guess
    `P_hat_0` of the state covariance matrix `P`.

    At the beginning of each timestep [n], the filter corrects its state and covariance
    estimates based on the control input `u[n]` and the measurement `y[n]`. This is the
    `correct` step.

    Correct step:
        `x_hat[n|n], P_hat[n|n] = correct(x_hat[n|n-1], P_hat[n|n-1], u[n], y[n])`

        Here, x_hat[n|n-1] and P_hat[n|n-1] represent the state estimate given all the
        measurements up tp t[n-1]

    This corrected state is the output of the filter between t[n] and t[n+1].

    Subsequently, after state correction, and also at the beginning of the time step
    t[n], the corrected state and covariance are propagated forwad to the next time
    step t[n+1] using the dynamics. This is the 'predict' or `propagate` step.

    Propagate step:
        `x_hat[n+1|n], P_hat[n+1|n] = propagate(x_hat[n|n], P_hat[n|n], u[n])`

        These internal predicted state and covariance (n+1|n) are the pre-corrected
        state and covariance for time step t[n+1].

    In the implementation below, the pre-corrected state and covariances are denoted by
    `x_hat_minus` and `P_hat_minus`, respectively, and the post-corrected state and
    covariances are denoted by `x_hat_plus` and `P_hat_plus`, respectively.

    The various filters that inherit from this class implement the `correct` and
    the `predict` steps. The `correct` step is implemented by the `_correct` method,
    and the `predict` step is implemented by the `_propagate` method.

    All filters created by this class will have the following ports:

    Input ports:
        (0) u[n] : control vector at timestep n
        (1) y[n] : measurement vector at timestep n
        (2) valid[n], when ``enable_validity`` is True: one flag per channel of
            y[n]. A channel whose flag is False, or whose measurement is NaN, is
            left out of the correct step at n: the update is the one computed
            without that channel's rows of the observation model and of R. With
            every channel left out the filter only propagates. The innovation
            output of a channel left out is NaN.

    Output ports:
        (0) x_hat[n] : state vector estimate at timestep n
        (1) innovation[n], when ``enable_output_innovation`` is True: the
            measurement residual ``y[n] - y_hat[n|n-1]`` of the correct step.
        (2) innovation_covariance[n], when ``enable_output_innovation`` is True:
            its covariance ``S[n]`` as the filter predicts it.
        (3) P_hat[n], when ``enable_output_state_covariance`` is True: the
            corrected state covariance ``P_hat[n|n]`` of ``x_hat[n]``.
        The numbers are those with both options on: the enabled optional ports
        follow x_hat in this order. With the innovation and its covariance,
        :func:`innovation_consistency` tests the filter's consistency.

    Parameters (apart from those defined by child classes)
        dt: float
            Time step of the discrete-time system
        x_hat_0: ndarray
            Initial state estimate
        P_hat_0: ndarray
            Initial state covariance matrix estimate
        enable_output_innovation: bool
            Add the ``innovation`` and ``innovation_covariance`` outputs.
            Default False.
        enable_output_state_covariance: bool
            Add the ``P_hat`` output. Default False.
        enable_validity: bool
            Add the ``valid`` input. Default False.
    """

    class DiscreteStateType(NamedTuple):
        """
        The state maintained by the Filter. It contains both `_minus` and `plus` states
        because, the output of the filter at t[n] is the `_plus` state, while the
        propagated state (the `minus` state of the next time step) needs to be stored
        for the next time step.
        """

        x_hat_minus: npa.ndarray
        P_hat_minus: npa.ndarray
        x_hat_plus: npa.ndarray
        P_hat_plus: npa.ndarray

    # A filter that implements ``_measurement_update`` reports its innovation
    # and covariance; one that only implements ``_correct`` cannot.
    _reports_innovation = False

    def __init__(
        self,
        dt,
        x_hat_0,
        P_hat_0,
        is_feedthrough,
        name=None,
        enable_output_innovation=False,
        enable_output_state_covariance=False,
        enable_validity=False,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)

        if (
            enable_output_innovation or enable_output_state_covariance
        ) and not self._reports_innovation:
            raise ValueError(
                f"{type(self).__name__} reports neither an innovation nor a "
                "state covariance; use KalmanFilter, ExtendedKalmanFilter, "
                "UnscentedKalmanFilter or AugmentedStateEKF for these outputs"
            )
        if enable_validity and not self._reports_innovation:
            raise ValueError(
                f"{type(self).__name__} cannot leave a measurement out of an "
                "update; use KalmanFilter, ExtendedKalmanFilter, "
                "UnscentedKalmanFilter or AugmentedStateEKF for a validity input"
            )

        self.dt = dt

        self.u_in_index = self.declare_input_port("u")
        self.y_in_index = self.declare_input_port("y")
        self.valid_in_index = None
        if enable_validity:
            self.valid_in_index = self.declare_input_port("valid")

        self.declare_discrete_state(
            default_value=self.DiscreteStateType(
                x_hat_minus=x_hat_0,
                P_hat_minus=P_hat_0,
                x_hat_plus=x_hat_0,
                P_hat_plus=P_hat_0,
            ),
            as_array=False,
        )

        self.declare_periodic_update(
            self._update,
            period=dt,
            offset=0.0,
        )

        self.is_feedthrough = is_feedthrough
        y_ticket = self.input_ports[self.y_in_index].ticket
        u_ticket = self.input_ports[self.u_in_index].ticket
        prereqs = [DependencyTicket.xd, y_ticket]
        required_inputs = [self.y_in_index]
        if self.valid_in_index is not None:
            required_inputs.append(self.valid_in_index)
            prereqs.append(self.input_ports[self.valid_in_index].ticket)

        if self.is_feedthrough:
            required_inputs.insert(0, self.u_in_index)
            prereqs.insert(0, u_ticket)

        self.declare_output_port(
            self._feedthrough_output_x_hat,
            period=dt,
            offset=0.0,
            default_value=x_hat_0,
            requires_inputs=required_inputs,
            prerequisites_of_calc=prereqs,
        )

        # Held on the x_hat tick, from the same correct step.
        held = dict(
            period=dt,
            offset=0.0,
            requires_inputs=required_inputs,
            prerequisites_of_calc=prereqs,
        )
        self.innovation_output_index = None
        self.innovation_covariance_output_index = None
        self.state_covariance_output_index = None
        if enable_output_innovation:
            self.innovation_output_index = self.declare_output_port(
                self._output_innovation, name="innovation", **held
            )
            self.innovation_covariance_output_index = self.declare_output_port(
                self._output_innovation_covariance,
                name="innovation_covariance",
                **held,
            )
        if enable_output_state_covariance:
            self.state_covariance_output_index = self.declare_output_port(
                self._output_state_covariance,
                name="P_hat",
                default_value=P_hat_0,
                **held,
            )

    def _measurement_update(self, time, x_hat_minus, P_hat_minus, *inputs):
        """
        The correct step and what it is computed from:

            `x_hat_plus, P_hat_plus, innovation, S = update(x_hat_minus,
                                                    P_hat_minus, u[n], y[n], valid[n])`

        where `innovation = y[n] - y_hat[n|n-1]` and `S` is its predicted
        covariance; `valid[n]` is passed when the filter has a validity input.
        A filter implements this or `_correct`; only one that implements this
        has the innovation and covariance outputs and the validity input.
        """
        raise NotImplementedError

    def _correct(self, time, x_hat_minus, P_hat_minus, *inputs):
        """
        Implements the correct step:

            `x_hat_plus, P_hat_plus = correct(x_hat_minus, P_hat_minus, u[n], y[n])`

        where:
            x_hat_minus = x_hat[n|n-1]
            P_hat_minus = P_hat[n|n-1]
            u[n], y[n] = inputs

            x_hat_plus = x_hat[n|n]
            P_hat_plus = P_hat[n|n]

        and returns:
            x_hat_plus, P_hat_plus
        """
        x_hat_plus, P_hat_plus, _, _ = self._measurement_update(
            time, x_hat_minus, P_hat_minus, *inputs
        )
        return x_hat_plus, P_hat_plus

    @abstractmethod
    def _propagate(self, time, x_hat_plus, P_hat_plus, *inputs):
        """
        Implements the propagate step:

            `x_hat_minus, P_hat_minus = propagate(x_hat_plus, P_hat_plus, u[n], y[n])`

        where:
            x_hat_plus = x_hat[n|n]
            P_hat_plus = P_hat[n|n]
            u[n], y[n] = inputs

            x_hat_minus = x_hat[n+1|n] (or x_hat[n|n-1] for the next step)
            P_hat_minus = P_hat[n+1|n] (or P_hat[n|n-1] for the next step)

        and returns:
            x_hat_minus, P_hat_minus
        """
        pass

    def _update(self, time, state, *inputs, **params):
        x_hat_minus = state.discrete_state.x_hat_minus  # n|n-1
        P_hat_minus = state.discrete_state.P_hat_minus  # n|n-1

        # Note: the correction below duplicates computation from _feedthrough_output_x_hat.
        # The two are kept separate because JAX does not provide a mechanism to share
        # intermediate computations across method calls at trace time — both paths are
        # JIT-compiled independently.  If this ever becomes a performance bottleneck,
        # caching via jaxonomy's DependencyTicket machinery could be explored.
        x_hat_plus, P_hat_plus = self._correct(
            time, x_hat_minus, P_hat_minus, *inputs
        )  # n|n

        x_hat_minus, P_hat_minus = self._propagate(
            time, x_hat_plus, P_hat_plus, *inputs
        )  # n+1|n (or n|n-1 for next step)

        return self.DiscreteStateType(
            x_hat_minus=x_hat_minus,
            P_hat_minus=P_hat_minus,
            x_hat_plus=x_hat_plus,
            P_hat_plus=P_hat_plus,
        )

    def _feedthrough_output_x_hat(self, time, state, *inputs, **params):
        x_hat_minus = state.discrete_state.x_hat_minus  # n|n-1
        P_hat_minus = state.discrete_state.P_hat_minus  # n|n-1

        x_hat_plus, P_hat_plus = self._correct(
            time, x_hat_minus, P_hat_minus, *inputs
        )  # n|n

        return x_hat_plus

    def _corrected(self, state, time, *inputs):
        return self._measurement_update(
            time,
            state.discrete_state.x_hat_minus,
            state.discrete_state.P_hat_minus,
            *inputs,
        )

    def _output_innovation(self, time, state, *inputs, **params):
        return self._corrected(state, time, *inputs)[2]

    def _output_innovation_covariance(self, time, state, *inputs, **params):
        return self._corrected(state, time, *inputs)[3]

    def _output_state_covariance(self, time, state, *inputs, **params):
        return self._corrected(state, time, *inputs)[1]
