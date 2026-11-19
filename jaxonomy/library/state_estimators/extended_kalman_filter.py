# SPDX-License-Identifier: MIT

"""Implements Extended Kalman Filter LeafSystem"""

import jax
import jax.numpy as jnp

from jaxonomy.framework.parameter import with_resolved_parameters

from ...framework import parameters
from .utils import (
    noise_as_functions,
    prepare_continuous_plant_for_nonlinear_kalman_filter,
    record_plant_form,
)

from .kalman_filter_base import KalmanFilterBase, leave_out_invalid


class ExtendedKalmanFilter(KalmanFilterBase):
    """
    Extended Kalman Filter (EKF) for the following system:

        ```
        x[n+1] = f(x[n], u[n]) + G(t[n]) w[n]
        y[n]   = g(x[n], u[n]) + v[n]

        E(w[n]) = E(v[n]) = 0
        E(w[n]w'[n]) = Q(t[n], x[n], u[n])
        E(v[n]v'[n] = R(t[n])
        E(w[n]v'[n] = N(t[n]) = 0
        ```

    `f` and `g` are discrete-time functions of state `x[n]` and control `u[n]`,
    while R` and `G` are discrete-time functions of time `t[n]`. `Q` is a discrete-time
    function of `t[n], x[n], u[n]`. This last aspect is included for zero-order-hold
    discretization of a continuous-time system

    Input ports:
        (0) u[n] : control vector at timestep n
        (1) y[n] : measurement vector at timestep n
        (2) valid[n] : see `enable_validity`

    Output ports:
        (0) x_hat[n] : state vector estimate at timestep n
        (1) innovation[n], (2) innovation_covariance[n] and (3) P_hat[n]: see
            `enable_output_innovation` and `enable_output_state_covariance`.

    Parameters:
        dt: float
            Time step of the discrete-time system
        forward: Callable
            A function with signature f(x[n], u[n]) -> x[n+1] that represents `f` in
            the above equations.
        observation: Callable
            A function with signature g(x[n], u[n]) -> y[n] that represents `g` in
            the above equations.
        G_func: Callable
            A function with signature G(t[n]) -> G[n] that represents `G` in
            the above equations.
        Q_func: Callable
            A function with signature Q(t[n], x[n], u[n]) -> Q[n] that represents `Q`
            in the above equations.
        R_func: Callable
            A function with signature R(t[n]) -> R[n] that represents `R` in
            the above equations.
        x_hat_0: ndarray
            Initial state estimate
        P_hat_0: ndarray
            Initial state covariance matrix estimate
        enable_output_innovation: bool
            Add the outputs `innovation`, `y[n] - g(x_hat[n|n-1], u[n])`, and
            `innovation_covariance`, `S[n] = C P_hat[n|n-1] C' + R(t[n])` with
            `C` the Jacobian of `g`. Default False.
        enable_output_state_covariance: bool
            Add the output `P_hat`, the covariance `P_hat[n|n]` of `x_hat[n]`.
            Default False.
        enable_validity: bool
            Add the input `valid`, one flag per measurement channel: a channel
            whose flag is False or whose measurement is NaN is left out of that
            step's correction, exactly as if its row of the observation model
            and of `R` were removed, and its innovation is NaN. Default False.
    """

    @parameters(
        static=[
            "dt",
            "forward",
            "observation",
            "G_func",
            "Q_func",
            "R_func",
            "x_hat_0",
            "P_hat_0",
        ],
    )
    def __init__(
        self,
        dt,
        forward,
        observation,
        G_func,
        Q_func,
        R_func,
        x_hat_0,
        P_hat_0,
        is_feedthrough=True,  # TODO: determine automatically?
        name=None,
        enable_output_innovation=False,
        enable_output_state_covariance=False,
        enable_validity=False,
        **kwargs,
    ):
        super().__init__(
            dt,
            x_hat_0,
            P_hat_0,
            is_feedthrough,
            name,
            enable_output_innovation=enable_output_innovation,
            enable_output_state_covariance=enable_output_state_covariance,
            enable_validity=enable_validity,
            **kwargs,
        )
        # set by for_continuous_plant when the filter has a document form
        self.plant_diagram = None
        self.plant_arguments = None

    def initialize(
        self,
        dt,
        forward,
        observation,
        G_func,
        Q_func,
        R_func,
        x_hat_0,
        P_hat_0,
    ):
        self.G_func = G_func
        self.Q_func = Q_func
        self.R_func = R_func

        self.nx = x_hat_0.size
        self.ny = self.R_func(0.0).shape[0]

        self.forward = forward
        self.observation = observation

        self.jac_forward = jax.jacfwd(forward)
        self.jac_observation = jax.jacfwd(observation)

        self.eye_x = jnp.eye(self.nx)

    _reports_innovation = True

    def _measurement_update(self, time, x_hat_minus, P_hat_minus, u, y, valid=None):
        y = jnp.atleast_1d(y)

        C = self.jac_observation(x_hat_minus, u).reshape((self.ny, self.nx))

        R = self.R_func(time)

        # Kalman gain via a linear solve instead of an explicit inverse of the
        # innovation covariance S — more numerically stable (matches the base
        # KalmanFilter._correct idiom). K = P Cᵀ S⁻¹ solves K S = P Cᵀ.
        S = C @ P_hat_minus @ C.T + R
        PCt = P_hat_minus @ C.T
        innovation = y - self.observation(x_hat_minus, u)
        S_gain, residual = S, innovation
        if valid is not None:
            valid, residual, S_gain, PCt = leave_out_invalid(
                valid, y, innovation, S, PCt
            )
        K = jnp.linalg.solve(S_gain.T, PCt.T).T

        x_hat_plus = x_hat_minus + jnp.dot(K, residual)  # n|n

        P_hat_plus = jnp.matmul(self.eye_x - jnp.matmul(K, C), P_hat_minus)  # n|n

        if valid is not None:
            innovation = jnp.where(valid, innovation, jnp.nan)
        return x_hat_plus, P_hat_plus, innovation, S

    def _propagate(self, time, x_hat_plus, P_hat_plus, *inputs):
        # Predict -- x_hat_plus of current step is propagated to be the
        # x_hat_minus of the next step
        # k+1|k in current step is n|n-1 for next step

        u = jnp.atleast_1d(inputs[0])

        A = self.jac_forward(x_hat_plus, u).reshape((self.nx, self.nx))

        G = self.G_func(time)
        Q = self.Q_func(time, x_hat_plus, u)
        GQGT = G @ Q @ G.T

        x_hat_minus = self.forward(x_hat_plus, u)  # n+1|n
        P_hat_minus = A @ P_hat_plus @ A.T + GQGT  # n+1|n

        return x_hat_minus, P_hat_minus

    #######################################
    # Make filter for a continuous plant  #
    #######################################

    @staticmethod
    @with_resolved_parameters
    def for_continuous_plant(
        plant,
        dt,
        G_func,
        Q_func,
        R_func,
        x_hat_0,
        P_hat_0,
        discretization_method="euler",
        discretized_noise=False,
        name=None,
        ui_id=None,
        **kwargs,
    ):
        """
        Extended Kalman Filter system for a continuous-time plant.

        The input plant contains the deterministic forms of the forward and observation
        operators:

        ```
            dx/dt = f(x,u)
            y = g(x,u)
        ```

        Note: (i) Only plants with one vector-valued input and one vector-valued output
        are currently supported. Furthermore, the plant LeafSystem/Diagram should have
        only one vector-valued integrator; (ii) the user may pass a plant with
        disturbances (not recommended) as the input plant. In this case, the forward
        and observation evaluations will be corrupted by noise.

        A plant with disturbances of the following form is then considered:

        ```
            dx/dt = f(x,u) + G(t) w         -- (C1)
            y = g(x,u) +  v                 -- (C2)
        ```

        where:

            `w` represents the process noise,
            `v` represents the measurement noise,

        and

        ```
            E(w) = E(v) = 0
            E(ww') = Q(t)
            E(vv') = R(t)
            E(wv') = N(t) = 0
        ```

        This plant is discretized to obtain the following form:

        ```
            x[n+1] = fd(x[n], u[n]) + Gd w[n]  -- (D1)
            y[n]   = gd(x[n], u[n]) + v[n]     -- (D2)

            E(w[n]) = E(v[n]) = 0
            E(w[n]w'[n]) = Qd
            E(v[n]v'[n] = Rd
            E(w[n]v'[n] = Nd = 0
        ```

        The above discretization is performed either via the `euler` or the `zoh`
        method, and an Extended Kalman Filter estimator for the system of equations
        (D1) and (D2) is returned.

        Note: If `discretized_noise` is True, then it is assumed that the user is
        directly providing Gd, Qd and Rd. If False, then Qd and Rd are computed from
        continuous-time Q, R, and G, and Gd is set to an Identity matrix.

        The returned system will have:

        Input ports:
            (0) u[n] : control vector at timestep n
            (1) y[n] : measurement vector at timestep n

        Output ports:
            (1) x_hat[n] : state vector estimate at timestep n

        Parameters:
            plant : a `Plant` object which can be a LeafSystem or a Diagram.
            dt: float
                Time step for the discretization.
            G_func: Callable or ndarray
                A function with signature G(t) -> G that represents `G` in
                the continuous-time equations (C1) and (C2), or the array
                `G` at every time.
            Q_func: Callable or ndarray
                A function with signature Q(t) -> Q that represents `Q` in
                the continuous-time equations (C1) and (C2), or the array
                `Q` at every time.
            R_func: Callable or ndarray
                A function with signature R(t) -> R that represents `R` in
                the continuous-time equations (C1) and (C2), or the array
                `R` at every time.
            x_hat_0: ndarray
                Initial state estimate
            P_hat_0: ndarray
                Initial state covariance matrix estimate. If `None`, an Identity
                matrix is assumed.
            discretization_method: str ("euler" or "zoh")
                Method to discretize the continuous-time plant. Default is "euler".
            discretized_noise: bool
                Whether the user is directly providing Gd, Qd and Rd. Default is False.
                If True, `G_func`, `Q_func`, and `R_func` provide Gd(t), Qd(t), and
                Rd(t), respectively.
            **kwargs:
                Further options of the filter (`enable_output_innovation`,
                `enable_output_state_covariance`, `enable_validity`).

        A filter built on a `Diagram` plant with `G_func`, `Q_func` and `R_func`
        given as arrays has a model document form: the plant is written as a
        sub-diagram of the filter node and the arguments as literals
        (`plant_diagram`, `plant_arguments`).
        """

        arguments = dict(
            dt=dt,
            G=G_func,
            Q=Q_func,
            R=R_func,
            x_hat_0=x_hat_0,
            P_hat_0=P_hat_0,
            discretization_method=discretization_method,
            discretized_noise=discretized_noise,
        )
        G_func, Q_func, R_func, constant_noise = noise_as_functions(
            G_func, Q_func, R_func
        )

        (
            forward,
            observation,
            Gd_func,
            Qd_func,
            Rd_func,
        ) = prepare_continuous_plant_for_nonlinear_kalman_filter(
            plant,
            dt,
            G_func,
            Q_func,
            R_func,
            x_hat_0,
            discretization_method,
            discretized_noise,
        )

        nx = x_hat_0.size
        if P_hat_0 is None:
            P_hat_0 = jnp.eye(nx)

        # TODO: If Gd_func is None, compute Gd automatically with u = u + w

        ekf = ExtendedKalmanFilter(
            dt,
            forward,
            observation,
            Gd_func,
            Qd_func,
            Rd_func,
            x_hat_0,
            P_hat_0,
            name=name,
            ui_id=ui_id,
            **kwargs,
        )
        record_plant_form(ekf, plant, constant_noise, arguments, kwargs)

        return ekf

    ###################################################################################
    # Make filter from direct specification of forward/observaton operators and noise #
    ###################################################################################

    @staticmethod
    @with_resolved_parameters
    def from_operators(
        dt,
        forward,
        observation,
        G_func,
        Q_func,
        R_func,
        x_hat_0,
        P_hat_0,
        name=None,
        ui_id=None,
        **kwargs,
    ):
        """
        Extended Kalman Filter (UKF) for the following system:

        ```
            x[n+1] = f(x[n], u[n]) + G(t[n]) w[n]
            y[n]   = g(x[n], u[n]) + v[n]

            E(w[n]) = E(v[n]) = 0
            E(w[n]w'[n]) = Q(t[n], x[n], u[n])
            E(v[n]v'[n] = R(t[n])
            E(w[n]v'[n] = N(t[n]) = 0
        ```

        `f` and `g` are discrete-time functions of state `x[n]` and control `u[n]`,
        while `Q` and `R` and `G` are discrete-time functions of time `t[n]`.

        Input ports:
            (0) u[n] : control vector at timestep n
            (1) y[n] : measurement vector at timestep n

        Output ports:
            (1) x_hat[n] : state vector estimate at timestep n

        Parameters:
            dt: float
                Time step of the discrete-time system
            forward: Callable
                A function with signature f(x[n], u[n]) -> x[n+1] that represents `f`
                in the above equations.
            observation: Callable
                A function with signature g(x[n], u[n]) -> y[n] that represents `g` in
                the above equations.
            G_func: Callable
                A function with signature G(t[n]) -> G[n] that represents `G` in
                the above equations.
            Q_func: Callable
                A function with signature Q(t[n]) -> Q[n] that represents
                `Q` in the above equations.
            R_func: Callable
                A function with signature R(t[n]) -> R[n] that represents `R` in
                the above equations.
            x_hat_0: ndarray
                Initial state estimate
            P_hat_0: ndarray
                Initial state covariance matrix estimate
            **kwargs:
                Further options of the filter (`enable_output_innovation`,
                `enable_output_state_covariance`, `enable_validity`).
        """

        def Q_func_aug(t, x_k, u_k):
            return Q_func(t)

        ekf = ExtendedKalmanFilter(
            dt,
            forward,
            observation,
            G_func,
            Q_func_aug,
            R_func,
            x_hat_0,
            P_hat_0,
            name=name,
            ui_id=ui_id,
            **kwargs,
        )

        return ekf

        return ekf
