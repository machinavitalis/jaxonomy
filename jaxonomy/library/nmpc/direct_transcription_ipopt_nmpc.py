# SPDX-License-Identifier: MIT

"""
Implementation of nonlinear MPC with direct transcription and IPOPT as the NLP solver.
"""

import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .base import NonlinearMPCIpopt, NMPCProblemStructure

from ..utils import make_ode_rhs
from ..utils import rk4_major_step_constant_u


class DirectTranscriptionNMPC(NonlinearMPCIpopt):
    """
    Implementation of nonlinear MPC with direct transcription and IPOPT as the NLP
    solver.

    Input ports:
        (0) x_0 : current state vector.
        (1) x_ref : reference state trajectory for the nonlinear MPC.
        (2) u_ref : reference input trajectory for the nonlinear MPC.

    Output ports:
        (1) u_opt : the optimal control input to be applied at the current time step
                    as determined by the nonlinear MPC.

    Parameters:
        plant: LeafSystem or Diagram
            The plant to be controlled.

        Q: Array
            State weighting matrix in the cost function.

        QN: Array
            Terminal state weighting matrix in the cost function.

        R: Array
            Control input weighting matrix in the cost function.

        N: int
            The prediction horizon, an integer specifying the number of steps to
            predict. Note: prediction and control horizons are identical for now.

        nh: int
            Number of minor steps to take within an RK4 major step.

        dt: float:
            Major time step, a scalar indicating the increment in time for each step in
            the prediction and control horizons.

        lb_x: Array
            Lower bound on the state vector.

        ub_x: Array
            Upper bound on the state vector.

        lb_u: Array
            Lower bound on the control input vector.

        ub_u: Array
            Upper bound on the control input vector.

        x_optvars_0: Array
            Initial guess for the state vector optimization variables in the NLP,
            shape ``(N + 1, nx)``. Defaults to zeros.

        u_optvars_0: Array
            Initial guess for the control vector optimization variables in the NLP,
            shape ``(N, nu)``. Defaults to zeros.

        warm_start: bool
            If True, each solve after the first starts from the previous solution
            advanced one step (its last point repeated) instead of from the
            initial guesses.

    Notes:
        ``lb_x``/``ub_x`` bound the predicted states ``x_1 ... x_N``. The first
        node is pinned to the measured state and left unbounded, so a plant that
        drifts slightly past a bound between samples still gets a solution.
    """

    def __init__(
        self,
        plant,
        Q,
        QN,
        R,
        N,
        nh,
        dt,
        lb_x=None,
        ub_x=None,
        lb_u=None,
        ub_u=None,
        x_optvars_0=None,
        u_optvars_0=None,
        name=None,
        warm_start=False,
    ):
        self.plant = plant

        self.Q = Q
        self.QN = QN
        self.R = R

        self.N = N
        self.nh = nh
        self.dt = dt

        self.lb_x = lb_x
        self.ub_x = ub_x
        self.lb_u = lb_u
        self.ub_u = ub_u

        self.nx = Q.shape[0]
        self.nu = R.shape[0]

        if lb_x is None:
            self.lb_x = -1e20 * jnp.ones(self.nx)

        if ub_x is None:
            self.ub_x = 1e20 * jnp.ones(self.nx)

        if lb_u is None:
            self.lb_u = -1e20 * jnp.ones(self.nu)

        if ub_u is None:
            self.ub_u = 1e20 * jnp.ones(self.nu)

        self.x_optvars_0 = x_optvars_0
        self.u_optvars_0 = u_optvars_0
        guesses = []
        for label, guess, shape in (
            ("u_optvars_0", u_optvars_0, (N, self.nu)),
            ("x_optvars_0", x_optvars_0, (N + 1, self.nx)),
        ):
            if guess is not None and np.size(guess) != np.prod(shape):
                warnings.warn(
                    f"DirectTranscriptionNMPC {name!r}: {label} has shape "
                    f"{np.shape(guess)}, expected {shape}; starting from zeros "
                    "instead.",
                    stacklevel=2,
                )
                guess = None
            guesses.append(np.zeros(shape) if guess is None else guess)
        self._optvars_guess = np.hstack([np.ravel(g) for g in guesses]).astype(float)

        self.ode_rhs = make_ode_rhs(plant, self.nu)

        nlp_structure_ipopt = NMPCProblemStructure(
            self.num_optvars,
            self._objective,
            self._constraints,
        )

        super().__init__(
            dt,
            self.nu,
            self.num_optvars,
            nlp_structure_ipopt,
            name=name,
            warm_start=warm_start,
        )

    @property
    def num_optvars(self):
        return (self.N + 1) * self.nx + self.N * self.nu

    @property
    def num_constraints(self):
        return (self.N + 1) * self.nx

    @property
    def bounds_optvars(self):
        # x_0 is pinned to the measured state by the first constraint. Bounding
        # it too makes the NLP infeasible whenever the plant sits even slightly
        # outside lb_x/ub_x (prediction-model error alone gets it there).
        free = 1e20 * jnp.ones(self.nx)
        lb = jnp.hstack(
            [jnp.tile(self.lb_u, self.N), -free, jnp.tile(self.lb_x, self.N)]
        )
        ub = jnp.hstack(
            [jnp.tile(self.ub_u, self.N), free, jnp.tile(self.ub_x, self.N)]
        )
        return (lb, ub)

    def _initial_guess(self):
        return self._optvars_guess

    def _shift_solution(self, optvars_sol):
        nu_N = self.nu * self.N
        u = np.reshape(optvars_sol[:nu_N], (self.N, self.nu))
        x = np.reshape(optvars_sol[nu_N:], (self.N + 1, self.nx))
        u = np.vstack([u[1:], u[-1:]])
        x = np.vstack([x[1:], x[-1:]])
        return np.hstack([u.ravel(), x.ravel()])

    @property
    def bounds_constraints(self):
        c_lb = jnp.zeros(self.num_constraints)
        c_ub = jnp.zeros(self.num_constraints)
        return (c_lb, c_ub)

    @partial(jax.jit, static_argnames=("self",))
    def _objective(self, optvars, t0, x0, x_ref, u_ref):
        u_and_x_flat = optvars

        u = u_and_x_flat[: self.nu * self.N].reshape((self.N, self.nu))
        x = u_and_x_flat[self.nu * self.N :].reshape((self.N + 1, self.nx))

        xdiff = x - x_ref
        udiff = u - u_ref

        # compute sum of quadratic products for x_0 to x_{N-1}
        A = jnp.dot(xdiff[:-1], self.Q)
        qp_x_sum = jnp.sum(xdiff[:-1] * A, axis=None)

        # Compute quadratic product for the x_N
        xN = xdiff[-1]
        qp_x_N = jnp.dot(xN, jnp.dot(self.QN, xN))

        # compute sum of quadratic products for u_0 to u_{N-1}
        B = jnp.dot(udiff, self.R)
        qp_u_sum = jnp.sum(udiff * B, axis=None)

        # Sum the quadratic products
        total_sum = qp_x_sum + qp_x_N + qp_u_sum
        return total_sum

    @partial(jax.jit, static_argnames=("self",))
    def _constraints(self, optvars, t0, x0, x_ref, u_ref):
        u_and_x_flat = optvars
        u = u_and_x_flat[: self.nu * self.N].reshape((self.N, self.nu))
        x = u_and_x_flat[self.nu * self.N :].reshape((self.N + 1, self.nx))

        x_sim = jnp.zeros((self.N, x0.size))

        def _update_function(idx, x_sim_l):
            t_major_start = t0 + self.dt * idx
            x_current = x[idx]
            u_current = u[idx]
            x_next = rk4_major_step_constant_u(
                t_major_start,
                x_current,
                u_current,
                self.dt,
                self.nh,
                self.ode_rhs,
            )
            return x_sim_l.at[idx].set(x_next)

        x_sim = jax.lax.fori_loop(0, self.N, _update_function, x_sim)  # x1, x2, ..., xN

        c0 = x0 - x[0]
        c_others = x[1:] - x_sim

        c_all = jnp.hstack([c0.ravel(), c_others.ravel()])

        return c_all
