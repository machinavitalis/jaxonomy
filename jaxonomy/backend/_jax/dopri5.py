# SPDX-License-Identifier: MIT

"""JAX-based Dormand-Prince ODE integration with adaptive stepsize.

Modified from the built-in JAX `odeint` function:
https://github.com/google/jax/blob/main/jax/experimental/ode.py

This version is modified to return a dense interpolant as well as the time points.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
from jax import lax

from jaxonomy.backend.typing import Array
from .ode_solver_impl import ODESolverImpl, ODESolverState, error_step_size_too_small

if TYPE_CHECKING:
    from ...framework.state import StateComponent

__all__ = [
    "Dopri5State",
    "Dopri5Solver",
]


def interp_fit_dopri(y0, y1, k, dt):
    # Fit a polynomial to the results of a Runge-Kutta step.
    dps_c_mid = jnp.array(
        [
            6025192743 / 30085553152 / 2,
            0,
            51252292925 / 65400821598 / 2,
            -2691868925 / 45128329728 / 2,
            187940372067 / 1594534317056 / 2,
            -1776094331 / 19743644256 / 2,
            11237099 / 235043384 / 2,
        ],
        dtype=y0.dtype,
    )
    y_mid = y0 + dt.astype(y0.dtype) * jnp.dot(dps_c_mid, k)
    return jnp.asarray(fit_4th_order_polynomial(y0, y1, y_mid, k[0], k[-1], dt))


def fit_4th_order_polynomial(y0, y1, y_mid, dy0, dy1, dt):
    dt = dt.astype(y0.dtype)
    a = -2.0 * dt * dy0 + 2.0 * dt * dy1 - 8.0 * y0 - 8.0 * y1 + 16.0 * y_mid
    b = 5.0 * dt * dy0 - 3.0 * dt * dy1 + 18.0 * y0 + 14.0 * y1 - 32.0 * y_mid
    c = -4.0 * dt * dy0 + dt * dy1 - 11.0 * y0 - 5.0 * y1 + 16.0 * y_mid
    d = dt * dy0
    e = y0
    return a, b, c, d, e


def runge_kutta_step(func, y0, f0, t0, dt):
    # Dopri5 Butcher tableaux
    alpha = jnp.array([1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0, 0], dtype=dt.dtype)
    beta = jnp.array(
        [
            [1 / 5, 0, 0, 0, 0, 0, 0],
            [3 / 40, 9 / 40, 0, 0, 0, 0, 0],
            [44 / 45, -56 / 15, 32 / 9, 0, 0, 0, 0],
            [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0, 0],
            [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0, 0],
            [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
        ],
        dtype=f0.dtype,
    )
    c_sol = jnp.array(
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0], dtype=f0.dtype
    )
    c_error = jnp.array(
        [
            35 / 384 - 1951 / 21600,
            0,
            500 / 1113 - 22642 / 50085,
            125 / 192 - 451 / 720,
            -2187 / 6784 - -12231 / 42400,
            11 / 84 - 649 / 6300,
            -1.0 / 60.0,
        ],
        dtype=f0.dtype,
    )

    def body_fun(i, k):
        ti = t0 + dt * alpha[i - 1]
        yi = y0 + dt.astype(f0.dtype) * jnp.dot(beta[i - 1, :], k)
        ft = func(yi, ti)
        return k.at[i, :].set(ft)

    k = jnp.zeros((7, f0.shape[0]), f0.dtype).at[0, :].set(f0)
    k = lax.fori_loop(1, 7, body_fun, k)

    y1 = dt.astype(f0.dtype) * jnp.dot(c_sol, k) + y0
    y1_error = dt.astype(f0.dtype) * jnp.dot(c_error, k)
    f1 = k[-1]
    return y1, f1, y1_error, k


@dataclasses.dataclass
class Dopri5State(ODESolverState):
    # `t_return` is the time value to return in time series.  Will be inf when
    # the end time is reached.  Otherwise it should match `t`.
    t_return: float = None
    interp_coeff: Array = None  # Current dense interpolation coefficients
    n_acc: int = 0  # Number of accepted steps
    n_rej: int = 0  # Number of rejected steps
    accepted: bool = False  # Whether the most recent attempted step was accepted
    unravel: Callable = None  # Unravel the flattened vector to the original pytree
    # Most recent finite (y, t) of the run, kept so a run that goes non-finite
    # can be diagnosed at the last state where it was still finite. ``None``
    # when tracking is off (the reverse-mode adjoint path).
    y_finite: Array = None
    t_finite: float = None
    # Set when no step could meet the tolerances above the spacing of
    # floating-point numbers at ``t``, or when the accepted steps stopped
    # making progress (see ``Dopri5Solver.step``). The simulator stops there;
    # the state is set to NaN, as BDF's bailout does, and the last accepted
    # one is kept in ``y_finite``.
    failed: bool = False
    t_window: float = None  # Time at the start of the current progress window
    n_window: int = 0  # Accepted steps at the start of that window
    # Index of the state whose error estimate was largest relative to its
    # tolerance on the last accepted step (kept only when the solver's
    # ``track_limit`` is set, for a step-size profile), and whether that step
    # was accepted at ``min_step_size`` with its error above tolerance (kept
    # only with a minimum step size). ``None`` otherwise, so the step loop
    # does not carry them.
    limit: int = None
    forced: bool = None
    # ``StepStats`` record of the run's steps for the early-stop report;
    # ``None`` when tracking is off (the reverse-mode adjoint).
    steps: object = None

    def __post_init__(self):
        if self.t_return is None:
            self.t_return = self.t
        if self.interp_coeff is None:
            self.interp_coeff = jnp.array([self.y] * 5)
        if self.t_prev is None:
            self.t_prev = self.t
        if self.t_window is None:
            self.t_window = self.t

    # Inherits docstring from `ODESolverState`
    def eval_interpolant(self, t_eval: float) -> Array:
        if self.unravel is None:
            raise ValueError("Unravel function not set: cannot evaluate interpolant.")
        t, last_t = self.t, self.t_prev
        relative_time = (t_eval - last_t) / (t - last_t)
        return self.unravel(jnp.polyval(self.interp_coeff, relative_time))

    # Inherits docstring from `ODESolverState`
    @property
    def unraveled_state(self) -> StateComponent:
        return self.unravel(self.y)

    def ravel(self, x: StateComponent) -> Array:
        return jnp.concatenate([jnp.ravel(e) for e in jax.tree_util.tree_leaves(x)])

    # Inherits docstring from `ODESolverState`
    def update(
        self, error_ratio, next_y, next_f, next_t, dt, new_interp_coeff
    ) -> Dopri5State:
        """Conditionally update the state depending on the error ratio."""
        new = [
            next_y,
            next_t,
            next_f,
            dt,
            self.t,
            next_t,
            new_interp_coeff,
            self.n_acc + 1,
            self.n_rej,
            True,
        ]
        old = [
            self.y,
            self.t,
            self.f,
            dt,
            self.t_prev,
            self.t,
            self.interp_coeff,
            self.n_acc,
            self.n_rej + 1,
            False,
        ]
        return Dopri5State(
            *jax.tree.map(partial(jnp.where, (error_ratio <= 1.0)), new, old),
            self.unravel,
            y_finite=self.y_finite,
            t_finite=self.t_finite,
            failed=self.failed,
            t_window=self.t_window,
            n_window=self.n_window,
            limit=self.limit,
            forced=self.forced,
            steps=self.steps,
        )

    @property
    def step_variables(self):
        return self.y, self.f, self.t, self.dt

    @property
    def return_variables(self):
        return self.t_return, self.y, self.interp_coeff

    def tree_flatten(self):
        children = (
            self.y,
            self.t,
            self.f,
            self.dt,
            self.t_prev,
            self.t_return,
            self.interp_coeff,
            self.n_acc,
            self.n_rej,
            self.accepted,
            self.y_finite,
            self.t_finite,
            self.failed,
            self.t_window,
            self.n_window,
            self.limit,
            self.forced,
            self.steps,
        )
        aux_data = (self.unravel,)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (unravel,) = aux_data
        return cls(*children[:-8], unravel, *children[-8:])


jax.tree_util.register_pytree_node(
    Dopri5State,
    lambda state: state.tree_flatten(),
    Dopri5State.tree_unflatten,
)


class Dopri5Solver(ODESolverImpl):
    """JAX-based Dormand-Prince (4)5 ODE integration with adaptive stepsize.

    Modified from the built-in JAX `odeint` function:
    https://github.com/google/jax/blob/main/jax/experimental/ode.py

    This version is modified to return a dense interpolant as well as the time points.
    It is also modified to work with `SystemBase` and `ContextBase` objects instead of
    raw arrays and functions.
    """

    def _initialize_state(self, func, t0, xc0, _mass, unravel, *args, dt=None):
        # Initialize the solver state.
        order = 4
        f0 = func(xc0, t0, *args)
        if dt is None:
            dt = self.initial_step_size(func, xc0, t0, order, f0, *args)
        # T-038a-followup-integrator-f32: pin ``t0`` to a strong JAX f64 dtype
        # so the ``while_loop`` carry stays type-stable when the state dtype
        # (and therefore ``dt``) is f32.  A weak-typed Python float ``t0``
        # would otherwise let ``t + dt`` produce strong f32 in the body
        # (weak f64 + strong f32 → f32), causing a carry mismatch with the
        # weak-f64 ``t``/``t_prev``/``t_return`` slots on the next iteration.
        # Promoting at the entry boundary keeps the f64 default path
        # numerically identical (still f64 throughout) — only the weak→strong
        # bit changes.
        t0 = jnp.asarray(t0, dtype=xc0.dtype)
        return Dopri5State(
            xc0, t0, f0, dt, unravel=unravel,
            limit=(
                jnp.full((), -1, dtype=int)
                if getattr(self, "track_limit", False) else None
            ),
            forced=jnp.zeros((), dtype=bool) if self.hmin > 0.0 else None,
        )

    def mean_error_ratio(self, error_estimate, y0, y1):
        err_tol = self.atol + self.rtol * jnp.maximum(jnp.abs(y0), jnp.abs(y1))
        err_ratio = error_estimate / err_tol.astype(error_estimate.dtype)
        return jnp.sqrt(jnp.mean(err_ratio**2))

    def optimal_step_size(
        self,
        last_step,
        mean_error_ratio,
        safety=0.9,
        ifactor=10.0,
        dfactor=0.2,
        order=5.0,
    ):
        """Compute optimal Runge-Kutta stepsize."""
        dfactor = jnp.where(mean_error_ratio < 1, 1.0, dfactor)

        factor = jnp.minimum(
            ifactor, jnp.maximum(mean_error_ratio ** (-1.0 / order) * safety, dfactor)
        )
        next_step = jnp.where(
            mean_error_ratio == 0, last_step * ifactor, last_step * factor
        )
        return jnp.clip(next_step, min=self.hmin, max=self.hmax)

    def attempt_rk_step(self, func, boundary_time, solver_state):
        y, f, t, dt = solver_state.step_variables
        dt_dtype = dt.dtype
        # T-038a-followup-integrator-f32: keep ``dt`` in its declared dtype so
        # the ``while_loop`` carry stays type-stable.  ``boundary_time - t`` is
        # in the time dtype (typically f64) which would otherwise promote a
        # f32 ``dt`` to f64 here.
        dt = jnp.clip(
            dt, min=self.hmin, max=(boundary_time - t).astype(dt_dtype)
        )
        next_y, next_f, next_y_error, k = runge_kutta_step(func, y, f, t, dt)
        next_t = t + dt
        error_ratio = self.mean_error_ratio(next_y_error, y, next_y)
        new_interp_coeff = interp_fit_dopri(y, next_y, k, dt)
        # Preserve dt's dtype across step-size control (defensive: matches the
        # carry slot dtype even if internal promotion lifts the intermediate).
        next_dt = self.optimal_step_size(dt, error_ratio).astype(dt_dtype)
        error_step_size_too_small(t, next_dt, boundary_time, self.enable_autodiff)
        # If the optimal next step size is at or below hmin the step size controller
        # can no longer reduce dt — the while_loop condition (~accepted) would never
        # become True, hanging forever.  Force-accept the current (inaccurate) step
        # so the loop terminates.  The error callback above has already notified the
        # caller; the resulting inaccuracy is intentional and documented.
        at_step_floor = (self.hmin > 0.0) & (next_dt <= self.hmin)
        # Two further termination guards (T-005/T-008 — the ``~accepted`` loop
        # only exits when a step is accepted):
        # - NaN error ratio (a NaN/Inf state or RHS, e.g. a NaN parameter):
        #   ``ratio <= 1`` is False forever and the controller propagates the
        #   NaN into ``next_dt``, so even the hmin floor above never fires.
        #   Force-accept so the non-finite state propagates to the caller and
        #   the simulation terminates (fixed-step rk4 semantics).  An *Inf*
        #   ratio is deliberately NOT force-accepted — shrinking dt and
        #   retrying can recover from an overflowed error estimate.
        # - Step-size underflow with the default hmin == 0: a diverging RHS
        #   shrinks ``next_dt`` geometrically without ever being accepted.
        #   Once dt falls below the smallest increment representable at the
        #   current time scale (~eps·max(|t|, |tf|)), no accuracy is
        #   achievable; force-accept the inaccurate step — the resulting
        #   blown-up state then terminates via the NaN guard on the next
        #   attempt.
        nan_error = jnp.isnan(error_ratio)
        dt_floor = jnp.finfo(dt_dtype).eps * jnp.maximum(
            jnp.abs(t), jnp.abs(boundary_time)
        ).astype(dt_dtype)
        dt_underflow = next_dt <= dt_floor
        force_accept = at_step_floor | nan_error | dt_underflow
        forced_accept_ratio = jnp.where(force_accept, 0.0, error_ratio)
        # The first non-finite step is accepted where it was taken, so the
        # recording shows when the run failed; the next one, whose step size
        # is NaN, jumps to the boundary as BDF's bailout does, so time stays
        # finite: a NaN ``t`` would poison every later periodic update.
        next_t = jnp.where(
            ~jnp.isfinite(next_t),
            jnp.asarray(boundary_time, dtype=next_t.dtype),
            next_t,
        )
        stepped = solver_state.update(
            forced_accept_ratio, next_y, next_f, next_t, next_dt, new_interp_coeff
        )
        # Both static opt-ins, so the default step computes neither.
        accepted = forced_accept_ratio <= 1.0
        if self.hmin > 0.0:
            forced = at_step_floor & ~nan_error & (error_ratio > 1.0)
            stepped = dataclasses.replace(
                stepped, forced=jnp.where(accepted, forced, solver_state.forced)
            )
        if getattr(self, "track_limit", False):
            err_tol = self.atol + self.rtol * jnp.maximum(jnp.abs(y), jnp.abs(next_y))
            limit = jnp.argmax(jnp.abs(next_y_error) / err_tol).astype(solver_state.limit.dtype)
            stepped = dataclasses.replace(
                stepped, limit=jnp.where(accepted, limit, solver_state.limit)
            )
        if self.enable_autodiff:
            # The adjoint's own step loop does not watch ``failed``, so it
            # keeps the force-accept above as its only termination guard.
            return stepped
        # A rejected step whose successor would fall below the floor cannot
        # meet the tolerances at any representable step size: stop here, as
        # SciPy's solve_ivp does ("required step size is less than spacing
        # between numbers"), instead of force-accepting steps of ~eps*t that
        # may never reach the boundary.
        collapsed = dt_underflow & ~at_step_floor & ~nan_error & (error_ratio > 1.0)
        # A collapsed step is a rejected one, so ``stepped`` holds the previous
        # state but for these scalars; ``step`` sets the state to NaN once the
        # attempts end. Selecting only these, not the whole solver state, keeps
        # an attempt's cost independent of the record and of the state's size.
        return dataclasses.replace(
            stepped,
            dt=jnp.where(collapsed, solver_state.dt, stepped.dt),
            n_rej=jnp.where(collapsed, solver_state.n_rej, stepped.n_rej),
            accepted=stepped.accepted | collapsed,
            failed=jnp.asarray(stepped.failed, dtype=bool) | collapsed,
        )

    # Accepted steps can meet the tolerances and still make no progress: next
    # to a singularity the solution may chatter across it with steps far above
    # the floating-point floor (x' = -1/x near x = 0 accepts steps of ~1e-13 s
    # forever). Every STALL_WINDOW accepted steps, the solver stops if the
    # window advanced time by less than STALL_FRACTION of what was left to the
    # boundary, i.e. if finishing would take more than ~1e10 steps at this
    # rate. Like the minor-step limits of other solvers (``maxiters`` in Julia's
    # DifferentialEquations, ``max_steps`` in Diffrax), but scale-free, so a
    # long run that is merely slow is never stopped.
    STALL_WINDOW = 10_000
    STALL_FRACTION = 1e-6

    # Inherits docstring from `ODESolverBase`
    def step(self, func, boundary_time, solver_state):
        new = lax.while_loop(
            lambda carry: ~carry.accepted,
            partial(self.attempt_rk_step, func, boundary_time),
            dataclasses.replace(solver_state, accepted=False),
        )
        if self.enable_autodiff or not self.progress_in_step:
            return new
        failed = jnp.asarray(new.failed, dtype=bool)
        check = (new.n_acc > 0) & (new.n_acc % self.STALL_WINDOW == 0) & ~failed
        return self._progress(new, boundary_time, check)

    def check_progress(self, state, boundary_time):
        """The stall check above, once per window of steps when the simulator
        runs its step loop a window at a time (``progress_in_step`` off): it
        falls on the first window that ends STALL_WINDOW or more accepted
        steps after the last check."""
        failed = jnp.asarray(state.failed, dtype=bool)
        n_window = jnp.asarray(state.n_window, dtype=jnp.result_type(state.n_acc))
        check = (state.n_acc - n_window >= self.STALL_WINDOW) & ~failed
        state = self._progress(state, boundary_time, check)
        return dataclasses.replace(
            state, n_window=jnp.where(check, state.n_acc, n_window)
        )

    def _progress(self, state, boundary_time, check):
        failed = jnp.asarray(state.failed, dtype=bool)
        t_window = jnp.asarray(state.t_window, dtype=jnp.result_type(state.t))
        stalled = check & (
            state.t - t_window < self.STALL_FRACTION * (boundary_time - t_window)
        )
        # A step that collapsed (``attempt_rk_step``) or stalled stops the run
        # with its state set to NaN (a failed state is NaN already).
        return dataclasses.replace(
            state,
            y=jnp.where(failed | stalled, jnp.full_like(state.y, jnp.nan), state.y),
            t_window=jnp.where(check, state.t, t_window),
            failed=failed | stalled,
        )

    # A step's dense interpolant keeps the state it started from as its
    # constant term (``interp_fit_dopri``), and ``t_prev`` its time.
    defers_last_finite = True

    # A step's first stage is the derivative the last one ended with (first
    # same as last), so the simulator takes it again after a discrete update.
    reuses_last_derivative = True

    def last_finite(self, state, entered_finite):
        ok = jnp.all(jnp.isfinite(state.y)) & jnp.isfinite(state.t)
        moved = ~ok & entered_finite
        t_dtype = jnp.result_type(state.t_finite)
        return dataclasses.replace(
            state,
            y_finite=jnp.where(
                ok, state.y,
                jnp.where(moved, state.interp_coeff[-1], state.y_finite),
            ),
            t_finite=jnp.where(
                ok, state.t, jnp.where(moved, state.t_prev, state.t_finite)
            ).astype(t_dtype),
        )
