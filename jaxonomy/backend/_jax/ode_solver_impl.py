# SPDX-License-Identifier: MIT

from __future__ import annotations
import dataclasses
from typing import TYPE_CHECKING, Any, NamedTuple
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax._src.numpy.util import promote_dtypes_inexact
from jax.flatten_util import ravel_pytree
from .rk4 import ravel_first_arg

from ..ode_solver import ODESolverBase, ODESolverState

from jaxonomy.lazy_loader import LazyLoader, LazyModuleAccessor


if TYPE_CHECKING:
    import equinox as eqx
    from scipy.linalg import block_diag

    from ...framework import ContextBase
else:
    eqx = LazyLoader("eqx", globals(), "equinox")
    scipy_linalg = LazyLoader("scipy_linalg", globals(), "scipy.linalg")
    block_diag = LazyModuleAccessor(scipy_linalg, "block_diag")


__all__ = [
    "ODESolverImpl",
    "ODESolverState",
    "norm",
    "error_step_size_too_small",
    "track_last_finite",
    "place_failure",
    "StepStats",
    "StepView",
    "track_steps",
    "window_open",
    "close_window",
    "keep_steps",
]

# The solver's steps are counted in windows of WINDOW_STEPS accepted steps.
# A window has collapsed when its steps average under COLLAPSE_FRACTION of
# their major step (capped by max_minor_step_size), or under
# STRADDLE_FRACTION of it with at least as many rejected steps as accepted
# ones: the solver straddling a discontinuity, which a smooth or stiff model
# (a rejection every few steps) does not do. A run of collapsed windows of
# COLLAPSE_STEPS steps or more is a collapse, which the early-stop report
# diagnoses (``jaxonomy.simulation.step_sizes``).
#
# Cost: an accepted step only increments a counter (``track_steps``); the
# simulator runs its step loop a window at a time and closes each window
# between them (``close_window``), so the record's arrays never change inside
# the step loop. A run starts where its first window does, so its reported
# start is at most one window, under WINDOW_STEPS * STRADDLE_FRACTION = 1/20
# of the major step, before the steps collapsed.
WINDOW_STEPS = 50
COLLAPSE_STEPS = 1000
COLLAPSE_FRACTION = 1e-6
STRADDLE_FRACTION = 1e-3


class StepRun(NamedTuple):
    """A run of consecutive collapsed windows (host-side view)."""

    n: Any  # windows in the run
    t0: Any  # its start
    t1: Any  # its end
    rej: Any  # rejected steps in it
    # A snapshot at the end of its 1st, 2nd, 4th, 8th, ... window, so
    # part-way through: the state, the time, and the window's mean step.
    y: Any
    t_at: Any
    h_at: Any


class StepView(NamedTuple):
    """Host-side view of a :class:`StepStats` record."""

    run: StepRun  # the current run of collapsed windows
    best: StepRun  # the longest finished run
    n_forced: Any  # steps accepted at the minimum step above tolerance
    forced_t0: Any  # start of the first of them
    forced_t1: Any  # end of the last
    forced_y: Any  # the state at the start of the first


# Slots of StepStats.f (times) and StepStats.i (counts).
W_T0, RUN_T0, RUN_T1, RUN_T_AT, RUN_H_AT = range(5)
BEST_T0, BEST_T1, BEST_T_AT, BEST_H_AT, FORCED_T0, FORCED_T1 = range(5, 11)
# REJ0 is the solver's rejected-step count at the start of the window
# (shifted over a solver restart, which resets the count).
REJ0, RUN_N, RUN_REJ, BEST_N, BEST_REJ, N_FORCED = range(6)


class StepStats(NamedTuple):
    """What the early-stop report needs to know about a run's steps; carried
    on the adaptive solvers' states and updated after each accepted step."""

    k: Any  # accepted steps in the current window
    f: Any  # float[11]: times, slots above
    i: Any  # int[6]: counts, slots above
    y: Any  # float[3, n]: the run's, the best run's and the forced snapshot

    @classmethod
    def initial(cls, y, t) -> "StepStats":
        t = jnp.asarray(t)
        return cls(
            k=jnp.zeros((), dtype=int),
            f=jnp.zeros((11,), dtype=t.dtype).at[W_T0].set(t),
            i=jnp.zeros((6,), dtype=int),
            y=jnp.zeros((3,) + y.shape, y.dtype),
        )

    def view(self) -> StepView:
        f, i, y = (np.asarray(a) for a in (self.f, self.i, self.y))

        def run(n, rej, t0, t1, t_at, h_at, row):
            return StepRun(int(i[n]), float(f[t0]), float(f[t1]), int(i[rej]),
                           y[row], float(f[t_at]), float(f[h_at]))

        return StepView(
            run=run(RUN_N, RUN_REJ, RUN_T0, RUN_T1, RUN_T_AT, RUN_H_AT, 0),
            best=run(BEST_N, BEST_REJ, BEST_T0, BEST_T1, BEST_T_AT, BEST_H_AT, 1),
            n_forced=int(i[N_FORCED]), forced_t0=float(f[FORCED_T0]),
            forced_t1=float(f[FORCED_T1]), forced_y=y[2],
        )


def track_steps(prev, new, recorder=None, track_forced=False):
    """Count the accepted step ``prev -> new`` in ``new.steps``.
    ``track_forced`` (static: the solver has a minimum step size) also
    records a step forced at it. With a ``recorder`` (opt-in), also send the
    step to it. A no-op for solver states that do not track steps."""
    if getattr(new, "steps", None) is None or getattr(prev, "steps", None) is None:
        return new
    # A solver step carries the record through unchanged, so read it from
    # ``new``: reading ``prev``'s after the step keeps the step loop's input
    # alive, and XLA copies the record on every step.
    s = new.steps
    if recorder is not None:
        jax.debug.callback(recorder.update, prev.t, new.t, jnp.asarray(getattr(new, "limit", -1)))
    # Only Dopri5 force-accepts a step at its minimum step size.
    if track_forced and getattr(new, "forced", None) is not None:
        f, i, y = s.f, s.i, s.y
        forced = jnp.asarray(new.forced, dtype=bool)
        first = forced & (i[N_FORCED] == 0)
        f = f.at[FORCED_T0].set(jnp.where(first, jnp.asarray(prev.t, f.dtype), f[FORCED_T0]))
        f = f.at[FORCED_T1].set(jnp.where(forced, jnp.asarray(new.t, f.dtype), f[FORCED_T1]))
        i = i.at[N_FORCED].add(forced.astype(i.dtype))
        y = y.at[2].set(jnp.where(first, prev.y, y[2]).astype(y.dtype))
        s = s._replace(f=f, i=i, y=y)
    return dataclasses.replace(new, steps=s._replace(k=s.k + 1))


def window_open(state):
    """Whether the current window of ``state``'s step record has room for
    another step (``True`` for a state without a record)."""
    s = getattr(state, "steps", None)
    return True if s is None else s.k < WINDOW_STEPS


def close_window(state, h_ref):
    """Fold a full window into ``state``'s step record and start the next;
    a no-op until the window is full. ``h_ref`` is the major step the steps
    are measured against (capped by ``max_minor_step_size``)."""
    s = getattr(state, "steps", None)
    if s is None:
        return state
    k, f, i, y = s.k, s.f, s.i, s.y
    dtype = f.dtype
    t1 = jnp.asarray(state.t, dtype=dtype)
    href = jnp.asarray(h_ref, dtype=dtype)
    full = k >= WINDOW_STEPS
    n_rej = jnp.asarray(getattr(state, "n_rej", 0), i.dtype)
    w_rej = n_rej - i[REJ0]
    mean = (t1 - f[W_T0]) / WINDOW_STEPS
    collapsed = full & (
        (mean < COLLAPSE_FRACTION * href)
        | ((mean < STRADDLE_FRACTION * href) & (w_rej >= WINDOW_STEPS))
    )
    n = jnp.where(collapsed, i[RUN_N] + 1, jnp.where(full, 0, i[RUN_N]))
    snap = collapsed & ((n & (n - 1)) == 0)
    ended = full & ~collapsed & (i[RUN_N] > i[BEST_N])
    f = jnp.concatenate([
        jnp.stack([
            jnp.where(full, t1, f[W_T0]),
            jnp.where(collapsed & (i[RUN_N] == 0), f[W_T0], f[RUN_T0]),
            jnp.where(collapsed, t1, f[RUN_T1]),
            jnp.where(snap, t1, f[RUN_T_AT]),
            jnp.where(snap, mean, f[RUN_H_AT]),
        ]),
        jnp.where(ended, f[RUN_T0:RUN_H_AT + 1], f[BEST_T0:BEST_H_AT + 1]),
        f[FORCED_T0:FORCED_T1 + 1],
    ])
    i = jnp.stack([
        jnp.where(full, n_rej, i[REJ0]),
        n,
        jnp.where(collapsed, i[RUN_REJ] + w_rej, i[RUN_REJ]),
        jnp.where(ended, i[RUN_N], i[BEST_N]),
        jnp.where(ended, i[RUN_REJ], i[BEST_REJ]),
        i[N_FORCED],
    ]).astype(i.dtype)
    y = jnp.stack([
        jnp.where(snap, state.y, y[0]),
        jnp.where(ended, y[0], y[1]),
        y[2],
    ]).astype(y.dtype)
    k = jnp.where(full, 0, k).astype(k.dtype)
    return dataclasses.replace(state, steps=StepStats(k, f, i, y))


def keep_steps(old, new):
    """Carry the step record of ``old`` over a solver restart to ``new``
    (whose rejected-step count starts again from zero)."""
    if getattr(new, "steps", None) is None or getattr(old, "steps", None) is None:
        return new
    s = old.steps
    shift = jnp.asarray(getattr(old, "n_rej", 0) - getattr(new, "n_rej", 0), s.i.dtype)
    return dataclasses.replace(new, steps=s._replace(i=s.i.at[REJ0].add(-shift)))


def norm(x):
    return (jnp.linalg.norm(x) / x.size**0.5).astype(x.dtype)


def error_step_size_too_small(t, h, tf, disable):
    """Adaptive-solver step-size-too-small diagnostic.

    Historically this routine used ``jax.debug.callback`` to raise a
    descriptive ``ODESolverError`` when the adaptive step size collapsed
    toward machine epsilon.  That was helpful in single-simulation runs
    but broke ``simulate_batch(use_vmap=True)`` with
    ``NotImplementedError: IO effect not supported in vmap-of-cond`` —
    the callback sat inside an adaptive-step ``lax.cond`` that ``vmap``
    then tried to lift (T-002b).

    The callback has been removed.  A runaway solve now manifests as
    either a NaN-valued state (the adaptive step size clips to ``hmin``
    and the error ratio is force-accepted) or, more commonly, the
    simulator hitting its ``max_major_steps`` budget with a descriptive
    ``max_major_steps exceeded`` error from the main loop.  Both paths
    surface the underlying problem without requiring an IO effect
    inside the ODE solver's inner loop.

    The function signature is preserved for backward compatibility with
    existing call sites; it is now a pure no-op.
    """
    del t, h, tf, disable  # unused; kept for signature compatibility


def track_last_finite(prev, new):
    """Carry the most recent finite ``(y, t)`` from ``prev`` into ``new``.

    The simulator calls this after every accepted minor step, so a run that
    goes non-finite can still be diagnosed at the last state where it was
    finite. A no-op for solver states that do not track it.
    """
    if getattr(new, "y_finite", None) is None or getattr(prev, "y_finite", None) is None:
        return new
    # The step leaves ``y_finite`` / ``t_finite`` as they were, so ``new``
    # holds ``prev``'s: reading them from ``prev`` would keep the step loop's
    # input alive and cost a copy on every step.
    ok = jnp.all(jnp.isfinite(new.y)) & jnp.isfinite(new.t)
    return dataclasses.replace(
        new,
        y_finite=jnp.where(ok, new.y, new.y_finite),
        t_finite=jnp.where(ok, new.t, new.t_finite).astype(jnp.result_type(new.t_finite)),
    )


def place_failure(start, end, results_data):
    """``end``, the solver state that ends a major step, moved back to its
    last finite instant when the step began finite, ended non-finite, and
    nothing was recorded after that instant; and whether it was moved.

    Then the failing step jumped from the last finite state to the end of the
    major step (a step size gone NaN, or BDF's bailout), and the next sample
    records the failure at that instant, where ``results.early_stop`` puts
    it, rather than at the boundary. Checked once per major step.
    """
    t_finite = getattr(end, "t_finite", None)
    rd = getattr(results_data, "_solution_data", results_data)
    times, index = getattr(rd, "time", None), getattr(rd, "buffer_index", None)
    if t_finite is None or times is None or index is None:
        return end, False
    last = times[jnp.maximum(index - 1, 0)]
    moved = (
        jnp.all(jnp.isfinite(start.y))
        & ~jnp.all(jnp.isfinite(end.y))
        & (t_finite < end.t)
        & (last <= t_finite)
    )
    t = jnp.where(moved, t_finite, end.t).astype(jnp.result_type(end.t))
    return dataclasses.replace(end, t=t), moved


def hermite_interpolate(dense, t):
    """Quintic Hermite interpolant of a recorded trajectory at time ``t``.

    ``dense`` is ``(ts, ys, dys, d2ys)``: non-decreasing times, states and the
    states' first and second time derivatives, one row per record (repeated
    rows pad the end).  Quintic, so the interpolant is as accurate as a
    fifth-order solver's own steps.  Outside the recorded span the nearest
    end is held.
    """
    ts, ys, dys, d2ys = dense
    i = jnp.clip(jnp.searchsorted(ts, t, side="right") - 1, 0, ts.shape[0] - 2)
    t0, t1 = ts[i], ts[i + 1]
    h = t1 - t0
    s = jnp.clip((t - t0) / jnp.where(h > 0, h, 1.0), 0.0, 1.0)
    s2, s3 = s * s, s * s * s
    s4, s5 = s3 * s, s3 * s2
    y = (
        (1 - 10 * s3 + 15 * s4 - 6 * s5) * ys[i]
        + (s - 6 * s3 + 8 * s4 - 3 * s5) * h * dys[i]
        + (0.5 * s2 - 1.5 * s3 + 1.5 * s4 - 0.5 * s5) * h * h * d2ys[i]
        + (0.5 * s3 - s4 + 0.5 * s5) * h * h * d2ys[i + 1]
        + (-4 * s3 + 7 * s4 - 3 * s5) * h * dys[i + 1]
        + (10 * s3 - 15 * s4 + 6 * s5) * ys[i + 1]
    )
    return jnp.where(h > 0, y, ys[jnp.where(t >= t1, i + 1, i)]).astype(ys.dtype)


class _StableUnravel:
    """Hashable, structurally-comparable unravel callable for pytree restoration.

    Unlike the closure returned by :func:`jax.flatten_util.ravel_pytree`, instances
    of this class implement ``__eq__`` and ``__hash__`` by *value* (based on the
    pytree structure, leaf shapes, and leaf dtypes).  Two instances representing the
    same pytree structure will therefore compare *equal*, which is required when the
    unravel is stored as JAX pytree ``aux_data`` (as in ``Dopri5State`` /
    ``BDFState``).

    Background
    ----------
    JAX's :func:`~jax.custom_vjp` mechanism traces the decorated function once to
    discover the expected output pytree structure, then traces the ``fwd`` rule a
    second time to obtain the actual primal + residuals.  Both traces independently
    call ``ravel_pytree``, producing two **different** ``HashablePartial`` closure
    objects that compare *unequal* (because ``HashablePartial.__eq__`` uses
    ``is``-identity for the wrapped function).  The resulting pytree structure
    mismatch raises ``TypeError: Custom VJP fwd rule … must produce a pair…``.

    ``_StableUnravel`` avoids this by comparing on structure rather than identity,
    so the two traces produce instances that are ``==`` to each other.
    """

    __slots__ = ("_treedef", "_leaf_shapes", "_leaf_dtypes")

    def __init__(self, example_pytree):
        leaves, treedef = jax.tree_util.tree_flatten(example_pytree)
        self._treedef = treedef
        self._leaf_shapes = tuple(
            np.asarray(leaf).shape if not hasattr(leaf, "shape") else leaf.shape
            for leaf in leaves
        )
        self._leaf_dtypes = tuple(
            np.asarray(leaf).dtype if not hasattr(leaf, "dtype") else leaf.dtype
            for leaf in leaves
        )

    # ------------------------------------------------------------------
    # Core callable
    # ------------------------------------------------------------------

    def __call__(self, flat):
        """Unravel a flat JAX array back to the original pytree structure."""
        n_leaves = len(self._leaf_shapes)
        if n_leaves == 0:
            return self._treedef.unflatten([])

        sizes = [int(np.prod(s)) if s else 1 for s in self._leaf_shapes]
        splits = list(np.cumsum(sizes[:-1]))
        parts = jnp.split(flat, splits) if splits else [flat]

        leaves = [
            part.reshape(shape).astype(dtype)
            for part, shape, dtype in zip(parts, self._leaf_shapes, self._leaf_dtypes)
        ]
        return self._treedef.unflatten(leaves)

    # ------------------------------------------------------------------
    # Value-based equality (the key property for pytree aux_data safety)
    # ------------------------------------------------------------------

    def __eq__(self, other):
        if not isinstance(other, _StableUnravel):
            return False
        return (
            self._treedef == other._treedef
            and self._leaf_shapes == other._leaf_shapes
            and self._leaf_dtypes == other._leaf_dtypes
        )

    def __hash__(self):
        return hash((
            self._treedef,
            self._leaf_shapes,
            tuple(str(d) for d in self._leaf_dtypes),
        ))

    def __repr__(self):
        return (
            f"_StableUnravel(treedef={self._treedef}, "
            f"shapes={self._leaf_shapes}, dtypes={self._leaf_dtypes})"
        )


class ODESolverImpl(ODESolverBase):
    """Common implementation for JAX ODE solvers.

    This class includes common functionality for JAX ODE solvers, such as
    overriding the `initialize` method to provide custom VJP definitions
    and a method for computing the initial step size.
    """

    # Whether ``step`` runs the solver's per-step progress check itself. The
    # simulator turns it off while it runs the step loop a window of steps at
    # a time and calls ``check_progress`` between windows instead.
    progress_in_step = True

    def _finalize(self):
        self.hmin = self.min_step_size or 0.0
        self.hmax = self.max_step_size or jnp.inf
        self.initialize = self._override_initialize_vjp()

    def check_progress(self, state, boundary_time):
        """A check of the run's progress, if the solver has one (Dopri5)."""
        return state

    # Whether ``last_finite`` can recover the last finite state after a step
    # loop that stops right after its first non-finite step, so the simulator
    # need not track it on every step (``track_last_finite``).
    defers_last_finite = False

    def last_finite(self, state, entered_finite):
        """``state`` with its last finite ``(y, t)`` brought up to date after a
        step loop that started finite (``entered_finite``) and stopped right
        after its first non-finite step, if it took one."""
        raise NotImplementedError

    def initialize(self, context: ContextBase, dt: float = None) -> ODESolverImpl:
        # The abstract base class requires an implementation of this method.
        # However, in order to provide a custom VJP definition, the class will
        # override this method with a custom VJP definition in `_override_initialize_vjp`.
        # Hence, this is a dummy implementation that should never actually be called.
        raise RuntimeError(
            "Default method should have been overridden in __post_init__"
        )

    def _initialize_state(
        self, func, t0, xc0, mass, unravel, *args, dt=None
    ) -> ODESolverState:
        raise NotImplementedError

    # Inherits docstring from `ODESolverBase`
    def _initialize(self, context: ContextBase, dt: float = None) -> ODESolverState:
        xc0 = context.continuous_state
        t0 = context.time

        # Use _StableUnravel instead of the closure returned by ravel_pytree.
        # ravel_pytree creates a new HashablePartial on every call, and two
        # HashablePartials wrapping different-identity closures compare *unequal*.
        # When JAX traces advance_to twice (once for structure discovery, once for
        # the custom_vjp fwd rule), the two Dopri5State / BDFState objects would
        # have different unravel objects in aux_data, causing a pytree structure
        # mismatch.  _StableUnravel has value-based __eq__ / __hash__, so two
        # instances representing the same pytree shape compare equal.
        stable_unravel = _StableUnravel(xc0)
        xc0, _ = ravel_pytree(xc0)  # get the flat array; discard JAX's unravel

        # Note that the mass matrix is known here statically, so it's
        # okay to use the scipy.linalg.block_diag function rather than the
        # jax.scipy version.
        self.mass = None
        if self.system.has_mass_matrix:
            self.mass = block_diag(*jax.tree.leaves(self.system.mass_matrix))

        from jax.api_util import debug_info
        self.flat_ode_rhs = ravel_first_arg(self.ode_rhs, stable_unravel, debug_info("flat_ode_rhs", self.ode_rhs, (), {}))
        state = self._initialize_state(
            self.flat_ode_rhs, t0, xc0, self.mass, stable_unravel, context, dt=dt
        )
        if not self.enable_autodiff and hasattr(state, "y_finite"):
            state = dataclasses.replace(state, y_finite=state.y, t_finite=state.t)
        if not self.enable_autodiff and hasattr(state, "steps"):
            state = dataclasses.replace(state, steps=StepStats.initial(state.y, state.t))
        return state

    def _override_initialize_vjp(self):
        if not self.enable_autodiff:
            return self._initialize

        # if self.system.has_mass_matrix:
        #     # TODO: See "The Adjoint DAE System and Its Numerical Solution"
        #     # by Cao, Li, Petzold, and Serban for a discussion of how to handle
        #     # adjoint sensitivity analysis for DAEs.
        #     # https://www.researchgate.net/publication/230872722_Adjoint_Sensitivity_Analysis_for_Differential-Algebraic_Equations_The_Adjoint_DAE_System_and_Its_Numerical_Solution
        #     raise NotImplementedError(
        #         "Automatic differentiation is not currently supported for systems "
        #         "with non-trivial mass matrices."
        #     )

        def _wrapped_initialize(self: ODESolverImpl, context, dt=None):
            return self._initialize(context, dt=dt)

        def _wrapped_initialize_fwd(self: ODESolverImpl, context, dt):
            # Need to correctly initialize the time step if it is not
            # provided.  This is probably not the most efficient
            # implementation, since it results in multiple call sites
            # to the RHS evaluation.  However, it will not typically end
            # up in the JIT computation graph unless differentiating through
            # reset maps. From some simple timing, the overhead seems to be pretty
            # minimal, at least.

            if dt is None:
                state = self._initialize(context, dt)
                dt = state.dt

            primals, vjp_fun = jax.vjp(partial(self._initialize, dt=dt), context)
            residuals = (vjp_fun,)
            return primals, residuals

        def _wrapped_initialize_adj(self, dt, residuals, adjoints):
            (vjp_fun,) = residuals
            (context_adj,) = vjp_fun(adjoints)
            return (context_adj,)

        initialize = jax.custom_vjp(_wrapped_initialize, nondiff_argnums=(0, 2))
        initialize.defvjp(_wrapped_initialize_fwd, _wrapped_initialize_adj)

        # Copy docstring and type hints
        initialize.__doc__ = super().initialize.__doc__
        initialize.__annotations__ = self._initialize.__annotations__

        return partial(initialize, self)

    def initialize_adjoint(self, func, init_adj_state, tf, args):
        """Initialize the solver configured for the adjoint reverse-time solve.

        ``args`` is ``(context, dense)``: ``dense`` is a ``(ts, ys, fs)``
        record of the primal trajectory over the interval being solved, from
        which the primal is interpolated.  The primal is never integrated
        backward: a state that decays forward grows backward, so backward
        integration amplifies any error in it exponentially.
        """

        def adj_dynamics(aug_state, neg_t, args):
            """Costate, vjp_t and vjp_args dynamics, with the primal slot a
            quadrature of the recorded derivative: it never feeds back, and it
            keeps the step-size control seeing the primal's motion."""
            context, dense = args
            _, y_bar, *_ = aug_state
            # `neg_t` here is negative time, so we need to negate again to get back to
            # normal time.  The VJP is filtered to only differentiable arguments
            y = hermite_interpolate(dense, -neg_t)
            y_dot, vjpfun = eqx.filter_vjp(func, y, -neg_t, context)
            return (-y_dot, *vjpfun(y_bar))

        n = len(init_adj_state[0])  # Number of states in the original system
        if self.mass is not None:
            init_adj_state = self._consistent_costate(func, init_adj_state, tf, args[0])

        # The adjoint solver state is used with checkpoint=False (no nested VJP),
        # so we don't need _StableUnravel here — JAX's standard unravel is fine.
        init_adj_state, unravel = ravel_pytree(init_adj_state)
        from jax.api_util import debug_info
        adj_dynamics = ravel_first_arg(adj_dynamics, unravel, debug_info("adj_dynamics", adj_dynamics, (), {}))
        kwargs = {}
        if self.mass is None:
            adj_mass = np.eye(len(init_adj_state))
        else:
            # The primal slot is a quadrature (identity), the costate takes
            # M.T, and the other quadratures the identity.
            n_quad = len(init_adj_state) - 2 * n
            adj_mass = block_diag(np.eye(n), self.mass.T, np.eye(n_quad))
            # The parameters' quadratures are left out of the error test, as
            # an equation-based solver leaves its quadratures by default: their
            # rates read the algebraic costate, which the corrector holds only
            # to its tolerance, so a large sensitivity makes them fail the test
            # at every step size while the costate passes it.
            if getattr(self, "supports_mass_matrix", False):
                kwargs["error_weights"] = np.concatenate([np.ones(2 * n), np.zeros(n_quad)])
        adj_solver_state = self._initialize_state(
            adj_dynamics, -tf, init_adj_state, adj_mass, unravel, args, **kwargs
        )
        return adj_solver_state, adj_dynamics

    def _consistent_costate(self, func, init_adj_state, tf, context):
        """The costate with its algebraic rows solved from their constraint.

        For ``M y' = f(y)`` the costate obeys ``M^T lambda' = -f_y^T lambda``;
        where ``M`` has algebraic rows and columns ``A`` (the rest ``D``), its
        rows ``A`` are no equation of motion but the constraint
        ``0 = f_{D,A}^T lambda_D + f_{A,A}^T lambda_A``, which fixes
        ``lambda_A`` from ``lambda_D`` (index 1: ``f_{A,A}`` invertible). The
        seed has none (an algebraic seed is carried into ``lambda_D``), and a
        backward solve that starts off the constraint takes its residual as a
        rate: its first steps can fail at every size. Solved here at the start
        of each backward interval, at the primal's end state; left as it was
        where ``f_{A,A}`` cannot be solved.
        """
        mass = np.asarray(self.mass)
        alg = np.all(mass == 0, axis=1)
        if not alg.any() or not np.array_equal(alg, np.all(mass == 0, axis=0)):
            return init_adj_state
        A, D = np.where(alg)[0], np.where(~alg)[0]
        yf, costate, *rest = init_adj_state
        J = jax.jacfwd(func)(yf, tf, context)
        lam_a = jnp.linalg.solve(
            J[np.ix_(A, A)].T, -(J[np.ix_(D, A)].T @ costate[D])
        ).astype(costate.dtype)
        lam_a = jnp.where(jnp.all(jnp.isfinite(lam_a)), lam_a, costate[A])
        return (yf, costate.at[A].set(lam_a), *rest)

    def initial_step_size(self, func, y0, t0, order, f0, *args):
        # Algorithm from:
        # E. Hairer, S. P. Norsett G. Wanner,
        # Solving Ordinary Differential Equations I: Nonstiff Problems, Sec. II.4.
        y0, f0 = promote_dtypes_inexact(y0, f0)
        dtype = y0.dtype

        scale = self.atol + jnp.abs(y0) * self.rtol
        scale = scale.astype(dtype)
        d0 = norm(y0 / scale)
        d1 = norm(f0 / scale)

        h0 = jnp.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / d1)
        y1 = y0 + h0.astype(dtype) * f0
        f1 = func(y1, t0 + h0, *args)
        d2 = norm((f1 - f0) / scale) / h0

        h1 = jnp.where(
            (d1 <= 1e-15) & (d2 <= 1e-15),
            jnp.maximum(1e-6, h0 * 1e-3),
            (0.01 / jnp.maximum(d1, d2)) ** (1.0 / (order + 1.0)),
        )

        dt = jnp.minimum(100.0 * h0, h1)
        return jnp.clip(dt, min=self.hmin, max=self.hmax)
