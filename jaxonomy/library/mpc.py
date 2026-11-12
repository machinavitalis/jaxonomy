# SPDX-License-Identifier: MIT

import warnings
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import jax
import jax.numpy as jnp

from ..framework import LeafSystem
from ..backend import cond
from ..lazy_loader import LazyLoader

if TYPE_CHECKING:
    from jax.scipy import linalg
else:
    linalg = LazyLoader("linalg", globals(), "jax.scipy.linalg")


_load_error_msg = (
    "OSQP is not installed. You can install it with:\n"
    "pip install cmake\n"
    "pip install jaxonomy[nmpc]"
)

osqp = LazyLoader(
    "osqp",
    globals(),
    "osqp",
    error_message=_load_error_msg,
)


def _osqp_major_version():
    version = getattr(osqp, "__version__", "") or ""
    try:
        return int(version.split(".")[0])
    except (ValueError, IndexError):
        return 0


def _osqp_warm_start_kwarg():
    """Name of OSQP's warm-start setting for the installed version.

    OSQP renamed the ``warm_start`` setting to ``warm_starting`` in 1.0, so the
    same code must pick the right keyword to run on both the 0.6.x line and the
    1.x line (the block otherwise raises ``TypeError`` at ``setup`` on whichever
    version it wasn't written for).
    """
    return "warm_starting" if _osqp_major_version() >= 1 else "warm_start"


def _osqp_solve_kwargs():
    # OSQP 1.x warns on every solve unless ``raise_error`` is given; the block
    # reads the status itself, so it asks for no exception. 0.6.x has no such
    # argument.
    return {"raise_error": False} if _osqp_major_version() >= 1 else {}

__all__ = [
    "LinearDiscreteTimeMPC",
    "LinearDiscreteTimeMPC_OSQP",
]


class LinearDiscreteTimeMPC(LeafSystem):
    """Model predictive control for a linear discrete-time system.

    Solves a constrained quadratic program at each time step using OSQP
    via ``jax.pure_callback``, making it compatible with JAX's JIT compiler.

    Notes:
        This block is *feedthrough*: the QP solver runs every time the output
        port is evaluated.  Pair with a zero-order hold so the solver is
        invoked only once per MPC step.

        Data-driven discrete-time operators (:func:`~jaxonomy.library.rom.dmdc`,
        :func:`~jaxonomy.library.rom.edmd`) compose directly: wrap the fitted
        ``A``, ``B`` as ``LinearizedSystem(A, B, C, D, {}, dt=dt)`` (``C``/``D``
        are unused by the MPC) and pass the result — no manual
        "un-discretization" needed.

        By default the last predicted state is pinned to ``x_ref`` by an
        equality, so a start too far for the horizon makes the QP infeasible
        however loose the input bounds are. A failed solve does not reach the
        plant: the command falls back to zero clipped into ``[lbu, ubu]``, a
        ``RuntimeWarning`` names the block and the time, and the ``status``
        port reports it. ``soft_terminal_weight`` replaces the equality with a
        terminal cost, which keeps the QP feasible from any start.

    Output ports:
        (0) The first command of the optimal plan, always within
            ``[lbu, ubu]``.
        (1) ``status``: the solve's outcome, one of ``STATUS_SOLVED``,
            ``STATUS_SOLVED_INACCURATE``, ``STATUS_INFEASIBLE`` or
            ``STATUS_FAILED`` (class attributes). Recordable under ``simulate``
            like any other port.

    Args:
        lin_sys: Prediction model. A continuous-time model (``LTISystem``
            block, or ``LinearizedSystem`` with ``dt=None``) is discretized
            internally by forward Euler at ``dt``. An already-discrete model
            (``LinearizedSystem`` with ``dt`` set — e.g. from
            ``discretize(...)`` or a ``dmdc``/``edmd`` fit — or an
            ``LTISystemDiscrete`` block) has its ``A``, ``B`` used as-is; its
            ``dt`` must equal the MPC ``dt``.
        Q: State cost matrix (n×n).
        R: Input cost matrix (m×m).
        N: Prediction horizon (number of steps).
        dt: MPC sampling period (also the Euler discretization step for a
            continuous-time ``lin_sys``).
        x_ref: Terminal state reference (length-n array).
        lbu: Lower bound on control input (scalar or length-m array).
        ubu: Upper bound on control input (scalar or length-m array).
        warm_start: Whether to warm-start the OSQP solver between solves.
        soft_terminal_weight: ``None`` (default) pins the last predicted state
            to ``x_ref`` by an equality. A scalar or n×n matrix ``W`` instead
            adds the terminal cost ``(x - x_ref)ᵀ W (x - x_ref) / 2`` on that
            state and drops the equality.

    The block's static parameters are ``A`` and ``B``, the discrete-time
    prediction model it solves with (``lin_sys``'s own for a discrete model,
    its forward-Euler discretization otherwise), and the other arguments
    above; a model document holds these.
    """

    STATUS_SOLVED = 0
    STATUS_SOLVED_INACCURATE = 1
    STATUS_INFEASIBLE = 2
    STATUS_FAILED = 3

    def __init__(
        self,
        lin_sys,
        Q,
        R,
        N,
        dt,
        x_ref,
        lbu=-np.inf,
        ubu=np.inf,
        name=None,
        warm_start=False,
        soft_terminal_weight=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if hasattr(lin_sys, "create_context"):
            lin_sys.create_context()
        self.n = lin_sys.A.shape[0]
        self.m = lin_sys.B.shape[1]
        self.N = N
        self.warm_start = warm_start
        self.soft_terminal_weight = soft_terminal_weight

        model_dt = getattr(lin_sys, "dt", None)
        if model_dt is not None:
            # Already-discrete model: x[k+1] = A x[k] + B u[k] as given.
            if not np.isclose(float(model_dt), float(dt)):
                raise ValueError(
                    f"lin_sys is discrete-time with dt={model_dt}, but the MPC "
                    f"step is dt={dt}; rediscretize the model at the MPC rate "
                    "or match dt to the model."
                )
            A = jnp.asarray(lin_sys.A)
            B = jnp.asarray(lin_sys.B)
        else:
            # Continuous-time model: forward-Euler discretization at dt
            A = jnp.eye(self.n) + dt * lin_sys.A
            B = dt * lin_sys.B

        # What a model document holds for the block: the discrete-time
        # prediction model it solves with, and the rest of its arguments.
        self.declare_static_parameters(
            A=A,
            B=B,
            Q=Q,
            R=R,
            N=N,
            dt=dt,
            x_ref=x_ref,
            lbu=lbu,
            ubu=ubu,
            warm_start=warm_start,
            soft_terminal_weight=soft_terminal_weight,
        )

        self.declare_input_port()

        # (command, status) returned by each solve
        self._result_template = (jnp.zeros(self.m), jnp.zeros((), jnp.int32))

        self._make_solver(A, B, Q, R, lbu, ubu, N, x_ref)
        self._u_lb = np.broadcast_to(np.asarray(lbu, dtype=float), (self.m,))
        self._u_ub = np.broadcast_to(np.asarray(ubu, dtype=float), (self.m,))

        # Wrap the non-JAX OSQP solve in a pure_callback so it is JIT-compatible
        self._jax_solve = partial(
            jax.pure_callback, self._np_command, self._result_template
        )

        # One QP solve per sample, held between samples, feeds both ports.
        solve_index = self.declare_cache(
            self._solve_sample,
            period=dt,
            offset=0.0,
            requires_inputs=True,
            name="qp_solve",
        )
        solve_cache = self.callbacks[solve_index]
        self._solve_cache_index = solve_cache.cache_index

        self.declare_output_port(
            self._command_output,
            requires_inputs=False,
            prerequisites_of_calc=[solve_cache.ticket],
        )
        self.declare_output_port(
            self._status_output,
            requires_inputs=False,
            prerequisites_of_calc=[solve_cache.ticket],
            name="status",
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_solver(self, A, B, Q, R, lbu, ubu, N, xf):
        from scipy import sparse

        n, m = self.n, self.m
        I_A = jnp.eye(n)
        I_B = jnp.eye(m)

        def e(k):
            return jnp.zeros(N).at[k].set(1.0)

        # Block-diagonal cost matrix P = diag(Q, R, Q, R, ...) of size (n+m)*N
        P_dense = linalg.block_diag(*([Q, R] * N))
        q = np.zeros(N * (n + m))

        soft = self.soft_terminal_weight is not None
        if soft:
            W = np.asarray(self.soft_terminal_weight, dtype=float)
            if W.ndim == 0:
                W = W * np.eye(n)
            k = (N - 1) * (n + m)  # x_{N-1}'s slot in the decision vector
            P_dense = P_dense.at[k : k + n, k : k + n].add(W)
            q[k : k + n] = -W @ np.asarray(xf, dtype=float)
        # The terminal rows pin x_{N-1} = xf, or are left free when soft
        lf_lb = jnp.full(n, -np.inf) if soft else xf
        lf_ub = jnp.full(n, np.inf) if soft else xf

        # Equality / dynamics constraints
        L0 = jnp.eye(n, N * (n + m))
        L_defect = jnp.vstack(
            [
                jnp.kron(e(k), jnp.hstack([A, B]))
                + jnp.kron(e(k + 1), jnp.hstack([-I_A, 0 * B]))
                for k in range(N - 1)
            ]
        )
        Lf = jnp.kron(e(N - 1), jnp.hstack([I_A, 0 * B]))
        L_input = jnp.vstack(
            [jnp.kron(e(k), jnp.hstack([0 * B.T, I_B])) for k in range(N)]
        )
        L_dense = jnp.vstack([L0, L_defect, Lf, L_input])

        self._L_defect_rows = L_defect.shape[0]
        self._xf = xf
        self._lbu = lbu
        self._ubu = ubu

        # Precompute JIT-compiled bounds helper (used inside pure_callback)
        def _get_bounds(x0):
            lb = jnp.hstack(
                [x0, jnp.zeros(L_defect.shape[0]), lf_lb, jnp.full(N * m, lbu)]
            )
            ub = jnp.hstack(
                [x0, jnp.zeros(L_defect.shape[0]), lf_ub, jnp.full(N * m, ubu)]
            )
            return lb, ub

        self._get_bounds = jax.jit(_get_bounds)

        # Set up OSQP with dummy initial bounds; updated before each solve
        lb0, ub0 = _get_bounds(jnp.zeros(n))
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.csc_matrix(np.array(P_dense)),
            q=q,
            A=sparse.csc_matrix(np.array(L_dense)),
            l=np.array(lb0),
            u=np.array(ub0),
            verbose=False,
            **{_osqp_warm_start_kwarg(): self.warm_start},
        )

    def _osqp_solve(self, x0):
        lb, ub = self._get_bounds(x0)
        self.solver.update(l=np.array(lb), u=np.array(ub))
        return self.solver.solve(**_osqp_solve_kwargs())

    def _np_solve(self, time, state, x0):
        """Full primal vector [x_0, u_0, ..., x_{N-1}, u_{N-1}] of one solve.

        Meaningless unless the solve succeeded: on an infeasible QP OSQP returns
        its infeasibility certificate here.
        """
        return self._osqp_solve(x0).x

    def _np_command(self, time, state, x0):
        """Non-JAX solve called via pure_callback: (command, status code)."""
        sol = self._osqp_solve(x0)
        # Map OSQP's status text, which is the same on 0.6.x and 1.x (the
        # numeric codes are not).
        text = str(sol.info.status)
        if text == "solved":
            status = self.STATUS_SOLVED
        elif text == "solved inaccurate":
            status = self.STATUS_SOLVED_INACCURATE
        elif text.startswith("primal infeasible"):
            status = self.STATUS_INFEASIBLE
        else:
            status = self.STATUS_FAILED

        if status <= self.STATUS_SOLVED_INACCURATE:
            u = np.asarray(sol.x[self.n : self.n + self.m])
        else:
            u = np.zeros(self.m)
        # OSQP meets bounds only to its tolerance; the command meets them exactly
        u = np.clip(u, self._u_lb, self._u_ub)

        if status > self.STATUS_SOLVED_INACCURATE:
            hint = (
                " No command within the input bounds reaches x_ref within the "
                "horizon; soft_terminal_weight relaxes the terminal equality."
                if status == self.STATUS_INFEASIBLE
                else ""
            )
            warnings.warn(
                f"LinearDiscreteTimeMPC {self.name!r}: the QP at "
                f"t={float(time):g} is {text}. The command falls back to "
                f"{u.tolist()} and the status port reads {status}.{hint}",
                RuntimeWarning,
                stacklevel=2,
            )
        return u.astype(self._result_template[0].dtype), np.int32(status)

    def _dummy_solve(self, _time, _state, *_inputs, **_params):
        """Return inf when time is inf (minor ODE steps guarding against OSQP errors)."""
        return (
            jnp.full(self._result_template[0].shape, jnp.inf),
            jnp.asarray(self.STATUS_FAILED, jnp.int32),
        )

    def _solve_sample(self, time, state, *inputs):
        args = (time, state, *inputs)
        return cond(jnp.isinf(time), self._dummy_solve, self._jax_solve, *args)

    def _command_output(self, time, state, **_params):
        return state.cache[self._solve_cache_index][0]

    def _status_output(self, time, state, **_params):
        return state.cache[self._solve_cache_index][1]


class LinearDiscreteTimeMPC_OSQP(LinearDiscreteTimeMPC):
    """Deprecated alias for :class:`LinearDiscreteTimeMPC`.

    Both classes now use OSQP via ``jax.pure_callback``.
    Use :class:`LinearDiscreteTimeMPC` directly.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LinearDiscreteTimeMPC_OSQP is deprecated and will be removed in a "
            "future release. Use LinearDiscreteTimeMPC instead — both classes now "
            "use OSQP via jax.pure_callback.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
