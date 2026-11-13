# SPDX-License-Identifier: MIT

import warnings
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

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
    "MPCSolve",
]


class MPCSolve(NamedTuple):
    """One QP solve of :class:`LinearDiscreteTimeMPC`, as logged on the host.

    Attributes:
        time: Simulation time of the sample.
        seconds: Wall time OSQP reported for the solve (setup excluded).
        iterations: OSQP iterations.
        status: The status code the ``status`` port reads.
        slack: The largest constraint slack used (0 when nothing was
            softened, or without soft constraints).
    """

    time: float
    seconds: float
    iterations: int
    status: int
    slack: float


def _bound(value, size, name):
    """A bound as a length-``size`` float vector, from a scalar or a vector."""
    v = np.asarray(value, dtype=float)
    if v.ndim == 0:
        return np.full(size, float(v))
    v = v.reshape(-1)
    if v.size != size:
        raise ValueError(f"{name} has {v.size} entries; it needs 1 or {size}")
    return v


class LinearDiscreteTimeMPC(LeafSystem):
    """Model predictive control for a linear discrete-time system.

    Solves a constrained quadratic program at each time step using OSQP
    via ``jax.pure_callback``, making it compatible with JAX's JIT compiler.

    At each sample it minimizes, over the horizon's states ``x_k`` and inputs
    ``u_k``, ``sum_k (x_k - x_ref)' Q (x_k - x_ref) + u_k' R u_k`` subject to
    the prediction model, the input bounds and, when given, bounds on the
    predicted states and outputs ``y_k = C x_k`` (from the second step on: the
    first is the measurement). With ``slack_weight`` the state and output
    bounds are soft: each may be exceeded by a slack ``s >= 0`` that costs
    ``slack_weight * (s + s**2 / 2)``, so a step on which they cannot all be
    met is solved, softened and reported instead of failing.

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

        Every sample's solve is logged on the host in :attr:`solve_log`
        (:class:`MPCSolve`: time, wall seconds, iterations, status, slack);
        :meth:`solve_summary` compares the solve times with the sample period.
        The log is a diagnostic outside the simulation's results (wall times
        differ from run to run); :meth:`clear_solve_log` empties it.

    Input ports:
        (0) The measured state.
        (1) ``x_ref``, the reference state, when ``reference_port=True``;
            otherwise the ``x_ref`` argument is the reference.

    Output ports:
        (0) The first command of the optimal plan, always within
            ``[lbu, ubu]``.
        (1) ``status``: the solve's outcome, one of ``STATUS_SOLVED``,
            ``STATUS_SOLVED_INACCURATE``, ``STATUS_INFEASIBLE``,
            ``STATUS_FAILED`` or ``STATUS_SOFTENED`` (solved with a soft
            bound exceeded; class attributes). Recordable under ``simulate``
            like any other port.
        (2) ``slack``, with ``slack_weight``: the largest slack the solve used.

    Args:
        lin_sys: Prediction model. A continuous-time model (``LTISystem``
            block, or ``LinearizedSystem`` with ``dt=None``) is discretized
            internally by forward Euler at ``dt``. An already-discrete model
            (``LinearizedSystem`` with ``dt`` set — e.g. from
            ``discretize(...)`` or a ``dmdc``/``edmd`` fit — or an
            ``LTISystemDiscrete`` block) has its ``A``, ``B`` used as-is; its
            ``dt`` must equal the MPC ``dt``.
        Q: State cost matrix (n×n), on the distance to ``x_ref``.
        R: Input cost matrix (m×m).
        N: Prediction horizon (number of steps).
        dt: MPC sampling period (also the Euler discretization step for a
            continuous-time ``lin_sys``).
        x_ref: Reference state (length-n array): the terminal state and the
            point the stage cost measures from. With ``reference_port=True``
            the port's value takes its place.
        lbu: Lower bound on control input (scalar or length-m array).
        ubu: Upper bound on control input (scalar or length-m array).
        warm_start: Whether to warm-start the OSQP solver between solves.
        soft_terminal_weight: ``None`` (default) pins the last predicted state
            to ``x_ref`` by an equality. A scalar or n×n matrix ``W`` instead
            adds the terminal cost ``(x - x_ref)ᵀ W (x - x_ref) / 2`` on that
            state and drops the equality.
        reference_port: Add the ``x_ref`` input port, so that the reference
            can change during a run or between the members of a batch.
        lbx, ubx: Bounds on the predicted states (scalar or length-n; ``None``
            for none).
        C: Output matrix for ``lby`` / ``uby`` (p×n). Default: ``lin_sys``'s
            ``C`` when it has one.
        lby, uby: Bounds on the predicted outputs ``C x`` (scalar or length-p).
        slack_weight: Make the state and output bounds soft, at this cost per
            unit of slack (linear plus quadratic). ``None`` keeps them hard.
        osqp_settings: Extra OSQP settings (``eps_abs``, ``eps_rel``,
            ``max_iter``, ...). OSQP meets constraints to ``eps_abs`` (1e-3 by
            default); tighten it when a bound must hold closely.

    The block's static parameters are ``A`` and ``B``, the discrete-time
    prediction model it solves with (``lin_sys``'s own for a discrete model,
    its forward-Euler discretization otherwise), and the other arguments
    above; a model document holds these.
    """

    STATUS_SOLVED = 0
    STATUS_SOLVED_INACCURATE = 1
    STATUS_INFEASIBLE = 2
    STATUS_FAILED = 3
    STATUS_SOFTENED = 4

    # Slack above this counts as a softened bound.
    _SLACK_TOL = 1e-6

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
        *,
        reference_port=False,
        lbx=None,
        ubx=None,
        C=None,
        lby=None,
        uby=None,
        slack_weight=None,
        osqp_settings=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if hasattr(lin_sys, "create_context"):
            lin_sys.create_context()
        self.n = lin_sys.A.shape[0]
        self.m = lin_sys.B.shape[1]
        self.N = N
        self.dt = dt
        self.warm_start = warm_start
        self.soft_terminal_weight = soft_terminal_weight
        self.reference_port = bool(reference_port)
        self.slack_weight = slack_weight
        self.osqp_settings = dict(osqp_settings or {})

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

        if (lby is not None or uby is not None) and C is None:
            C = getattr(lin_sys, "C", None)
            if C is None:
                raise ValueError("lby / uby bound C x: pass C, the output matrix")
        if C is not None:
            C = np.atleast_2d(np.asarray(C, dtype=float))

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
            reference_port=self.reference_port,
            lbx=lbx,
            ubx=ubx,
            C=C,
            lby=lby,
            uby=uby,
            slack_weight=slack_weight,
            osqp_settings=osqp_settings,
        )

        self.declare_input_port()
        if self.reference_port:
            self.declare_input_port(name="x_ref")

        soft = slack_weight is not None
        # (command, status, slack) returned by each solve
        self._result_template = (
            jnp.zeros(self.m),
            jnp.zeros((), jnp.int32),
            jnp.zeros(()),
        )

        self._u_lb = _bound(lbu, self.m, "lbu")
        self._u_ub = _bound(ubu, self.m, "ubu")
        self._x_lb = None if lbx is None else _bound(lbx, self.n, "lbx")
        self._x_ub = None if ubx is None else _bound(ubx, self.n, "ubx")
        if (lbx is None) != (ubx is None):
            self._x_lb = np.full(self.n, -np.inf) if lbx is None else self._x_lb
            self._x_ub = np.full(self.n, np.inf) if ubx is None else self._x_ub
        self._C = C
        p = 0 if C is None else C.shape[0]
        self._y_lb = None if lby is None else _bound(lby, p, "lby")
        self._y_ub = None if uby is None else _bound(uby, p, "uby")
        if (lby is None) != (uby is None):
            self._y_lb = np.full(p, -np.inf) if lby is None else self._y_lb
            self._y_ub = np.full(p, np.inf) if uby is None else self._y_ub
        self._soft = soft
        self._solver_args = (A, B, Q, R, N, x_ref)
        self.solve_log: list = []

        self._make_solver(A, B, Q, R, lbu, ubu, N, x_ref)

        # Wrap the non-JAX OSQP solve in a pure_callback so it is JIT-compatible.
        # Members of a vmapped batch are solved one after the other.
        self._jax_solve = partial(
            jax.pure_callback,
            self._np_command,
            self._result_template,
            vmap_method="sequential",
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
        if soft:
            self.declare_output_port(
                self._slack_output,
                requires_inputs=False,
                prerequisites_of_calc=[solve_cache.ticket],
                name="slack",
            )

    def __deepcopy__(self, memo):
        # The OSQP workspace cannot be copied; a copy (Diagram.with_parameters)
        # builds its own from the same problem, with an empty solve log.
        skip = {"solver", "_get_bounds", "_get_q", "solve_log"}
        state = {k: self.__dict__.pop(k) for k in skip if k in self.__dict__}
        try:
            result = super().__deepcopy__(memo)
        finally:
            self.__dict__.update(state)
        A, B, Q, R, N, x_ref = result._solver_args
        result._make_solver(A, B, Q, R, None, None, N, x_ref)
        result.solve_log = []
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_solver(self, A, B, Q, R, lbu, ubu, N, xf):
        from scipy import sparse

        n, m = self.n, self.m
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        nz = N * (n + m)

        def x_slot(k):
            return k * (n + m)

        def u_slot(k):
            return k * (n + m) + n

        # Rows of the bounded predicted quantities, k = 1 .. N-1: states, outputs
        bounded = []  # (matrix row over x, lower, upper)
        if self._x_lb is not None:
            for k in range(1, N):
                for i in range(n):
                    row = np.zeros(nz)
                    row[x_slot(k) + i] = 1.0
                    bounded.append((row, self._x_lb[i], self._x_ub[i]))
        if self._y_lb is not None:
            for k in range(1, N):
                for i in range(self._C.shape[0]):
                    row = np.zeros(nz)
                    row[x_slot(k) : x_slot(k) + n] = self._C[i]
                    bounded.append((row, self._y_lb[i], self._y_ub[i]))
        n_s = len(bounded) if self._soft else 0
        nv = nz + n_s

        # Cost: stage cost on x - x_ref and on u, terminal weight, slack cost
        P = np.zeros((nv, nv))
        Qn, Rn = np.asarray(Q, dtype=float), np.asarray(R, dtype=float)
        for k in range(N):
            P[x_slot(k) : x_slot(k) + n, x_slot(k) : x_slot(k) + n] += Qn
            P[u_slot(k) : u_slot(k) + m, u_slot(k) : u_slot(k) + m] += Rn
        soft_terminal = self.soft_terminal_weight is not None
        W = None
        if soft_terminal:
            W = np.asarray(self.soft_terminal_weight, dtype=float)
            if W.ndim == 0:
                W = W * np.eye(n)
            k = x_slot(N - 1)
            P[k : k + n, k : k + n] += W
        q_slack = np.zeros(n_s)
        if n_s:
            rho = float(self.slack_weight)
            P[nz:, nz:] += rho * np.eye(n_s)
            q_slack[:] = rho

        def get_q(r):
            r = np.asarray(r, dtype=float).reshape(n)
            q = np.zeros(nv)
            for k in range(N):
                q[x_slot(k) : x_slot(k) + n] = -Qn @ r
            if soft_terminal:
                k = x_slot(N - 1)
                q[k : k + n] += -W @ r
            q[nz:] = q_slack
            return q

        # Constraint rows: initial state, dynamics, terminal, inputs, bounds
        rows, lo, hi = [], [], []
        for i in range(n):  # x_0 = measurement
            row = np.zeros(nv)
            row[x_slot(0) + i] = 1.0
            rows.append(row)
        n_init = n
        for k in range(N - 1):  # x_{k+1} = A x_k + B u_k
            for i in range(n):
                row = np.zeros(nv)
                row[x_slot(k) : x_slot(k) + n] = A[i]
                row[u_slot(k) : u_slot(k) + m] = B[i]
                row[x_slot(k + 1) + i] = -1.0
                rows.append(row)
        n_defect = (N - 1) * n
        for i in range(n):  # terminal x_{N-1} = x_ref (free when soft)
            row = np.zeros(nv)
            row[x_slot(N - 1) + i] = 1.0
            rows.append(row)
        for k in range(N):  # input bounds
            for i in range(m):
                row = np.zeros(nv)
                row[u_slot(k) + i] = 1.0
                rows.append(row)
                lo.append(self._u_lb[i])
                hi.append(self._u_ub[i])
        bound_lo, bound_hi = [], []
        for j, (row_x, l, u) in enumerate(bounded):
            row = np.zeros(nv)
            row[:nz] = row_x
            if n_s:  # x + s >= l and x - s <= u
                low = row.copy()
                low[nz + j] = 1.0
                rows.append(low)
                bound_lo.append(l)
                bound_hi.append(np.inf)
                up = row.copy()
                up[nz + j] = -1.0
                rows.append(up)
                bound_lo.append(-np.inf)
                bound_hi.append(u)
            else:
                rows.append(row)
                bound_lo.append(l)
                bound_hi.append(u)
        for j in range(n_s):  # s >= 0
            row = np.zeros(nv)
            row[nz + j] = 1.0
            rows.append(row)
            bound_lo.append(0.0)
            bound_hi.append(np.inf)
        L = np.vstack(rows)
        tail_lo = np.asarray(lo + bound_lo, dtype=float)
        tail_hi = np.asarray(hi + bound_hi, dtype=float)

        self._L_defect_rows = n_defect
        self._xf = xf
        self._lbu = self._u_lb
        self._ubu = self._u_ub
        self._n_slack = n_s
        self._n_z = nz

        def get_bounds(x0, r=None):
            r = xf if r is None else r
            x0 = np.asarray(x0, dtype=float).reshape(n)
            r = np.asarray(r, dtype=float).reshape(n)
            term_lo = np.full(n, -np.inf) if soft_terminal else r
            term_hi = np.full(n, np.inf) if soft_terminal else r
            lb = np.concatenate([x0, np.zeros(n_defect), term_lo, tail_lo])
            ub = np.concatenate([x0, np.zeros(n_defect), term_hi, tail_hi])
            return lb, ub

        self._get_bounds = get_bounds
        self._get_q = get_q

        # Set up OSQP with dummy initial bounds; updated before each solve
        lb0, ub0 = get_bounds(np.zeros(n))
        settings = {"verbose": False, _osqp_warm_start_kwarg(): self.warm_start}
        settings.update(self.osqp_settings)
        self._rho0 = float(settings.get("rho", 0.1))
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.csc_matrix(np.triu(P)),
            q=get_q(xf),
            A=sparse.csc_matrix(L),
            l=lb0,
            u=ub0,
            **settings,
        )

    def _osqp_solve(self, x0, r=None):
        if not self.warm_start:
            # OSQP adapts its step size rho during a solve and keeps it: start
            # each solve from the configured one, so that a solve depends on
            # its inputs alone (a batch member, a replay, a copy).
            self.solver.update_settings(rho=self._rho0)
        lb, ub = self._get_bounds(x0, r)
        if r is not None or self.reference_port:
            self.solver.update(q=self._get_q(self._xf if r is None else r), l=lb, u=ub)
        else:
            self.solver.update(l=lb, u=ub)
        return self.solver.solve(**_osqp_solve_kwargs())

    def _np_solve(self, time, state, x0, r=None):
        """Full primal vector [x_0, u_0, ..., x_{N-1}, u_{N-1}, slacks] of one
        solve.

        Meaningless unless the solve succeeded: on an infeasible QP OSQP returns
        its infeasibility certificate here.
        """
        return self._osqp_solve(x0, r).x

    def _np_command(self, time, state, x0, r=None):
        """Non-JAX solve called via pure_callback: (command, status, slack)."""
        sol = self._osqp_solve(x0, r)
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

        solved = status <= self.STATUS_SOLVED_INACCURATE
        slack = 0.0
        if solved and self._n_slack:
            slack = float(np.max(np.maximum(sol.x[self._n_z :], 0.0)))
            if slack > self._SLACK_TOL:
                status = self.STATUS_SOFTENED
        if solved:
            u = np.asarray(sol.x[self.n : self.n + self.m])
        else:
            u = np.zeros(self.m)
        # OSQP meets bounds only to its tolerance; the command meets them exactly
        u = np.clip(u, self._u_lb, self._u_ub)
        entry = MPCSolve(
            float(time),
            float(getattr(sol.info, "solve_time", float("nan"))),
            int(getattr(sol.info, "iter", 0)),
            int(status),
            slack,
        )
        # The simulator may evaluate a sample's solve more than once (when
        # the context is created and again at the first step): one entry per
        # sample time, the last.
        if self.solve_log and self.solve_log[-1].time == entry.time:
            self.solve_log[-1] = entry
        else:
            self.solve_log.append(entry)

        if not solved:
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
        elif status == self.STATUS_SOFTENED:
            warnings.warn(
                f"LinearDiscreteTimeMPC {self.name!r}: at t={float(time):g} the "
                f"state or output bounds cannot all be met; the solve exceeds "
                f"them by up to {slack:.3g} (slack) and the status port reads "
                f"{status}.",
                RuntimeWarning,
                stacklevel=2,
            )
        return (
            u.astype(self._result_template[0].dtype),
            np.int32(status),
            np.asarray(slack, dtype=self._result_template[2].dtype),
        )

    def _dummy_solve(self, _time, _state, *_inputs, **_params):
        """Return inf when time is inf (minor ODE steps guarding against OSQP errors)."""
        return (
            jnp.full(self._result_template[0].shape, jnp.inf),
            jnp.asarray(self.STATUS_FAILED, jnp.int32),
            jnp.zeros(()),
        )

    def _solve_sample(self, time, state, *inputs):
        args = (time, state, *inputs)
        return cond(jnp.isinf(time), self._dummy_solve, self._jax_solve, *args)

    def _command_output(self, time, state, **_params):
        return state.cache[self._solve_cache_index][0]

    def _status_output(self, time, state, **_params):
        return state.cache[self._solve_cache_index][1]

    def _slack_output(self, time, state, **_params):
        return state.cache[self._solve_cache_index][2]

    # ------------------------------------------------------------------
    # Solve-time report
    # ------------------------------------------------------------------

    def clear_solve_log(self) -> None:
        """Empty :attr:`solve_log` (before a run whose solves you will read)."""
        self.solve_log.clear()

    def solve_summary(self) -> dict:
        """The logged solves against the sample period: ``{"solves",
        "max_seconds", "mean_seconds", "period", "max_fraction_of_period",
        "softened", "failed"}``."""
        log = self.solve_log
        secs = np.array([s.seconds for s in log], dtype=float)
        status = np.array([s.status for s in log], dtype=int)
        out = {
            "solves": len(log),
            "max_seconds": float(np.max(secs)) if len(log) else float("nan"),
            "mean_seconds": float(np.mean(secs)) if len(log) else float("nan"),
            "period": float(self.dt),
        }
        out["max_fraction_of_period"] = out["max_seconds"] / float(self.dt)
        out["softened"] = int(np.sum(status == self.STATUS_SOFTENED))
        out["failed"] = int(
            np.sum((status == self.STATUS_INFEASIBLE) | (status == self.STATUS_FAILED))
        )
        return out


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
