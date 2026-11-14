# SPDX-License-Identifier: MIT

"""
PID autotoning (without a measurement filter) with constraints in the frequency domain.

See the following references for more details:

[1] Hast, M., Åström, K.J., Bernhardsson, B. and Boyd, S., 2013, July.
PID design by convex-concave optimization. In 2013 European Control Conference (ECC)
(pp. 4460-4465). IEEE.

[2] Soltesz, K., Grimholt, C. and Skogestad, S., 2017. Simultaneous design of
proportional–integral–derivative controller and measurement filter by optimisation.
IET Control Theory & Applications, 11(3), pp.341-348.
"""

import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import jaxonomy
from jaxonomy.lazy_loader import LazyLoader, LazyModuleAccessor
from jaxonomy.library import (
    PID,
    Abs,
    Adder,
    Integrator,
    LTISystem,
    Step,
)
from jaxonomy.library.state_estimators.utils import linearize_plant
from jaxonomy.simulation import SimulatorOptions

scipy = LazyLoader("scipy", globals(), "scipy")
NonlinearConstraint = LazyModuleAccessor(scipy, "optimize.NonlinearConstraint")
minimize = LazyModuleAccessor(scipy, "optimize.minimize")

ct = LazyLoader("ct", globals(), "control")
plt = LazyLoader("plt", globals(), "matplotlib.pyplot")

cyipopt = LazyLoader(
    "cyipopt",
    globals(),
    "cyipopt",
    error_message="cyipopt is not installed.",
)

nlopt = LazyLoader(
    "nlopt",
    globals(),
    "nlopt",
    error_message="nlopt is not installed.",
)

SCIPY_METHODS = {
    "scipy-slsqp": "SLSQP",
    "scipy-cobyla": "COBYLA",
    "scipy-trust-constr": "trust-constr",
}

NLOPT_METHODS_LOCAL = {
    "nlopt-slsqp": lambda: nlopt.LD_SLSQP,
    "nlopt-cobyla": lambda: nlopt.LN_COBYLA,
    "nlopt-ld_mma": lambda: nlopt.LD_MMA,
}

NLOPT_METHODS_GLOBAL = {
    "nlopt-isres": lambda: nlopt.GN_ISRES,
    "nlopt-ags": lambda: nlopt.GN_AGS,
    "nlopt-direct": lambda: nlopt.GN_ORIG_DIRECT,
}

NLOPT_METHODS = {**NLOPT_METHODS_LOCAL, **NLOPT_METHODS_GLOBAL}


@dataclass
class OptResults:
    x: np.ndarray | float
    fun: np.ndarray | float
    success: bool
    message: str
    Ms_realized: float = float("nan")
    Mt_realized: float = float("nan")


# The constraints are imposed this far (relative) below the requested Ms / Mt,
# so that the peak verified on the dense grid, which may sit between the
# constraint grid's points or carry the solver's constraint tolerance, still
# meets the request. 0.01 % is immaterial to a design and larger than what
# SLSQP, trust-constr and IPOPT leave on their grid; a peak above the request
# is a miss, however small.
_PEAK_MARGIN = 1e-4
# Rounds of constraint-grid refinement after a solve whose verified peak
# exceeds the request (an exchange method for the semi-infinite constraint).
_MAX_GRID_REFINEMENTS = 3


def make_closed_loop_pid_system(system, metric, kp=0.1, ki=0.1, kd=0.1, n=100):
    builder = jaxonomy.DiagramBuilder()

    pid = builder.add(PID(kp=kp, ki=ki, kd=kd, n=n, initial_state=0.0, name="pid"))
    plant = builder.add(system)

    err = builder.add(Adder(2, operators="+-", name="err"))
    ref = builder.add(Step(0.0, 1.0, 0.0, name="ref"))

    builder.connect(ref.output_ports[0], err.input_ports[0])
    builder.connect(plant.output_ports[0], err.input_ports[1])

    builder.connect(err.output_ports[0], pid.input_ports[0])
    builder.connect(pid.output_ports[0], plant.input_ports[0])

    integrator = builder.add(Integrator(initial_state=0.0, name="integrator"))
    if metric == "IAE":
        abs = builder.add(Abs(name="abs"))
        builder.connect(err.output_ports[0], abs.input_ports[0])
        builder.connect(abs.output_ports[0], integrator.input_ports[0])
    elif metric == "IE":
        builder.connect(err.output_ports[0], integrator.input_ports[0])
    else:
        raise ValueError("Invalid metric")

    builder.export_output(plant.output_ports[0], name="plant_output")
    diagram = builder.build(name="closed_loop_system")
    return pid, integrator, diagram


class AutoTuner:
    """
    PID autotuning (without a measurement filter) with constraints in the frequency
    domain.

    Supports only SISO systems.

    Supports only continuous-time plants (TODO: extend to discrete-time systems)

    Parameters:
        plant: LeafSystem or a Diagram.
            If plant is not an LTISystem, operating points x_op and u_op must be
            provided for linearization.
        n: int, optional
            Filter coefficient for the continuous-time PID controller
        sim_time: float, optional
            Simulation time for computation of the error metric. The metric's
            gradient comes from reverse-mode autodiff through the simulation,
            whose accuracy follows the solver tolerances as the metric does
            (not the number of adjoint checkpoints).
        metric: str, optional
            Error metric to be minimized. Options are "IAE" and "IE"
                "IAE": Integral of the absolute error
                "IE": Integral of the error
        x_op: np.ndarray, optional
            Operating point of state vector for linearization
        u_op: np.ndarray, optional
            Operating point of control vector for linearization
        pid_gains_0: list or Array, optional
            Initial guess for PID gains [kp, ki, kd]
        pid_gains_upper_bounds: list or Array, optional
            Upper bounds for PID gains [kp, ki, kd]. Lower bounds are set to 0
        Ms: float, optional
            Maximum sensitivity, the peak of |1 / (1 + L(jw))|
        Mt: float, optional
            Maximum complementary sensitivity, the peak of |L / (1 + L)|.
            Both peaks are taken on the loop L = P C with the PID block the
            tuner designs, C(s) = kp + ki/s + kd n s / (s + n), so the
            derivative filter `n` is included.
        add_filter: bool, optional
            Add measurement filter (currently not implemented)
        method: str, optional
            The method for optimization. Available options are:
                - "scipy-slsqp"
                - "scipy-cobyla"
                - "scipy-trust-constr"
                - "ipopt"
                - "nlopt-slsqp"
                - "nlopt-cobyla"
                - "nlopt-ld_mma"
                - "nlopt-isres"
                - "nlopt-ags"
                - "nlopt-direct"
        omega_grid: array, optional
            Frequencies (rad/s) at which the Ms and Mt constraints are imposed
            during optimization. By default the grid is derived from the
            plant's poles and zeros, the filter `n` and the PID zeros at the
            initial gains and at the upper bounds, spanning two decades
            beyond them; after each solve it is refined where the verified
            peak exceeds the request. A grid given here is used as is.

    Notes:

    The utilities `plot_freq_response`, `plot_time_response`, and
    `plot_freq_and_time_responses` can be used to visualize the frequency and time
    responses of the closed-loop system.

    Post initialization the `tune` method should be called to obtain the optimal PID
    gains. See `notebooks/opt_framework/pid_autotuning.ipynb` for an example.

    `tune` checks the design it returns: the realised peaks, those
    `loop_margins` finds on the loop with the PID block it designs, are in
    `res.Ms_realized` and `res.Mt_realized` (infinite when the closed loop is
    unstable). When either
    exceeds the request, or the closed loop is unstable, `res.success` is False
    and a warning names the peaks.

    """

    def __init__(
        self,
        plant,
        n=100,
        sim_time=2.0,
        metric="IAE",
        x_op=None,
        u_op=None,
        pid_gains_0=[1.0, 10.0, 0.1],
        pid_gains_upper_bounds=None,
        Ms=100.0,
        Mt=100.0,
        add_filter=False,  # NOTE: add measurement filter (currently not implemented)
        method="scipy-slsqp",
        omega_grid=None,
    ):
        if isinstance(plant, LTISystem):  # LTISystem includes TransferFunction
            linear_plant = plant
            linear_plant.create_context()
        else:
            if x_op is None or u_op is None:
                raise ValueError("Operating point x_op and u_op must be provided")

            _, linear_plant = linearize_plant(plant, x_op, u_op)

        if linear_plant.B.shape[1] != 1 or linear_plant.C.shape[0] != 1:
            raise ValueError("Plant must be SISO")

        self.A, self.B, self.C, self.D = (
            linear_plant.A,
            linear_plant.B,
            linear_plant.C,
            linear_plant.D,
        )

        self.pid, self.integrator, self.diagram = make_closed_loop_pid_system(
            linear_plant,
            metric,
            n=n,
        )

        self.lb = [0.0] * 3
        if pid_gains_upper_bounds is None:
            self.ub = [jnp.inf] * 3
        else:
            self.ub = pid_gains_upper_bounds

        self.base_context = self.diagram.create_context()

        self.n = n
        self.sim_time = sim_time
        self.metric = metric
        self.pid_gains_0 = pid_gains_0
        self.Ms = Ms
        self.Mt = Mt
        self.add_filter = add_filter
        self.method = method

        self._refine_grid = omega_grid is None
        if omega_grid is None:
            omega_grid = self._default_omega_grid()
        self.omega_grid = jnp.sort(jnp.asarray(omega_grid, dtype=float).ravel())
        self.options = SimulatorOptions(
            enable_autodiff=True,
            max_major_step_length=0.01,  # rtol=1e-08, atol=1e-10
        )

        self.circle_constraint_vectorized = jax.vmap(
            self.circle_constraint_, in_axes=(None, None, None, 0, None, None)
        )  # Deprecated

        self.Ps_vectorized = jax.vmap(self.Ps, in_axes=0)
        self.Cs_vectorized = jax.vmap(self.Cs, in_axes=(None, None, None, 0))
        self.vec_absolute = jax.vmap(jnp.absolute)

    @partial(jax.jit, static_argnums=(0,))
    def objective(self, pid_params):
        kp, ki, kd = pid_params
        pid_subcontext = self.base_context[self.pid.system_id].with_parameters(
            {"kp": kp, "ki": ki, "kd": kd}
        )
        context = self.base_context.with_subcontext(self.pid.system_id, pid_subcontext)
        sol = jaxonomy.simulate(
            self.diagram, context, (0.0, self.sim_time), options=self.options
        )
        return self.integrator.output_ports[0].eval(sol.context) / self.sim_time

    @partial(jax.jit, static_argnums=(0,))
    def Ps(self, s):
        P = (
            self.C @ jnp.linalg.inv(s * jnp.eye(self.A.shape[0]) - self.A) @ self.B
            + self.D
        )
        return P[0, 0]

    @partial(jax.jit, static_argnums=(0,))
    def Cs(self, kp, ki, kd, s):
        # The PID block's own transfer function, derivative filter included.
        return kp + ki / s + kd * self.n * s / (s + self.n)

    @partial(jax.jit, static_argnums=(0,))
    def circle_constraint_(self, kp, ki, kd, omega, c, r):
        """Deprecated: this is needed for `self.constraints_` which is deprecated
        and replaced by `self.constraints`.
        """
        s = omega * 1.0j
        L = self.Ps(s) * self.Cs(kp, ki, kd, s)
        return jnp.absolute(L - c) - r

    @partial(jax.jit, static_argnums=(0,))
    def constraints_(self, pid_params):
        """Deprecated: replaced by `self.constraints`"""
        kp, ki, kd = pid_params
        Ms, Mt = self.Ms, self.Mt
        g_Ms = self.circle_constraint_vectorized(
            kp, ki, kd, self.omega_grid, -1.0, 1.0 / Ms
        )
        g_Mt = self.circle_constraint_vectorized(
            kp, ki, kd, self.omega_grid, -(Mt**2) / (Mt**2 - 1.0), Mt / (Mt**2 - 1.0)
        )
        return jnp.array([jnp.min(g_Ms), jnp.min(g_Mt)])

    def constraints(self, pid_params):
        """[Ms - max|S|, Mt - max|T|] over `self.omega_grid`; >= 0 when met."""
        return self._constraints_on_grid(pid_params, self.omega_grid)

    @partial(jax.jit, static_argnums=(0,))
    def _constraints_on_grid(self, pid_params, omega_grid):
        kp, ki, kd = pid_params
        S_grid = 1.0 / (
            1.0
            + self.Ps_vectorized(omega_grid * 1.0j)
            * self.Cs_vectorized(kp, ki, kd, omega_grid * 1.0j)
        )
        T_grid = 1.0 - S_grid

        S_grid = self.vec_absolute(S_grid)
        T_grid = self.vec_absolute(T_grid)

        return jnp.array(
            [
                self.Ms * (1.0 - _PEAK_MARGIN) - jnp.max(S_grid),
                self.Mt * (1.0 - _PEAK_MARGIN) - jnp.max(T_grid),
            ]
        )

    # ------------------------------------------------------------------
    # Frequency grids and verification of the realised design (numpy)
    # ------------------------------------------------------------------

    def _plant_matrices(self):
        return tuple(np.asarray(m, dtype=float) for m in (self.A, self.B, self.C, self.D))

    def _characteristic_frequencies(self, gain_sets):
        """|poles| and |zeros| of the plant, the filter `n`, and the |zeros|
        of the PID for each gain triple in `gain_sets`."""
        A, B, C, D = self._plant_matrices()
        num = np.atleast_1d(scipy.signal.ss2tf(A, B, C, D)[0][0])
        # Leading numerator terms at roundoff level of the largest are zeros of
        # a lower-degree numerator; kept, they read as spurious far-out zeros.
        num = num[np.argmax(np.abs(num) > 1e-9 * np.abs(num).max()) :]
        zeros, poles = np.roots(num), np.linalg.eigvals(A)
        freqs = [np.abs(poles), np.abs(zeros), np.array([float(self.n)])]
        for kp, ki, kd in gain_sets:
            # numerator of kp + ki/s + kd n s/(s+n) over s (s + n)
            num = [kp + kd * self.n, kp * self.n + ki, ki * self.n]
            if np.all(np.isfinite(num)) and np.any(num):
                freqs.append(np.abs(np.roots(np.trim_zeros(num, "f"))))
        freqs = np.concatenate(freqs)
        return freqs[np.isfinite(freqs) & (freqs > 0)]

    @staticmethod
    def _log_grid(freqs, decades_beyond, points_per_decade):
        lo = np.log10(freqs.min()) - decades_beyond
        hi = np.log10(freqs.max()) + decades_beyond
        return np.logspace(lo, hi, int(np.ceil((hi - lo) * points_per_decade)) + 1)

    def _default_omega_grid(self):
        gain_sets = [np.asarray(self.pid_gains_0, dtype=float)]
        if np.all(np.isfinite(np.asarray(self.ub, dtype=float))):
            gain_sets.append(np.asarray(self.ub, dtype=float))
        freqs = self._characteristic_frequencies(gain_sets)
        # Peaks of |S| and |T| sit where |L| is near 1, between the slowest
        # and the fastest of these frequencies for gains near the ones given;
        # two decades on each side cover that, and the verification after
        # each solve refines the grid wherever a peak still falls between or
        # beyond its points.
        return self._log_grid(freqs, decades_beyond=2, points_per_decade=100)

    def _loop_response(self, pid_params, omega):
        """L(jw) of the plant and the PID block (filter `n` included)."""
        A, B, C, D = self._plant_matrices()
        kp, ki, kd = (float(g) for g in pid_params)
        s = 1j * np.asarray(omega, dtype=float)
        X = np.linalg.solve(
            s[:, None, None] * np.eye(A.shape[0]) - A,
            np.broadcast_to(B, (s.size,) + B.shape).astype(complex),
        )
        P = (C @ X)[:, 0, 0] + D[0, 0]
        return P * (kp + ki / s + kd * self.n * s / (s + self.n))

    def _closed_loop_poles(self, pid_params):
        A, B, C, D = self._plant_matrices()
        kp, ki, kd = (float(g) for g in pid_params)
        n = float(self.n)
        if ki == 0.0:
            # Without integral action the PID's integrator state does not
            # reach the output; leave that hidden mode at s = 0 out.
            Ac, Bc, Cc = np.array([[-n]]), np.array([[1.0]]), np.array([[-kd * n * n]])
        else:
            Ac = np.array([[0.0, 1.0], [0.0, -n]])
            Bc = np.array([[0.0], [1.0]])
            Cc = np.array([[ki * n, (kp * n + ki) - (kp + kd * n) * n]])
        Dc = kp + kd * n
        m = 1.0 / (1.0 + Dc * D[0, 0])
        A_cl = np.block(
            [
                [A - m * Dc * B @ C, m * B @ Cc],
                [-Bc @ (C - m * Dc * D[0, 0] * C), Ac - m * D[0, 0] * Bc @ Cc],
            ]
        )
        return np.linalg.eigvals(A_cl)

    def _loop(self, pid_params):
        """The loop ``L = P C`` with the PID block the tuner designs, as a
        :class:`LinearizedSystem` (PID states first, then the plant's)."""
        from ..library import LinearizedSystem

        kp, ki, kd = (float(g) for g in np.asarray(pid_params, dtype=float))
        n = float(self.n)
        Ac = np.array([[0.0, 1.0], [0.0, -n]])
        Bc = np.array([[0.0], [1.0]])
        Cc = np.array([[ki * n, (kp * n + ki) - (kp + kd * n) * n]])
        Dc = np.array([[kp + kd * n]])
        Ap, Bp, Cp, Dp = self._plant_matrices()
        Bp, Cp, Dp = Bp.reshape(-1, 1), Cp.reshape(1, -1), Dp.reshape(1, 1)
        npl = Ap.shape[0]
        A = np.block([[Ac, np.zeros((2, npl))], [Bp @ Cc, Ap]])
        B = np.vstack([Bc, Bp @ Dc])
        C = np.hstack([Dp @ Cc, Cp])
        return LinearizedSystem(A, B, C, Dp @ Dc, {})

    def _realized_peaks(self, pid_params):
        """Verified (Ms, w_Ms, Mt, w_Mt) of a design, from
        :func:`~jaxonomy.library.loop_margins` on the loop it builds (which
        samples every open- and closed-loop pole and zero frequency, so a
        lightly damped peak is not stepped over); Ms = Mt = inf if the
        closed loop is unstable."""
        from ..library import loop_margins

        m = loop_margins(self._loop(pid_params))
        if not m.closed_loop_stable:
            return np.inf, np.nan, np.inf, np.nan
        return (
            float(m.sensitivity_peak), float(m.sensitivity_peak_frequency),
            float(m.complementary_sensitivity_peak),
            float(m.complementary_sensitivity_peak_frequency),
        )

    def tune(self):
        x0 = jnp.array(self.pid_gains_0)
        grid = np.asarray(self.omega_grid)
        rounds = _MAX_GRID_REFINEMENTS if self._refine_grid else 0
        print(f"Tuning with {self.method}")
        for _ in range(rounds + 1):
            res = self._solve(x0, jnp.asarray(grid))
            Ms_r, w_Ms, Mt_r, w_Mt = self._realized_peaks(res.x)
            missed = [
                w
                for asked, got, w in ((self.Ms, Ms_r, w_Ms), (self.Mt, Mt_r, w_Mt))
                if got > asked and np.isfinite(w)
            ]
            if not missed:
                break
            # Impose the constraints where the verified peak exceeded them,
            # densely around it, and solve again from the design found.
            patches = [w * np.logspace(-0.1, 0.1, 41) for w in missed]
            grid = np.unique(np.concatenate([grid, *patches]))
            x0 = jnp.asarray(res.x)
        self.omega_grid = jnp.asarray(grid)

        res.Ms_realized, res.Mt_realized = Ms_r, Mt_r
        problems = []
        if not np.isfinite(Ms_r):
            problems.append("the closed loop is unstable")
        else:
            if Ms_r > self.Ms:
                problems.append(f"sensitivity peak {Ms_r:.4g} > Ms = {self.Ms:.4g}")
            if Mt_r > self.Mt:
                problems.append(
                    f"complementary sensitivity peak {Mt_r:.4g} > Mt = {self.Mt:.4g}"
                )
        if problems:
            note = "AutoTuner design misses its constraints: " + "; ".join(problems)
            res.success = False
            res.message = f"{note} (solver: {res.message})"
            warnings.warn(note, stacklevel=2)
        return res.x, res

    def _solve(self, x0, omega_grid):
        bounds = list(zip(self.lb, self.ub))

        obj = jax.jit(self.objective)

        def constraints(pid_params):
            return self._constraints_on_grid(pid_params, omega_grid)

        cons = jax.jit(constraints)

        obj_grad = jax.grad(self.objective)
        obj_hess = jax.jit(jax.hessian(self.objective))

        cons_jac = jax.jit(jax.jacfwd(constraints))

        if self.method in SCIPY_METHODS:
            constraints_scipy = NonlinearConstraint(cons, 0.0, jnp.inf, jac=cons_jac)

            res = minimize(
                obj,
                x0,
                jac=obj_grad,
                method=SCIPY_METHODS[self.method],
                bounds=bounds,
                constraints=constraints_scipy,
                options={"maxiter": 100},
            )

        elif self.method == "ipopt":
            cons_hess = jax.hessian(constraints)
            cons_hess_vp = jax.jit(
                lambda x, v: jnp.sum(
                    # pylint: disable-next=not-callable
                    jnp.multiply(v[:, jnp.newaxis, jnp.newaxis], cons_hess(x)),
                    axis=0,
                )
            )

            constraints_ipopt = [
                {"type": "ineq", "fun": cons, "jac": cons_jac, "hess": cons_hess_vp}
            ]

            res = cyipopt.minimize_ipopt(
                obj,
                x0=x0,
                jac=obj_grad,
                hess=obj_hess,
                constraints=constraints_ipopt,
                bounds=bounds,
                options={
                    "max_iter": 500,
                    "disp": 5,
                },
            )

        elif self.method in NLOPT_METHODS:
            if self.method in NLOPT_METHODS_GLOBAL and any(
                ub == jnp.inf for ub in self.ub
            ):
                raise ValueError(
                    f"Method {self.method} requires finite upper bounds for all "
                    "parameters. Please specify `pid_gains_upper_bounds`."
                )

            # Define the objective function for nlopt
            def nlopt_obj(x, grad):
                if grad.size > 0:
                    grad[:] = obj_grad(jnp.array(x))
                # pylint: disable-next=not-callable
                return float(obj(jnp.array(x)))

            # Define the objective function for nlopt
            def nlopt_cons(result, x, grad):
                if grad.size > 0:
                    # pylint: disable-next=not-callable
                    grad[:, :] = -cons_jac(jnp.array(x))
                # pylint: disable-next=not-callable
                result[:] = -cons(jnp.array(x))

            # Initialize nlopt optimizer
            method = NLOPT_METHODS[self.method]()
            opt = nlopt.opt(method, len(x0))

            # Set the objective function
            opt.set_min_objective(nlopt_obj)

            # Set the constraints
            opt.add_inequality_mconstraint(nlopt_cons, [1e-6, 1e-06])

            # Set the bounds
            lower_bounds, upper_bounds = zip(*bounds)
            opt.set_lower_bounds(lower_bounds)
            opt.set_upper_bounds(upper_bounds)

            # Set stopping criteria
            opt.set_maxeval(500)
            opt.set_ftol_rel(1e-5)
            opt.set_xtol_rel(1e-6)
            opt.set_maxtime(30.0)

            # Run the optimization
            x_opt = opt.optimize(x0)
            print(f"{x_opt=}")
            minf = opt.last_optimum_value()

            nlopt_success_codes = {
                nlopt.SUCCESS: "SUCCESS",
                nlopt.STOPVAL_REACHED: "STOPVAL_REACHED",
                nlopt.FTOL_REACHED: "FTOL_REACHED",
                nlopt.XTOL_REACHED: "XTOL_REACHED",
                nlopt.MAXEVAL_REACHED: "MAXEVAL_REACHED",
                nlopt.MAXTIME_REACHED: "MAXTIME_REACHED",
            }

            nlopt_error_codes = {
                nlopt.FAILURE: "FAILURE",
                nlopt.INVALID_ARGS: "INVALID_ARGS",
                nlopt.OUT_OF_MEMORY: "OUT_OF_MEMORY",
                nlopt.ROUNDOFF_LIMITED: "ROUNDOFF_LIMITED",
                nlopt.FORCED_STOP: "FORCED_STOP",
            }

            nlopt_status_codes = {**nlopt_success_codes, **nlopt_error_codes}

            res = OptResults(
                x=x_opt,
                fun=minf,
                success=opt.last_optimize_result() in nlopt_success_codes,
                message=nlopt_status_codes[opt.last_optimize_result()],
            )

        else:
            raise ValueError("Invalid method")
        return res

    def plot_freq_response(
        self, pid_params, plant_tf_num, plant_tf_den, Ms=None, Mt=None
    ):
        if Ms is None:
            Ms = self.Ms

        if Mt is None:
            Mt = self.Mt

        kp, ki, kd = pid_params
        n = self.n  # the PID block's derivative filter, as in the constraints
        Cs = ct.TransferFunction(
            [kp + kd * n, kp * n + ki, ki * n], [1, n, 0], name="PID"
        )
        Ps = ct.TransferFunction(plant_tf_num, plant_tf_den, name="Plant")

        # Plot Gang of Four transfer functions
        fig1 = plt.figure()
        ct.gangof4_plot(Ps, Cs, omega=self.omega_grid)

        axs = fig1.get_axes()

        axs[3].set_title(r"$T = \dfrac{PC}{1+PC}$")
        axs[1].set_title(r"$PS = \dfrac{P}{1+PC}$")
        axs[2].set_title(r"$CS = \dfrac{C}{1+PC}$")
        axs[0].set_title(r"$S = \dfrac{1}{1+PC}$")

        if Ms is not None:
            axs[0].hlines(
                Ms,
                self.omega_grid.min(),
                self.omega_grid.max(),
                colors="r",
                linestyles="--",
            )

        if Mt is not None:
            axs[3].hlines(
                Mt,
                self.omega_grid.min(),
                self.omega_grid.max(),
                colors="b",
                linestyles="--",
            )

        # Set x-axis labels for the bottom plots
        axs[2].set_xlabel("Frequency (rad/sec)")
        axs[3].set_xlabel("Frequency (rad/sec)")

        fig1.tight_layout()
        fig1.suptitle("Frequency domain response")

        # Plot Nyquist plot
        fig2 = plt.figure()
        ct.nyquist_plot(
            Ps * Cs, omega=self.omega_grid, warn_nyquist=False, warn_encirclements=False
        )
        axs = fig2.get_axes()
        ax = axs[0]

        def gen_circle_points(c, r):
            t = jnp.linspace(-jnp.pi / 2, jnp.pi / 2, 100)
            return jnp.array([c + r * jnp.cos(t), r * jnp.sin(t)])

        if Ms is not None:
            c1, r1 = -1.0, 1.0 / Ms
            xc1, yc1 = gen_circle_points(c1, r1)
            ax.plot(xc1, yc1, "r--")

        if Mt is not None:
            c2, r2 = -(Mt**2) / (Mt**2 - 1.0), Mt / (Mt**2 - 1.0)
            xc2, yc2 = gen_circle_points(c2, r2)
            ax.plot(xc2, yc2, "b--")

        ax.set_title("Nyquist Plot")
        fig2.tight_layout()

        return fig1, fig2

    def plot_time_response(self, pid_params):
        kp, ki, kd = pid_params
        pid_subcontext = self.base_context[self.pid.system_id].with_parameters(
            {"kp": kp, "ki": ki, "kd": kd}
        )
        context = self.base_context.with_subcontext(self.pid.system_id, pid_subcontext)

        recorded_signals = {
            "objective": self.diagram["integrator"].output_ports[0],
            "ref": self.diagram["ref"].output_ports[0],
            "plant": self.diagram.output_ports[0],
            "pid": self.diagram["pid"].output_ports[0],
        }

        sol = jaxonomy.simulate(
            self.diagram,
            context,
            (0.0, self.sim_time),
            recorded_signals=recorded_signals,
        )

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1)

        ax1.plot(sol.time, sol.outputs["plant"], label=r"plant: $y$")
        ax1.plot(sol.time, sol.outputs["ref"], label=r"reference: $y_r$")
        ax2.plot(
            sol.time,
            sol.outputs["objective"] / self.sim_time,
            label=f"objective: {self.metric}",
        )
        ax3.plot(sol.time, sol.outputs["pid"], label=r"pid-control: $u$")

        ax3.set_xlabel("Time (s)")
        for ax in (ax1, ax2, ax3):
            ax.legend()

        fig.suptitle("Time domain response")
        fig.tight_layout()

        print(
            f"objective = "
            f"{self.integrator.output_ports[0].eval(sol.context)/self.sim_time}"
        )
        return fig

    def plot_freq_and_time_responses(
        self, pid_params, plant_tf_num, plant_tf_den, Ms=None, Mt=None
    ):
        fig1, fig2 = self.plot_freq_response(
            pid_params, plant_tf_num, plant_tf_den, Ms, Mt
        )
        fig3 = self.plot_time_response(pid_params)
        return fig1, fig2, fig3


@dataclass
class GainSchedule:
    """PID gains tuned at each operating point of a schedule; see
    :func:`tune_gain_schedule`.

    Attributes:
        points: The scheduling variable at each point, increasing.
        gains: ``(P, 3)`` array of ``kp, ki, kd`` at each point.
        trims: The :class:`~jaxonomy.library.OperatingPoint` of each point
            (``findop`` vmapped over the points: fields carry the point axis
            first).
        plants: The plant linearized at each trim, a
            :class:`~jaxonomy.library.LinearizedSystem` family (matrices
            carry the point axis first).
        results: The tuner's result at each point (``success``,
            ``Ms_realized``, ``Mt_realized``, ...).
        margins: :func:`~jaxonomy.library.loop_margins` of each point's loop,
            the PID block's design on that point's plant.
        Ms, Mt: The peaks asked at every point.
    """

    points: np.ndarray
    gains: np.ndarray
    trims: object
    plants: object
    results: tuple
    margins: tuple
    Ms: float
    Mt: float

    @property
    def passed(self) -> np.ndarray:
        """Per point: the trim converged, the tuner succeeded and its loop is
        stable with both peaks within the request."""
        conv = np.atleast_1d(np.asarray(self.trims.converged))
        return np.array([
            bool(c) and bool(r.success) and bool(m.closed_loop_stable)
            and m.sensitivity_peak <= self.Ms
            and m.complementary_sensitivity_peak <= self.Mt
            for c, r, m in zip(conv, self.results, self.margins)
        ])

    def table(self, gain: str, interpolation: str = "linear", **kwargs):
        """A :class:`~jaxonomy.library.LookupTable1d` of ``gain`` (``"kp"``,
        ``"ki"`` or ``"kd"``) over the scheduling variable, to feed a PID's
        dynamic gain port (e.g. ``PIDController2DOF(kp_dynamic=True)``)."""
        from ..library import LookupTable1d

        k = ("kp", "ki", "kd").index(gain)
        kwargs.setdefault("name", f"{gain}_table")
        return LookupTable1d(self.points, self.gains[:, k], interpolation, **kwargs)

    def tables(self, interpolation: str = "linear") -> dict:
        """``{"kp": table, "ki": table, "kd": table}``; see :meth:`table`."""
        return {g: self.table(g, interpolation) for g in ("kp", "ki", "kd")}


def tune_gain_schedule(
    plant,
    base_context,
    schedule_output,
    points,
    *,
    input_port=None,
    output_port=None,
    Ms: float,
    Mt: float,
    n: float = 100,
    sim_time: float = 2.0,
    metric: str = "IAE",
    pid_gains_0=(1.0, 10.0, 0.1),
    pid_gains_upper_bounds=None,
    method: str = "scipy-slsqp",
) -> GainSchedule:
    """Tune a PID at each operating point of a gain schedule, and check each.

    At every value of ``points`` the plant is trimmed with
    ``schedule_output`` held at that value and ``input_port`` free
    (:func:`~jaxonomy.library.findop`, vmapped over the points), linearized
    from ``input_port`` to ``output_port`` at each trim
    (:func:`~jaxonomy.linearize`, vmapped over the trims), and an
    :class:`AutoTuner` with the given peaks designs the PID on each linear
    model, starting from the previous point's gains. Each design is checked
    with :func:`~jaxonomy.library.loop_margins` on its own point's loop.

    Args:
        plant: The plant, a system with ``input_port`` (the command) and
            ``schedule_output`` among its ports.
        base_context: A context of ``plant``, the starting guess of the
            trims.
        schedule_output: The output port the schedule is over (held at each
            point by the trim).
        points: Increasing values of the scheduling variable.
        input_port: The command input; the plant's only input by default.
        output_port: The controlled output; ``schedule_output`` by default.
        Ms, Mt, n, sim_time, metric, pid_gains_0, pid_gains_upper_bounds,
            method: As for :class:`AutoTuner`, at every point.

    Returns:
        A :class:`GainSchedule`: the gains, trims, plants, tuner results and
        margins per point, ``passed`` per point, and the gain tables.
    """
    from ..library import findop, loop_margins
    from ..library.linear_system import linearize

    points = np.asarray(points, dtype=float).ravel()
    if points.size < 2 or np.any(np.diff(points) <= 0):
        raise ValueError("tune_gain_schedule: points must be at least two increasing values.")
    if input_port is None:
        if len(plant.input_ports) != 1:
            raise ValueError("tune_gain_schedule: pass input_port for a plant with several inputs.")
        input_port = plant.input_ports[0]
    output_port = schedule_output if output_port is None else output_port

    def trim(p):
        return findop(
            plant, base_context, input_port=input_port,
            output_targets={schedule_output: p}, free_inputs=input_port,
        )

    trims = jax.vmap(trim)(jnp.asarray(points))

    def lin(x, u):
        return linearize(
            plant, base_context.with_continuous_state(x), input_port=input_port,
            output_port=output_port, input_value=u,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # each trim's equilibrium is checked below
        plants = jax.vmap(lin)(trims.x, trims.u)

    gains, results, margins = [], [], []
    start = list(pid_gains_0)
    for i in range(points.size):
        model = LTISystem(
            *[np.asarray(M)[i] for M in (plants.A, plants.B, plants.C, plants.D)],
            name="plant",
        )
        tuner = AutoTuner(
            model, n=n, sim_time=sim_time, metric=metric, pid_gains_0=start,
            pid_gains_upper_bounds=pid_gains_upper_bounds, Ms=Ms, Mt=Mt,
            method=method,
        )
        g, res = tuner.tune()
        g = np.asarray(g, dtype=float)
        gains.append(g)
        results.append(res)
        margins.append(loop_margins(tuner._loop(g)))
        start = list(g)
    return GainSchedule(
        points=points, gains=np.stack(gains), trims=trims, plants=plants,
        results=tuple(results), margins=tuple(margins), Ms=float(Ms), Mt=float(Mt),
    )
