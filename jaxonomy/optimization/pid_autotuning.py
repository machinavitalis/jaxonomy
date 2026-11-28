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

import copy
import dataclasses
import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import jaxonomy
from jaxonomy.lazy_loader import LazyLoader, LazyModuleAccessor
from jax.flatten_util import ravel_pytree

from jaxonomy.framework import Diagram
from jaxonomy.library import (
    PID,
    Abs,
    Adder,
    Constant,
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


@dataclass
class StepTarget:
    """A reference step of the loop the PID will run, and what it must meet.

    With ``AutoTuner(step=StepTarget(...))`` the tuner closes the plant it
    was given (not its linearisation) with the PID it designs, output limits
    and anti-windup included::

        ref --(+)--> PID --(+ bias)--> plant --> y
              ^-                               |
              +--------------------------------+

    and steps the reference from ``initial_value`` to ``final_value`` at
    ``t = 0``, the plant starting in state ``x0`` and the PID's integrator at
    zero. The design minimises this step's integrated absolute error, keeps
    the peaks on the linear loop, and fails unless its step meets the
    targets given (``None``: not checked).

    Attributes:
        final_value: The reference after the step.
        initial_value: The reference before it; the plant's output at
            ``x0`` by default.
        x0: The plant's state at ``t = 0``, flattened as ``x_op`` is:
            ``x_op`` by default (zeros for an ``LTISystem`` plant).
        bias: Added to the PID's output to make the plant's input (a
            feedforward, such as the input at the operating point). The
            PID's output limits apply to the input, bias included.
        duration: The run, in seconds; ``sim_time`` by default.
        overshoot: Largest overshoot, in percent of the step.
        settling_time: Latest settling time, in seconds.
        settling_band: The settling band, a fraction of the step.
        rise_time: Latest 10-90 % rise time, in seconds.
        rtol, atol: Solver tolerances of the step's runs.
        sample_interval: The step's metrics are read on this grid (s).
    """

    final_value: float
    initial_value: float | None = None
    x0: object = None
    bias: float = 0.0
    duration: float | None = None
    overshoot: float | None = None
    settling_time: float | None = None
    settling_band: float = 0.02
    rise_time: float | None = None
    rtol: float = 1e-6
    atol: float = 1e-8
    sample_interval: float = 1e-3


@dataclass
class StepCheck:
    """A design checked on the loop it will run; see :meth:`AutoTuner.check`.

    Attributes:
        gains: ``[kp, ki, kd]``.
        margins: :func:`~jaxonomy.library.loop_margins` of the linear loop.
        step: :func:`~jaxonomy.library.step_metrics` of the step on the
            plant itself, limits and anti-windup included; ``None`` without
            a :class:`StepTarget`.
        linear_step: The same step's metrics on the linear loop, which
            knows no limit.
        windup_overshoot: How far ``step``'s overshoot exceeds the linear
            loop's own, in percent of the step (0 when it does not).
        problems: Each target the design misses, in words; empty when it
            meets them all.

    ``phase_margin``, ``gain_margin_db`` and ``sensitivity_peak`` read the
    linear loop's margins, and ``robustness`` holds each part of the
    robustness floor (``Ms <= 2``, a gain margin of at least 6 dB) the design
    is under, whatever it was asked for: a design can meet its targets and
    be fragile.
    """

    gains: np.ndarray
    margins: object
    step: object = None
    linear_step: object = None
    windup_overshoot: float = float("nan")
    problems: list = None

    @property
    def met(self) -> bool:
        return not self.problems

    @property
    def phase_margin(self) -> float:
        """The linear loop's phase margin (degrees)."""
        return float(self.margins.phase_margin)

    @property
    def gain_margin_db(self) -> float:
        """The linear loop's gain margin (dB)."""
        return float(self.margins.gain_margin_db)

    @property
    def sensitivity_peak(self) -> float:
        """The linear loop's sensitivity peak Ms."""
        return float(self.margins.sensitivity_peak)

    @property
    def robustness(self) -> list:
        """Each part of the robustness floor the design is under, in words;
        empty when it clears the floor."""
        m = self.margins
        if m.closed_loop_stable is False:
            return ["the closed loop is unstable"]
        out = []
        if not m.sensitivity_peak <= ROBUSTNESS_FLOOR_MS:
            out.append(f"sensitivity peak {m.sensitivity_peak:.4g} > {ROBUSTNESS_FLOOR_MS:g}")
        if not m.gain_margin_db >= ROBUSTNESS_FLOOR_GAIN_MARGIN_DB:
            out.append(f"gain margin {m.gain_margin_db:.3g} dB < {ROBUSTNESS_FLOOR_GAIN_MARGIN_DB:g} dB")
        return out


@dataclass
class FilterChoice:
    """The derivative filter chosen against measurement noise; see
    :meth:`AutoTuner.filter_for_noise`.

    Attributes:
        n: The chosen filter coefficient (rad/s), or None when no ``n``
            tried meets the budgets.
        met: True when one does.
        effort_rms: ``{n: RMS of the plant input}`` under the noise.
        phase_margin: ``{n: phase margin}`` of the linear loop (degrees).
        phase_margin_ideal: The same gains' phase margin with an
            unfiltered derivative.
        phase_margin_loss: ``phase_margin_ideal - phase_margin[n]``.
    """

    n: float | None
    met: bool
    effort_rms: dict
    phase_margin: dict
    phase_margin_ideal: float
    phase_margin_loss: float


@dataclass
class StepSearch:
    """The tuner's search for the fastest step; see :meth:`AutoTuner.search`.

    Attributes:
        best: The :class:`StepCheck` of the design that settles first among
            those meeting the linear constraints and the overshoot target.
        met: True when ``best`` meets every target.
        evaluated: Gain sets tried.
        feasible: Of those, how many meet the linear constraints (stable,
            peaks, phase margin), each run on the plant.
        gains: ``(feasible, 3)`` array of those gain sets.
        settling_times, overshoots: Their step's settling time (s) and
            overshoot (%).
        notch: When `tune`'s search misses and the plant has a lightly
            damped mode, the :class:`NotchSuggestion` at it; else None.
    """

    best: StepCheck
    met: bool
    evaluated: int
    feasible: int
    gains: np.ndarray
    settling_times: np.ndarray
    overshoots: np.ndarray
    notch: object = None


@dataclass(frozen=True)
class LightlyDampedMode:
    """A lightly damped pair of the linear plant's poles.

    Attributes:
        frequency: Natural frequency (rad/s).
        damping: Damping ratio.
    """

    frequency: float
    damping: float


@dataclass
class NotchSuggestion:
    """A notch at the lightly damped mode that limits the gains, and the
    design the tuner finds behind it; see :meth:`AutoTuner.suggest_notch`.
    The tuner never adds it: the caller places :meth:`blocks` to accept it.

    Attributes:
        mode: The :class:`LightlyDampedMode` the notch sits at.
        numerator, denominator: The notch's transfer function, highest
            power first: zeros on the mode, poles at its frequency with
            damping 0.7, unity gain at DC and at high frequency.
        search: The :class:`StepSearch` of the loop with the notch on the
            controller output; None when no gains met the linear
            constraints there.
        tuner: The :class:`AutoTuner` of that loop (``output_filter`` the
            notch).
    """

    mode: LightlyDampedMode
    numerator: tuple
    denominator: tuple
    search: object
    tuner: object

    @property
    def met(self) -> bool:
        """True when the design behind the notch meets every target."""
        return self.search is not None and self.search.met

    @property
    def gains(self) -> np.ndarray:
        """``[kp, ki, kd]`` of the design behind the notch."""
        return self.search.best.gains

    @property
    def check(self) -> StepCheck:
        """That design's :class:`StepCheck`: the step, margins and peaks."""
        return self.search.best

    def blocks(self, kind="PID", **kwargs) -> list:
        """The design as blocks: ``[pid, notch]``, a PID block and a
        ``TransferFunction``, the PID's output into the notch and the
        notch's output to the plant; see :meth:`AutoTuner.blocks`."""
        return self.tuner.blocks(self.gains, kind, **kwargs)


@dataclass
class SetpointWeights:
    """A 2-DOF PID's setpoint weights tuned for the step; see
    :meth:`AutoTuner.tune_setpoint_weights`.

    Attributes:
        b: Weight of the setpoint in the proportional term.
        c: Weight of the setpoint in the derivative term (1, untuned,
            without a derivative gain).
        gains: ``[kp, ki, kd]``, the feedback gains the weights were tuned
            for.
        dt: The 2-DOF PID's sample period.
        step: :func:`~jaxonomy.library.step_metrics` of the step on the
            plant with these weights.
        baseline: The same step with ``b = c = 1`` (the 1-DOF PID).
        margins: :func:`~jaxonomy.library.loop_margins` of the linear loop
            of the gains: the weights do not enter the feedback path, so
            they hold for every ``b`` and ``c``.
        weights: Every ``(b, c)`` tried, shape ``(k, 2)``.
        overshoots, settling_times: Their steps' overshoot (%) and settling
            time (s).
        problems: Each target of the step the chosen weights miss, in
            words; empty when they meet them all.
    """

    b: float
    c: float
    gains: np.ndarray
    dt: float
    step: object
    baseline: object
    margins: object
    weights: np.ndarray
    overshoots: np.ndarray
    settling_times: np.ndarray
    problems: list

    @property
    def met(self) -> bool:
        return not self.problems


# Overshoots within this many percent of the step of the least one tie, and
# the step that settles first is taken among them.
_OVERSHOOT_TIE_PCT = 0.1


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
# The robustness floor a checked design is reported against, whatever it was
# asked for: a sensitivity peak of at most 2 (the usual range is 1.2 to 2)
# and a gain margin of at least 6 dB. Ms <= 2 alone implies a gain margin of
# 2 (6.02 dB) and a phase margin of 29 degrees.
ROBUSTNESS_FLOOR_MS = 2.0
ROBUSTNESS_FLOOR_GAIN_MARGIN_DB = 6.0
# A pair of plant poles at most this damped is a lightly damped mode, and a
# suggested notch's poles are damped this much.
_LIGHT_DAMPING = 0.1
_NOTCH_POLE_DAMPING = 0.7


# The constraints' frequency grid is padded to a multiple of this many points by repeating its last frequency: the peaks
# over it, and their gradients, are the grid's own, and grids of nearby sizes (another version of the plant, a grid
# refined between solves) share one shape, so one program.
_GRID_BUCKET = 256


def _padded_grid(omega_grid):
    if isinstance(omega_grid, jax.core.Tracer):  # inside a caller's trace: padded there
        grid = jnp.ravel(omega_grid)
        size = int(grid.shape[0])
        target = max(_GRID_BUCKET, -(-size // _GRID_BUCKET) * _GRID_BUCKET)
        return grid if target == size else jnp.concatenate([grid, jnp.full(target - size, grid[-1])])
    # On the host, so a grid of a new size compiles no program of its own.
    grid = np.asarray(omega_grid, dtype=float).ravel()
    size = int(grid.shape[0])
    target = max(_GRID_BUCKET, -(-size // _GRID_BUCKET) * _GRID_BUCKET)
    if target != size:
        grid = np.concatenate([grid, np.full(target - size, grid[-1])])
    return jnp.asarray(grid)


def _pristine(system):
    """A copy of ``system``, which belongs to no diagram yet, for a loop of
    its own later (the tuner's step loop takes the system itself)."""
    return copy.deepcopy(system)


def _filter_steady_state(A, B, u):
    """The filter's state at rest under the constant input ``u``."""
    if abs(np.linalg.det(A)) < 1e-300:
        raise ValueError("AutoTuner: output_filter must have no pole at s = 0")
    return -np.linalg.solve(A, B).ravel() * float(u)


def _unit_step(A, B, C, D, t):
    """A SISO system's unit-step response at the increasing times ``t``, from
    zero, exact interval by interval (the expm of each interval, not of
    ``A t``, which overflows on a stiff, strongly coupled loop)."""
    from scipy.linalg import expm

    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n:] = A, B
    x, y, steps = np.zeros(n), np.empty(len(t)), {}
    t = np.asarray(t, dtype=float)
    for j in range(len(t)):
        dt = t[j] - t[j - 1] if j else t[0]
        if dt:
            key = round(dt, 15)
            if key not in steps:
                steps[key] = expm(M * dt)
            E = steps[key]
            x = E[:n, :n] @ x + E[:n, n]
        y[j] = (C @ x)[0] + D[0, 0]
    return y


class _PlantStates:
    """A plant's continuous states as ``x_op`` flattens them, read before the
    plant joins a diagram (a child diagram does not list its leaves)."""

    def __init__(self, plant, u):
        self.plant, self.u = plant, 0.0 if u is None else u
        with plant.input_ports[0].fixed(self.u):
            self.context = plant.create_context()
        flat, self._unravel = ravel_pytree(self.context.continuous_state)
        self.size = int(np.size(flat))
        if isinstance(plant, Diagram):
            self.leaves = [s for s in plant.leaf_systems if s.has_continuous_state]
        else:
            self.leaves = [plant] if self.size else []

    def split(self, x):
        if not self.size:
            return []
        parts = self._unravel(jnp.asarray(x, dtype=float).ravel())
        return list(parts) if isinstance(parts, (list, tuple)) else [parts]

    def output_at(self, x):
        ctx = self.context
        if self.size:
            ctx = ctx.with_continuous_state(self._unravel(jnp.asarray(x, dtype=float).ravel()))
        with self.plant.input_ports[0].fixed(self.u):
            return float(np.asarray(self.plant.output_ports[0].eval(ctx)).reshape(-1)[0])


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
        structure: str, optional
            "PID" (default) tunes kp, ki and kd; "PI" holds kd at 0 and
            tunes kp and ki.
        output_min, output_max: float, optional
            The PID's output limits (the actuator's), on the PID block it
            designs and in the step it checks; `None` for none.
        anti_windup_method: str, optional
            The PID's anti-windup, as on :class:`~jaxonomy.library.PID`:
            "none" (default), "back_calc" or "clamping".
        anti_windup_gain: float, optional
            The back-calculation time constant Tt (s); `None` (default)
            uses Ti = kp / ki of each design.
        step: StepTarget, optional
            A step of the loop the PID will run, on the plant given (not its
            linearisation): the design minimises that step's integrated
            absolute error instead of the linear loop's, and fails unless
            the step meets its targets. When it misses one, `tune` searches
            the gains (see `search`) and returns the search's design if that
            meets every target.
        phase_margin: float, optional
            The least phase margin (degrees) of the linear loop; a design
            below it fails. The solve itself keeps only `Ms` and `Mt` (a
            sensitivity peak Ms implies a phase margin of at least
            2 asin(1 / (2 Ms))).
        output_filter: (num, den), optional
            A transfer function in series on the controller output, the
            PID's output into it and its output to the plant (a notch at a
            lightly damped mode, say): the tuner designs the PID for the
            plant behind it, in the linear loop and in the step, and
            `blocks` returns it with the PID. Its poles must not be at 0;
            in the step it starts at rest under the step's `bias`.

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
    and a warning names the peaks. With a `phase_margin` or a `step`, the
    design is checked against them too (`check`), and `res.check` holds the
    result: the step on the plant, its linear twin, the windup overshoot and
    the margins. A checked design under the robustness floor (a sensitivity
    peak above 2 or a gain margin below 6 dB) is called out by a warning and
    in `res.message`, even when it meets every target asked.

    The solve runs in gains scaled by the starting gains (a zero starting
    gain by 1), so that its first step is in proportion to them.

    When the search misses the step and the linear plant has a lightly
    damped mode (damping at most 0.1), `res.search.notch` names the mode the
    design's sensitivity peaks nearest and suggests a notch there, with the
    design the tuner finds behind it (`suggest_notch`); the tuner does not
    add it.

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
        structure="PID",
        output_min=None,
        output_max=None,
        anti_windup_method="none",
        anti_windup_gain=None,
        step=None,
        phase_margin=None,
        output_filter=None,
    ):
        if structure not in ("PID", "PI"):
            raise ValueError(f"structure must be 'PID' or 'PI'; got {structure!r}")
        # What a second tuner on the same plant (behind a suggested notch)
        # is built from.
        self._settings = dict(
            n=n, sim_time=sim_time, metric=metric, pid_gains_0=list(pid_gains_0),
            pid_gains_upper_bounds=pid_gains_upper_bounds, Ms=Ms, Mt=Mt, method=method,
            omega_grid=None if omega_grid is None else omega_grid, structure=structure,
            output_min=output_min, output_max=output_max, anti_windup_method=anti_windup_method,
            anti_windup_gain=anti_windup_gain, phase_margin=phase_margin,
        )
        self._source = None
        self._plant_is_lti = isinstance(plant, LTISystem)
        if step is not None and not self._plant_is_lti and output_filter is None:
            try:
                self._source = (_pristine(plant), x_op, u_op, step)
            except Exception:  # a plant that cannot be copied: no notch is suggested
                self._source = None
        self.output_filter = None
        if output_filter is not None:
            num, den = output_filter
            self.output_filter = (tuple(float(c) for c in num), tuple(float(c) for c in den))
            plant, x_op, step = self._behind_filter(plant, x_op, u_op, step)
        self.structure = structure
        if structure == "PI":
            # kd is held at 0: two gains, or three with kd ignored
            pid_gains_0 = [*list(pid_gains_0)[:2], 0.0]
            if pid_gains_upper_bounds is not None:
                pid_gains_upper_bounds = [*list(pid_gains_upper_bounds)[:2], 0.0]
        self.output_min, self.output_max = output_min, output_max
        self.anti_windup_method = anti_windup_method
        self.anti_windup_gain = anti_windup_gain
        self.step = step
        self.phase_margin = phase_margin
        if step is not None:
            # Before the plant is linearised or added to any diagram: its
            # states as x_op flattens them, for the step's initial state.
            layout = _PlantStates(plant, u_op)
            x0 = step.x0 if step.x0 is not None else x_op
            x0 = np.zeros(layout.size) if x0 is None else np.asarray(x0, dtype=float).ravel()
            self._step_plant_states = (layout, x0)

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
        self._u_op = u_op
        self.Ms = Ms
        self.Mt = Mt
        self.add_filter = add_filter
        self.method = method

        self._refine_grid = omega_grid is None
        if omega_grid is None:
            omega_grid = self._default_omega_grid()
        self.omega_grid = jnp.asarray(np.sort(np.asarray(omega_grid, dtype=float).ravel()))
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

        if step is not None:
            step_plant = plant
            if isinstance(plant, LTISystem):
                # The plant itself is in the frequency loop: the step runs on
                # a copy, its states laid out on that copy.
                step_plant = LTISystem(self.A, self.B, self.C, self.D, name="plant")
                layout, x0 = self._step_plant_states
                self._step_plant_states = (_PlantStates(step_plant, layout.u), x0)
            self._build_step_loop(step_plant)

    def _behind_filter(self, plant, x_op, u_op, step):
        """The plant behind ``output_filter``, its operating point and the
        step's initial state with the filter's states first."""
        from ..library import TransferFunction

        num, den = self.output_filter
        filt = TransferFunction(list(num), list(den), name="output_filter")
        Af, Bf, Cf, Df = (np.atleast_2d(np.asarray(m, dtype=float)) for m in (filt.A, filt.B, filt.C, filt.D))
        bias = 0.0 if step is None else float(step.bias)
        if isinstance(plant, LTISystem):
            A, B, C, D = (np.atleast_2d(np.asarray(m, dtype=float)) for m in (plant.A, plant.B, plant.C, plant.D))
            nf, n = Af.shape[0], A.shape[0]
            series = LTISystem(
                np.block([[Af, np.zeros((nf, n))], [B @ Cf, A]]), np.vstack([Bf, B @ Df]),
                np.hstack([D @ Cf, C]), D @ Df, name=plant.name,
            )
            if step is not None and step.x0 is not None:
                x0 = np.concatenate([_filter_steady_state(Af, Bf, bias), np.ravel(step.x0)])
                step = dataclasses.replace(step, x0=x0)
            return series, x_op, step
        if x_op is None or u_op is None:
            raise ValueError("Operating point x_op and u_op must be provided")
        layout = _PlantStates(plant, u_op)
        builder = jaxonomy.DiagramBuilder()
        f, p = builder.add(filt), builder.add(plant)
        builder.connect(f.output_ports[0], p.input_ports[0])
        builder.export_input(f.input_ports[0], "u")
        builder.export_output(p.output_ports[0], "y")
        behind = builder.build(name=f"{plant.name}_behind_filter")

        def flat(x_plant, u):
            with behind.input_ports[0].fixed(jnp.asarray(float(u))):
                ctx = behind.create_context()
            ctx = ctx.with_subcontext(
                f.system_id, ctx[f.system_id].with_continuous_state(jnp.asarray(_filter_steady_state(Af, Bf, u)))
            )
            for leaf, value in zip(layout.leaves, layout.split(x_plant)):
                ctx = ctx.with_subcontext(leaf.system_id, ctx[leaf.system_id].with_continuous_state(value))
            return np.asarray(ravel_pytree(ctx.continuous_state)[0])

        x_op_behind = flat(x_op, u_op)
        if step is not None:
            x0 = step.x0 if step.x0 is not None else x_op
            step = dataclasses.replace(step, x0=flat(x0, bias))
        return behind, x_op_behind, step

    def lightly_damped_modes(self, max_damping=_LIGHT_DAMPING) -> list:
        """The linear plant's pole pairs damped at most ``max_damping``, as
        :class:`LightlyDampedMode`, lowest frequency first."""
        poles = np.linalg.eigvals(np.asarray(self.A, dtype=float))
        modes = []
        for p in poles[np.imag(poles) > 0]:
            w = float(np.abs(p))
            zeta = float(-np.real(p) / w)
            if zeta <= max_damping:
                modes.append(LightlyDampedMode(frequency=w, damping=zeta))
        return sorted(modes, key=lambda m: m.frequency)

    def suggest_notch(self, search=None, bounds=None, points=12, refine=True):
        """A notch at the lightly damped mode that limits the gains, and the
        design behind it, or None when the plant has no such mode.

        The mode is the one nearest (in log frequency) the sensitivity peak
        of ``search``'s best design (the lowest without a search). The notch
        ``(s^2 + 2 z w s + w^2) / (s^2 + 1.4 w s + w^2)`` puts its zeros on
        the mode (frequency ``w``, damping ``z``); on the controller output,
        a second tuner with the same settings searches the gains behind it
        (`search`'s ``bounds``, ``points`` and ``refine``). Needs a `step`;
        a tuner with an ``output_filter`` suggests none.
        """
        if self.step is None:
            raise ValueError("AutoTuner.suggest_notch needs a StepTarget (step=...)")
        modes = self.lightly_damped_modes()
        if self.output_filter is not None or not modes:
            return None
        if self._source is None and not self._plant_is_lti:
            return None  # the plant could not be copied for a second loop
        mode = modes[0]
        if search is not None:
            w_peak = float(search.best.margins.sensitivity_peak_frequency)
            if np.isfinite(w_peak) and w_peak > 0:
                mode = min(modes, key=lambda m: abs(np.log(m.frequency / w_peak)))
        w, z = mode.frequency, mode.damping
        num = (1.0, 2.0 * z * w, w * w)
        den = (1.0, 2.0 * _NOTCH_POLE_DAMPING * w, w * w)
        if self._source is not None:
            plant, x_op, u_op, step = self._source
            plant = _pristine(plant)
        else:  # a linear plant, rebuilt from its matrices
            plant, x_op, u_op, step = LTISystem(self.A, self.B, self.C, self.D, name="plant"), None, None, self.step
        tuner = AutoTuner(plant, x_op=x_op, u_op=u_op, step=step, output_filter=(num, den), **self._settings)
        try:
            found = tuner.search(bounds=bounds, points=points, refine=refine)
        except ValueError:
            found = None
        return NotchSuggestion(mode=mode, numerator=num, denominator=den, search=found, tuner=tuner)

    # ------------------------------------------------------------------
    # The loop the PID will run: the plant itself, limits included
    # ------------------------------------------------------------------

    def _build_step_loop(self, plant):
        step = self.step
        bias = float(step.bias)
        layout, x0 = self._step_plant_states
        self._step_y0 = layout.output_at(x0)
        self._step_from = (
            float(self._step_y0) if step.initial_value is None else float(step.initial_value)
        )
        self._step_to = float(step.final_value)
        if self._step_to == self._step_from:
            raise ValueError("StepTarget: final_value equals the initial value; nothing steps")
        self._step_duration = float(self.sim_time if step.duration is None else step.duration)

        # A copy for the loops the tuner builds later (a 2-DOF PID's).
        try:
            self._step_plant_template = _pristine(plant)
        except Exception:  # a plant that cannot be copied
            self._step_plant_template = None
        builder = jaxonomy.DiagramBuilder()
        plant = builder.add(plant)
        lo = None if self.output_min is None else self.output_min - bias
        hi = None if self.output_max is None else self.output_max - bias
        aw = {}
        if self.anti_windup_method != "none":
            aw = dict(anti_windup_method=self.anti_windup_method, anti_windup_gain=1.0)
        kp, ki, kd = (float(g) for g in self.pid_gains_0)
        pid = builder.add(
            PID(kp, ki, kd, self.n, output_min=lo, output_max=hi,
                enable_output_integrator=True, name="pid", **aw)
        )
        ref = builder.add(Step(self._step_from, self._step_to, 0.0, name="ref"))
        err = builder.add(Adder(2, operators="+-", name="err"))
        builder.connect(ref.output_ports[0], err.input_ports[0])
        builder.connect(plant.output_ports[0], err.input_ports[1])
        builder.connect(err.output_ports[0], pid.input_ports[0])
        if bias:
            ff = builder.add(Constant(bias, name="bias"))
            cmd = builder.add(Adder(2, operators="++", name="command"))
            builder.connect(pid.output_ports[0], cmd.input_ports[0])
            builder.connect(ff.output_ports[0], cmd.input_ports[1])
            builder.connect(cmd.output_ports[0], plant.input_ports[0])
        else:
            builder.connect(pid.output_ports[0], plant.input_ports[0])
        abs_err = builder.add(Abs(name="abs_err"))
        iae = builder.add(Integrator(initial_state=0.0, name="iae"))
        builder.connect(err.output_ports[0], abs_err.input_ports[0])
        builder.connect(abs_err.output_ports[0], iae.input_ports[0])
        self.step_diagram = builder.build(name="step_loop")
        self._step_pid, self._step_plant, self._step_iae = pid, plant, iae

        context = self.step_diagram.create_context()
        for leaf, value in zip(layout.leaves, layout.split(x0)):
            context = context.with_subcontext(
                leaf.system_id, context[leaf.system_id].with_continuous_state(value)
            )
        self._step_base_context = context
        self._step_options = SimulatorOptions(rtol=step.rtol, atol=step.atol)
        self._step_ad_options = SimulatorOptions(
            rtol=step.rtol, atol=step.atol, enable_autodiff=True, max_major_step_length=0.01,
        )

    def _step_context(self, pid_params):
        return self._step_context_from(pid_params, self._step_base_context, self.anti_windup_gain)

    def _step_context_from(self, pid_params, base, tt):
        kp, ki, kd = pid_params[0], pid_params[1], pid_params[2]
        values = {"kp": kp, "ki": ki, "kd": kd}
        if self.anti_windup_method != "none":
            # Ti = kp / ki, finite at kp = ki = 0
            values["anti_windup_gain"] = (kp + 1e-12) / (ki + 1e-12) if tt is None else tt
        sub = base[self._step_pid.system_id].with_parameters(values)
        return base.with_subcontext(self._step_pid.system_id, sub)

    def _step_values(self):
        """The step's numbers its objective reads as arguments (``_values``' pattern): the step loop's context, the
        step's size and a given anti-windup gain."""
        values = {"context": self._step_base_context, "size": jnp.asarray(abs(self._step_to - self._step_from))}
        if self.anti_windup_gain is not None:
            values["tt"] = jnp.asarray(float(self.anti_windup_gain))
        return values

    def step_objective(self, pid_params):
        """The step's integrated absolute error per second, per unit of step,
        on the plant with the PID's limits and anti-windup."""
        return self._step_objective_at(pid_params, self._step_values())

    @partial(jax.jit, static_argnums=(0,))
    def _step_objective_at(self, pid_params, values):
        sol = jaxonomy.simulate(
            self.step_diagram, self._step_context_from(pid_params, values["context"], values.get("tt")),
            (0.0, self._step_duration), options=self._step_ad_options,
        )
        return self._step_iae.output_ports[0].eval(sol.context) / (self._step_duration * values["size"])

    def step_response(self, pid_params):
        """The step on the plant with the PID's limits and anti-windup:
        ``(t, y, u, integral_term)`` on the step's sample grid, ``u`` the
        plant's input (bias included) and ``integral_term`` ``ki`` times the
        PID's integrator."""
        from ..simulation import ResultsMode, ResultsOptions

        g = jnp.asarray(pid_params, dtype=float)
        res = jaxonomy.simulate(
            self.step_diagram, self._step_context(g), (0.0, self._step_duration),
            options=self._step_options,
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval,
                fixed_results_interval=self.step.sample_interval,
            ),
            recorded_signals={
                "y": self._step_plant.output_ports[0],
                "u": self._step_pid.output_ports[0],
                "i": self._step_pid.get_output_port("integrator"),
            },
        )
        u = np.asarray(res.outputs["u"]) + float(self.step.bias)
        return (
            np.asarray(res.time), np.asarray(res.outputs["y"]), u,
            float(g[1]) * np.asarray(res.outputs["i"]),
        )

    def _linear_step(self, pid_params, t):
        """The step's metrics on the linear loop (no limits)."""
        from ..library import step_metrics

        L = self._loop(pid_params)
        A, B, C, D = (np.asarray(m, dtype=float) for m in (L.A, L.B, L.C, L.D))
        k = 1.0 / (1.0 + D[0, 0])
        size = self._step_to - self._step_from
        y = self._step_from + size * _unit_step(A - k * B @ C, k * B, k * C, k * D, t)
        return step_metrics(
            t, y, initial_value=self._step_from, final_value=self._step_to,
            settling_band=self.step.settling_band,
        )

    def check(self, pid_params, margins=None) -> StepCheck:
        """Check a design against every target: the peaks and phase margin
        on the linear loop, and, with a `step`, its step on the plant."""
        from ..library import loop_margins, step_metrics

        g = np.asarray(self._full(pid_params), dtype=float)
        if margins is None:
            margins = loop_margins(self._loop(g))
        problems = []
        if not margins.closed_loop_stable:
            problems.append("the closed loop is unstable")
        else:
            if margins.sensitivity_peak > self.Ms:
                problems.append(f"sensitivity peak {margins.sensitivity_peak:.4g} > Ms = {self.Ms:.4g}")
            if margins.complementary_sensitivity_peak > self.Mt:
                problems.append(
                    f"complementary sensitivity peak {margins.complementary_sensitivity_peak:.4g}"
                    f" > Mt = {self.Mt:.4g}"
                )
            if self.phase_margin is not None and margins.phase_margin < self.phase_margin:
                problems.append(
                    f"phase margin {margins.phase_margin:.4g} deg < {self.phase_margin:.4g} deg"
                )
        out = StepCheck(gains=g, margins=margins, problems=problems)
        if self.step is None:
            return out
        t, y, _, _ = self.step_response(g)
        s = self.step
        out.step = step_metrics(
            t, y, initial_value=self._step_from, final_value=self._step_to,
            settling_band=s.settling_band,
        )
        if margins.closed_loop_stable:
            out.linear_step = self._linear_step(g, t)
            out.windup_overshoot = max(0.0, out.step.overshoot - out.linear_step.overshoot)
        for name, got, limit, unit in (
            ("overshoot", out.step.overshoot, s.overshoot, " %"),
            ("settling time", out.step.settling_time, s.settling_time, " s"),
            ("rise time", out.step.rise_time, s.rise_time, " s"),
        ):
            if limit is not None and not got <= limit:
                problems.append(f"step {name} {got:.4g}{unit} > {limit:.4g}{unit} on the plant")
        return out

    def search(self, bounds=None, points=12, refine=True) -> StepSearch:
        """Search the gains for the step that settles first.

        Gains on a grid (``points`` per gain, logarithmic, with 0 where a
        bound is 0) are kept when their linear loop is stable and meets
        ``Ms``, ``Mt`` and ``phase_margin``; each kept design runs its step
        on the plant, and among those within the overshoot target the one
        that settles first, and the next two, are refined by a Nelder-Mead
        search over the logarithms of the gains (``refine``). The result shows the step
        every feasible design reaches, which is what proves a target out of
        reach when ``met`` is False.

        Args:
            bounds: ``[(lo, hi), ...]`` per tuned gain (kp, ki, and kd for a
                PID); the tuner's bounds by default, which must then be
                finite above.
            points: Grid points per gain.
            refine: Refine the best grid point.
        """
        from ..library import loop_margins

        if self.step is None:
            raise ValueError("AutoTuner.search needs a StepTarget (step=...)")
        nvar = self._nvar
        if bounds is None:
            bounds = list(zip(self.lb, self.ub))[:nvar]
        bounds = [(float(lo), float(hi)) for lo, hi in bounds]
        if len(bounds) != nvar or not all(np.isfinite(hi) and hi > 0 for _, hi in bounds):
            raise ValueError(
                f"AutoTuner.search: give {nvar} finite (lo, hi) bounds, or finite "
                "pid_gains_upper_bounds"
            )
        axes = []
        for lo, hi in bounds:
            if lo > 0:
                axes.append(np.geomspace(lo, hi, points))
            else:
                axes.append(np.concatenate([[0.0], np.geomspace(hi * 1e-3, hi, points - 1)]))
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, nvar)

        os_max = np.inf if self.step.overshoot is None else self.step.overshoot
        feasible, settle, over, checks = [], [], [], {}
        for x in grid:
            c = self._quick_check(x, loop_margins)
            if c is None:
                continue
            feasible.append(self._full(x))
            settle.append(c.step.settling_time)
            over.append(c.step.overshoot)
            checks[len(feasible) - 1] = c
        feasible = np.asarray(feasible).reshape(-1, 3)
        settle, over = np.asarray(settle), np.asarray(over)
        if not len(feasible):
            raise ValueError("AutoTuner.search: no gains on the grid meet the linear constraints")
        within = over <= os_max
        order = np.argsort(np.where(within, settle, np.inf)) if within.any() else np.argsort(over)
        best = checks[int(order[0])]
        if refine:
            # from the three fastest grid points
            best = self._refine([checks[int(k)] for k in order[:3]], bounds, loop_margins)
        best = self.check(best.gains)
        return StepSearch(
            best=best, met=best.met, evaluated=len(grid), feasible=len(feasible),
            gains=feasible, settling_times=settle, overshoots=over,
        )

    def _quick_check(self, x, loop_margins):
        """The check of ``x`` with its step, or None when its linear loop
        misses a constraint (its step is not run then)."""
        from ..library import step_metrics

        g = np.asarray(self._full(x), dtype=float)
        m = loop_margins(self._loop(g))
        if not m.closed_loop_stable or m.sensitivity_peak > self.Ms:
            return None
        if m.complementary_sensitivity_peak > self.Mt:
            return None
        if self.phase_margin is not None and not m.phase_margin >= self.phase_margin:
            return None
        t, y, _, _ = self.step_response(g)
        if not np.all(np.isfinite(y)):
            return None
        metrics = step_metrics(
            t, y, initial_value=self._step_from, final_value=self._step_to,
            settling_band=self.step.settling_band,
        )
        return StepCheck(gains=g, margins=m, step=metrics, problems=[])

    def _refine(self, starts, bounds, loop_margins):
        """Nelder-Mead over the logarithms of the gains from each of
        ``starts``: the settling time, among designs meeting the linear
        constraints and the overshoot target. A gain at 0 starts at a
        thousandth of its upper bound, the grid's smallest nonzero value."""
        os_max = np.inf if self.step.overshoot is None else self.step.overshoot
        hi = np.array([b[1] for b in bounds])
        lo = np.array([max(b[0], b[1] * 1e-4) for b in bounds])
        found = {"check": starts[0], "score": self._score(starts[0], os_max)}

        def score(z):
            c = self._quick_check(np.clip(np.exp(z), lo, hi), loop_margins)
            if c is None:
                return 1e6
            s = self._score(c, os_max)
            if s < found["score"]:
                found.update(check=c, score=s)
            return s

        for start in starts:
            x = np.clip(np.asarray(start.gains)[: self._nvar], lo, hi)
            minimize(
                score, np.log(x), method="Nelder-Mead",
                options={"maxfev": 60 * self._nvar, "xatol": 1e-3, "fatol": 1e-4},
            )
        return found["check"]

    @staticmethod
    def _score(check, os_max):
        """Settling time, plus a penalty for overshoot past the target."""
        st = check.step.settling_time
        st = 1e3 if not np.isfinite(st) else st
        return st + max(0.0, check.step.overshoot - os_max)

    def filter_for_noise(
        self, pid_params, noise_std, effort_rms_max, *, correlation_time=1e-3,
        n_grid=(10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0), phase_margin_loss_max=None,
        duration=1.0, settle_time=0.2, seed=0,
    ) -> "FilterChoice":
        """Choose the derivative filter coefficient ``n`` against a stated
        measurement noise.

        For each ``n`` of ``n_grid`` the linear loop (the plant linearised at
        the operating point, the PID with these gains and that filter, its
        output limits taken about the operating point's input ``u_op``) runs
        at rest for ``duration`` with band-limited white noise of standard
        deviation ``noise_std`` and correlation time ``correlation_time``
        (:class:`~jaxonomy.library.WhiteNoise`, seeded) added to the
        measurement; the control effort is the RMS of the plant's input
        after ``settle_time``. The phase margin of each loop is compared with
        that of the same gains with an unfiltered derivative. The choice is
        the largest ``n`` (the least phase lost) whose effort is within
        ``effort_rms_max`` and, if given, whose phase margin loss is within
        ``phase_margin_loss_max`` degrees.
        """
        from ..library import Gain, WhiteNoise, loop_margins
        from ..simulation import ResultsMode, ResultsOptions

        g = np.asarray(self._full(pid_params), dtype=float)
        u_op = 0.0 if self._u_op is None else float(np.asarray(self._u_op).reshape(-1)[0])
        lo = None if self.output_min is None else self.output_min - u_op
        hi = None if self.output_max is None else self.output_max - u_op
        aw = {}
        if self.anti_windup_method != "none":
            aw = dict(anti_windup_method=self.anti_windup_method, anti_windup_gain=self._tt(g))
        b = jaxonomy.DiagramBuilder()
        plant = b.add(LTISystem(self.A, self.B, self.C, self.D, name="plant"))
        pid = b.add(PID(*g, float(n_grid[0]), output_min=lo, output_max=hi, name="pid", **aw))
        noise = b.add(WhiteNoise(correlation_time, noise_std**2, seed=seed, name="noise"))
        meas = b.add(Adder(2, operators="++", name="measured"))
        err = b.add(Gain(-1.0, name="err"))
        b.connect(plant.output_ports[0], meas.input_ports[0])
        b.connect(noise.output_ports[0], meas.input_ports[1])
        b.connect(meas.output_ports[0], err.input_ports[0])
        b.connect(err.output_ports[0], pid.input_ports[0])
        b.connect(pid.output_ports[0], plant.input_ports[0])
        loop = b.build(name="noise_loop")
        base = loop.create_context()
        effort, pm = {}, {}
        for n in n_grid:
            ctx = base.with_subcontext(pid.system_id, base[pid.system_id].with_parameters({"n": float(n)}))
            res = jaxonomy.simulate(
                loop, ctx, (0.0, duration),
                options=SimulatorOptions(rtol=1e-6, atol=1e-8, max_major_step_length=correlation_time),
                results_options=ResultsOptions(
                    mode=ResultsMode.fixed_interval, fixed_results_interval=correlation_time / 2,
                ),
                recorded_signals={"u": pid.output_ports[0]},
            )
            u = np.asarray(res.outputs["u"])[np.asarray(res.time) >= settle_time]
            effort[float(n)] = float(np.sqrt(np.mean((u - u.mean()) ** 2)))
            pm[float(n)] = float(loop_margins(self._loop(g, n)).phase_margin)
        pm_ideal = self._ideal_derivative_phase_margin(g)
        ok = [
            n for n in effort
            if effort[n] <= effort_rms_max
            and (phase_margin_loss_max is None or pm_ideal - pm[n] <= phase_margin_loss_max)
        ]
        chosen = max(ok) if ok else None
        return FilterChoice(
            n=chosen, met=chosen is not None, effort_rms=effort, phase_margin=pm,
            phase_margin_ideal=pm_ideal,
            phase_margin_loss=float("nan") if chosen is None else pm_ideal - pm[chosen],
        )

    def _ideal_derivative_phase_margin(self, pid_params):
        """The phase margin of the gains with an unfiltered derivative,
        ``C = kp + ki/s + kd s``, from the loop's response on a dense grid."""
        from ..library import loop_margins

        kp, ki, kd = (float(v) for v in pid_params)
        freqs = self._characteristic_frequencies([np.asarray(pid_params, dtype=float)])
        w = self._log_grid(freqs, decades_beyond=3, points_per_decade=2000)
        A, B, C, D = self._plant_matrices()
        s = 1j * w
        X = np.linalg.solve(
            s[:, None, None] * np.eye(A.shape[0]) - A,
            np.broadcast_to(B, (s.size,) + B.shape).astype(complex),
        )
        P = (C @ X)[:, 0, 0] + D[0, 0]
        return float(loop_margins((w, P * (kp + ki / s + kd * s))).phase_margin)

    def _tt(self, pid_params):
        """The back-calculation time constant of a design: as given, or Ti."""
        if self.anti_windup_gain is not None:
            return float(self.anti_windup_gain)
        kp, ki = float(pid_params[0]), float(pid_params[1])
        return (kp + 1e-12) / (ki + 1e-12)

    def tune_setpoint_weights(self, pid_params, *, dt, n=None, points=21, c_points=5) -> SetpointWeights:
        """Tune a 2-DOF PID's setpoint weights for the step, its feedback gains kept.

        The 2-DOF law ``u = kp (b r - y) + ki ∫(r - y) + kd D(c r - y)`` feeds
        the measurement back through the same ``kp``, ``ki`` and ``kd``
        whatever ``b`` and ``c`` are: the weights shape how a setpoint
        change enters, not the loop, so the margins stay those of the gains
        (fix the gains first, by ``tune`` or ``search`` under the robustness
        floor). This runs the tuner's `step` on the plant it was given, with
        the ``PIDController2DOF`` that :meth:`block` returns (sample period
        ``dt``, its output limits and anti-windup), for ``b`` at ``points``
        values in [0, 1] and, with a derivative gain, ``c`` at ``c_points``
        values in [0, 1]. Of the weights whose step meets the target's
        settling and rise times, it takes the one that overshoots least (and
        of those within 0.1 % of the step of it, the one that settles first);
        when none meets them, the one that settles first. Without a
        derivative gain ``c`` is not tuned and stays 1.

        Afterwards :meth:`block` and :meth:`blocks` give a
        ``PIDController2DOF`` for these gains and ``dt`` these weights,
        unless ``b`` or ``c`` is passed.

        Returns:
            :class:`SetpointWeights`, which ``problems`` lists the step's
            targets the weights miss (overshoot included).
        """
        from ..library import loop_margins, step_metrics
        from ..simulation import ResultsMode, ResultsOptions

        if self.step is None:
            raise ValueError("AutoTuner.tune_setpoint_weights needs a StepTarget (step=...)")
        g = np.asarray(self._full(pid_params), dtype=float)
        dt = float(dt)
        diagram, context, pid, plant = self._two_dof_step_loop(g, dt, float(self.n if n is None else n))
        target = self.step
        grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=target.sample_interval)

        def run(b, c):
            sub = context[pid.system_id].with_parameters({"b": b, "c": c})
            res = jaxonomy.simulate(
                diagram, context.with_subcontext(pid.system_id, sub), (0.0, self._step_duration),
                options=self._step_options, results_options=grid,
                recorded_signals={"y": plant.output_ports[0]},
            )
            return step_metrics(
                np.asarray(res.time), np.asarray(res.outputs["y"]),
                initial_value=self._step_from, final_value=self._step_to,
                settling_band=target.settling_band,
            )

        bs = np.linspace(0.0, 1.0, int(points))
        cs = np.linspace(0.0, 1.0, int(c_points)) if g[2] != 0.0 else np.array([1.0])
        weights = np.array([(b, c) for b in bs for c in cs])
        steps = [run(b, c) for b, c in weights]
        baseline = run(1.0, 1.0)

        def fast_enough(m):
            return (target.settling_time is None or m.settling_time <= target.settling_time) and (
                target.rise_time is None or m.rise_time <= target.rise_time
            )

        settle = np.array([m.settling_time for m in steps])
        over = np.array([m.overshoot for m in steps])
        ok = np.array([fast_enough(m) for m in steps])
        if ok.any():
            tie = ok & (over <= over[ok].min() + _OVERSHOOT_TIE_PCT)
            best = int(np.flatnonzero(tie)[np.argmin(settle[tie])])
        else:
            best = int(np.argmin(settle))
        chosen = steps[best]
        problems = []
        for name, got, limit, unit in (
            ("overshoot", chosen.overshoot, target.overshoot, " %"),
            ("settling time", chosen.settling_time, target.settling_time, " s"),
            ("rise time", chosen.rise_time, target.rise_time, " s"),
        ):
            if limit is not None and not got <= limit:
                problems.append(f"step {name} {got:.4g}{unit} > {limit:.4g}{unit} on the plant")
        out = SetpointWeights(
            b=float(weights[best, 0]), c=float(weights[best, 1]), gains=g, dt=dt, step=chosen,
            baseline=baseline, margins=loop_margins(self._loop(g)), weights=weights,
            overshoots=over, settling_times=settle, problems=problems,
        )
        self.setpoint_weights = out
        return out

    def _two_dof_step_loop(self, gains, dt, n):
        """The step loop with a ``PIDController2DOF`` (setpoint and
        measurement on its own inputs) on a copy of the step's plant."""
        from ..library import PIDController2DOF

        if self._step_plant_template is None:
            raise ValueError("AutoTuner: the plant could not be copied for a 2-DOF PID's loop")
        bias = float(self.step.bias)
        plant = _pristine(self._step_plant_template)
        layout = _PlantStates(plant, self._u_op)
        x0 = self._step_plant_states[1]
        kp, ki, kd = (float(v) for v in gains)
        lo = None if self.output_min is None else self.output_min - bias
        hi = None if self.output_max is None else self.output_max - bias
        extra = {} if kd == 0.0 else dict(filter_type="backward", filter_coefficient=n)
        if self.anti_windup_method != "none":
            extra.update(anti_windup_method=self.anti_windup_method, anti_windup_gain=self._tt(gains))
        builder = jaxonomy.DiagramBuilder()
        builder.add(plant)
        pid = builder.add(
            PIDController2DOF(dt, kp=kp, ki=ki, kd=kd, output_min=lo, output_max=hi, name="pid", **extra)
        )
        ref = builder.add(Step(self._step_from, self._step_to, 0.0, name="ref"))
        builder.connect(ref.output_ports[0], pid.input_ports[0])
        builder.connect(plant.output_ports[0], pid.input_ports[1])
        if bias:
            ff = builder.add(Constant(bias, name="bias"))
            cmd = builder.add(Adder(2, operators="++", name="command"))
            builder.connect(pid.output_ports[0], cmd.input_ports[0])
            builder.connect(ff.output_ports[0], cmd.input_ports[1])
            builder.connect(cmd.output_ports[0], plant.input_ports[0])
        else:
            builder.connect(pid.output_ports[0], plant.input_ports[0])
        diagram = builder.build(name="step_loop_2dof")
        context = diagram.create_context()
        for leaf, value in zip(layout.leaves, layout.split(x0)):
            context = context.with_subcontext(
                leaf.system_id, context[leaf.system_id].with_continuous_state(value)
            )
        return diagram, context, pid, plant

    def block(self, pid_params, kind="PID", *, dt=None, n=None, name="pid", **kwargs):
        """The design as a block, with the tuner's output limits and
        anti-windup (Tt as given, or Ti = kp / ki of the design).

        ``kind`` is "PID" (filter ``n``, the tuner's by default),
        "PIDDiscrete" or "PIDController2DOF" (sample period ``dt``; with a
        derivative gain, a backward-Euler derivative filter of coefficient
        ``n``, which approximates the continuous one when ``n dt`` is
        small). Further keyword arguments go to the block, such as the 2-DOF
        PID's setpoint weights ``b`` and ``c``; without them, a
        ``PIDController2DOF`` for the gains and ``dt`` of the last
        :meth:`tune_setpoint_weights` gets its weights.
        """
        from ..library import PIDController2DOF, PIDDiscrete

        kp, ki, kd = (float(v) for v in self._full(pid_params))
        n = float(self.n if n is None else n)
        limits = dict(output_min=self.output_min, output_max=self.output_max)
        if self.anti_windup_method != "none":
            limits.update(
                anti_windup_method=self.anti_windup_method,
                anti_windup_gain=self._tt([kp, ki, kd]),
            )
        if kind == "PID":
            return PID(kp, ki, kd, n, name=name, **limits, **kwargs)
        if kind not in ("PIDDiscrete", "PIDController2DOF"):
            raise ValueError(f"kind must be 'PID', 'PIDDiscrete' or 'PIDController2DOF'; got {kind!r}")
        if dt is None:
            raise ValueError(f"AutoTuner.block: a {kind} needs its sample period dt")
        filt = {} if kd == 0.0 else dict(filter_type="backward", filter_coefficient=n)
        tuned = getattr(self, "setpoint_weights", None)
        if (
            kind == "PIDController2DOF" and tuned is not None and "b" not in kwargs and "c" not in kwargs
            and float(dt) == tuned.dt and np.allclose([kp, ki, kd], tuned.gains, rtol=1e-12, atol=0.0)
        ):
            kwargs = dict(kwargs, b=tuned.b, c=tuned.c)
        cls = PIDDiscrete if kind == "PIDDiscrete" else PIDController2DOF
        return cls(dt, kp=kp, ki=ki, kd=kd, name=name, **filt, **limits, **kwargs)

    def blocks(self, pid_params, kind="PID", *, filter_name="output_filter", **kwargs) -> list:
        """The design as the blocks to place: ``[pid]``, or ``[pid, filter]``
        with an ``output_filter``, a ``TransferFunction`` the PID's output
        feeds and whose output drives the plant. ``kind`` and the keyword
        arguments are as for :meth:`block`."""
        from ..library import TransferFunction

        out = [self.block(pid_params, kind, **kwargs)]
        if self.output_filter is not None:
            num, den = self.output_filter
            out.append(TransferFunction(list(num), list(den), name=filter_name))
        return out

    @property
    def _nvar(self):
        return 2 if self.structure == "PI" else 3

    def _full(self, x):
        """``[kp, ki, kd]`` from the tuned gains (``kd = 0`` for a PI)."""
        x = np.asarray(x, dtype=float).ravel()
        return x if self._nvar == 3 else np.concatenate([x[:2], [0.0]])

    def _values(self):
        """The numbers the tuner's programs read as arguments rather than constants: the loop's context (the plant's
        matrices are its parameters), the plant's A, B, C, D, the filter ``n`` and the peaks asked for. Another
        version of the same model, its numbers changed, then runs the same programs, loaded from a compilation cache
        (``enable_persistent_jit_cache``) rather than compiled again."""
        return {
            "context": self.base_context,
            "A": jnp.asarray(self.A, dtype=float), "B": jnp.asarray(self.B, dtype=float),
            "C": jnp.asarray(self.C, dtype=float), "D": jnp.asarray(self.D, dtype=float),
            "n": jnp.asarray(float(self.n)), "Ms": jnp.asarray(float(self.Ms)), "Mt": jnp.asarray(float(self.Mt)),
            **({"step": self._step_values()} if self.step is not None else {}),
        }

    def objective(self, pid_params):
        """The metric of the closed loop's unit step at ``pid_params`` (``[kp, ki, kd]``), over its time."""
        return self._objective_at(pid_params, self._values())

    @partial(jax.jit, static_argnums=(0,))
    def _objective_at(self, pid_params, values):
        kp, ki, kd = pid_params
        base = values["context"]
        pid_subcontext = base[self.pid.system_id].with_parameters(
            {"kp": kp, "ki": ki, "kd": kd}
        )
        context = base.with_subcontext(self.pid.system_id, pid_subcontext)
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

    def _constraints_on_grid(self, pid_params, omega_grid):
        return self._constraints_at(pid_params, _padded_grid(omega_grid), self._values())

    @partial(jax.jit, static_argnums=(0,))
    def _constraints_at(self, pid_params, omega_grid, values):
        kp, ki, kd = pid_params
        A, B, C, D, n = values["A"], values["B"], values["C"], values["D"], values["n"]
        eye = jnp.eye(A.shape[0])

        def plant(s):
            return (C @ jnp.linalg.inv(s * eye - A) @ B + D)[0, 0]

        def pid(s):
            # The PID block's own transfer function, derivative filter included.
            return kp + ki / s + kd * n * s / (s + n)

        s_grid = omega_grid * 1.0j
        S_grid = 1.0 / (1.0 + jax.vmap(plant)(s_grid) * jax.vmap(pid)(s_grid))
        T_grid = 1.0 - S_grid

        S_grid = self.vec_absolute(S_grid)
        T_grid = self.vec_absolute(T_grid)

        return jnp.array(
            [
                values["Ms"] * (1.0 - _PEAK_MARGIN) - jnp.max(S_grid),
                values["Mt"] * (1.0 - _PEAK_MARGIN) - jnp.max(T_grid),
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

    def _loop(self, pid_params, n=None):
        """The loop ``L = P C`` with the PID block the tuner designs (filter
        ``n``, the tuner's by default), as a :class:`LinearizedSystem` (PID
        states first, then the plant's)."""
        from ..library import LinearizedSystem

        kp, ki, kd = (float(g) for g in np.asarray(pid_params, dtype=float))
        n = float(self.n if n is None else n)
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
        x0 = jnp.array(self._full(self.pid_gains_0[: self._nvar]))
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
        if self.phase_margin is not None or self.step is not None:
            res.check = self.check(res.x)
            problems = list(res.check.problems)
            if problems and self.step is not None:
                if np.all(np.isfinite(np.asarray(self.ub, dtype=float)[: self._nvar])):
                    res.search = self.search()
                    if res.search.met:
                        note = "; ".join(problems)
                        res.x, res.check, problems = res.search.best.gains, res.search.best, []
                        res.Ms_realized = float(res.check.margins.sensitivity_peak)
                        res.Mt_realized = float(res.check.margins.complementary_sensitivity_peak)
                        res.message = (
                            f"the solve's design missed ({note}); AutoTuner.search's "
                            f"design meets every target (solver: {res.message})"
                        )
                    else:
                        b = res.search.best.step
                        problems.append(
                            f"no design of AutoTuner.search's {res.search.feasible} feasible "
                            f"ones meets the step: the fastest settles in "
                            f"{b.settling_time:.4g} s with {b.overshoot:.4g} % overshoot"
                        )
                        res.search.notch = notch = self.suggest_notch(res.search)
                        if notch is not None and notch.met:
                            problems.append(
                                f"a notch at the plant's {notch.mode.frequency:.4g} rad/s mode "
                                f"(damping {notch.mode.damping:.2g}) on the controller output "
                                "allows a design that meets every target (res.search.notch)"
                            )
                else:
                    problems.append("give finite pid_gains_upper_bounds to search the gains")
        if problems:
            note = "AutoTuner design misses its constraints: " + "; ".join(problems)
            res.success = False
            res.message = f"{note} (solver: {res.message})"
            warnings.warn(note, stacklevel=2)
        check = getattr(res, "check", None)
        if check is not None and check.margins.closed_loop_stable and check.robustness:
            floor = (
                "AutoTuner design is under the robustness floor: " + "; ".join(check.robustness)
                + f" (phase margin {check.phase_margin:.4g} deg)"
            )
            res.message = f"{res.message}; {floor}"
            warnings.warn(floor, stacklevel=2)
        return res.x, res

    def _solve_programs(self):
        """The solve's programs, made once a tuner: the scale, the numbers (``_values``) and the frequency grid are
        their arguments, so the next solve on a grid of the same size, and another version of the model, run them
        again rather than compile them."""
        programs = self.__dict__.get("_programs")
        if programs is not None:
            return programs
        nvar = self._nvar

        def full(z, s):
            g = z * s
            return g if nvar == 3 else jnp.concatenate([g, jnp.zeros(1)])

        if self.step is None:
            def objective(z, s, values):
                return self._objective_at(full(z, s), values)
        else:
            def objective(z, s, values):
                return self._step_objective_at(full(z, s), values["step"])

        def constraints(z, s, values, omega_grid):
            return self._constraints_at(full(z, s), omega_grid, values)

        programs = {
            "objective": objective,
            "objective_jit": jax.jit(objective),
            "objective_hessian": jax.jit(jax.hessian(objective)),
            "constraints": constraints,
            "constraints_jit": jax.jit(constraints),
            "constraints_jacobian": jax.jit(jax.jacfwd(constraints)),
        }
        self.__dict__["_programs"] = programs
        return programs

    def _solve(self, x0, omega_grid):
        # The solve runs in gains scaled by the start (a zero gain by 1), so
        # that SLSQP's first step, the objective's gradient, is in proportion
        # to them; a PI's kd is not a variable.
        nvar = self._nvar
        start = np.asarray(x0, dtype=float)[:nvar]
        scale = np.where(start != 0.0, np.abs(start), 1.0)
        s = jnp.asarray(scale)

        bounds = [(lo / k, hi / k) for (lo, hi), k in zip(list(zip(self.lb, self.ub))[:nvar], scale)]
        x0 = jnp.asarray(start / scale)
        programs, values = self._solve_programs(), self._values()
        omega_grid = _padded_grid(omega_grid)

        def full(z):
            g = z * s
            return g if nvar == 3 else jnp.concatenate([g, jnp.zeros(1)])

        def objective(z):
            return programs["objective"](z, s, values)

        def obj(z):
            return programs["objective_jit"](z, s, values)

        def constraints(z):
            return programs["constraints"](z, s, values, omega_grid)

        def cons(z):
            return programs["constraints_jit"](z, s, values, omega_grid)

        obj_grad = jax.grad(objective)

        def obj_hess(z):
            return programs["objective_hessian"](z, s, values)

        def cons_jac(z):
            return programs["constraints_jacobian"](z, s, values, omega_grid)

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
        res.x = np.asarray(full(jnp.asarray(res.x, dtype=float)))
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
    model, each from ``pid_gains_0`` (so a point's design does not depend
    on the others). Each design is checked with
    :func:`~jaxonomy.library.loop_margins` on its own point's loop.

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
    for i in range(points.size):
        model = LTISystem(
            *[np.asarray(M)[i] for M in (plants.A, plants.B, plants.C, plants.D)],
            name="plant",
        )
        tuner = AutoTuner(
            model, n=n, sim_time=sim_time, metric=metric, pid_gains_0=list(pid_gains_0),
            pid_gains_upper_bounds=pid_gains_upper_bounds, Ms=Ms, Mt=Mt,
            method=method,
        )
        g, res = tuner.tune()
        g = np.asarray(g, dtype=float)
        gains.append(g)
        results.append(res)
        margins.append(loop_margins(tuner._loop(g)))
    return GainSchedule(
        points=points, gains=np.stack(gains), trims=trims, plants=plants,
        results=tuple(results), margins=tuple(margins), Ms=float(Ms), Mt=float(Mt),
    )
