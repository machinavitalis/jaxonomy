# SPDX-License-Identifier: MIT

"""Linearization workflow primitives (T-109 phase 1 + followup-fre).

This module ships small, decoupled helpers that sit on top of the existing
:func:`jaxonomy.library.linear_system.linearize` API:

* :func:`frequency_response` — evaluate ``G(jω) = C (jωI − A)⁻¹ B + D`` for a
  :class:`LinearizedSystem` over a vector of angular frequencies.  Returns a
  ``FrequencyResponse`` dataclass with complex response, magnitudes and phases.
* :func:`bode_data` — convenience that returns frequencies (Hz), magnitudes
  in dB and phases in degrees, ready for matplotlib (no plotting dependency
  inside ``jaxonomy``).
* :func:`findop` — a Newton-iteration operating-point solver that finds a
  continuous state ``x*`` such that ``ẋ(x*, u₀) = 0`` for a fixed input ``u₀``
  taken from the supplied ``base_context``, or the state and free inputs
  that hold outputs at targets.  Built on ``jax.jacrev`` and
  ``npa.linalg.solve`` so the residual remains differentiable through the
  initial guess and through model parameters, and traceable, so
  ``jax.vmap`` trims a grid of operating points.
* :func:`estimate_frequency_response` (T-109 followup-fre) — empirical
  transfer-function estimation by simulating the diagram with an excitation
  signal (chirp / PRBS / band-limited noise) on a chosen input port and
  computing ``G(f) = Sxy(f) / Sxx(f)`` from the recorded input/output
  trajectories.  Returns the same :class:`FrequencyResponse` NamedTuple as
  :func:`frequency_response` so downstream code (``bode_data`` etc.) is
  drop-in interchangeable.

All helpers stay strictly inside ``jaxonomy.library`` and do not touch
``simulator.py``, ``lazy_results.py`` or ``library/primitives.py``.
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jaxonomy.backend import numpy_api as npa
from .linear_system import LinearizedSystem, LTISystemBase, LTISystemDiscrete

__all__ = [
    "FrequencyResponse",
    "frequency_response",
    "bode_data",
    "findop",
    "estimate_frequency_response",
    "FrequencyResponseComparison",
    "compare_frequency_response",
    "pole_zero_map",
    "step_response",
    "impulse_response",
    "nyquist_data",
    "LoopMargins",
    "loop_margins",
    "Resonance",
    "resonances",
    "bandwidth",
    "StepMetrics",
    "step_metrics",
    "discretize",
    "with_observer",
]


@dataclass
class FrequencyResponse:
    """Result of a frequency-response evaluation.

    Attributes:
        omegas: Angular frequency vector ``ω`` in rad/s, shape ``(K,)``.
        response: Complex frequency response ``G(jω)``, shape
            ``(K, n_outputs, n_inputs)``.
        magnitudes: ``|G(jω)|``, shape ``(K, n_outputs, n_inputs)``.
        phases: Phase ``arg G(jω)`` in radians, shape
            ``(K, n_outputs, n_inputs)``.
        coherence: For an estimate (:func:`estimate_frequency_response`),
            the magnitude-squared coherence ``|Sxy|² / (Sxx Syy)`` at each
            frequency, shape ``(K,)``: 1 where the output is a linear
            response to the input, lower where noise or a nonlinearity adds
            output the input does not explain.  ``None`` for a model's
            response.
    """

    omegas: Any  # jax.Array, shape (K,)
    response: Any  # complex jax.Array, shape (K, p, m)
    magnitudes: Any  # real jax.Array, shape (K, p, m)
    phases: Any  # real jax.Array, shape (K, p, m)
    coherence: Any = None  # real array, shape (K,), estimates only


def _ensure_2d(M, n_rows, n_cols):
    """Promote a possibly-1d state-space matrix to ``(n_rows, n_cols)``."""
    M = jnp.asarray(M)
    if M.ndim == 0:
        M = M.reshape((1, 1))
    elif M.ndim == 1:
        # Heuristic: row vector if it matches n_cols, else column vector
        if M.size == n_cols and n_rows == 1:
            M = M.reshape((1, n_cols))
        elif M.size == n_rows and n_cols == 1:
            M = M.reshape((n_rows, 1))
        else:
            M = M.reshape((n_rows, n_cols))
    return M


def frequency_response(linsys: LinearizedSystem, omegas) -> FrequencyResponse:
    """Compute the frequency response of a linearized state-space system.

    For a continuous-time LTI ``ẋ = Ax + Bu, y = Cx + Du`` the transfer function
    evaluated at ``s = jω`` is the ``(p, m)`` transfer-function matrix
    ``G(s) = C (sI − A)⁻¹ B + D``.  This helper vectorises that evaluation
    across an ``omegas`` array and naturally handles MIMO systems
    (``m > 1`` inputs and/or ``p > 1`` outputs) — the returned array shape
    is always ``(K, p, m)``.  SISO is the special case ``p = m = 1`` which
    produces shape ``(K, 1, 1)``.

    Args:
        linsys: A :class:`LinearizedSystem` (typically produced by
            :func:`linearize`).  ``A`` is ``(n, n)``, ``B`` is ``(n, m)``,
            ``C`` is ``(p, n)``, ``D`` is ``(p, m)``.
        omegas: 1-D array-like of angular frequencies ``ω`` (rad/s).

    Returns:
        :class:`FrequencyResponse` with ``omegas`` (shape ``(K,)``), complex
        ``response`` (shape ``(K, p, m)``), and corresponding ``magnitudes``
        and ``phases`` (radians).  For MIMO ``response[k, i, j]`` is the
        transfer function from input ``j`` to output ``i`` evaluated at
        ``ω = omegas[k]``.

    Notes:
        A pure delay the system carries (``LinearizedSystem.delay``, the
        TransportDelay blocks :func:`linearize` factors out) multiplies the
        response by ``e^{-jω·delay}``.

        The implementation is fully JAX-traceable and differentiable through
        ``A, B, C, D`` and ``omegas`` so it composes with ``jax.grad`` and
        ``jax.vmap``.  ``jnp.linalg.solve`` solves the matrix RHS ``B`` in
        one shot per frequency so the per-omega cost is one LU decomposition
        plus ``m`` triangular back-substitutions — substantially cheaper than
        looping over input channels.
    """
    omegas = jnp.asarray(omegas)
    if omegas.ndim == 0:
        omegas = omegas.reshape((1,))

    A = jnp.asarray(linsys.A)
    if A.ndim == 0:
        A = A.reshape((1, 1))
    elif A.ndim == 1:
        n = A.size
        A = A.reshape((n, n))
    n = A.shape[0]

    B = _ensure_2d(linsys.B, n, max(jnp.asarray(linsys.B).size // n, 1))
    m = B.shape[1]

    C_arr = jnp.asarray(linsys.C)
    if C_arr.ndim <= 1:
        # Single-output row vector or scalar
        C_arr = C_arr.reshape((max(C_arr.size // n, 1), n))
    p = C_arr.shape[0]

    D = _ensure_2d(linsys.D, p, m)

    # Promote to complex once.
    A_c = A.astype(jnp.complex64) if A.dtype == jnp.float32 else A.astype(jnp.complex128)
    B_c = B.astype(A_c.dtype)
    C_c = C_arr.astype(A_c.dtype)
    D_c = D.astype(A_c.dtype)
    eye = jnp.eye(n, dtype=A_c.dtype)

    # Discrete-time systems evaluate the transfer function at z = e^{jωΔt}
    # rather than at s = jω; the matrices (A, B, C, D) are already the
    # discrete realization. ``is_discrete`` is a Python bool, so the branch
    # is resolved statically under jit/vmap.
    is_discrete = linsys.dt is not None
    dt = linsys.dt

    def one(omega):
        if is_discrete:
            s = jnp.exp(1j * omega * dt).astype(A_c.dtype)
        else:
            s = (1j * omega).astype(A_c.dtype)
        # Solve (sI − A) X = B   →   X = (sI − A)⁻¹ B
        # (for discrete systems s is the z-variable e^{jωΔt}).
        X = jnp.linalg.solve(s * eye - A_c, B_c)
        return C_c @ X + D_c

    response = jax.vmap(one)(omegas)  # shape (K, p, m)
    delay = getattr(linsys, "delay", 0.0)
    if delay:
        response = response * jnp.exp(-1j * omegas * delay).astype(A_c.dtype)[:, None, None]
    magnitudes = jnp.abs(response)
    phases = jnp.angle(response)
    return FrequencyResponse(
        omegas=omegas,
        response=response,
        magnitudes=magnitudes,
        phases=phases,
    )


def bode_data(linsys: LinearizedSystem, omegas):
    """Return matplotlib-ready Bode arrays for ``linsys``.

    Handles MIMO systems out of the box: when the underlying
    :func:`frequency_response` returns shape ``(K, p, m)`` with ``p > 1``
    or ``m > 1``, the returned ``magnitude_db`` / ``phase_deg`` arrays
    keep the same ``(K, p, m)`` shape — one Bode pair per
    ``(output, input)`` channel pair.  The phase is unwrapped along the
    frequency axis (``axis=0``) independently for each channel, which is
    the standard convention for MIMO Bode plots.

    Args:
        linsys: A :class:`LinearizedSystem` (``p`` outputs, ``m`` inputs).
        omegas: 1-D array-like of angular frequencies ``ω`` (rad/s).

    Returns:
        Dictionary with keys:
            ``"omega"`` — angular frequencies (rad/s), shape ``(K,)``;
            ``"freq_hz"`` — ``ω / (2π)`` for log-Hz plotting, shape ``(K,)``;
            ``"magnitude_db"`` — ``20 log₁₀ |G(jω)|`` (dB); shape ``(K,)``
                for SISO (squeezed for backward-compatibility with phase 1),
                shape ``(K, p, m)`` for MIMO;
            ``"phase_deg"`` — phase in degrees, unwrapped along the
                frequency axis; same shape as ``magnitude_db``.
    """
    fr = frequency_response(linsys, omegas)
    mag = fr.magnitudes
    phase = fr.phases
    # Detect SISO from the underlying (K, p, m) shape; for SISO squeeze
    # to 1-D (K,) for backward-compatibility with the T-109 phase-1 API.
    is_siso = (mag.ndim == 3 and mag.shape[-1] == 1 and mag.shape[-2] == 1)
    if is_siso:
        mag = mag[..., 0, 0]
        phase = phase[..., 0, 0]
        # axis=-1 == axis=0 here; either works on a 1-D array.
        phase_deg = jnp.unwrap(phase) * (180.0 / jnp.pi)
    else:
        # MIMO: unwrap along the frequency axis (axis=0), independently per
        # (output, input) channel pair.  Using axis=-1 (the default) would
        # unwrap along the input axis and produce a meaningless mixture
        # across channels.
        phase_deg = jnp.unwrap(phase, axis=0) * (180.0 / jnp.pi)
    mag_db = 20.0 * jnp.log10(jnp.maximum(mag, 1e-300))
    return {
        "omega": fr.omegas,
        "freq_hz": fr.omegas / (2.0 * jnp.pi),
        "magnitude_db": mag_db,
        "phase_deg": phase_deg,
    }


def _residual_fn(system, base_context, input_port):
    """Build a function ``r(x) = ẋ(x, u₀)`` from the system + frozen ``u₀``."""
    u0 = input_port.eval(base_context)

    def residual(x):
        ctx = base_context.with_continuous_state(x)
        with input_port.fixed(u0):
            xdot = system.eval_time_derivatives(ctx)
        return xdot

    return residual, u0


@dataclass
class OperatingPoint:
    """Result of :func:`findop`.

    A pytree: ``jax.vmap`` over :func:`findop` returns one OperatingPoint
    whose fields carry the grid axis first.

    Attributes:
        x: Equilibrium continuous state.
        u: Value of ``input_port`` at the operating point: the value held
            fixed during the search (taken from ``base_context`` at call
            time), or the solved value when the port is one of the
            ``free_inputs``.
        residual_norm: Final ``‖ẋ(x*, u)‖_∞`` after Newton iterations (with
            ``output_targets``, the output errors count too, and with
            ``discrete=True`` each sampled block's change per tick over its
            period).
        converged: True if ``residual_norm`` met ``tol`` within
            ``max_iter`` steps.
        iterations: Number of Newton iterations actually executed.
        residual: The final residual vector (scaled like ``residual_norm``),
            every entry of it: what ``converged=False`` could not meet.
        inputs: The solved value of each of ``free_inputs``, in their order
            (empty without them).
        discrete: With ``discrete=True``, each trimmed block's discrete
            state, by its ``system_id`` (empty otherwise).
        held: With ``discrete=True``, each trimmed block's held output at
            its fixed point, by ``(system_id, cache_index)``.
    """

    x: Any
    u: Any
    residual_norm: float
    converged: bool
    iterations: int
    residual: Any = None
    inputs: tuple = ()
    discrete: dict = field(default_factory=dict)
    held: dict = field(default_factory=dict)

    def apply(self, context):
        """``context`` at this operating point: its continuous state ``x``,
        and each trimmed block's discrete state and held output."""
        ctx = context.with_continuous_state(self.x)
        for system_id, value in self.discrete.items():
            ctx = ctx.with_subcontext(system_id, ctx[system_id].with_discrete_state(value))
        for (system_id, index), value in self.held.items():
            ctx = ctx.with_subcontext(system_id, ctx[system_id].with_cached_value(index, value))
        return ctx


jax.tree_util.register_pytree_node(
    OperatingPoint,
    lambda op: (
        (op.x, op.u, op.residual_norm, op.converged, op.iterations,
         op.residual, tuple(op.inputs), op.discrete, op.held),
        None,
    ),
    lambda _, children: OperatingPoint(*children),
)


def findop(
    system,
    base_context,
    *,
    initial_guess=None,
    input_port=None,
    tol: float = 1e-8,
    max_iter: int = 50,
    damping: float = 1e-10,
    axis_mask=None,
    residual_fn=None,
    residual_scaling=None,
    scaling_eps: float = 1e-8,
    output_targets=None,
    free_inputs=None,
    discrete: bool = False,
) -> OperatingPoint:
    """Find a continuous-state operating point ``x*`` such that ``ẋ(x*, u₀) ≈ 0``.

    Performs damped Newton iteration on the residual ``r(x) = ẋ(x, u₀)`` where
    ``u₀`` is read from ``base_context`` (and held fixed for the duration of
    the search).  The Jacobian is computed with ``jax.jacrev`` and the linear
    update is solved with ``jnp.linalg.solve`` plus a small Levenberg
    regularisation so singular Jacobians degrade to a least-squares step
    instead of NaN.

    To trim to an output instead of at a fixed input, name the outputs to
    hold (``output_targets``) and the inputs to solve for (``free_inputs``):
    the unknowns are then the state and those inputs, and the residual is
    ``ẋ`` followed by each output's error.  For example, the voltage that
    holds a motor at 40 rad/s::

        op = findop(motor, ctx, output_targets={motor.output_ports[0]: 40.0},
                    free_inputs=motor.input_ports[0])
        op.u, op.x   # the voltage, and the current and speed it holds

    A system with no input port (a closed loop with no reference) is
    trimmed with nothing held; ``OperatingPoint.u`` is then empty.

    A sampled block (a discrete PID, a filter, a ``ZeroOrderHold``) keeps the
    state and held output its context gives it, unless ``discrete=True``:
    each block with inputs and one rate, as ``linearize(...,
    discrete_blocks="tustin")`` carries it, then has its discrete state solved
    for its update's fixed point and its output taken as its tick computes it,
    so a loop through it is trimmed at its operating point rather than at the
    controller's initial output. ``op.apply(context)`` gives the context
    there, the discrete states and held outputs included::

        op = findop(loop, ctx, discrete=True)
        lin = linearize(loop, op.apply(ctx), open_at=pid.output_ports[0],
                        discrete_blocks="tustin")

    A ``TransportDelay`` is taken at its steady state, its output equal to
    its input (its buffer full of the steady value), as :func:`linearize`
    takes it; :func:`linearize` then reports the delay itself, and
    :func:`loop_margins` folds it into the loop's phase.

    ``findop`` is traceable: ``jax.vmap`` over targets, initial guesses or
    parameters trims a whole grid in one call (and ``linearize(...,
    input_value=op.u)`` gives the family of linear models at those trims).

    Args:
        system: The system whose equilibrium is sought.
        base_context: A context that supplies the initial state, parameter
            values, and (via ``input_port.eval``) the held-fixed input.
        initial_guess: Optional initial state.  Defaults to
            ``base_context.continuous_state``.
        input_port: Input port to read ``u₀`` from.  Defaults to
            ``system.input_ports[0]`` (errors if ``system`` has multiple
            inputs and none is specified, unless ``free_inputs`` is given:
            then the first of them).
        tol: Stop when ``max(|scaled residual|) < tol`` over the solved-for
            components (equals ``max(|ẋ|)`` when ``residual_scaling`` is off).
        max_iter: Hard cap on Newton iterations.
        damping: Tikhonov damping added to ``JᵀJ`` for ill-conditioned solves.
        axis_mask: Optional selector for which state components the Newton
            iteration drives to zero.  Either a boolean array (length =
            number of flat state components, ``True`` = solve this component)
            or a sequence of integer indices.  Components *not* selected are
            held at ``initial_guess`` and excluded from both the residual and
            the unknowns — use this to trim systems with *passive* states whose
            equilibrium derivative is intrinsically nonzero (a cornering
            vehicle's heading ``ψ̇ = r ≠ 0``, a free integrator), which would
            otherwise dominate the full-state Newton step and prevent
            convergence.  ``None`` (default) solves the full state.
        residual_fn: Optional ``(x) -> residual_vector`` overriding the default
            ``ẋ(x, u₀)`` — e.g. to add a custom equilibrium condition or drop
            terms.  Receives the full state ``x``, and is evaluated with the
            free inputs fixed at their current values.  An output with one
            entry per state component is masked / scaled like the default
            residual; any other length is used whole, solved in the
            least-squares sense when it has more entries than unknowns, and
            ``converged`` then requires every entry within ``tol``.
        residual_scaling: Optional per-component residual weighting to put
            disparate units on a common footing (cf. MATLAB ``findop``'s
            ``XScaling`` / ``YScaling``) — e.g. a chassis residual in ``m/s²``
            ~10 alongside a wheel residual in ``rad/s²`` ~100.  One of:
            ``None`` (no scaling), ``"auto"`` (component ``i`` scaled by
            ``1/max(|rᵢ(x₀)|, scaling_eps)`` so each starts at order 1), or an
            explicit array (full-state length, or solved-subset length when
            ``axis_mask`` is given, then one entry per output-target
            element).  Applied to the Newton step *and* the convergence test;
            ``residual_norm`` is then reported in scaled units.
        scaling_eps: Floor for the ``"auto"`` scaling denominator.
        output_targets: Optional ``{output_port: target}``: hold each output
            at its target (a scalar or an array of the port's shape).
        free_inputs: Optional input port, sequence of ports, or
            ``{input_port: initial_guess}``, solved for along with the state.
            Without a guess a port starts from its value in
            ``base_context``.  As many free input elements as output-target
            elements make a square problem; otherwise it is solved in the
            least-squares sense.
        discrete: Also trim each sampled block to its update's fixed point
            (see above). Its residual entries, each block's change per tick
            over its period, follow the rest, and an explicit
            ``residual_scaling`` without them scales them by 1. A block whose
            update has no fixed point (a counter) leaves ``converged`` False.

    Returns:
        :class:`OperatingPoint` carrying the equilibrium state and convergence
        metadata.  ``x`` always has the structure of ``initial_guess`` — for a
        Diagram, the list of per-block states, so ``context.with_continuous_state
        (op.x)`` works (held components carry their initial values when
        ``axis_mask`` is used).  ``axis_mask`` indexes the flattened state, in
        the order of ``jax.flatten_util.ravel_pytree``.  Called eagerly,
        ``residual_norm``, ``converged`` and ``iterations`` are Python
        scalars; under a JAX transformation they are arrays.

    Every input port of ``system`` is left fixed (to the same value) or not
    fixed, as it was on entry, also when the search raises.

    Notes:
        The returned ``x`` is a JAX array, so the residual function used here
        is differentiable: ``jax.grad(lambda x0: jnp.sum(residual(x0)**2))``
        works.  Composing :func:`findop` itself under ``jax.grad`` requires an
        implicit-differentiation wrapper which is deferred to a follow-up.

        **Robust fallback.**  Newton operating-point search can stall on stiff,
        strongly-coupled, or badly-scaled systems even with ``axis_mask`` and
        ``residual_scaling``.  The most robust equilibrium finder is simply to
        *integrate to steady state*: ``simulate`` the system from a reasonable
        initial condition over a horizon long relative to its slowest mode and
        take the final state (optionally asserting ``max(|ẋ|)`` is small
        there).  Use that when ``findop`` reports ``converged=False``.
    """
    from .linear_system import _restore_input_ports

    with _restore_input_ports(system):
        return _findop(
            system, base_context, initial_guess, input_port, tol, max_iter,
            damping, axis_mask, residual_fn, residual_scaling, scaling_eps,
            output_targets, free_inputs, discrete,
        )


class _Sampled(NamedTuple):
    block: Any
    update: Any  # its state-update event, or None
    out: Any  # its output port
    flat: Any  # its discrete state, flat
    unravel: Any
    dt: float


def _sampled_blocks(system, context, passed):
    """The blocks ``findop(..., discrete=True)`` trims: each leaf with inputs,
    one output and one concrete rate, a float discrete state and no mode or
    zero crossing, as ``linearize(..., discrete_blocks="tustin")`` carries;
    ``passed`` blocks (delays at their steady state) are left out."""
    from jax.flatten_util import ravel_pytree
    from ..framework import LeafSystem
    from .linear_system import _concrete_float

    found = []
    for block in getattr(system, "leaf_systems", None) or [system]:
        if not isinstance(block, LeafSystem) or any(block is p for p in passed):
            continue
        if not block.input_ports or len(block.output_ports) != 1:
            continue
        if getattr(block, "_default_mode", None) is not None or block.has_zero_crossing_events:
            continue
        updates = [ev for ev in block._state_update_events if ev is not None]
        out = block.output_ports[0]
        if not updates and out.event is None:
            continue
        periods = [ev.event_data.period for ev in updates]
        if out.event is not None:
            periods.append(out.event.event_data.period)
        periods = [_concrete_float(p) for p in periods]
        if len(updates) > 1 or None in periods or len(set(periods)) != 1:
            continue
        xd = context[block.system_id].discrete_state if updates else ()
        if not all(jnp.issubdtype(jnp.asarray(v).dtype, jnp.inexact)
                   for v in jax.tree_util.tree_leaves(xd)):
            continue
        flat, unravel = ravel_pytree(xd)
        found.append(_Sampled(block, updates[0] if updates else None, out, flat, unravel, periods[0]))
    return found


class _ticked_outputs:
    """Within the block, each sampled block's output is the one its tick
    computes from its state and inputs, not the value it holds."""

    def __init__(self, sampled):
        self.outs = [s.out for s in sampled if s.out.event is not None]

    def __enter__(self):
        self.saved = [out._callback for out in self.outs]
        for out in self.outs:
            def _out(ctx, out=out):
                return out.event.callback(ctx).cache[out.cache_index]
            out._callback = _out

    def __exit__(self, *exc):
        for out, cb in zip(self.outs, self.saved):
            out._callback = cb
        return False


def _findop(
    system, base_context, initial_guess, input_port, tol, max_iter, damping,
    axis_mask, residual_fn, residual_scaling, scaling_eps, output_targets,
    free_inputs, discrete=False,
):
    from jax.flatten_util import ravel_pytree

    # Free inputs and their starting values, read before any evaluation
    # fixes (and then unfixes) a port.
    if free_inputs is None:
        free_inputs = {}
    elif isinstance(free_inputs, dict):
        free_inputs = dict(free_inputs)
    elif isinstance(free_inputs, (list, tuple)):
        free_inputs = {port: None for port in free_inputs}
    else:
        free_inputs = {free_inputs: None}
    free_ports = list(free_inputs)
    u_free0 = [
        jnp.asarray(port.eval(base_context) if guess is None else guess, dtype=float)
        for port, guess in free_inputs.items()
    ]

    if input_port is None:
        if len(system.input_ports) == 1:
            input_port = system.input_ports[0]
        elif free_ports:
            input_port = free_ports[0]
        elif system.input_ports:
            names = ", ".join(port.name for port in system.input_ports)
            raise ValueError(
                f"findop(): {system.name} has {len(system.input_ports)} input "
                f"ports ({names}); pass input_port=... to say which one to hold."
            )
        # else: no input at all (a closed loop): nothing is held.
    input_is_free = any(port is input_port for port in free_ports)
    if input_port is None:
        u0 = jnp.zeros((0,))
    else:
        u0 = None if input_is_free else input_port.eval(base_context)
    targets = list((output_targets or {}).items())

    if initial_guess is None:
        initial_guess = base_context.continuous_state
    # A Diagram's state is a list of per-block arrays: solve on its flat form.
    x0_flat, unravel = ravel_pytree(
        jax.tree.map(jnp.asarray, initial_guess)
    )
    n_total = x0_flat.shape[0]
    u0_flat, unravel_u = ravel_pytree(u_free0)

    # Resolve axis_mask -> integer indices of the components the Newton
    # iteration solves for.  ``None`` -> all components (legacy full solve).
    if axis_mask is None:
        free_idx = np.arange(n_total)
    else:
        m = np.asarray(axis_mask)
        if m.dtype == bool:
            if m.ravel().shape[0] != n_total:
                raise ValueError(
                    f"findop(): boolean axis_mask has {m.size} entries but the "
                    f"state has {n_total} components."
                )
            free_idx = np.where(m.ravel())[0]
        else:
            free_idx = m.ravel().astype(int)
        if free_idx.size == 0:
            raise ValueError("findop(): axis_mask selects no state components.")

    free_idx_j = jnp.asarray(free_idx)
    n_x = free_idx.size

    def _full_from_z(z):
        return unravel(x0_flat.at[free_idx_j].set(z[:n_x]))

    # At an equilibrium a TransportDelay's output is its input: its buffer
    # holds the steady value. Pass each one through as linearize does.
    from .dynamics import TransportDelay
    from .linear_system import _pass_through

    delays = [
        leaf for leaf in (getattr(system, "leaf_systems", None) or ())
        if isinstance(leaf, TransportDelay)
    ]

    # With ``discrete``, each sampled block's state is solved too, after the
    # state and the free inputs, for its update's fixed point.
    sampled = _sampled_blocks(system, base_context, delays) if discrete else []
    n_u = u0_flat.shape[0]
    d_sizes = [s.flat.shape[0] for s in sampled]
    n_d = int(sum(d_sizes))
    d_splits = np.cumsum(d_sizes)[:-1].tolist()
    xd0_flat = (
        jnp.concatenate([s.flat for s in sampled]) if n_d
        else jnp.zeros((0,), dtype=x0_flat.dtype)
    )

    def _parts(z):
        return jnp.split(z[n_x + n_u:], d_splits) if sampled else []

    def _at(z, fn):
        # ``fn(x, ctx, parts)`` in the context at ``z``: its continuous state,
        # each sampled block's discrete state (``parts``), the held and free
        # inputs fixed, each delay passed through and each sampled block's
        # output the one its tick computes.
        x = _full_from_z(z)
        ctx = base_context.with_continuous_state(x)
        parts = _parts(z)
        for s, part in zip(sampled, parts):
            if s.update is not None:
                sub = ctx[s.block.system_id].with_discrete_state(s.unravel(part))
                ctx = ctx.with_subcontext(s.block.system_id, sub)
        fixed = [] if input_is_free or input_port is None else [(input_port, u0)]
        values = fixed + list(zip(free_ports, unravel_u(z[n_x:n_x + n_u])))
        # Each evaluation fixes the ports it reads; findop restores them all.
        for port, value in values:
            port.fix_value(value)
        try:
            with _pass_through(delays), _ticked_outputs(sampled):
                return fn(x, ctx, parts)
        finally:
            for port, _ in values:
                port.unfix()

    def _residual_parts(x, ctx, parts):
        r = residual_fn(x) if residual_fn is not None else (
            system.eval_time_derivatives(ctx)
        )
        errors = [
            jnp.ravel(jnp.asarray(port.eval(ctx)) - jnp.asarray(target))
            for port, target in targets
        ]
        # A block's state changes by its step per tick: over its period, a
        # rate as ``ẋ`` is, so neither swamps the other in the Newton step.
        steps = [
            (ravel_pytree(s.update.callback(ctx).discrete_state)[0] - part) / s.dt
            for s, part in zip(sampled, parts)
            if s.update is not None
        ]
        return r, errors, steps

    def _masked_residual(z):
        r, errors, steps = _at(z, _residual_parts)
        r = jnp.atleast_1d(ravel_pytree(r)[0])
        # The state's own residual is masked to the solved components; a
        # residual of another length (extra equilibrium conditions) is kept
        # whole, every entry of it.
        r = r[free_idx_j] if r.shape[0] == n_total else r
        rest = errors + steps
        return jnp.concatenate([r, *rest]) if rest else r

    z = jnp.concatenate([x0_flat[free_idx_j], u0_flat, xd0_flat])

    # Per-component residual scaling (applied to the solved-for subset).
    r0 = _masked_residual(z)
    if residual_scaling is None:
        scale = jnp.ones_like(r0)
    elif isinstance(residual_scaling, str) and residual_scaling == "auto":
        scale = 1.0 / jnp.maximum(jnp.abs(r0), scaling_eps)
    else:
        scale = jnp.asarray(residual_scaling).ravel()
        # Output-target entries after the state's, then the sampled blocks'.
        n_extra = r0.shape[0] - n_x - n_d
        if scale.shape[0] == n_total + n_extra and n_x != n_total:
            scale = jnp.concatenate([scale[:n_total][free_idx_j], scale[n_total:]])
        if n_d and scale.shape[0] == r0.shape[0] - n_d:
            scale = jnp.concatenate([scale, jnp.ones((n_d,), dtype=scale.dtype)])
        if scale.shape[0] != r0.shape[0]:
            raise ValueError(
                f"findop(): residual_scaling has {scale.shape[0]} entries but "
                f"the solved residual has {r0.shape[0]} components."
            )

    def _scaled_residual(z):
        return _masked_residual(z) * scale

    jac_fn = jax.jacrev(_scaled_residual)

    def _not_done(carry):
        k, _, r = carry
        return (k < max_iter) & ~(jnp.max(jnp.abs(r)) < tol)

    def _newton_step(carry):
        k, z, r = carry
        J = jnp.atleast_2d(jac_fn(z))
        # Damped normal-equation step: (JᵀJ + λI) Δ = Jᵀ r
        n = J.shape[1]
        JtJ = J.T @ J + damping * jnp.eye(n, dtype=J.dtype)
        delta = npa.linalg.solve(JtJ, J.T @ jnp.atleast_1d(r))
        z = z - delta.reshape(z.shape)
        return k + 1, z, _scaled_residual(z)

    # A bounded while loop rather than a Python loop on ``float(residual)``:
    # the search stays traceable, so ``jax.vmap`` trims a grid in one call.
    iterations, z, res_val = jax.jit(
        lambda z0: jax.lax.while_loop(
            _not_done, _newton_step, (0, z0, _scaled_residual(z0))
        )
    )(z)
    res_norm = jnp.max(jnp.abs(res_val))
    converged = res_norm < tol
    if not isinstance(res_norm, jax.core.Tracer):
        res_norm, converged, iterations = (
            float(res_norm), bool(converged), int(iterations)
        )

    u_free = tuple(unravel_u(z[n_x:n_x + n_u]))
    u = next((v for port, v in zip(free_ports, u_free) if port is input_port), u0)

    # Each trimmed block's state, and the output it holds there.
    discrete_states, held = {}, {}
    if sampled:
        ticked = _at(z, lambda x, ctx, parts: [
            s.out.event.callback(ctx).cache[s.out.cache_index] if s.out.event is not None else None
            for s in sampled
        ])
        for s, part, y in zip(sampled, _parts(z), ticked):
            if s.update is not None:
                discrete_states[s.block.system_id] = s.unravel(part)
            if y is not None:
                held[(s.block.system_id, s.out.cache_index)] = y

    return OperatingPoint(
        x=_full_from_z(z),
        u=u,
        residual_norm=res_norm,
        converged=converged,
        iterations=iterations,
        residual=res_val,
        inputs=u_free,
        discrete=discrete_states,
        held=held,
    )


# ---------------------------------------------------------------------------
# T-109 followup-fre — Empirical Frequency Response Estimation
# ---------------------------------------------------------------------------


def _resample_to_uniform(t, x, n_samples=None):
    """Resample a possibly non-uniformly-sampled signal onto a uniform grid.

    Args:
        t: 1-D array of (possibly non-uniform) sample times.
        x: 1-D array of samples co-indexed with ``t``.
        n_samples: Number of points on the uniform grid.  Defaults to
            ``len(t)``.

    Returns:
        Tuple ``(t_uniform, x_uniform, dt)``.
    """
    t = np.asarray(t).ravel()
    x = np.asarray(x).ravel()
    if n_samples is None:
        n_samples = len(t)
    t_uniform = np.linspace(t[0], t[-1], n_samples)
    x_uniform = np.interp(t_uniform, t, x)
    dt = (t[-1] - t[0]) / (n_samples - 1)
    return t_uniform, x_uniform, dt


def _hann_window(n):
    """Hann window (numpy implementation, no scipy dependency)."""
    if n <= 1:
        return np.ones(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))


def estimate_frequency_response(
    diagram,
    ctx,
    t_span,
    input_port,
    output_port,
    freq_grid,
    *,
    options=None,
    recorded_signals_extra=None,
    window: bool = True,
    coherence_floor: float = 1e-12,
    n_segments: int = 8,
    segment_overlap: float = 0.5,
    sample_interval: Optional[float] = None,
) -> FrequencyResponse:
    """Empirically estimate the SISO transfer function of ``diagram``.

    Drives ``diagram`` with whatever signal is already wired to ``input_port``
    (typically a :class:`jaxonomy.library.Chirp`, :class:`PRBS`, or
    :class:`BandLimitedNoise` source connected upstream of ``input_port``)
    and records the input/output trajectories.  The empirical transfer
    function is computed as the cross-spectral ratio
    ``G(f) = Sxy(f) / Sxx(f)`` where ``Sxx`` and ``Sxy`` are the (Hann-
    windowed) auto- and cross-spectral densities of input/output.  Results
    are interpolated onto the user-supplied ``freq_grid`` (Hz).

    This is the practical alternative to analytic :func:`linearize` /
    :func:`frequency_response` when:

    * the system contains hard nonlinearities (lookup tables, saturation,
      contact dynamics) that make symbolic linearization fragile, or
    * you want an empirical sanity-check against the linearized model.

    Args:
        diagram: A built diagram (typically with a chirp or PRBS source
            wired to the block-under-test's input port).
        ctx: Initial simulation context.
        t_span: ``(t0, tf)`` simulation horizon.  Make this comfortably
            longer than the slowest period of interest in ``freq_grid``.
        input_port: ``OutputPort`` whose recorded trajectory provides the
            excitation samples ``u(t)``.  This is typically the upstream
            source's output port (the same signal that drives the
            block-under-test).
        output_port: ``OutputPort`` whose recorded trajectory provides the
            measured response ``y(t)``.
        freq_grid: 1-D array of frequencies (Hz) at which the empirical
            response should be evaluated.  Frequencies outside the
            simulation's resolved band ``[1/T, fs/2]`` are clamped — the
            caller should keep ``freq_grid`` inside that band.
        options: Optional :class:`SimulatorOptions`.  ``recorded_signals``
            is overridden internally; everything else (rtol, atol, solver,
            etc.) is honoured.  ``buffer_length`` plays no part: the signals
            are recorded on a fixed grid (``sample_interval``), whatever
            steps the solver takes.
        recorded_signals_extra: Optional ``dict[str, OutputPort]`` of
            additional signals to record alongside the input/output
            (useful for debugging / plotting).  Not used by the estimator
            itself.
        window: If True (default) apply a Hann window before the FFT to
            suppress spectral leakage.  If False (rectangular) the
            transfer-function ratio is more sensitive to leakage but
            faithful to the raw FFT.
        coherence_floor: Minimum ``|U(f)|²`` in the auto-spectrum below
            which the ratio is set to zero — guards against division by
            zero at frequencies the excitation never visited.
        n_segments: Number of overlapping segments to average (Welch's
            method).  More segments → less variance, lower frequency
            resolution.  ``n_segments=1`` falls back to a single-window
            FFT estimate.  Default 8 is a reasonable trade-off for most
            chirp/PRBS excitations.
        segment_overlap: Fractional overlap between consecutive segments
            (Welch's method), in ``[0, 1)``.  Default 0.5 (50%).
        sample_interval: Spacing (s) of the uniform grid the input and
            output are recorded on, from the solver's continuous extension
            (``ResultsMode.fixed_interval``), rounded to whole nanoseconds.
            Defaults to ``options.max_major_step_length`` when set, else to
            ``1 / (20 · max(freq_grid))``.  Keep ``1/(2·sample_interval)``
            above every frequency the excitation carries, or that content
            aliases into the band.

    Returns:
        :class:`FrequencyResponse` with ``omegas = 2π·freq_grid``, complex
        ``response`` of shape ``(K, 1, 1)``, the corresponding
        ``magnitudes`` and ``phases``, and the ``coherence`` at each
        frequency.  Drop-in compatible with :func:`bode_data`; see
        :func:`compare_frequency_response` to check it against a linear
        model.

    Notes:
        * The implementation is intentionally pure-NumPy on the
          post-simulation arrays; it does not need to be JAX-traceable
          (callers can JIT downstream code that consumes the returned
          ``response`` array).
        * For best results pick an excitation that covers the band of
          interest densely: a linear :class:`Chirp` from ``f0 ≪ freq_min``
          to ``f1 ≳ freq_max`` over a horizon of several seconds, or a
          :class:`PRBS` with sample time ``≪ 1/(2·freq_max)``.
        * The returned ``response`` is a NumPy complex array (consumers
          calling :func:`bode_data` will see ``jnp.asarray`` promotion);
          this is fine because :class:`FrequencyResponse` fields are typed
          ``Any``.
    """
    # Lazy import to avoid a top-level circular dependency between
    # ``jaxonomy.library`` and ``jaxonomy.simulation``.
    from jaxonomy.simulation import simulate
    from jaxonomy.simulation.types import ResultsMode, ResultsOptions

    recorded = {"_fre_in": input_port, "_fre_out": output_port}
    if recorded_signals_extra:
        # Rename collisions are caller-error; just merge.
        recorded.update(recorded_signals_extra)

    freq_grid = np.asarray(freq_grid, dtype=np.float64).ravel()
    # A fixed recording grid: one row per instant, however many steps the
    # adaptive solver takes, so no buffer can fill and decimate the record.
    if sample_interval is None:
        step = getattr(options, "max_major_step_length", None)
        f_max = float(np.max(np.abs(freq_grid), initial=0.0))
        if step is not None:
            sample_interval = float(step)
        elif f_max > 0.0:
            sample_interval = 1.0 / (20.0 * f_max)
        else:
            sample_interval = (float(t_span[1]) - float(t_span[0])) / 1000.0
    sample_interval = max(round(float(sample_interval) * 1e9), 1) / 1e9

    results = simulate(
        diagram,
        ctx,
        t_span=t_span,
        options=options,
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval,
            fixed_results_interval=sample_interval,
        ),
        recorded_signals=recorded,
    )

    t = np.asarray(results.time)
    reached = np.isfinite(t)  # instants after an early stop are never reached
    t = t[reached]
    u_raw = np.asarray(results.outputs["_fre_in"])[reached]
    y_raw = np.asarray(results.outputs["_fre_out"])[reached]

    # Coerce vector-valued single-channel outputs to scalar-per-sample.
    if u_raw.ndim > 1:
        u_raw = u_raw.reshape(u_raw.shape[0], -1)
        if u_raw.shape[1] != 1:
            raise ValueError(
                "estimate_frequency_response(): input_port must be SISO "
                f"(got width {u_raw.shape[1]}).  Use Demux to select a "
                "single channel."
            )
        u_raw = u_raw[:, 0]
    if y_raw.ndim > 1:
        y_raw = y_raw.reshape(y_raw.shape[0], -1)
        if y_raw.shape[1] != 1:
            raise ValueError(
                "estimate_frequency_response(): output_port must be SISO "
                f"(got width {y_raw.shape[1]}).  Use Demux to select a "
                "single channel."
            )
        y_raw = y_raw[:, 0]

    if t.size < 4:
        raise ValueError(
            "estimate_frequency_response(): need at least 4 samples; got "
            f"{t.size} at sample_interval={sample_interval!r} s.  Lengthen "
            "``t_span`` or pass a smaller ``sample_interval``."
        )

    # Resample to a uniform grid so np.fft.rfft is correct.
    n = int(t.size)
    t_u, u, dt = _resample_to_uniform(t, u_raw, n_samples=n)
    _, y, _ = _resample_to_uniform(t, y_raw, n_samples=n)

    # Linear-detrend (a DC offset or a slow drift — e.g. from an integrator
    # reacting to the small DC component of a chirp — would dominate the
    # low-frequency bins and bleed into higher bins via spectral leakage).
    def _linear_detrend(arr):
        idx = np.arange(arr.size, dtype=np.float64)
        # Least-squares fit y = a*idx + b in closed form.
        n_arr = arr.size
        sum_x = idx.sum()
        sum_y = arr.sum()
        sum_xx = (idx * idx).sum()
        sum_xy = (idx * arr).sum()
        denom = n_arr * sum_xx - sum_x * sum_x
        if denom == 0.0:
            return arr - arr.mean()
        slope = (n_arr * sum_xy - sum_x * sum_y) / denom
        intercept = (sum_y - slope * sum_x) / n_arr
        return arr - (slope * idx + intercept)

    u = _linear_detrend(u)
    y = _linear_detrend(y)

    # ---- Welch-style segmented average of cross-/auto-spectra. ----
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")
    if not (0.0 <= segment_overlap < 1.0):
        raise ValueError("segment_overlap must be in [0, 1)")

    if n_segments == 1:
        seg_len = n
        starts = [0]
    else:
        # Choose a segment length so ``n_segments`` overlapping windows
        # fit inside ``n``.  ``hop = seg_len * (1 - overlap)`` →
        # ``n >= seg_len + (n_segments - 1) * hop``  →
        # ``seg_len <= n / (1 + (n_segments - 1)*(1 - overlap))``.
        denom = 1.0 + (n_segments - 1) * (1.0 - segment_overlap)
        seg_len = max(int(n / denom), 8)
        if seg_len >= n:
            seg_len = n
            starts = [0]
        else:
            hop = max(int(seg_len * (1.0 - segment_overlap)), 1)
            starts = [k * hop for k in range(n_segments) if k * hop + seg_len <= n]
            if not starts:
                starts = [0]
                seg_len = n

    if window:
        w = _hann_window(seg_len)
    else:
        w = np.ones(seg_len)

    n_freqs = seg_len // 2 + 1
    Sxx_acc = np.zeros(n_freqs, dtype=np.float64)
    Syy_acc = np.zeros(n_freqs, dtype=np.float64)
    Sxy_acc = np.zeros(n_freqs, dtype=np.complex128)

    for s in starts:
        u_seg = u[s : s + seg_len] * w
        y_seg = y[s : s + seg_len] * w
        U = np.fft.rfft(u_seg)
        Y = np.fft.rfft(y_seg)
        Sxx_acc += (U.conj() * U).real
        Syy_acc += (Y.conj() * Y).real
        Sxy_acc += U.conj() * Y

    Sxx_acc /= len(starts)
    Syy_acc /= len(starts)
    Sxy_acc /= len(starts)
    freqs = np.fft.rfftfreq(seg_len, d=dt)

    # ---- Smoothed transfer-function estimate. ----
    # The bin-by-bin ratio ``Sxy/Sxx`` is high-variance for excitations
    # like a chirp (which dwell only briefly at any instantaneous freq).
    # The standard fix is to compute the ratio of *smoothed* spectra:
    # smooth Sxx and Sxy with a small box (or Hann) kernel along
    # frequency, then take the ratio.  This is the H1 estimator from
    # the system-ID literature.
    # Choose smoothing kernel half-width.  We want the smoothing window
    # to be much narrower than the spacing between user-requested target
    # frequencies (so we don't mush them together).  A safe heuristic:
    # 1/4 of the smallest target-frequency gap, or 3 bins minimum.
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    if freq_grid.size >= 2:
        min_gap = float(np.min(np.diff(np.sort(freq_grid))))
        kernel_half = max(3, int(min_gap / (4.0 * df)))
    else:
        kernel_half = 3
    # Cap at 1% of the spectrum to avoid degenerate cases.
    kernel_half = min(kernel_half, max(3, Sxx_acc.size // 100))
    kernel_len = 2 * kernel_half + 1
    kernel = np.ones(kernel_len) / kernel_len  # box smoother

    # Same convolution length via 'same' mode.
    Sxx_smooth = np.convolve(Sxx_acc, kernel, mode="same")
    Syy_smooth = np.convolve(Syy_acc, kernel, mode="same")
    # Smooth real and imaginary of Sxy independently to keep it complex.
    Sxy_smooth = (
        np.convolve(Sxy_acc.real, kernel, mode="same")
        + 1j * np.convolve(Sxy_acc.imag, kernel, mode="same")
    )

    safe = Sxx_smooth > coherence_floor
    G_emp = np.zeros_like(Sxy_smooth, dtype=np.complex128)
    G_emp[safe] = Sxy_smooth[safe] / Sxx_smooth[safe]
    # Magnitude-squared coherence over the same averages (segments, then
    # the smoothing kernel): with one segment it is the smoothing that gives
    # it meaning, as it would be 1 bin by bin.
    gamma2 = np.zeros(Sxx_smooth.shape, dtype=np.float64)
    ok = safe & (Syy_smooth > 0.0)
    gamma2[ok] = np.abs(Sxy_smooth[ok]) ** 2 / (Sxx_smooth[ok] * Syy_smooth[ok])
    coherence = np.clip(np.interp(freq_grid, freqs, gamma2), 0.0, 1.0)

    if not np.any(safe):
        G_grid = np.zeros(freq_grid.size, dtype=np.complex128)
    else:
        # Linear interp of magnitude and unwrapped phase — std Bode plot.
        mag = np.abs(G_emp)
        phase = np.unwrap(np.angle(G_emp))
        mag_grid = np.interp(freq_grid, freqs, mag)
        phase_grid = np.interp(freq_grid, freqs, phase)
        G_grid = mag_grid * np.exp(1j * phase_grid)

    # Reshape to ``(K, 1, 1)`` to match :func:`frequency_response`.
    K = freq_grid.size
    response = G_grid.reshape((K, 1, 1))
    magnitudes = np.abs(response)
    phases = np.angle(response)
    omegas = 2.0 * np.pi * freq_grid

    # Promote via npa so consumers that JIT downstream see jax arrays.
    return FrequencyResponse(
        omegas=npa.asarray(omegas),
        response=npa.asarray(response),
        magnitudes=npa.asarray(magnitudes),
        phases=npa.asarray(phases),
        coherence=npa.asarray(coherence),
    )


@dataclass(frozen=True)
class FrequencyResponseComparison:
    """An estimated frequency response checked against a linear model; see
    :func:`compare_frequency_response`.  Arrays have one entry per frequency.

    Attributes:
        omegas: Angular frequencies (rad/s).
        gain_error_db: ``20 log10 |estimate / model|``.
        phase_error_deg: ``angle(estimate / model)`` in degrees, in
            ``[-180, 180]``.
        coherence: The estimate's coherence (ones when it carries none).
        flagged: The estimate and the model disagree by more than
            ``gain_tol_db`` or ``phase_tol_deg`` while the coherence is at
            least ``min_coherence``: the output there is a consistent
            response to the input that the model does not describe (a
            nonlinearity, such as a saturation the excitation reaches), not
            noise.
        low_coherence: The coherence is below ``min_coherence``: noise (or
            output the input does not explain) leaves the estimate there
            unfit to judge the model, so it is never flagged.
        gain_tol_db, phase_tol_deg, min_coherence: The tolerances applied.
    """

    omegas: Any
    gain_error_db: Any
    phase_error_deg: Any
    coherence: Any
    flagged: Any
    low_coherence: Any
    gain_tol_db: float
    phase_tol_deg: float
    min_coherence: float


def compare_frequency_response(
    estimate: FrequencyResponse,
    model,
    *,
    gain_tol_db: float = 1.0,
    phase_tol_deg: float = 5.0,
    min_coherence: float = 0.9,
) -> FrequencyResponseComparison:
    """Flag the frequencies where an estimated response departs from a model.

    Typically ``estimate`` comes from :func:`estimate_frequency_response`
    and ``model`` is the :func:`linearize` result at the operating point the
    excitation is centred on.  Where the two agree, the linear model holds
    for that excitation; where they disagree with high coherence, the plant
    responds consistently but not as the model says (the excitation drives
    a nonlinearity); where the coherence is low, the estimate is noise-bound
    and no verdict is given.

    Args:
        estimate: A SISO :class:`FrequencyResponse`; its ``coherence`` is
            used when present.
        model: A SISO :class:`LinearizedSystem`, evaluated at
            ``estimate.omegas`` with :func:`frequency_response`, or a SISO
            :class:`FrequencyResponse` at those frequencies.
        gain_tol_db: Largest gain difference (dB) still counted as agreement.
        phase_tol_deg: Largest phase difference (degrees) still counted as
            agreement.
        min_coherence: Coherence from which a disagreement is flagged.

    Returns:
        :class:`FrequencyResponseComparison`.

    Host-side (NumPy arrays out), like :func:`estimate_frequency_response`.
    """
    def _siso(fr, what):
        g = np.asarray(fr.response)
        if g.ndim == 3:
            if g.shape[1:] != (1, 1):
                raise ValueError(
                    f"compare_frequency_response: the {what} must be SISO; got "
                    f"a response of shape {g.shape}."
                )
            g = g[:, 0, 0]
        return g.astype(complex)

    omegas = np.asarray(estimate.omegas, dtype=float).ravel()
    est = _siso(estimate, "estimate")
    if isinstance(model, FrequencyResponse):
        if not np.allclose(np.asarray(model.omegas, dtype=float).ravel(), omegas):
            raise ValueError(
                "compare_frequency_response: the model's response is at other "
                "frequencies than the estimate; pass the LinearizedSystem, or "
                "evaluate it at estimate.omegas."
            )
        ref = _siso(model, "model")
    else:
        ref = _siso(frequency_response(model, omegas), "model")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = est / ref
        gain_error_db = 20.0 * np.log10(np.abs(ratio))
    phase_error_deg = np.degrees(np.angle(ratio))
    if estimate.coherence is None:
        coherence = np.ones(omegas.shape)
    else:
        coherence = np.asarray(estimate.coherence, dtype=float).ravel()
    low = coherence < min_coherence
    disagree = (np.abs(gain_error_db) > gain_tol_db) | (
        np.abs(phase_error_deg) > phase_tol_deg
    )
    return FrequencyResponseComparison(
        omegas=omegas,
        gain_error_db=gain_error_db,
        phase_error_deg=phase_error_deg,
        coherence=coherence,
        flagged=disagree & ~low,
        low_coherence=low,
        gain_tol_db=float(gain_tol_db),
        phase_tol_deg=float(phase_tol_deg),
        min_coherence=float(min_coherence),
    )


# ---------------------------------------------------------------------------
# T-109 followup-pzmap-step-impulse — pole-zero map + step/impulse responses
# ---------------------------------------------------------------------------


def _coerce_state_space(linsys):
    """Promote ``(A, B, C, D)`` to 2-D arrays and return ``(A, B, C, D, n, m, p)``.

    Shared helper for :func:`pole_zero_map`, :func:`step_response`, and
    :func:`impulse_response`.  Accepts the scalar/1-D shorthand that
    :class:`LinearizedSystem` users sometimes hand-construct (e.g.
    ``A=-1.0, B=1.0, C=1.0, D=0.0``).
    """
    A = jnp.asarray(linsys.A)
    if A.ndim == 0:
        A = A.reshape((1, 1))
    elif A.ndim == 1:
        n = A.size
        A = A.reshape((n, n))
    n = A.shape[0]

    B_raw = jnp.asarray(linsys.B)
    if B_raw.ndim == 0:
        B = B_raw.reshape((1, 1))
    elif B_raw.ndim == 1:
        # Column vector by default (single input).
        B = B_raw.reshape((n, 1)) if B_raw.size == n else B_raw.reshape((-1, 1))
    else:
        B = B_raw
    m = B.shape[1]

    C_raw = jnp.asarray(linsys.C)
    if C_raw.ndim == 0:
        C = C_raw.reshape((1, 1))
    elif C_raw.ndim == 1:
        # Row vector by default (single output).
        C = C_raw.reshape((1, n)) if C_raw.size == n else C_raw.reshape((1, -1))
    else:
        C = C_raw
    p = C.shape[0]

    D = _ensure_2d(linsys.D, p, m)

    return A, B, C, D, n, m, p


def pole_zero_map(linsys: LinearizedSystem) -> dict:
    """Compute poles and zeros of a :class:`LinearizedSystem`.

    Poles are the eigenvalues of ``A``.  Zeros are the (transmission)
    zeros of the SISO transfer function ``G(s) = C (sI − A)⁻¹ B + D``,
    computed as the finite generalised eigenvalues of the Rosenbrock
    system pencil

    .. code-block:: text

        P(s) = [[ sI − A, −B ],
                [   C   ,  D ]]

    by solving the generalised eigenproblem ``λ E v = M v`` with

    .. code-block:: text

        E = [[ I, 0 ],   M = [[ A, B ],
             [ 0, 0 ]]        [ C, D ]]

    Finite eigenvalues (those with non-zero ``E``-weight) of this pencil
    are the invariant zeros of the system; for SISO they coincide with
    the numerator roots of the transfer function.  The high-frequency
    gain is reported as ``D[0, 0]`` (the asymptotic value of
    ``G(s) → D`` for ``|s| → ∞``); for a strictly-proper system
    (``D = 0``) the leading-coefficient gain is harder to define
    unambiguously without polynomial fitting and is left to a deeper
    follow-up.

    Args:
        linsys: A :class:`LinearizedSystem`.  Phase 1 ships SISO support
            only — for MIMO systems the first input/output channel is
            used.

    Returns:
        Dictionary with keys:
            ``"poles"`` — complex 1-D array of eigenvalues of ``A``,
            ``"zeros"`` — complex 1-D array of (finite) invariant zeros,
            ``"gain"`` — feedthrough scalar ``D[0, 0]``.

    Notes:
        Pole computation is differentiable through ``A`` (via
        ``jnp.linalg.eigvals``).  Zero computation uses
        :func:`scipy.linalg.eig` on the generalised problem and is
        therefore not currently traceable by JAX — call it eagerly,
        outside ``jit``.  A differentiable variant is a deeper follow-up.
    """
    A, B, C, D, n, m, p = _coerce_state_space(linsys)

    # Poles: eigenvalues of A.
    poles = jnp.linalg.eigvals(A)

    # Zeros: finite generalised eigenvalues of the Rosenbrock pencil.
    # SISO assumption — restrict to first input/output for phase 1.
    B0 = B[:, :1]  # (n, 1)
    C0 = C[:1, :]  # (1, n)
    D0 = D[:1, :1]  # (1, 1)

    # Block-assemble M and E (size n+1 x n+1).
    M_top = jnp.concatenate([A, B0], axis=1)            # (n, n+1)
    M_bot = jnp.concatenate([C0, D0], axis=1)           # (1, n+1)
    M = jnp.concatenate([M_top, M_bot], axis=0)         # (n+1, n+1)

    E_top = jnp.concatenate(
        [jnp.eye(n, dtype=A.dtype), jnp.zeros((n, 1), dtype=A.dtype)],
        axis=1,
    )
    E_bot = jnp.zeros((1, n + 1), dtype=A.dtype)
    E = jnp.concatenate([E_top, E_bot], axis=0)

    # Generalised eigenproblem — defer to scipy.linalg.eig because
    # jax.numpy does not yet expose a generalised eigensolver.  Pure
    # NumPy fallback would also work; scipy gives us a stable QZ.
    try:
        from scipy.linalg import eig as _scipy_eig
        eigvals, _ = _scipy_eig(np.asarray(M), np.asarray(E))
        eigvals = np.asarray(eigvals)
        # Filter infinities — those correspond to dynamic modes the
        # pencil decoupled into the singular part of E.
        finite = np.isfinite(eigvals.real) & np.isfinite(eigvals.imag)
        zeros = jnp.asarray(eigvals[finite])
    except Exception:
        # If scipy unavailable, fall back to the strictly-proper
        # invertible-A formula: zeros are eigenvalues of (A − B*C/D) when
        # D ≠ 0.  Otherwise return an empty zeros vector.
        d_scalar = float(np.asarray(D0).reshape(-1)[0])
        if abs(d_scalar) > 1e-300:
            zeros = jnp.linalg.eigvals(A - (B0 @ C0) / d_scalar)
        else:
            zeros = jnp.zeros((0,), dtype=jnp.complex128)

    gain = jnp.asarray(D0).reshape(())

    return {
        "poles": poles,
        "zeros": zeros,
        "gain": float(np.asarray(gain)),
    }


# Sweeps of the power-of-two balancing before an expm (LAPACK's gebal
# converges in a few; each sweep is cheap next to the expm).
_BALANCE_SWEEPS = 8


def _expm_balanced(M):
    """``expm(M)``, computed on ``D⁻¹ M D`` with ``D`` a diagonal of powers of
    two that balances the norms of each row and column (Parlett-Reinsch, as
    LAPACK's ``gebal`` without permutations).

    ``jax.scipy.linalg.expm`` chooses its scaling from ``‖M‖``, which a
    strongly coupled (non-normal) matrix inflates: ``A = [[-1, 1e6], [0, -2]]``
    over 0.7 s needs more squarings than it allows, and it returns NaN, or,
    allowed more, loses digits to them. Balanced, the same matrix has a
    norm of a few units. ``expm(M) = D expm(D⁻¹ M D) D⁻¹`` for any ``D``, so
    ``D`` is held constant for differentiation and the gradient is that of
    ``expm(M)``; powers of two make the scaling itself exact.
    """
    from jax.scipy.linalg import expm

    n = M.shape[0]
    m_abs = jnp.abs(jax.lax.stop_gradient(M))
    a = m_abs * (1.0 - jnp.eye(n, dtype=M.dtype))
    # A coupling with nothing to balance it (a triangular one, or an input
    # column of an augmented matrix) is brought down to the matrix's own
    # scale: its largest diagonal entry, or 1.
    tau = jnp.maximum(jnp.max(jnp.diagonal(m_abs)), 1.0)

    def sweep(_, log2d):
        def one(i, log2d):
            scale = jnp.exp2(log2d)
            S = a * scale[None, :] / scale[:, None]
            c, r = jnp.sum(S[:, i]), jnp.sum(S[i, :])
            safe_c, safe_r = jnp.where(c > 0, c, 1.0), jnp.where(r > 0, r, 1.0)
            step = jnp.where(
                (c > 0) & (r > 0),
                jnp.round(0.5 * jnp.log2(safe_r / safe_c)),
                jnp.where(
                    c > 0,
                    jnp.minimum(0.0, jnp.round(jnp.log2(tau / safe_c))),
                    jnp.where(r > 0, jnp.maximum(0.0, jnp.round(jnp.log2(safe_r / tau))), 0.0),
                ),
            )
            return log2d.at[i].add(step)

        return jax.lax.fori_loop(0, n, one, log2d)

    log2d = jax.lax.fori_loop(0, _BALANCE_SWEEPS, sweep, jnp.zeros(n, dtype=M.dtype))
    d = jax.lax.stop_gradient(jnp.exp2(log2d))
    E = expm(M * d[None, :] / d[:, None])
    return E * d[:, None] / d[None, :]


def _augmented_step_block(A, B, t):
    """Return ``∫₀ᵗ expm(A·s) ds · B`` via the augmented-matrix trick.

    For an LTI system the step response involves the matrix integral
    ``∫₀ᵗ expm(A·s) ds`` which equals ``A⁻¹(expm(A·t) − I)`` when ``A``
    is invertible.  We avoid the inverse (which fails for integrators
    ``A = 0``) by computing ``expm`` of the block matrix

    .. code-block:: text

        M = [[ A·t, B·t ],
             [  0 ,  0  ]]

    and reading the top-right ``(n, m)`` block of ``expm(M)``; this
    block equals exactly ``∫₀ᵗ expm(A·s) ds · B``.  See Van Loan (1978)
    or Moler-Van Loan (2003), "Nineteen Dubious Ways..." for the proof.
    The exponential is taken balanced (:func:`_expm_balanced`).
    """
    n = A.shape[0]
    m = B.shape[1]
    # Top row: [A·t, B·t]; bottom row: zeros of shape (m, n+m).
    top = jnp.concatenate([A * t, B * t], axis=1)              # (n, n+m)
    bottom = jnp.zeros((m, n + m), dtype=A.dtype)              # (m, n+m)
    M = jnp.concatenate([top, bottom], axis=0)                 # (n+m, n+m)
    EM = _expm_balanced(M)
    return EM[:n, n:]  # (n, m) block = ∫₀ᵗ expm(A·s) ds · B


def _discrete_time_to_steps(t_grid, dt, fn_name):
    """Map a time grid onto the integer sample grid ``k = t/dt``.

    Policy for discrete-time responses: every requested time must lie on
    the sampling grid (within a 1e-6·dt float tolerance) — a discrete
    system is simply not defined between samples, and silently rounding
    would return values for instants the system never produces.  Negative
    times are allowed and map to the causal pre-input response (zero).

    Returns ``(k, scalar_input)`` with ``k`` an int numpy array.  Requires
    a concrete (non-traced) ``t_grid``; the discrete path is a host-side
    analysis helper like :func:`bode_data`.
    """
    t_np = np.asarray(t_grid, dtype=float)
    scalar_input = (t_np.ndim == 0)
    t_flat = np.atleast_1d(t_np)
    k_float = t_flat / dt
    k = np.rint(k_float).astype(int)
    off_grid = np.abs(k_float - k) > 1e-6
    if off_grid.any():
        bad = t_flat[off_grid][:5]
        raise ValueError(
            f"{fn_name}: discrete-time response is only defined on the "
            f"sampling grid t = k*dt (dt={dt}); got off-grid times "
            f"{bad.tolist()}. Pass times that are integer multiples of dt "
            f"(e.g. np.arange(K)*dt)."
        )
    return k, scalar_input


def _discrete_response_samples(A, B, C, D, K, kind):
    """Samples ``y[0..K]`` of the discrete step or impulse response.

    Exact recurrence ``x[k+1] = A x[k] + B u[k]``, ``y[k] = C x[k] + D u[k]``
    from zero initial state, evaluated with ``lax.scan`` (no matrix power to
    a traced exponent).  The state is propagated as an ``(n, m)`` block —
    one column per input channel — so all channel pairs come out of one scan.

    step:    ``u[k] = 1``  for k ≥ 0  →  ``y[k] = C·(Σ_{j<k} Aʲ)·B + D``
    impulse: ``u[0] = 1``, else 0     →  ``y[0] = D``, ``y[k] = C·A^{k-1}·B``
    """
    from jax import lax

    if kind == "step":
        def scan_step(x, _):
            y = C @ x + D
            return A @ x + B, y

        x0 = jnp.zeros((A.shape[0], B.shape[1]), dtype=B.dtype)
        _, ys = lax.scan(scan_step, x0, None, length=K + 1)
        return ys  # (K+1, p, m)

    # impulse: x[1] = B, then x[k+1] = A x[k]; y[0] = D is prepended.
    def scan_impulse(x, _):
        y = C @ x
        return A @ x, y

    if K == 0:
        return jnp.asarray(D)[None, ...]
    _, ys = lax.scan(scan_impulse, jnp.asarray(B), None, length=K)
    return jnp.concatenate([jnp.asarray(D)[None, ...], ys], axis=0)


def step_response(linsys: LinearizedSystem, t_grid):
    """Step response of an LTI system, continuous- or discrete-time.

    **Continuous** (``linsys.dt is None``): for zero initial state and unit
    step input ``u(t) = 1`` (for ``t ≥ 0``) the closed-form response is

    .. code-block:: text

        y(t) = C · ∫₀ᵗ expm(A·s) ds · B  +  D·1

    The matrix integral is computed via the augmented-matrix expm trick
    (see :func:`_augmented_step_block`) so the routine works correctly
    for non-invertible ``A`` (e.g. integrators).  When ``A`` is
    invertible the same value equals ``C·A⁻¹·(expm(A·t) − I)·B + D``.

    **Discrete** (``linsys.dt`` set, e.g. from :func:`discretize`): the exact
    recurrence ``x[k+1] = A x[k] + B``, ``y[k] = C x[k] + D`` from zero
    initial state, sampled on the integer grid ``k = t/dt``.  Every entry of
    ``t_grid`` must lie on the sampling grid (within 1e-6·dt) — off-grid
    times raise ``ValueError`` rather than silently interpolating.  Negative
    times return the causal pre-input response (zero).  For a ``"zoh"``
    discretization the discrete samples equal the continuous step response
    at ``t = k·dt`` exactly.

    Args:
        linsys: A :class:`LinearizedSystem` (either time base).
        t_grid: Scalar or 1-D array of evaluation times.  Continuous:
            negative times are evaluated formally (the closed-form result
            is still well defined; physically the step starts at ``t = 0``).
            Discrete: must be integer multiples of ``dt`` (see above), and
            must be concrete (not JAX-traced).

    Returns:
        Array of shape ``(K, p, m)`` — step response at each ``t`` for
        each ``(output, input)`` pair, where ``K = len(t_grid)``,
        ``p = n_outputs``, ``m = n_inputs``.  If ``t_grid`` is a scalar
        the returned shape is ``(p, m)``.  For SISO systems with
        scalar ``t_grid`` the result squeezes naturally to a scalar.

    Notes:
        Fully differentiable through ``A, B, C, D`` — via
        :func:`jax.scipy.linalg.expm` (continuous) or ``lax.scan``
        (discrete).  For very large continuous state dimensions
        (``n > 50``) the augmented expm may be slow — the honest fall-
        back is to simulate the diagram with a :class:`Step` source
        (deferred to a deeper follow-up).
    """
    A, B, C, D, n, m, p = _coerce_state_space(linsys)

    if linsys.is_discrete:
        k, scalar_input = _discrete_time_to_steps(
            t_grid, linsys.dt, "step_response"
        )
        K = int(k.max()) if k.size and k.max() > 0 else 0
        samples = _discrete_response_samples(A, B, C, D, K, "step")
        out = jnp.where(
            (k >= 0)[:, None, None], samples[jnp.clip(k, 0)], 0.0
        )
        return out[0] if scalar_input else out

    t_arr = jnp.asarray(t_grid)
    scalar_input = (t_arr.ndim == 0)
    if scalar_input:
        t_arr = t_arr.reshape((1,))

    def one(t):
        block = _augmented_step_block(A, B, t)  # (n, m)
        return C @ block + D                    # (p, m)

    out = jax.vmap(one)(t_arr)  # (K, p, m)
    if scalar_input:
        return out[0]
    return out


def impulse_response(linsys: LinearizedSystem, t_grid):
    """Impulse response of an LTI system, continuous- or discrete-time.

    **Continuous** (``linsys.dt is None``): for zero initial state the
    (finite part of the) impulse response is

    .. code-block:: text

        y(t) = C · expm(A·t) · B            for t > 0

    The Dirac component ``D · δ(t)`` is omitted from the returned
    samples since it is not representable on a numeric grid; consumers
    that need it can add ``D`` to the ``t = 0`` sample explicitly.

    **Discrete** (``linsys.dt`` set): the response to the unit pulse
    ``u[0] = 1`` (which, unlike the Dirac, *is* representable):
    ``y[0] = D``, ``y[k] = C·A^{k-1}·B`` for ``k ≥ 1``, evaluated by the
    exact recurrence and sampled on the integer grid ``k = t/dt``.
    Off-grid times raise ``ValueError`` (same policy as
    :func:`step_response`); negative times return zero.  This matches the
    ``scipy.signal.dimpulse`` convention.

    Args:
        linsys: A :class:`LinearizedSystem` (either time base).
        t_grid: Scalar or 1-D array of evaluation times.  Discrete: must
            be integer multiples of ``dt`` and concrete (not JAX-traced).

    Returns:
        Array of shape ``(K, p, m)`` for vector ``t_grid``, or ``(p, m)``
        for scalar ``t_grid``.  ``K = len(t_grid)``, ``p = n_outputs``,
        ``m = n_inputs``.

    Notes:
        Fully differentiable through ``A, B, C, D``.
    """
    A, B, C, D, n, m, p = _coerce_state_space(linsys)

    if linsys.is_discrete:
        k, scalar_input = _discrete_time_to_steps(
            t_grid, linsys.dt, "impulse_response"
        )
        K = int(k.max()) if k.size and k.max() > 0 else 0
        samples = _discrete_response_samples(A, B, C, D, K, "impulse")
        out = jnp.where(
            (k >= 0)[:, None, None], samples[jnp.clip(k, 0)], 0.0
        )
        return out[0] if scalar_input else out

    t_arr = jnp.asarray(t_grid)
    scalar_input = (t_arr.ndim == 0)
    if scalar_input:
        t_arr = t_arr.reshape((1,))

    def one(t):
        # expm(A t) B = B + ∫₀ᵗ expm(A s) ds · A B: the augmented form, which
        # balances where expm(A t) alone may not (a triangular coupling).
        return C @ (B + _augmented_step_block(A, A @ B, t))   # (p, m)

    out = jax.vmap(one)(t_arr)               # (K, p, m)
    if scalar_input:
        return out[0]
    return out


# ---------------------------------------------------------------------------
# T-109 followup-nyquist — Nyquist contour data
# ---------------------------------------------------------------------------


def nyquist_data(linsys: LinearizedSystem, omegas) -> dict:
    """Return Nyquist-contour arrays for ``linsys``.

    The Nyquist plot traces ``G(jω)`` through the complex plane.  This
    helper returns the real and imaginary parts of ``G(jω)`` over the
    supplied positive angular frequencies and additionally the reflected
    negative-frequency arrays (since ``G(-jω) = conj(G(jω))`` for a
    real-coefficient LTI, the reflection is given exactly by
    ``(Re, -Im)``).  Consumers can concatenate the negative and positive
    arrays to obtain the full closed contour used for encirclement
    counting; for stability margins computed only from the positive
    sweep, ``real`` and ``imag`` are sufficient.

    For MIMO systems the returned ``real`` / ``imag`` arrays preserve
    the ``(K, p, m)`` channel structure from :func:`frequency_response`;
    for SISO they are squeezed to ``(K,)``, matching the convention of
    :func:`bode_data`.

    Args:
        linsys: A :class:`LinearizedSystem`.
        omegas: 1-D array-like of *positive* angular frequencies
            ``ω`` (rad/s).  Negative or zero entries are not rejected —
            ``G(0)`` is the DC gain and is returned unchanged, but
            duplicating with the mirror is not meaningful at ω = 0.

    Returns:
        Dictionary with keys:
            ``"omega"`` — positive angular frequencies (rad/s), shape
                ``(K,)``;
            ``"real"`` — ``Re G(jω)``; shape ``(K,)`` for SISO,
                ``(K, p, m)`` for MIMO;
            ``"imag"`` — ``Im G(jω)``; same shape as ``real``;
            ``"real_neg"`` — ``Re G(-jω) = Re G(jω)``; same shape as
                ``real`` (mirror; provided for convenience when plotting
                the full closed contour);
            ``"imag_neg"`` — ``Im G(-jω) = -Im G(jω)``; same shape as
                ``imag``.

    Notes:
        Fully differentiable through ``A, B, C, D`` and ``omegas`` via
        the underlying :func:`frequency_response`.
    """
    fr = frequency_response(linsys, omegas)
    response = fr.response
    # SISO squeeze, matching bode_data convention.
    is_siso = (
        response.ndim == 3 and response.shape[-1] == 1 and response.shape[-2] == 1
    )
    if is_siso:
        response = response[..., 0, 0]
    real = jnp.real(response)
    imag = jnp.imag(response)
    return {
        "omega": fr.omegas,
        "real": real,
        "imag": imag,
        "real_neg": real,
        "imag_neg": -imag,
    }


# ---------------------------------------------------------------------------
# Loop and step metrics
# ---------------------------------------------------------------------------
#
# Host-side analysis on top of the arrays above: numpy + scipy root finding,
# Python floats out. Not traceable — a margin inside a ``jax.grad`` objective
# is built from :func:`frequency_response` directly.


@dataclass(frozen=True)
class LoopMargins:
    """Stability margins and closed-loop peaks of a SISO loop; see :func:`loop_margins`.

    ``L`` is the loop transfer function and the loop closes with unity
    negative feedback, so ``S = 1/(1 + L)`` and ``T = L/(1 + L)``.
    Conventions follow python-control's ``stability_margins``: the gain
    margin is a linear factor, phases are in degrees, frequencies in rad/s.

    Attributes:
        gain_margin: ``1/|L|`` where ``L`` crosses the negative real axis,
            as a factor, not dB (see :attr:`gain_margin_db`).  Below 1 the
            gain must *shrink* by that factor to reach the boundary.  With
            several phase crossovers, the one closest to 1 (smallest
            ``|log gm|``).  ``inf`` when ``L`` never crosses the negative
            real axis.
        phase_margin: ``angle L + 180`` at a gain crossover ``|L| = 1``,
            wrapped into ``[-180, 180)`` degrees.  With several gain
            crossovers, the smallest in absolute value.  ``inf`` when ``|L|``
            never crosses 1.
        delay_margin: Seconds of pure delay before ``L·e^{-jωτ}`` passes
            through ``-1``: ``min_i (PM_i mod 360°)/ω_i`` over all gain
            crossovers (in seconds for a discrete loop too: ``k`` samples
            are tolerated while ``k·dt`` is below it).  ``inf`` without a
            gain crossover; ``0.0`` when the closed loop is known to be
            unstable, as MATLAB reports it.  python-control has no
            equivalent.
        phase_crossover_frequency: Where :attr:`gain_margin` is measured;
            ``nan`` without one.
        gain_crossover_frequency: Where :attr:`phase_margin` is measured;
            ``nan`` without one.
        sensitivity_peak: ``Ms = sup |S|``; ``1/Ms`` is the closest approach
            of the Nyquist curve to ``-1`` (python-control's ``sm``).  Unlike
            ``sm``, which is ``inf`` when that approach is only reached as
            ``ω → ∞``, this is the supremum: 1.0 for a strictly proper loop
            whose ``|S|`` rises toward 1.
        sensitivity_peak_frequency: ``0.0`` when the supremum is the DC
            value, ``inf`` when it is the high-frequency limit.
        complementary_sensitivity_peak: ``Mt = sup |T|``.
        complementary_sensitivity_peak_frequency: As for ``Ms``.
        bandwidth: Closed-loop bandwidth: the first frequency where ``|T|``
            falls 3 dB below ``|T(0)|`` (python-control's ``bandwidth`` of
            ``T``).  ``inf`` if it never does, ``nan`` if ``|T(0)|`` is
            infinite.
        closed_loop_stable: From the closed-loop poles of a system, those
            the loop both drives and sees (a hidden state, such as a position
            integrated from a controlled speed, is left out, as a transfer
            function leaves it out); ``None`` for frequency-response data,
            which cannot tell.  The margins are distances to instability only
            when this is True.
        gain_crossover_frequencies: Every frequency where ``|L|`` crosses 1,
            increasing (a lightly damped peak that lifts ``|L|`` above 1
            again adds two); :attr:`gain_crossover_frequency` is one of them.
        phase_margins: The phase margin at each of
            :attr:`gain_crossover_frequencies`, as :attr:`phase_margin`.
        phase_crossover_frequencies: Every frequency where ``L`` crosses the
            negative real axis, increasing.
        gain_margins: The gain margin (a factor) at each of
            :attr:`phase_crossover_frequencies`, as :attr:`gain_margin`.
    """

    gain_margin: float
    phase_margin: float
    delay_margin: float
    phase_crossover_frequency: float
    gain_crossover_frequency: float
    sensitivity_peak: float
    sensitivity_peak_frequency: float
    complementary_sensitivity_peak: float
    complementary_sensitivity_peak_frequency: float
    bandwidth: float
    closed_loop_stable: Optional[bool]
    gain_crossover_frequencies: tuple = ()
    phase_margins: tuple = ()
    phase_crossover_frequencies: tuple = ()
    gain_margins: tuple = ()

    @property
    def gain_margin_db(self) -> float:
        """:attr:`gain_margin` in dB (``20 log10``)."""
        with np.errstate(divide="ignore"):
            return float(20.0 * np.log10(self.gain_margin))


@dataclass(frozen=True)
class StepMetrics:
    """Step-response characteristics; see :func:`step_metrics`.

    Times are measured from the step time.  Fields that depend on the final
    value are ``nan`` when it was estimated from a trace that had not
    settled; times that are never reached within the trace are ``inf``.

    Attributes:
        rise_time: From 10 % to 90 % of the step (``rise_limits``).
        settling_time: When the response enters the settling band around
            the final value for good.
        overshoot: Percent of the step amplitude beyond the final value.
        undershoot: Percent of the step amplitude in the wrong direction
            (non-minimum-phase dip).
        peak_value: The sample farthest from the initial value, signed
            (python-control's ``Peak`` is its magnitude).
        peak_time: When :attr:`peak_value` occurs.
        final_value: The value the metrics are measured against.
        steady_state_error: ``reference - final_value``; ``nan`` without a
            reference.
        settled: True when the trace ends inside the settling band and the
            final value is trustworthy.
    """

    rise_time: float
    settling_time: float
    overshoot: float
    undershoot: float
    peak_value: float
    peak_time: float
    final_value: float
    steady_state_error: float
    settled: bool


def _siso_state_space(system, fn_name):
    """``(A, B, C, D, dt)`` as float arrays for a SISO system, or ``None``.

    ``None`` means *not a system* (frequency data, or unsupported).  LTI
    blocks are read from their declared parameters, which exist before
    ``initialize`` runs (a discrete block sets ``self.A`` only then).
    """
    if isinstance(system, LinearizedSystem):
        linsys = system
    elif isinstance(system, LTISystemBase):
        mats = [
            system.parameters[k].get() if k in system.parameters else getattr(system, k)
            for k in ("A", "B", "C", "D")
        ]
        dt = system.dt if isinstance(system, LTISystemDiscrete) else None
        linsys = LinearizedSystem(*mats, operating_point={}, dt=dt)
    else:
        return None
    A, B, C, D, n, m, p = _coerce_state_space(linsys)
    if m != 1 or p != 1:
        raise ValueError(
            f"{fn_name} needs a SISO system; got {p} outputs and {m} inputs. "
            f"Select one channel, e.g. LinearizedSystem(A, B[:, [j]], "
            f"C[[i], :], D[[i]][:, [j]], {{}})."
        )
    A, B, C, D = (np.asarray(M, dtype=float) for M in (A, B, C, D))
    return A, B, C, D, linsys.dt


def _frequency_data(data, fn_name):
    """``(omega, G)`` as float / complex 1-D arrays from frequency-response data."""
    if isinstance(data, FrequencyResponse):
        omega, G = data.omegas, data.response
    elif isinstance(data, dict) and "omega" in data and "magnitude_db" in data:
        G = 10.0 ** (np.asarray(data["magnitude_db"]) / 20.0) * np.exp(
            1j * np.deg2rad(np.asarray(data["phase_deg"]))
        )
        omega = data["omega"]
    elif isinstance(data, dict) and "omega" in data and "real" in data:
        G = np.asarray(data["real"]) + 1j * np.asarray(data["imag"])
        omega = data["omega"]
    elif isinstance(data, (tuple, list)) and len(data) == 2:
        omega, G = data
    else:
        raise TypeError(
            f"{fn_name} takes a LinearizedSystem, an LTISystem / "
            f"TransferFunction block, or frequency-response data (the dict "
            f"from bode_data or nyquist_data, a FrequencyResponse, or a tuple "
            f"(omega, complex response)); got {type(data).__name__}."
        )
    omega = np.asarray(omega, dtype=float).ravel()
    G = np.asarray(G)
    if G.ndim == 3 and G.shape[1:] == (1, 1):
        G = G[:, 0, 0]
    if G.ndim != 1:
        raise ValueError(
            f"{fn_name} needs a SISO frequency response; got shape {G.shape}. "
            f"Select one channel, e.g. response[:, i, j]."
        )
    G = G.astype(complex)
    if omega.size != G.size or omega.size < 2:
        raise ValueError(
            f"{fn_name}: omega and the response need the same length (>= 2); "
            f"got {omega.size} and {G.size}."
        )
    if omega[0] < 0 or np.any(np.diff(omega) <= 0):
        raise ValueError(
            f"{fn_name}: omega must be non-negative and strictly increasing."
        )
    if not np.all(np.isfinite(G)):
        raise ValueError(
            f"{fn_name}: the response has non-finite samples (a pole on the "
            f"imaginary axis at a sampled frequency?); drop those frequencies."
        )
    return omega, G


def _siso_response(A, B, C, D, dt, w):
    """Exact ``G(jω)`` (``G(e^{jωdt})`` when discrete); ``inf`` at an axis pole."""
    w = np.atleast_1d(np.asarray(w, dtype=float))
    s = 1j * w if dt is None else np.exp(1j * w * dt)
    d = complex(D[0, 0])
    n = A.shape[0]
    if n == 0 or w.size == 0:
        return np.full(w.shape, d)
    M = s[:, None, None] * np.eye(n) - A
    Bc = B.astype(complex)
    try:
        return (C @ np.linalg.solve(M, np.broadcast_to(Bc, (w.size, n, 1))))[:, 0, 0] + d
    except np.linalg.LinAlgError:
        out = np.empty(w.size, dtype=complex)
        for k in range(w.size):
            try:
                out[k] = (C @ np.linalg.solve(M[k], Bc))[0, 0] + d
            except np.linalg.LinAlgError:
                out[k] = _limit_at_axis_eigenvalue(A, B, C, D, dt, w[k])
        return out


def _limit_at_axis_eigenvalue(A, B, C, D, dt, w):
    """``G`` at a frequency where ``A`` has an eigenvalue: its limit when the
    mode is hidden (uncontrollable or unobservable, so it cancels), else inf."""
    eps = 1e-7 * max(abs(w), 1.0)
    if dt is not None:
        eps = min(eps, 1e-7 * np.pi / dt)
    near, nearer = (_siso_response(A, B, C, D, dt, [w + e])[0] for e in (eps, eps / 10))
    if np.isfinite(near) and np.isfinite(nearer) and abs(near - nearer) <= 1e-6 * max(1.0, abs(nearer)):
        return nearer
    return np.inf


def _seen_eigenvalues(A, B, C):
    """Eigenvalues of ``A`` whose modes are controllable from ``B`` and
    observable at ``C`` (PBH rank test): the poles a transfer function has."""
    n = A.shape[0]
    eig = np.linalg.eigvals(A)
    scale = max(np.linalg.norm(A), np.linalg.norm(B), np.linalg.norm(C), 1.0)
    seen = []
    for lam in eig:
        shifted = A - lam * np.eye(n)
        ctrb = np.linalg.svd(np.hstack([shifted, B]), compute_uv=False)
        obsv = np.linalg.svd(np.vstack([shifted, C]), compute_uv=False)
        tol = 1e-9 * scale
        if ctrb[n - 1] > tol and obsv[n - 1] > tol:
            seen.append(lam)
    return np.asarray(seen)


def _frequency_sweep(A, B, C, D, dt, A_closed=None):
    """Log sweep spanning three decades past every pole and zero (open and,
    if given, closed loop), plus those frequencies themselves so a lightly
    damped resonance is sampled at its peak.  Ends at Nyquist when discrete.
    """
    roots = []
    if A.shape[0]:
        roots.append(np.linalg.eigvals(A))
        zeros = pole_zero_map(LinearizedSystem(A, B, C, D, {}))["zeros"]
        roots.append(np.asarray(zeros, dtype=complex))
    if A_closed is not None and A_closed.shape[0]:
        roots.append(np.linalg.eigvals(A_closed))
    r = np.concatenate(roots) if roots else np.zeros(0, dtype=complex)
    if dt is None:
        f = np.abs(r)
    else:
        r = r[np.abs(r) > 0]
        f = np.abs(np.log(r.astype(complex))) / dt
    f = f[np.isfinite(f)]
    f = f[f > 1e-9 * max(1.0, f.max(initial=0.0))]
    if f.size:
        lo, hi = f.min() / 1e3, f.max() * 1e3
    else:
        lo, hi = 1e-3, 1e3
    if dt is not None:
        hi = np.pi / dt
        lo = min(lo, hi * 1e-5)
    n = max(200, int(100 * np.log10(hi / lo)) + 1)
    grid = np.logspace(np.log10(lo), np.log10(hi), n)
    grid[0], grid[-1] = lo, hi
    return np.unique(np.concatenate([grid, f[(f > lo) & (f < hi)]]))


def _crossing_cells(v, phase_like=False):
    """Indices ``i`` where ``v`` changes sign or hits zero between samples
    ``i`` and ``i+1`` (a crossover can land exactly on a sweep point).

    For an angle (``phase_like``) only continuous passes through zero count,
    not the ±π wrap: the two samples must sum to less than π in magnitude.
    """
    with np.errstate(invalid="ignore"):
        prod = np.sign(v[:-1]) * np.sign(v[1:])
        cells = (prod <= 0) & ((v[:-1] != 0) | (v[1:] != 0))
        if phase_like:
            cells &= np.abs(v[:-1]) + np.abs(v[1:]) < np.pi
    return np.nonzero(cells)[0]


def _distinct(w, values=None):
    """Sorted crossings with near-duplicates (a zero shared by two cells)
    merged; ``values`` paired with ``w`` are reordered and merged alike."""
    w = np.asarray(w, dtype=float)
    order = np.argsort(w)
    w = w[order]
    keep = np.concatenate([[True], np.diff(w) > 1e-9 * w[1:]])[: w.size]
    if values is None:
        return w[keep]
    return w[keep], np.asarray(values)[order][keep]


def _refine_roots(func, w, cells, tol):
    """Roots of ``func`` in each bracketing cell, by Brent's method in log ω.

    A bracketed sign change that is not a root (a jump through a pole) fails
    the ``|func| < tol`` check and is dropped.
    """
    from scipy.optimize import brentq

    def g(u):
        return func(np.exp(u))

    roots = []
    for i in cells:
        a, b = np.log(w[i]), np.log(w[i + 1])
        try:
            u = brentq(g, a, b, xtol=1e-14, maxiter=200)
        except ValueError:  # endpoint sign flipped on re-evaluation
            u = a if abs(g(a)) < abs(g(b)) else b
        if abs(g(u)) < tol:
            roots.append(np.exp(u))
    return np.asarray(roots, dtype=float)


def _interp_cells(w, v, cells):
    """Linear zero crossing of ``v`` in each cell, in log ω (linear from ω = 0).

    Returns the crossing frequencies and the fractions ``t`` along each cell.
    """
    t = v[cells] / (v[cells] - v[cells + 1])
    w0, w1 = w[cells], w[cells + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        logw = np.log(w0) + t * (np.log(w1) - np.log(w0))
    wc = np.where(w0 > 0, np.exp(logw), w0 + t * (w1 - w0))
    return wc, t


def _peak(mag_fn, w, continuous_limit):
    """``(sup |G|, ω at the sup)`` over ``[0, w[-1]]`` (``[0, ∞)`` if a limit is given).

    ``mag_fn`` maps a frequency array to ``|G|``.  The sweep maximum is
    refined by bounded maximization between its neighbours.
    """
    from scipy.optimize import minimize_scalar

    w_all = np.concatenate([[0.0], w])
    mag = mag_fn(w_all)
    k = int(np.nanargmax(mag))
    peak, w_peak = float(mag[k]), float(w_all[k])
    if np.isfinite(peak) and 0 < k < w_all.size - 1:
        lo = np.log(w_all[k - 1]) if w_all[k - 1] > 0 else np.log(w_all[k]) - 1.0
        res = minimize_scalar(
            lambda u: -mag_fn(np.exp(np.atleast_1d(u)))[0],
            bounds=(lo, np.log(w_all[k + 1])),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if -res.fun > peak:
            peak, w_peak = float(-res.fun), float(np.exp(res.x))
    if continuous_limit is not None and continuous_limit >= peak:
        peak, w_peak = float(continuous_limit), np.inf
    return peak, w_peak


def _bandwidth_from_magnitude(mag_fn, w, dc, dbdrop, refine):
    """First ω where ``|G|`` drops ``dbdrop`` dB below ``dc`` (python-control's rule)."""
    from scipy.optimize import brentq

    if not np.isfinite(dc):
        return float("nan")
    level = dc * 10.0 ** (dbdrop / 20.0)
    mag = mag_fn(w)
    below = np.nonzero(mag < level)[0]
    if below.size == 0:
        return float("inf")
    k = int(below[0])
    if k == 0:
        lo, hi = 0.0, w[0]
    else:
        lo, hi = w[k - 1], w[k]
    if refine:
        return float(brentq(lambda x: mag_fn(np.atleast_1d(x))[0] - level, lo, hi,
                            xtol=1e-15 * hi, rtol=4 * np.finfo(float).eps))
    if lo <= 0:
        return float(hi)
    # Between samples: log magnitude linear in log frequency.
    v0, v1 = np.log(mag[k - 1] / level), np.log(mag[k] / level)
    return float(np.exp(np.log(lo) + v0 / (v0 - v1) * (np.log(hi) - np.log(lo))))


def _crossing_lists(w_pc, L_pc, w_gc, L_gc):
    """Every crossover and its margin, as the trailing LoopMargins fields."""
    with np.errstate(divide="ignore"):
        gms = 1.0 / np.abs(L_pc)
    pms = np.remainder(np.angle(L_gc, deg=True), 360.0) - 180.0
    return (
        tuple(float(x) for x in w_gc), tuple(float(x) for x in pms),
        tuple(float(x) for x in w_pc), tuple(float(x) for x in gms),
    )


def _margins_from_crossings(w_pc, L_pc, w_gc, L_gc, closed_loop_stable):
    with np.errstate(divide="ignore"):
        gms = 1.0 / np.abs(L_pc)
        if gms.size and not np.all(np.isinf(gms)):
            k = int(np.argmin(np.abs(np.log(gms))))
            gm, w_gm = float(gms[k]), float(w_pc[k])
        else:
            gm, w_gm = float("inf"), float("nan")
    if w_gc.size:
        pms = np.remainder(np.angle(L_gc, deg=True), 360.0) - 180.0
        k = int(np.argmin(np.abs(pms)))
        pm, w_pm = float(pms[k]), float(w_gc[k])
        dm = float(np.min(np.deg2rad(np.remainder(pms, 360.0)) / w_gc))
    else:
        pm, w_pm, dm = float("inf"), float("nan"), float("inf")
    if closed_loop_stable is False:
        dm = 0.0
    return gm, pm, dm, w_gm, w_pm


def loop_margins(loop, delay: float = 0.0) -> LoopMargins:
    """Gain, phase and delay margins, Ms, Mt and bandwidth of a SISO loop.

    ``loop`` is the loop transfer function ``L`` with the negative-feedback
    sign convention of python-control (the loop closes as ``e = r - y``):
    ``linearize(diagram, trim, open_at=signal)`` opens the closed loop at a
    signal and returns it, or multiply controller and plant.

    ``delay`` is a pure delay in the loop, in seconds: the margins are those
    of ``L(s) e^{-s delay}``. A :class:`LinearizedSystem` adds its own
    ``delay`` (the TransportDelay blocks :func:`linearize` factors out of an
    opened loop). The gain crossovers do not move; the phase falls by
    ``ω·delay``, the delay margin shrinks by the delay, and a loop stable
    without it stays stable while the delay is below that margin.

    Args:
        loop: One of

            * a SISO :class:`LinearizedSystem`, continuous or discrete;
            * an ``LTISystem``, ``TransferFunction``, ``LTISystemDiscrete``
              or ``TransferFunctionDiscrete`` block (its declared matrices);
            * frequency-response data: the dict from :func:`bode_data` or
              :func:`nyquist_data`, a :class:`FrequencyResponse` (such as
              the empirical one from :func:`estimate_frequency_response`),
              or a tuple ``(omega, response)`` of increasing angular
              frequencies (rad/s) and complex ``L(jω)``.

    Returns:
        :class:`LoopMargins`; its docstring gives each convention and the
        value reported when a crossover does not exist.

    For a system, crossovers and peaks are located on a sweep set by the
    open- and closed-loop poles and zeros, then refined on the exact response
    (root finding, bounded maximization).  A discrete loop is swept up to
    the Nyquist frequency, and a crossing of the negative real axis exactly
    there counts — unlike python-control, which misses it (e.g. the gain
    margin of ``k/(z - 1)``).  For data, crossovers are interpolated between
    samples (in log frequency) and the peaks are the largest samples: the
    result is only as good as the grid, features outside it are not seen,
    and the closed-loop DC gain for the bandwidth is the lowest-frequency
    sample.

    Not traceable (host-side, Python floats); for a margin inside a
    ``jax.grad`` objective, build it from :func:`frequency_response`.

    Raises:
        TypeError: ``loop`` is none of the above.
        ValueError: a MIMO system or response, a negative delay, or
            malformed data.
    """
    tau = float(delay) + float(getattr(loop, "delay", 0.0) or 0.0)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError(f"loop_margins: the delay must be a finite number of seconds >= 0; got {tau!r}.")
    ss = _siso_state_space(loop, "loop_margins")
    if ss is None:
        w, L = _frequency_data(loop, "loop_margins")
        if tau:
            L = L * np.exp(-1j * w * tau)
        return _loop_margins_from_data(w, L)
    if tau:
        return _delayed_loop_margins(ss, tau)
    A, B, C, D, dt = ss
    one_plus_d = 1.0 + D[0, 0]
    if abs(one_plus_d) < 1e-12:
        raise ValueError(
            "loop_margins: L(∞) = D = -1, so the unity-feedback loop is "
            "ill-posed (1 + L has no inverse at high frequency)."
        )
    # T = L/(1 + L) closed with u = r - y; S = 1 - T shares its realization.
    A_cl = A - B @ C / one_plus_d
    T = (A_cl, B / one_plus_d, C / one_plus_d, D / one_plus_d)
    S = (A_cl, B / one_plus_d, -C / one_plus_d, 1.0 - D / one_plus_d)
    # A mode the loop neither drives nor sees (a hidden state) has no bearing
    # on the loop transfer, so stability is judged on the poles it has.
    eig_cl = _seen_eigenvalues(A_cl, B, C) if A_cl.size else np.zeros(0)
    stable = bool(
        np.all(eig_cl.real < 0) if dt is None else np.all(np.abs(eig_cl) < 1)
    )

    w = _frequency_sweep(A, B, C, D, dt, A_cl)

    def L_of(x):
        return _siso_response(A, B, C, D, dt, x)

    L = L_of(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mag = np.log(np.abs(L))
    w_gc = _distinct(_refine_roots(lambda x: np.log(np.abs(L_of(x)[0])), w,
                                   _crossing_cells(log_mag), 1e-8))
    w_pc = _refine_roots(lambda x: np.angle(-L_of(x)[0]), w,
                         _crossing_cells(np.angle(-L), phase_like=True), 1e-8)
    if dt is not None:
        # L(e^{jπ}) = L(-1) is real: a phase crossover can sit at Nyquist.
        L_ny = L[-1]
        if np.isfinite(L_ny) and L_ny.real < 0 and abs(L_ny.imag) <= 1e-9 * abs(L_ny):
            w_pc = np.append(w_pc, w[-1])
    w_pc = _distinct(w_pc)
    L_pc, L_gc = L_of(w_pc), L_of(w_gc)
    gm, pm, dm, w_gm, w_pm = _margins_from_crossings(w_pc, L_pc, w_gc, L_gc, stable)

    def mag_of(realization):
        return lambda x: np.abs(_siso_response(*realization, dt, x))

    def high_frequency_limit(realization):
        # sup over [0, ∞) includes ω → ∞ for a continuous loop.
        return None if dt is not None else abs(complex(realization[3][0, 0]))

    ms, w_ms = _peak(mag_of(S), w, high_frequency_limit(S))
    mt, w_mt = _peak(mag_of(T), w, high_frequency_limit(T))
    T_dc = float(mag_of(T)([0.0])[0])
    bw = _bandwidth_from_magnitude(mag_of(T), w, T_dc, -3.0, refine=True)
    return LoopMargins(gm, pm, dm, w_gm, w_pm, ms, w_ms, mt, w_mt, bw, stable,
                       *_crossing_lists(w_pc, L_pc, w_gc, L_gc))


def _delayed_loop_margins(ss, tau) -> LoopMargins:
    """:func:`loop_margins` of ``L(s) e^{-s tau}`` for a state-space ``L``:
    crossovers and peaks refined on the exact delayed response; stability
    from the loop without the delay and its delay margin."""
    A, B, C, D, dt = ss
    free = loop_margins(LinearizedSystem(A, B, C, D, {}, dt=dt))
    stable = free.closed_loop_stable
    if stable is not None:
        stable = bool(stable) and tau < free.delay_margin

    def L_of(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        resp = _siso_response(A, B, C, D, dt, x)
        # An axis pole stays inf (inf * e^{-jωτ} would be nan).
        finite = np.isfinite(resp)
        out = resp.copy()
        out[finite] = resp[finite] * np.exp(-1j * x[finite] * tau)
        return out

    one_plus_d = 1.0 + D[0, 0]
    A_cl = A - B @ C / one_plus_d
    w = _frequency_sweep(A, B, C, D, dt, A_cl)
    # The delay turns the phase once every 2 pi / tau rad/s: sample it finely
    # enough to see each crossing of the negative real axis.
    top = w[-1] if dt is None else np.pi / dt
    dense = np.arange(np.pi / (16.0 * tau), top, np.pi / (16.0 * tau))
    w = np.unique(np.concatenate([w, dense[: 20000]]))
    L = L_of(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mag = np.log(np.abs(L))
    w_gc = _distinct(_refine_roots(lambda x: np.log(np.abs(L_of(x)[0])), w,
                                   _crossing_cells(log_mag), 1e-8))
    w_pc = _distinct(_refine_roots(lambda x: np.angle(-L_of(x)[0]), w,
                                   _crossing_cells(np.angle(-L), phase_like=True), 1e-8))
    L_pc, L_gc = L_of(w_pc), L_of(w_gc)
    gm, pm, dm, w_gm, w_pm = _margins_from_crossings(w_pc, L_pc, w_gc, L_gc, stable)

    def s_mag(x):
        Lx = L_of(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(1.0 / (1.0 + Lx))

    def t_mag(x):
        Lx = L_of(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(Lx / (1.0 + Lx))

    d = abs(float(D[0, 0]))
    # As ω → ∞ a continuous loop tends to D e^{-jω tau}, which turns: the
    # supremum of |S| there is 1/(1 - |D|), of |T| |D|/(1 - |D|).
    hf_s = None if dt is not None else (1.0 / abs(1.0 - d) if d < 1 else np.inf)
    hf_t = None if dt is not None else (d / abs(1.0 - d) if d < 1 else np.inf)
    ms, w_ms = _peak(s_mag, w, hf_s)
    mt, w_mt = _peak(t_mag, w, hf_t)
    T_dc = float(t_mag([0.0])[0])
    bw = _bandwidth_from_magnitude(t_mag, w, T_dc, -3.0, refine=True)
    return LoopMargins(gm, pm, dm, w_gm, w_pm, ms, w_ms, mt, w_mt, bw, stable,
                       *_crossing_lists(w_pc, L_pc, w_gc, L_gc))


def _loop_margins_from_data(w, L):
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mag = np.log(np.abs(L))
    phase = np.angle(L)

    cells = _crossing_cells(log_mag)
    w_gc, t = _interp_cells(w, log_mag, cells)
    dphase = np.angle(np.exp(1j * (phase[cells + 1] - phase[cells])))
    w_gc, L_gc = _distinct(w_gc, np.exp(1j * (phase[cells] + t * dphase)))

    g = np.angle(-L)
    cells = _crossing_cells(g, phase_like=True)
    w_pc, t = _interp_cells(w, g, cells)
    w_pc, L_pc = _distinct(
        w_pc, -np.exp(log_mag[cells] + t * (log_mag[cells + 1] - log_mag[cells]))
    )

    gm, pm, dm, w_gm, w_pm = _margins_from_crossings(w_pc, L_pc, w_gc, L_gc, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.abs(1.0 / (1.0 + L))
        T = np.abs(L / (1.0 + L))
    ks, kt = int(np.nanargmax(S)), int(np.nanargmax(T))
    bw = _bandwidth_from_magnitude(lambda x: T, w, float(T[0]), -3.0, refine=False)
    return LoopMargins(gm, pm, dm, w_gm, w_pm, float(S[ks]), float(w[ks]),
                       float(T[kt]), float(w[kt]), bw, None,
                       *_crossing_lists(w_pc, L_pc, w_gc, L_gc))


def bandwidth(system, dbdrop: float = -3.0) -> float:
    """First frequency (rad/s) where the gain drops ``dbdrop`` dB below DC.

    python-control's ``bandwidth`` convention: relative to the DC gain
    ``|G(0)|``, ``nan`` when that is infinite (an integrator), ``inf`` when
    the gain never drops that far (e.g. a feedthrough ``|D|`` above it).
    For the closed-loop bandwidth of a loop ``L`` use
    :attr:`LoopMargins.bandwidth` from :func:`loop_margins`, which applies
    this to ``T = L/(1 + L)``.

    Args:
        system: A SISO :class:`LinearizedSystem` or LTI block, or
            frequency-response data as :func:`loop_margins` takes it (the
            lowest-frequency sample then stands for DC, and the crossing is
            interpolated between samples).
        dbdrop: The drop, a negative number of dB.

    Not traceable (host-side, Python float).
    """
    if not np.isscalar(dbdrop) or not dbdrop < 0:
        raise ValueError(f"bandwidth: dbdrop must be a negative number of dB; got {dbdrop!r}.")
    ss = _siso_state_space(system, "bandwidth")
    if ss is None:
        w, G = _frequency_data(system, "bandwidth")
        mag = np.abs(G)
        return _bandwidth_from_magnitude(lambda x: mag, w, float(mag[0]), dbdrop, refine=False)
    A, B, C, D, dt = ss
    w = _frequency_sweep(A, B, C, D, dt)

    def mag_fn(x):
        return np.abs(_siso_response(A, B, C, D, dt, x))

    return _bandwidth_from_magnitude(mag_fn, w, float(mag_fn([0.0])[0]), dbdrop, refine=True)


@dataclass(frozen=True)
class Resonance:
    """A lightly damped mode of a SISO system; see :func:`resonances`.

    Attributes:
        natural_frequency: ``|p|`` (rad/s) of the mode's pole pair ``p, p̄``
            (for a discrete system, of ``p = log(z)/dt``).
        damping: ``-Re(p)/|p|``; negative for an unstable mode.
        peak_gain: The local maximum of ``|G(jω)|`` the mode raises, as a
            factor (see :attr:`peak_gain_db`); ``nan`` when it raises none
            (a mode damped above about ``1/√2``, or cancelled by a zero).
        peak_frequency: Where that maximum is (rad/s); ``nan`` likewise.
    """

    natural_frequency: float
    damping: float
    peak_gain: float
    peak_frequency: float

    @property
    def peak_gain_db(self) -> float:
        """:attr:`peak_gain` in dB (``20 log10``)."""
        return float(20.0 * np.log10(self.peak_gain))


def resonances(system, max_damping: float = 0.3) -> tuple:
    """The lightly damped modes of a SISO system, by increasing frequency.

    Every complex pole pair that the input drives and the output sees (a
    hidden mode cannot ring in this transfer) with damping at most
    ``max_damping`` gives one :class:`Resonance`: its natural frequency and
    damping from the pole itself, and the peak of the gain it raises,
    located on a sweep around the mode and refined by bounded maximization.

    Args:
        system: A SISO :class:`LinearizedSystem` (continuous or discrete) or
            an LTI block.
        max_damping: Largest damping ratio reported.

    Returns:
        A tuple of :class:`Resonance`; empty without such a mode.

    Not traceable (host-side, Python floats).
    """
    from scipy.optimize import minimize_scalar

    ss = _siso_state_space(system, "resonances")
    if ss is None:
        raise TypeError(
            "resonances takes a LinearizedSystem or an LTI block; got "
            f"{type(system).__name__}."
        )
    A, B, C, D, dt = ss
    poles = _seen_eigenvalues(A, B, C) if A.size else np.zeros(0, dtype=complex)
    if dt is not None:
        poles = poles[np.abs(poles) > 0]
        poles = np.log(poles.astype(complex)) / dt
    poles = poles[poles.imag > 0]  # one of each conjugate pair
    w_max = np.inf if dt is None else np.pi / dt

    def mag(x):
        return np.abs(_siso_response(A, B, C, D, dt, x))

    found = []
    for p in poles:
        wn = float(abs(p))
        zeta = float(-p.real / wn)
        if zeta > max_damping:
            continue
        if zeta == 0.0:
            found.append(Resonance(wn, zeta, float("inf"), wn))
            continue
        half = min(5.0 * abs(zeta), 0.5)
        w = np.linspace(wn * (1.0 - half), min(wn * (1.0 + half), w_max), 2001)
        m = mag(w)
        interior = np.nonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
        if interior.size == 0:
            found.append(Resonance(wn, zeta, float("nan"), float("nan")))
            continue
        k = int(interior[np.argmin(np.abs(w[interior] - wn))])
        res = minimize_scalar(
            lambda x: -mag(np.atleast_1d(x))[0],
            bounds=(w[k - 1], w[k + 1]),
            method="bounded",
            options={"xatol": 1e-12 * wn},
        )
        w_peak, peak = (float(res.x), float(-res.fun)) if -res.fun >= m[k] else (
            float(w[k]), float(m[k])
        )
        found.append(Resonance(wn, zeta, peak, w_peak))
    return tuple(sorted(found, key=lambda r: r.natural_frequency))


def _first_reach(t, d, level):
    """Earliest time ``d`` reaches ``level`` (interpolated), ``inf`` if never."""
    k = int(np.argmax(d >= level))
    if not d[k] >= level:
        return np.inf
    if k == 0:
        return t[0]
    return t[k - 1] + (level - d[k - 1]) / (d[k] - d[k - 1]) * (t[k] - t[k - 1])


def step_metrics(
    t,
    y,
    *,
    step_time: Optional[float] = None,
    initial_value: Optional[float] = None,
    final_value: Optional[float] = None,
    reference: Optional[float] = None,
    settling_band: float = 0.02,
    rise_limits: tuple = (0.1, 0.9),
) -> StepMetrics:
    """Rise time, settling time, overshoot, peak and steady-state error of a step.

    Works on any recorded step: :func:`step_response` output, or the time
    and output of a nonlinear ``simulate`` run (non-uniform samples are fine).

    Conventions are python-control's ``step_info``, generalized to a step
    from ``initial_value`` at ``step_time`` (python-control measures from 0
    at ``t = 0``; with those values the two agree):

    * rise time from 10 % to 90 % of the step ``final_value -
      initial_value``;
    * settling: inside ``±settling_band`` times the step amplitude around
      ``final_value``, from the settling time to the end of the trace;
    * overshoot and undershoot in percent of the step amplitude, so a
      downward step (to a negative value, say) overshoots *below* it;
    * peak: the sample farthest from ``initial_value``.

    Threshold crossings are interpolated linearly between samples
    (python-control snaps to the next sample, so the two differ by up to one
    sample interval); peaks are samples.

    The final value: without ``final_value`` it is the last sample, which is
    only meaningful if the response has stopped moving.  It is trusted, and
    ``settled`` is True, only if the response stays inside the band around
    it for at least as long as it took to get there (a record at least twice
    the settling time); otherwise everything that depends on it is ``nan``
    and ``settling_time`` is ``inf``.  A drift slower than the band over the
    whole record cannot be told from a settled response: pass
    ``final_value`` (a DC gain, a setpoint under integral action) when you
    know it.  With ``final_value`` given, a trace that ends outside the band
    (unstable, undamped, cut short) reports ``settled=False`` and
    ``settling_time=inf``, and a rise that never reaches 90 % is ``inf``.

    Args:
        t: Times, non-decreasing.
        y: Values, one per time; a ``(K, 1, 1)`` :func:`step_response`
            array is accepted.
        step_time: When the step is applied; samples before it are ignored
            and times are measured from it.  Default ``t[0]``.
        initial_value: The pre-step value.  Default: the response at
            ``step_time``.  A response with direct feedthrough jumps at the
            step (``step_response`` of a system with ``D != 0`` starts at
            ``D``); pass the pre-step value (0 for ``step_response``) to
            measure from it, as python-control does.
        final_value: The value the response settles to; see above.
        reference: The commanded value, for ``steady_state_error``.
        settling_band: Half-width of the band, as a fraction of the step
            amplitude.
        rise_limits: ``(low, high)`` fractions of the step for the rise
            time.

    Raises:
        ValueError: mismatched or non-finite arrays, a ``step_time`` outside
            the trace, a zero-amplitude step, or out-of-range options.
    """
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if y.ndim == 0 or y.shape[0] != t.size:
        raise ValueError(
            f"step_metrics: t and y need the same number of samples; got "
            f"{t.size} times and y of shape {y.shape}."
        )
    y = y.reshape(t.size, -1)
    if y.shape[1] != 1:
        raise ValueError(
            f"step_metrics takes one output channel; got {y.shape[1]} values "
            f"per sample. Select one, e.g. y[:, i, j]."
        )
    y = y[:, 0]
    if t.size < 2 or np.any(np.diff(t) < 0):
        raise ValueError("step_metrics: t must hold at least two non-decreasing times.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("step_metrics: t and y must be finite.")
    if not 0.0 < settling_band < 1.0:
        raise ValueError(f"step_metrics: settling_band must be in (0, 1); got {settling_band}.")
    lo, hi = rise_limits
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"step_metrics: rise_limits must satisfy 0 <= low < high <= 1; got {rise_limits}.")

    t0 = t[0] if step_time is None else float(step_time)
    if not t[0] <= t0 < t[-1]:
        raise ValueError(
            f"step_metrics: step_time={t0} lies outside the trace "
            f"[{t[0]}, {t[-1]})."
        )
    keep = t >= t0
    ts, ys = t[keep], y[keep]
    if ts[0] > t0:
        ts = np.concatenate([[t0], ts])
        ys = np.concatenate([[np.interp(t0, t, y)], ys])
    y0 = float(np.interp(t0, t, y)) if initial_value is None else float(initial_value)
    known_final = final_value is not None
    yf = float(final_value) if known_final else float(ys[-1])
    amplitude = yf - y0
    if amplitude == 0.0:
        raise ValueError(
            f"step_metrics: the final value equals the initial value ({yf}); "
            f"a zero-amplitude step has no step metrics."
        )
    d = (ys - y0) / amplitude  # normalized: 0 before the step, 1 at the end

    outside = np.abs(d - 1.0) > settling_band
    if not outside.any():
        t_in = ts[0]
    elif outside[-1]:
        t_in = np.inf
    else:
        k = int(np.nonzero(outside)[0][-1])
        edge = 1.0 + settling_band if d[k] > 1.0 else 1.0 - settling_band
        t_in = ts[k] + (edge - d[k]) / (d[k + 1] - d[k]) * (ts[k + 1] - ts[k])
    settled = bool(np.isfinite(t_in))
    if settled and not known_final:
        settled = bool(ts[-1] - t_in >= t_in - t0)

    k_peak = int(np.argmax(np.abs(ys - y0)))
    peak_value, peak_time = float(ys[k_peak]), float(ts[k_peak] - t0)

    if not settled and not known_final:
        nan = float("nan")
        return StepMetrics(nan, float("inf"), nan, nan, peak_value, peak_time,
                           yf, nan, False)
    t_hi = _first_reach(ts, d, hi)
    rise = np.inf if np.isinf(t_hi) else t_hi - _first_reach(ts, d, lo)
    return StepMetrics(
        rise_time=float(rise),
        settling_time=float(t_in - t0) if settled else float("inf"),
        overshoot=float(100.0 * max(0.0, d.max() - 1.0)),
        undershoot=float(100.0 * max(0.0, -d.min())),
        peak_value=peak_value,
        peak_time=peak_time,
        final_value=yf,
        steady_state_error=float("nan") if reference is None else float(reference) - yf,
        settled=settled,
    )


# ---------------------------------------------------------------------------
# T-109 phase 4 (LTI sub-piece): discretize a LinearizedSystem
# ---------------------------------------------------------------------------
#
# Phase 4 of T-109 calls for diagram-level higher-order operators —
# ``jaxonomy.discretize(diagram, dt, method)`` and
# ``jaxonomy.with_observer(diagram, gain)`` — promoted from the
# matrix-level helpers in ``jaxonomy.library.state_estimators.utils``.
# The full diagram-level lift (walking a Diagram tree and converting
# every continuous block to its discrete equivalent) is a large
# refactor; this ships the *LTI-level* sub-piece, which is what every
# downstream controller-design call actually consumes once linearize
# has run.
#
# Future work: a diagram-level ``discretize`` that walks the tree
# (filed as T-109-followup-diagram-level-discretize when the demand
# materialises).


def discretize(
    linsys,
    dt: float,
    *,
    method: str = "zoh",
    base_context=None,
    input_port=None,
    output_port=None,
    prewarp_frequency=None,
) -> LinearizedSystem:
    """Discretize a continuous-time linear system (T-109 phase 4).

    Two call patterns, dispatched on the type of ``linsys``:

    1. ``discretize(linsys: LinearizedSystem, dt, *, method)``  — the
       LTI-level path (shipped first as the T-109 phase-4 sub-piece).
       Wraps the matrix-level helpers in
       :mod:`jaxonomy.library.state_estimators.utils`.
    2. ``discretize(system: SystemBase, dt, *, method, base_context, input_port, output_port)``
       — the **diagram-level lift** (T-109 phase 4 completion).
       Linearizes ``system`` about ``base_context`` (via :func:`linearize`)
       then routes the result through path 1. Equivalent to
       ``discretize(linearize(system, base_context, ...), dt, method=method)``;
       provided so controller-design workflows can write
       ``ddiagram = jaxonomy.discretize(diagram, dt, base_context=ctx)``
       in one call.

    Converts ``dx/dt = Ax + Bu`` into ``x[k+1] = A_d x[k] + B_d u[k]``.
    ``"zoh"`` and ``"euler"`` keep ``C`` and ``D`` untouched; ``"tustin"``
    changes them too (see below). The operating point is forwarded. The
    returned :class:`LinearizedSystem` carries ``dt`` so downstream
    consumers (e.g. :meth:`LinearizedSystem.is_stable`) interpret it as
    discrete-time.

    Args:
        linsys: Either a continuous-time :class:`LinearizedSystem`
            (``dt`` must be ``None``) or a :class:`SystemBase` /
            :class:`Diagram`. In the diagram case, ``base_context`` is
            required.
        dt: Sampling period in seconds. Must be positive.
        method: Discretization rule.
            ``"zoh"`` (default) — exact zero-order-hold, read off the
            augmented matrix exponential
            ``expm([[A, B], [0, 0]]·dt) = [[A_d, B_d], [0, I]]``. Exact
            for singular ``A`` too, so integrator dynamics need no
            special-casing.
            ``"euler"`` — first-order forward-Euler:
            ``A_d = I + A·dt``, ``B_d = B·dt``. Cheap and JAX-clean but
            biased; use ``"zoh"`` unless you specifically need the
            Euler shape for hardware-in-the-loop parity.
            ``"tustin"`` — bilinear transform ``s = k (z - 1) / (z + 1)``
            with ``k = 2 / dt``, in the realization of
            ``scipy.signal.cont2discrete(..., method="bilinear")``: with
            ``M = I - A·T/2`` and ``T = 2 / k``,
            ``A_d = M⁻¹ (I + A·T/2)``, ``B_d = M⁻¹ B·T``,
            ``C_d = C M⁻¹``, ``D_d = D + C B_d / 2``. Maps the stable
            half-plane onto the unit disk, so stability is preserved,
            but compresses frequencies: continuous ``ω`` appears at
            ``(2/dt)·atan(ω·dt/2)``. Fails (non-finite matrices) only
            if ``A`` has the eigenvalue ``k`` exactly.
        base_context: Required when ``linsys`` is a SystemBase /
            Diagram; ignored when it's already a LinearizedSystem.
            The operating point about which to linearize.
        input_port: Optional input port for :func:`linearize` (diagram
            path only). Defaults to the diagram's single input.
        output_port: Optional output port for :func:`linearize`
            (diagram path only). Defaults to the diagram's single
            output.
        prewarp_frequency: ``"tustin"`` only. Angular frequency ``ω₀``
            (rad/s) at which the discrete frequency response is made to
            equal the continuous one exactly, by using
            ``k = ω₀ / tan(ω₀·dt/2)`` in place of ``2 / dt``. Must lie
            in ``(0, π/dt)``. ``None`` (default) is plain Tustin. The
            returned system still samples at ``dt``.

    Returns:
        A new :class:`LinearizedSystem` with discrete matrices and
        ``dt`` set. ``operating_point`` is forwarded unchanged, and so
        are ``C`` and ``D`` for ``"zoh"`` and ``"euler"``.

    Raises:
        ValueError: If ``dt <= 0``, ``method`` is not ``"zoh"``,
            ``"euler"`` or ``"tustin"``, ``prewarp_frequency`` is given
            with another method or lies outside ``(0, π/dt)``,
            ``linsys`` is already discrete, or the diagram path is
            invoked without ``base_context``.

    Notes:
        Differentiable through ``A``, ``B``, ``C``, ``D``, ``dt`` and
        ``prewarp_frequency`` via the JAX-traceable matrix exponential
        and linear solves.
        The diagram path is differentiable through whatever
        :func:`linearize` is itself differentiable through.

    See also:
        :func:`linearize` — the continuous-time linearization step.
        :func:`jaxonomy.library.state_estimators.utils.discretize_forward_zoh`
            and :func:`discretize_forward_euler` — the matrix-level
            primitives the LTI path wraps.
    """
    # Diagram-level dispatch: linearize first, then route through the
    # LTI path. Detect by the absence of LinearizedSystem-y attributes
    # rather than isinstance so we accept any structurally-equivalent
    # wrapper.
    if not isinstance(linsys, LinearizedSystem):
        if base_context is None:
            raise ValueError(
                "discretize: when the first argument is a SystemBase / "
                "Diagram, base_context= is required (it's the operating "
                "point to linearize about)."
            )
        # Lazy import to avoid the framework→library cycle at module load.
        from .linear_system import linearize

        kwargs = {}
        if input_port is not None:
            kwargs["input_port"] = input_port
        if output_port is not None:
            kwargs["output_port"] = output_port
        linsys = linearize(linsys, base_context, **kwargs)

    from .state_estimators.utils import (
        discretize_forward_euler,
        discretize_forward_zoh,
    )

    if linsys.dt is not None:
        raise ValueError(
            f"discretize: linsys already carries dt={linsys.dt!r}; "
            f"discretizing an already-discrete LinearizedSystem is not "
            f"well-defined without re-continuization first."
        )
    if method not in ("zoh", "euler", "tustin"):
        raise ValueError(
            f"discretize: unknown method {method!r}; expected "
            f"'zoh', 'euler' or 'tustin'."
        )
    if prewarp_frequency is not None and method != "tustin":
        raise ValueError(
            f"discretize: prewarp_frequency only applies to method='tustin'; "
            f"got method={method!r}."
        )
    # Concrete-only positivity check — under jax.grad / jit ``dt`` is a
    # traced array and we cannot coerce it to a Python float. Skip the
    # eager validation in that case; XLA will surface any value-domain
    # issues at runtime via the underlying linear-algebra ops.
    try:
        dt_concrete = float(dt)
    except (TypeError, jax.errors.ConcretizationTypeError):
        dt_concrete = None
    if dt_concrete is not None and not (dt_concrete > 0):
        raise ValueError(f"discretize: dt must be positive; got {dt!r}.")
    if prewarp_frequency is not None and dt_concrete is not None:
        try:
            w0 = float(prewarp_frequency)
        except (TypeError, jax.errors.ConcretizationTypeError):
            w0 = None
        if w0 is not None and not (0.0 < w0 < np.pi / dt_concrete):
            raise ValueError(
                f"discretize: prewarp_frequency must lie in (0, pi/dt) = "
                f"(0, {np.pi / dt_concrete:.6g}) rad/s for dt={dt_concrete!r}; "
                f"got {prewarp_frequency!r}. Frequencies at or above the "
                f"Nyquist frequency have no discrete-time counterpart."
            )

    A = jnp.asarray(linsys.A)
    if A.ndim == 0:
        A = A.reshape((1, 1))
    elif A.ndim == 1:
        n = A.size
        A = A.reshape((n, n))
    n = A.shape[0]

    B = _ensure_2d(linsys.B, n, max(jnp.asarray(linsys.B).size // n, 1))

    C, D = linsys.C, linsys.D
    if method == "zoh":
        Ad, Bd = discretize_forward_zoh(A, B, dt)
    elif method == "euler":
        Ad, Bd = discretize_forward_euler(A, B, dt)
    else:  # "tustin"
        Ad, Bd, C, D = _discretize_tustin(A, B, C, D, dt, prewarp_frequency)

    # Stamp dt as a Python float when concrete (so the dataclass repr is
    # readable and is_discrete is cheap); pass through the traced array
    # unchanged when called under jit / grad.
    dt_field = dt_concrete if dt_concrete is not None else dt
    return LinearizedSystem(
        A=Ad,
        B=Bd,
        C=C,
        D=D,
        operating_point=linsys.operating_point,
        dt=dt_field,
    )


def _discretize_tustin(A, B, C, D, dt, prewarp_frequency):
    """Bilinear transform in scipy's ``gbt`` (alpha = 1/2) realization.

    Prewarping replaces ``2/dt`` in ``s = (2/dt)(z - 1)/(z + 1)`` by
    ``ω₀ / tan(ω₀ dt / 2)``, which is the same as running the plain
    transform with the step ``T = 2 tan(ω₀ dt / 2) / ω₀``.
    """
    n = A.shape[0]
    m = B.shape[1]
    C = jnp.asarray(C)
    if C.ndim <= 1:
        C = C.reshape((max(C.size // n, 1), n))
    D = _ensure_2d(D, C.shape[0], m)
    if prewarp_frequency is None:
        T = dt
    else:
        T = 2.0 * jnp.tan(prewarp_frequency * dt / 2.0) / prewarp_frequency
    eye = jnp.eye(n, dtype=jnp.result_type(A, T))
    M = eye - A * (T / 2.0)
    Ad = jnp.linalg.solve(M, eye + A * (T / 2.0))
    Bd = jnp.linalg.solve(M, B * T)
    Cd = jnp.linalg.solve(M.T, C.T).T
    Dd = D + 0.5 * (C @ Bd)
    return Ad, Bd, Cd, Dd


# ---------------------------------------------------------------------------
# T-109-followup-with-observer: attach a Luenberger observer to a plant
# ---------------------------------------------------------------------------


def with_observer(
    plant,
    observer,
    *,
    plant_u_port: int = 0,
    plant_y_port: int = 0,
    name: str = "plant_with_observer",
):
    """Build a new diagram with ``observer`` attached to ``plant``.

    Wires the plant's control input through to both the plant and the
    observer; wires the plant's measurement output through to the
    observer; exports the observer's ``x_hat`` estimate as a top-level
    output of the augmented diagram. The plant's other output ports
    are not re-exported automatically — call sites that need them can
    wire them up in a parent diagram.

    Args:
        plant: A built :class:`Diagram` (or :class:`SystemBase`)
            representing the open-loop plant. Must expose at least one
            input port (for control ``u``) and one output port (for
            measurement ``y``).
        observer: A built observer block (typically
            :class:`jaxonomy.library.Luenberger` or any block that
            accepts ``(u, y)`` inputs and produces ``x_hat`` as its
            first output port).
        plant_u_port: Index of the plant input port carrying the
            control signal ``u``. Defaults to 0.
        plant_y_port: Index of the plant output port carrying the
            measurement ``y``. Defaults to 0.
        name: Name for the resulting wrapper diagram.

    Returns:
        A new :class:`Diagram` containing both ``plant`` and
        ``observer`` wired as described, with:

        * a single exported input port ``u`` (the control signal,
          fed to both the plant and the observer's ``u`` input),
        * a single exported output port ``x_hat`` (the observer's
          state estimate).

    Notes:
        The result is a "passive" instrumentation pattern — the
        observer reads ``(u, y)`` and emits an estimate, but the
        estimate is not fed back into the plant. To close a loop
        around the estimate (state-feedback control with observed
        state), build a controller subdiagram and wire its output
        back to ``plant.u`` in a parent diagram.
    """
    # Lazy import to avoid the framework→library cycle.
    from ..framework import DiagramBuilder
    from .routing import IOPort

    builder = DiagramBuilder()
    p = builder.add(plant)
    o = builder.add(observer)

    # The control signal needs to fan out to both the plant's u-input
    # and the observer's u-input. ``DiagramBuilder.export_input`` only
    # maps an exported port to one destination, so we use an IOPort
    # passthrough as the fan-out node: external "u" → IOPort → both.
    u_router = builder.add(IOPort(name="u_router"))
    builder.connect(u_router.output_ports[0], p.input_ports[plant_u_port])
    builder.connect(u_router.output_ports[0], o.input_ports[0])
    builder.connect(p.output_ports[plant_y_port], o.input_ports[1])

    builder.export_input(u_router.input_ports[0], name="u")
    builder.export_output(o.output_ports[0], name="x_hat")
    return builder.build(name=name)
