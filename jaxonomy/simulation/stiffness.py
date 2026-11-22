# SPDX-License-Identifier: MIT

"""What ``ode_solver_method="auto"`` resolves to, and why.

A system with a mass matrix gets BDF, as before. Otherwise ``simulate``
estimates stiffness from the spread of the eigenvalues of the ODE Jacobian:
the stiffness ratio ``max|Re λ| / min|Re λ|`` over the decaying modes, with
``1e3`` or more the usual practical threshold for stiffness (Hairer and Wanner,
*Solving ODEs II*, §IV.1). A stiff model gets BDF, any other keeps Dopri5.

The Jacobian is taken at the initial state and at a few points along the
initial direction of motion, ``x0 + h f(x0)`` for ``h`` from 1e-3 to 1e-9 of
the horizon: a model whose fast scale only appears once its state leaves an
exact initial value (Robertson's chemistry starts with two species at zero,
where the fast reactions are switched off) shows its stiffness there.

Stiffness is a property of the steps a run takes, not of the model alone: an
explicit method is held back only where its stability, not its accuracy,
limits the step. A model's periodic updates end a step at every sample, so a
stiff model whose smallest update period is a step at which Dopri5 is already
stable for every decaying mode (``|R(h λ)| <= 1`` for Dopri5's stability
function ``R``) gains nothing from BDF, and keeps Dopri5
(``rule="explicit_stable_at_update_period"``). Such a model is often one whose
right-hand side switches with its state (a brake or a Coulomb friction torque
``T * sign(ω)``), where BDF's Newton iteration cannot settle once the switch
chatters and its steps collapse, while an explicit step chatters through.

The estimate costs one compiled Jacobian per model; above ``MAX_STATES``
continuous states it is skipped, saying so, and today's rule applies. The
decision is made once per model (and its ``with_parameters`` copies) and
horizon.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from ..logging import logger

if TYPE_CHECKING:
    from ..framework import ContextBase, SystemBase

__all__ = ["resolve_auto_method", "STIFFNESS_THRESHOLD", "MAX_STATES"]

STIFFNESS_THRESHOLD = 1e3
MAX_STATES = 200
_LADDER = 10.0 ** -np.arange(3, 10)  # fractions of the horizon

_DECISIONS: dict = {}  # (id(lineage), t0, tf, rtol, atol) -> (lineage ref, choice)


def _ref(obj):
    try:
        return weakref.ref(obj)
    except TypeError:  # not weak-referenceable: hold it (lineage tokens are tiny)
        return lambda: obj


def _state_names(system, context) -> list:
    """``block[i]`` for every component of the flattened continuous state."""
    import jax

    from ..framework.context import DiagramContext

    if isinstance(context, DiagramContext):
        by_id = {leaf.system_id: leaf for leaf in system.leaf_systems}
        subs = [(by_id.get(s.system_id), s) for s in context.continuous_subcontexts]
    else:
        subs = [(system, context)]
    names = []
    for leaf, sub in subs:
        n = sum(int(np.size(x)) for x in jax.tree_util.tree_leaves(sub.continuous_state))
        label = ".".join(leaf.name_path) if leaf is not None else "?"
        names.extend([f"{label}[{i}]" if n > 1 else label for i in range(n)])
    return names


def _spread(J: np.ndarray):
    """Stiffness ratio of ``J``, the flat state indices that carry the fast
    and the slow decaying modes, and those modes' decay rates (1/s)."""
    if not np.isfinite(J).all():
        return 1.0, None, None, None, None
    lam, vec = np.linalg.eig(J)
    decaying = np.flatnonzero(lam.real < 0)
    if decaying.size == 0:
        return 1.0, None, None, None, None
    rates = -lam.real[decaying]
    keep = rates > 1e-12 * rates.max()  # a zero mode (a free integrator) has no scale
    decaying, rates = decaying[keep], rates[keep]
    fast, slow = decaying[np.argmax(rates)], decaying[np.argmin(rates)]
    # Modal participation factors |v_k w_k| (right times left eigenvector):
    # the state a mode lives in, even when conservation couples the states.
    try:
        left = np.linalg.inv(vec)
        part = np.abs(vec * left.T)
    except np.linalg.LinAlgError:
        part = np.abs(vec)
    return (
        float(rates.max() / rates.min()),
        int(np.argmax(part[:, fast])),
        int(np.argmax(part[:, slow])),
        float(rates.max()),
        float(rates.min()),
    )


def _jacobians(system, context, t_span):
    """The right-hand side's Jacobian at the start and at points a short way
    along the initial direction of motion (fractions of the horizon)."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree

    y0, unravel = ravel_pytree(context.continuous_state)

    def f(y):
        ctx = context.with_continuous_state(unravel(y))
        return ravel_pytree(system.eval_time_derivatives(ctx))[0]

    horizon = float(t_span[1]) - float(t_span[0])
    f0 = jax.jit(f)(y0)
    points = jnp.concatenate(
        [y0[None], y0[None] + (horizon * _LADDER)[:, None] * f0[None]]
    )
    return np.asarray(jax.jit(jax.vmap(jax.jacfwd(f)))(points))


def _estimate(system, context, t_span):
    jacobians = _jacobians(system, context, t_span)
    best = max((_spread(J) for J in jacobians), key=lambda r: r[0])
    return best, jacobians


def _update_period(system) -> float | None:
    """The smallest period of the system's periodic updates, which caps every
    step of a run; None without one."""
    import jax

    from ..framework.event import is_event_data

    periodic = system.periodic_events
    if not periodic.has_events:
        return None
    periods = jax.tree_util.tree_leaves(
        jax.tree_util.tree_map(lambda e: e.period, periodic, is_leaf=is_event_data)
    )
    finite = [float(p) for p in periods if np.isfinite(float(p)) and float(p) > 0]
    return min(finite) if finite else None


def _dopri5_gain(z):
    """|R(z)| of Dopri5 (Dormand and Prince's 5th-order solution): how much one
    step multiplies a mode ``y' = lambda y`` by, at ``z = h lambda``."""
    return np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24 + z**5 / 120 + z**6 / 600)


def _explicit_stable_at(jacobians, step) -> bool:
    """Whether a Dopri5 step of ``step`` damps every decaying mode of every
    Jacobian (so stability never holds its steps below ``step``)."""
    for J in jacobians:
        if not np.isfinite(J).all():
            return False
        lam = np.linalg.eigvals(J)
        lam = lam[lam.real < 0]
        if lam.size and float(np.max(_dopri5_gain(step * lam))) > 1 + 1e-9:
            return False
    return True


def _rk4_gain(z):
    """|R(z)| of the classic RK4 method: how much one step multiplies a mode
    ``y' = lambda y`` by, at ``z = h lambda``."""
    return np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)


def rk4_step_warning(system, context, t_span, step) -> str | None:
    """The warning for a fixed RK4 step that amplifies a decaying mode of
    ``system`` (its Jacobian at the start, and a short way along), naming
    the mode, the state it lives in and the step that holds it; else None.
    Not checked on a model too large for the stiffness estimate, or one that
    cannot be evaluated outside a run."""
    import jax

    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(
            (tuple(t_span), step))):
        # Under an outer jit, grad or vmap of the span there is no horizon to
        # check on, and none to key the check by, as for the ``auto`` decision.
        return None
    # One check per model, horizon and step, as the ``auto`` decision is.
    lineage = getattr(system, "_kernel_lineage_token", None)
    anchor = lineage() if callable(lineage) else system
    key = ("rk4", id(anchor), float(t_span[0]), float(t_span[1]), float(step))
    hit = _DECISIONS.get(key)
    if hit is not None and hit[0]() is anchor:
        return hit[1]
    text = _rk4_step_warning(system, context, t_span, step)
    _DECISIONS[key] = (_ref(anchor), text)
    return text


def _rk4_step_warning(system, context, t_span, step):
    import jax

    if (
        not system.has_continuous_state
        or system.has_ode_side_effects
        or system.has_feedthrough_side_effects
        or any(
            isinstance(x, jax.core.Tracer)
            for x in jax.tree_util.tree_leaves((context, tuple(t_span)))
        )
    ):
        return None
    names = _state_names(system, context)
    if len(names) > MAX_STATES:
        return None
    try:
        jacobians = _jacobians(system, context, t_span)
    except Exception:  # the model cannot be evaluated outside a run
        return None
    worst = None
    for J in jacobians:
        if not np.isfinite(J).all():
            continue
        lam, vec = np.linalg.eig(J)
        for k in np.flatnonzero(lam.real < 0):
            g = float(_rk4_gain(step * lam[k]))
            if g > 1 + 1e-9 and (worst is None or g > worst[0]):
                worst = (g, lam[k], vec, k)
    if worst is None:
        return None
    gain, lam_k, vec, k = worst
    lo, hi = 0.0, float(step)  # the largest step with |R| <= 1 for this mode
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _rk4_gain(mid * lam_k) <= 1 else (lo, mid)
    try:
        part = np.abs(vec * np.linalg.inv(vec).T)[:, k]
    except np.linalg.LinAlgError:
        part = np.abs(vec[:, k])
    state = names[int(np.argmax(part))]
    value = f"{lam_k.real:.4g}" if abs(lam_k.imag) < 1e-12 * abs(lam_k) else f"{lam_k:.4g}"
    return (
        f"simulate: ode_solver_method='rk4' with a fixed step of {step:g} s "
        f"amplifies a decaying mode of this model (eigenvalue {value} /s, in "
        f"{state!r}): each step multiplies it by {gain:.3g}, so the answer "
        f"grows without bound. A step of at most {lo:.3g} s holds it: set "
        f"SimulatorOptions(max_minor_step_size=...) below that, or use "
        f"ode_solver_method='dopri5' or 'bdf'."
    )


def resolve_auto_method(
    system: "SystemBase",
    context: "ContextBase",
    t_span,
    rtol: float,
    atol: float,
) -> tuple[str, dict[str, Any]]:
    """Resolve ``"auto"`` to ``"bdf"`` or ``"dopri5"`` for ``system``;
    returns the method and the reason (a JSON-friendly dict)."""
    if getattr(system, "has_mass_matrix", False):
        return "bdf", {"rule": "mass_matrix"}
    if not system.has_continuous_state:
        return "dopri5", {"rule": "no_continuous_state"}
    if system.has_ode_side_effects or system.has_feedthrough_side_effects:
        # Evaluating such a model outside the run could change its state.
        return "dopri5", {"rule": "side_effects"}
    import jax

    if any(
        isinstance(x, jax.core.Tracer)
        for x in jax.tree_util.tree_leaves((context, tuple(t_span)))
    ):
        # Under an outer jit, grad or vmap there are no values to estimate from.
        return "dopri5", {"rule": "traced"}

    # One decision per model and horizon: a ``with_parameters`` copy shares
    # its original's kernel lineage, and with it the decision, so a sweep over
    # copies compiles nothing here either.
    lineage = getattr(system, "_kernel_lineage_token", None)
    anchor = lineage() if callable(lineage) else system
    key = (id(anchor), float(t_span[0]), float(t_span[1]), rtol, atol)
    hit = _DECISIONS.get(key)
    if hit is not None and hit[0]() is anchor:
        return hit[1]

    names = _state_names(system, context)
    if len(names) > MAX_STATES:
        logger.info(
            "ode_solver_method='auto': %d continuous states is above the %d "
            "up to which the stiffness estimate is taken; using dopri5, as "
            "for any model without a mass matrix.",
            len(names), MAX_STATES,
        )
        choice = ("dopri5", {"rule": "too_many_states_to_estimate", "n_states": len(names)})
    else:
        try:
            (ratio, fast, slow, fast_rate, slow_rate), jacobians = _estimate(
                system, context, t_span
            )
        except Exception as exc:  # the model cannot be evaluated outside a run
            logger.info(
                "ode_solver_method='auto': no stiffness estimate (%s); using dopri5.",
                type(exc).__name__,
            )
            choice = ("dopri5", {"rule": "no_estimate"})
        else:
            stiff = ratio >= STIFFNESS_THRESHOLD
            method = "bdf" if stiff else "dopri5"
            reason = {
                "rule": "stiffness_ratio",
                "ratio": ratio,
                "threshold": STIFFNESS_THRESHOLD,
                "fast_state": names[fast] if fast is not None else None,
                "slow_state": names[slow] if slow is not None else None,
                # Time constants of the fastest and slowest decaying modes.
                "fast_time_scale_s": None if fast_rate is None else 1.0 / fast_rate,
                "slow_time_scale_s": None if slow_rate is None else 1.0 / slow_rate,
            }
            period = _update_period(system) if stiff else None
            if period is not None and _explicit_stable_at(jacobians, period):
                method = "dopri5"
                reason = {
                    **reason,
                    "rule": "explicit_stable_at_update_period",
                    "update_period_s": period,
                }
                logger.info(
                    "ode_solver_method='auto' chose dopri5: stiffness ratio %.3g >= "
                    "%.0e (fast time scale %.3g s in %s), but the model's updates "
                    "every %.3g s end each step where an explicit step is stable "
                    "for every mode, so BDF would take no longer steps.",
                    ratio, STIFFNESS_THRESHOLD,
                    reason["fast_time_scale_s"] or float("nan"), reason["fast_state"],
                    period,
                )
            else:
                logger.info(
                    "ode_solver_method='auto' chose %s: stiffness ratio %.3g %s %.0e "
                    "(fast time scale %.3g s in %s, slow %.3g s in %s).",
                    method, ratio, ">=" if stiff else "<", STIFFNESS_THRESHOLD,
                    reason["fast_time_scale_s"] or float("nan"), reason["fast_state"],
                    reason["slow_time_scale_s"] or float("nan"), reason["slow_state"],
                )
            choice = (method, reason)
    _DECISIONS[key] = (_ref(anchor), choice)
    if len(_DECISIONS) > 256:
        for k in [k for k, (ref, _) in _DECISIONS.items() if ref() is None]:
            del _DECISIONS[k]
    return choice
