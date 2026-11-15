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


def _estimate(system, context, t_span):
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
    jacobians = np.asarray(jax.jit(jax.vmap(jax.jacfwd(f)))(points))
    best = max((_spread(J) for J in jacobians), key=lambda r: r[0])
    return best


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
            ratio, fast, slow, fast_rate, slow_rate = _estimate(system, context, t_span)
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
