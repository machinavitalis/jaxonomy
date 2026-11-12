# SPDX-License-Identifier: MIT

"""
Parameter combinations an objective cannot resolve.

When parameters enter a model only through a combination (two gains seen
only as their product, two offsets only as their sum), the objective is flat
along a direction in parameter space. A fit then stops at an arbitrary point
on that direction with a small loss, and a gradient-size screen misses it:
the gradient vanishes along the flat direction, not across it.

The flat direction is a near-zero eigenvalue of a Hessian taken in scaled
coordinates. Two scalings are used, both unchanged by each parameter's units:

* relative changes, ``p_i -> p_i exp(u_i)``: the Hessian in ``u`` is
  ``P H P + diag(p * g)`` with ``P = diag(p)``. A product or ratio of
  parameters is exactly flat in ``u`` at any point, optimum or not.
* scaled absolute changes, ``p_i -> p_i (1 + u_i)``: the Hessian in ``u`` is
  ``P H P``. A weighted sum is exactly flat in ``u`` at any point.

At a stationary point (``g = 0``) the two coincide; a short probe of the
objective along the direction then tells which form describes it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from jaxonomy.logging import logger

from .optimizable import OptimizableWithStochasticVars

# A direction is reported when the objective's curvature along it is at most
# this fraction of the largest curvature, both on a scaled Hessian (so the
# ratio does not depend on the parameters' units). 1e-6 is the condition
# number `SensitivityResult.condition_number` documents as near-collinear: the
# combination is then over 1000x less determined, in relative terms, than the
# best-determined one. The finite-difference Hessian computed here put an exact
# product's flat direction at 1e-10 of the largest eigenvalue or below on the
# tests' simulation objectives, well under the threshold.
RELATIVE_CURVATURE_TOL = 1e-6

# A parameter belongs to a flat direction when its component is at least a
# tenth of the largest one: within an order of magnitude of the dominant
# parameter, rather than numerical leakage into the others.
_MEMBER_FRACTION = 0.1

# Parameters within this of zero are scaled absolutely (by 1), as in
# `compute_sensitivity`'s normalised sensitivity.
_ZERO = 1e-10

# Relative finite-difference step on the autodiff gradient.
_FD_STEP = 1e-4

# The post-fit check costs 2 n gradient evaluations; above this many
# parameters it is skipped.
MAX_PARAMS_CHECKED_AFTER_FIT = 100


def _expand_param_names(params_dict: dict) -> list[str]:
    """Expand a parameter dict into flat names.

    Scalar parameters contribute one name each; array parameters contribute
    one name per element: ``"theta[0,1]"``, ``"theta[2,0]"``, etc.
    """
    names: list[str] = []
    for key, val in params_dict.items():
        val_np = np.asarray(val)
        if val_np.ndim == 0 or val_np.size == 1:
            names.append(key)
        else:
            for idx in np.ndindex(val_np.shape):
                idx_str = ",".join(map(str, idx))
                names.append(f"{key}[{idx_str}]")
    return names


@dataclass
class UnidentifiableDirection:
    """A direction in parameter space along which the objective is flat.

    Attributes
    ----------
    params : list[str]
        The parameters that move along the direction.
    direction : dict[str, float]
        Unit vector over all parameters of relative changes ``dp/p``
        (``dp`` for a parameter at zero).
    kind : str
        ``"relative"`` when the objective stays flat along the curve
        ``p_i exp(t u_i)`` (a product or ratio is what is determined),
        ``"absolute"`` when it stays flat along the line ``p_i (1 + t u_i)``
        (a weighted sum is).
    combination : str
        The combination of ``params`` the objective does determine, e.g.
        ``"S * a"``. Empty for a single parameter (the objective does not
        depend on it) or for three or more (several combinations are).
    relative_curvature : float
        The curvature along the direction over the largest curvature.
    """

    params: list[str]
    direction: dict[str, float]
    kind: str
    combination: str
    relative_curvature: float

    def __str__(self) -> str:
        curvature = f"relative curvature {self.relative_curvature:.1e}"
        if len(self.params) == 1:
            return f"the objective does not depend on {self.params[0]} ({curvature})"
        along = " : ".join(f"d{p}/{p}" for p in self.params)
        ratio = " : ".join(f"{self.direction[p]:.3g}" for p in self.params)
        text = (
            f"{', '.join(self.params)} are not separately identifiable: the "
            f"objective is flat along {along} = {ratio} ({curvature})"
        )
        if self.combination:
            text += f"; only {self.combination} is determined"
        return text


def _monomial(names, exponents):
    def power(n, e):
        return n if np.isclose(abs(e), 1) else f"{n}^{abs(e):.3g}"

    num = [power(n, e) for n, e in zip(names, exponents) if e > 0]
    den = [power(n, e) for n, e in zip(names, exponents) if e < 0]
    text = " * ".join(num) if num else "1"
    return text + "".join(f" / {d}" for d in den)


def _linear_form(names, weights):
    text = ""
    for i, (n, w) in enumerate(zip(names, weights)):
        coeff = "" if np.isclose(abs(w), 1) else f"{abs(w):.3g}*"
        sign = ("-" if w < 0 else "") if i == 0 else (" - " if w < 0 else " + ")
        text += f"{sign}{coeff}{n}"
    return text


def _combination(kind, names, v, scale):
    """The combination of a two-parameter direction that stays determined."""
    if len(names) != 2:
        return ""
    if kind == "absolute":
        v = v * scale  # back to absolute changes
    w = np.array([v[1], -v[0]])  # orthogonal to the flat direction
    w = w / np.max(np.abs(w)) * np.sign(w[0])
    return _monomial(names, w) if kind == "relative" else _linear_form(names, w)


def find_unidentifiable_directions(
    hessian,
    gradient,
    params_flat,
    names,
    objective=None,
    rtol: float = RELATIVE_CURVATURE_TOL,
) -> list[UnidentifiableDirection]:
    """Directions along which an objective is flat at ``params_flat``.

    Parameters
    ----------
    hessian, gradient : array-like
        Hessian and gradient of the objective at ``params_flat``.
    params_flat : array-like
        The point, as a flat vector.
    names : list[str]
        One name per entry of ``params_flat``.
    objective : callable or None
        The objective on flat vectors. Used to tell a product from a sum when
        both scalings show the same flat direction (at a stationary point);
        without it the direction is reported as relative.
    rtol : float
        Curvature, relative to the largest, below which a direction is flat.
    """
    p = np.asarray(params_flat, dtype=float).ravel()
    g = np.asarray(gradient, dtype=float).ravel()
    H = np.asarray(hessian, dtype=float)
    if p.size == 0 or not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
        return []
    H = 0.5 * (H + H.T)
    nonzero = np.abs(p) > _ZERO
    scale = np.where(nonzero, p, 1.0)
    H_abs = scale[:, None] * H * scale[None, :]
    H_rel = H_abs + np.diag(np.where(nonzero, p * g, 0.0))

    def flat(M):
        lam, V = np.linalg.eigh(M)
        top = np.max(np.abs(lam))
        rel = np.abs(lam) / top if top > 0 else np.zeros_like(lam)
        keep = rel <= rtol
        return V[:, keep], rel[keep]

    V_rel, c_rel = flat(H_rel)
    V_abs, c_abs = flat(H_abs)

    candidates = []
    for k in range(V_rel.shape[1]):
        v = V_rel[:, k]
        # The same direction is flat in both scalings when the gradient term
        # is negligible along it; then probe which form the objective follows.
        in_abs = V_abs.shape[1] and np.linalg.norm(v - V_abs @ (V_abs.T @ v)) < 0.1
        kind = "relative"
        if in_abs and objective is not None:
            kind = _probe_kind(objective, p, v, nonzero, scale)
        candidates.append((kind, v, c_rel[k]))
    for k in range(V_abs.shape[1]):
        v = V_abs[:, k]
        if V_rel.shape[1] and np.linalg.norm(v - V_rel @ (V_rel.T @ v)) < 0.1:
            continue  # already reported from the relative scaling
        candidates.append(("absolute", v, c_abs[k]))

    directions = []
    for kind, v, curvature in candidates:
        v = v * np.sign(v[np.argmax(np.abs(v))])
        members = np.flatnonzero(np.abs(v) >= _MEMBER_FRACTION * np.max(np.abs(v)))
        member_names = [names[i] for i in members]
        directions.append(
            UnidentifiableDirection(
                params=member_names,
                direction={n: float(x) for n, x in zip(names, v)},
                kind=kind,
                combination=_combination(kind, member_names, v[members], scale[members]),
                relative_curvature=float(curvature),
            )
        )
    return directions


def _probe_kind(objective, p, v, nonzero, scale, step=0.1):
    """Move 10 % along ``v`` as a relative and as an absolute change, and
    keep the form along which the objective changes less."""
    f0 = float(objective(jnp.asarray(p)))
    p_rel = np.where(nonzero, p * np.exp(step * v), p + step * v)
    p_abs = p + step * v * scale
    d_rel = abs(float(objective(jnp.asarray(p_rel))) - f0)
    d_abs = abs(float(objective(jnp.asarray(p_abs))) - f0)
    return "relative" if d_rel <= d_abs else "absolute"


def _in_original_space(optimizable, params_flat):
    """Map an optimizer-space flat vector to the original parameters, with
    the objective as a function of those."""
    params_flat = jnp.asarray(params_flat, dtype=float)
    tf = getattr(optimizable, "transformation", None)
    if tf is None:
        names = _expand_param_names(optimizable.unflatten_params(params_flat))
        return params_flat, optimizable.objective_flat, names
    original = tf.inverse_transform(optimizable.unflatten_params(params_flat))
    p_orig, unflatten_orig = ravel_pytree(original)

    def objective(p):
        transformed = tf.transform(unflatten_orig(p))
        return optimizable.objective_flat(ravel_pytree(transformed)[0])

    return p_orig, objective, _expand_param_names(unflatten_orig(p_orig))


def identifiability_at(optimizable, params_flat, grad_fn=None):
    """Flat directions of ``optimizable``'s objective at ``params_flat``.

    ``params_flat`` is in the optimizer's space (transformed, if the
    optimizable has a transformation); directions are reported in the
    original parameters. The Hessian is a central difference of the
    autodiff gradient (2 n gradient evaluations), which also works for
    simulations whose solver supports only first-order reverse mode.
    ``grad_fn`` reuses an already compiled gradient of
    ``optimizable.objective_flat`` when there is no transformation.
    """
    p, objective, names = _in_original_space(optimizable, params_flat)
    if grad_fn is None or getattr(optimizable, "transformation", None) is not None:
        grad_fn = jax.jit(jax.grad(objective))
    objective = jax.jit(objective)
    p_np = np.asarray(p, dtype=float)
    g = np.asarray(grad_fn(jnp.asarray(p_np)), dtype=float)
    steps = _FD_STEP * np.where(np.abs(p_np) > _ZERO, np.abs(p_np), 1.0)
    H = np.empty((p_np.size, p_np.size))
    for j, h in enumerate(steps):
        e = np.zeros_like(p_np)
        e[j] = h
        g_plus = np.asarray(grad_fn(jnp.asarray(p_np + e)), dtype=float)
        g_minus = np.asarray(grad_fn(jnp.asarray(p_np - e)), dtype=float)
        H[:, j] = (g_plus - g_minus) / (2.0 * h)
    return find_unidentifiable_directions(H, g, p_np, names, objective=objective)


def warn_if_unidentifiable(optimizable, params_flat, grad_fn=None):
    """After a fit: warn, naming the parameters and the determined
    combination, when the result lies on a flat direction of the objective.

    Returns the directions found (empty when none, when the optimizable has
    stochastic variables, when it has more than
    ``MAX_PARAMS_CHECKED_AFTER_FIT`` parameters, or when the check cannot be
    evaluated).
    """
    if (
        isinstance(optimizable, OptimizableWithStochasticVars)
        or np.size(params_flat) > MAX_PARAMS_CHECKED_AFTER_FIT
    ):
        return []
    try:
        directions = identifiability_at(optimizable, params_flat, grad_fn=grad_fn)
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not fail a fit
        logger.debug("Identifiability check after the fit was skipped: %s", exc)
        return []
    if directions:
        warnings.warn(
            "The fit's parameters are not all identifiable from this objective, "
            "so their individual values are arbitrary: "
            + "; ".join(str(d) for d in directions),
            UserWarning,
            stacklevel=3,
        )
    return directions
