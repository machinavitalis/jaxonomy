# SPDX-License-Identifier: MIT

"""Flat directions of an objective: parameters seen only in combination."""

import jax
import jax.numpy as jnp
import pytest

from jaxonomy.optimization.framework.base.identifiability import (
    find_unidentifiable_directions,
)

NAMES = ["S", "a"]


def _directions_at(loss, point):
    p = jnp.asarray(point, dtype=float)
    return find_unidentifiable_directions(
        jax.hessian(loss)(p), jax.grad(loss)(p), p, NAMES, objective=loss
    )


def product(p):
    return (p[0] * p[1] - 1.0) ** 2


def ratio(p):
    return (p[0] / p[1] - 1.0) ** 2


def total(p):
    return (p[0] + p[1] - 2.0) ** 2


def separable(p):
    return (p[0] - 1.0) ** 2 + (p[1] - 2.0) ** 2 + 0.5 * (p[0] - 1.0) * (p[1] - 2.0)


@pytest.mark.parametrize(
    "loss, point, kind, combination",
    [
        (product, [1.3, 1.2], "relative", "S * a"),  # away from the optimum
        (product, [0.8, 1.25], "relative", "S * a"),  # on the optimum's ridge
        (ratio, [1.3, 1.2], "relative", "S / a"),
        (total, [1.3, 1.2], "absolute", "S + a"),
        (total, [0.8, 1.2], "absolute", "S + a"),
    ],
)
def test_pair_seen_only_in_combination_is_named_with_that_combination(
    loss, point, kind, combination
):
    (direction,) = _directions_at(loss, point)
    assert direction.params == NAMES
    assert direction.kind == kind
    assert direction.combination == combination
    assert direction.relative_curvature < 1e-9
    assert combination in str(direction)


@pytest.mark.parametrize("point", [[1.3, 1.2], [1.0, 2.0]])
def test_identifiable_pair_has_no_flat_direction(point):
    assert _directions_at(separable, point) == []


def test_parameter_the_objective_ignores_is_named_alone():
    (direction,) = _directions_at(lambda p: (p[0] - 1.0) ** 2, [1.3, 1.2])
    assert direction.params == ["a"]
    assert "does not depend on a" in str(direction)
