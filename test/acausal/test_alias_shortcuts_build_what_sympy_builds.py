# SPDX-License-Identifier: MIT

"""The compiler's shortcuts past SymPy build what SymPy builds.

A node's potential equation between two distinct real unknown functions of
time is built without SymPy's equality test, which can never decide it, and an
alias equation between two unknowns is solved by the other one without a
derivative. Each must be the very expression the long way gives.
"""

from __future__ import annotations

import pytest
import sympy as sp

from jaxonomy.acausal.component_library.base import Eqn, EqnKind
from jaxonomy.acausal.diagram_processing import DiagramProcessing, _unknowns_eq

t = sp.Symbol("t", real=True)
F, G = sp.Function("np0_volt_0", real=True)(t), sp.Function("c1_V", real=True)(t)


def test_two_real_unknowns_give_the_eq_sympy_gives():
    built = _unknowns_eq(F, G)
    assert sp.srepr(built) == sp.srepr(sp.Eq(F, G))
    assert isinstance(built, sp.Equality)


@pytest.mark.parametrize("rhs", [
    F,                                              # the same unknown: an identity
    sp.Function("plain")(t),                        # no assumptions
    sp.Function("pos", positive=True)(t),           # other assumptions
    sp.Symbol("k", real=True),                      # a parameter, not a function
    G + 1,                                          # an expression
    sp.Integer(3),
])
def test_any_other_pair_is_built_as_sympy_builds_it(rhs):
    assert sp.srepr(_unknowns_eq(F, rhs)) == sp.srepr(sp.Eq(F, rhs))


def _solve(s, e):
    dp = DiagramProcessing.__new__(DiagramProcessing)
    return dp.sanitize_solve(s, Eqn(e=e, kind=EqnKind.comp))


@pytest.mark.parametrize("e", [sp.Eq(F, G, evaluate=False), sp.Eq(G, F, evaluate=False)])
def test_an_alias_between_two_unknowns_is_solved_as_the_linear_path_solves_it(e):
    expr = e.lhs - e.rhs
    coef = expr.diff(F)
    linear = -sp.expand(expr - coef * F) / coef
    assert sp.srepr(_solve(F, e)) == sp.srepr(linear) == sp.srepr(G)


def test_an_equation_with_an_expression_takes_the_linear_path():
    e = sp.Eq(F, 2 * G, evaluate=False)  # not two atoms: solved as before
    assert sp.srepr(_solve(F, e)) == sp.srepr(2 * G)
