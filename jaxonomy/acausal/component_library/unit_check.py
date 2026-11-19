# SPDX-License-Identifier: MIT

"""Dimensional check of an acausal component's equations; see
:meth:`ComponentBase.check_units`."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from jaxonomy.lazy_loader import LazyLoader

sp = LazyLoader("sp", globals(), "sympy")

_SECOND = (0, 0, 1, 0, 0, 0, 0)


@dataclass(frozen=True)
class UnitImbalance:
    """A term of a component's equation whose dimension differs from the
    equation's.

    Attributes:
        component: The component's name.
        equation: The equation, as text.
        term: The term that does not balance, as text.
        units: Its dimension, as SI exponents ``(kg, m, s, A, K, mol, cd)``.
        expected: The dimension of the equation's other terms.
    """

    component: str
    equation: str
    term: str
    units: tuple
    expected: tuple

    def __str__(self) -> str:
        return (
            f"{self.component}: in {self.equation}, the term {self.term} has dimension "
            f"{_dims_text(self.units)} where the equation's terms have {_dims_text(self.expected)}"
        )


def _dims_text(dims) -> str:
    names = ("kg", "m", "s", "A", "K", "mol", "cd")
    parts = [n if e == 1 else f"{n}^{e}" for n, e in zip(names, dims) if e]
    return "*".join(parts) or "1"


def _add(a, b, k=1):
    return tuple(x + k * y for x, y in zip(a, b))


class _Unknown(Exception):
    pass


class _Mismatch(Exception):
    pass


def _symbol_units(component) -> dict:
    """The dimension of each symbol of ``component`` that has one."""
    units = {}
    for sym in component.syms:
        if getattr(sym, "units", None) is not None:
            units[sym] = tuple(sym.units.dims)
    for port in component.ports.values():
        for attr, unit_attr in (("flow", "flow_units"), ("pot", "pot_units")):
            sym, unit = getattr(port, attr, None), getattr(port, unit_attr, None)
            if sym is not None and unit is not None and sym not in units:
                units[sym] = tuple(unit.dims)
    changed = True
    while changed:  # along the derivative relations, both ways
        changed = False
        for sym in list(component.syms):
            if sym not in units:
                continue
            for other, k in ((getattr(sym, "der_sym", None), -1), (getattr(sym, "int_sym", None), 1)):
                if other is not None and other not in units:
                    units[other] = _add(units[sym], _SECOND, k)
                    changed = True
        for sym in list(component.syms):
            if sym in units:
                continue
            for other, k in ((getattr(sym, "int_sym", None), -1), (getattr(sym, "der_sym", None), 1)):
                if other is not None and other in units:
                    units[sym] = _add(units[other], _SECOND, k)
                    changed = True
                    break
    return {sym.s: dims for sym, dims in units.items()}


def _dims(expr, known, t):
    """The dimension of ``expr``; raises _Unknown or _Mismatch."""
    zero = (0,) * 7
    if expr.is_Number:
        return zero
    if expr in known:
        return known[expr]
    if isinstance(expr, sp.Derivative):
        inner = _dims(expr.expr, known, t)
        order = sum(count for _, count in expr.variable_count)  # in time
        return _add(inner, _SECOND, -order)
    if expr.is_Mul:
        out = zero
        for factor in expr.args:
            out = _add(out, _dims(factor, known, t))
        return out
    if expr.is_Pow:
        base, exp = expr.args
        if not exp.is_Number:
            if _dims(base, known, t) != zero or _dims(exp, known, t) != zero:
                raise _Mismatch(expr)
            return zero
        power = float(exp)
        power = int(power) if power.is_integer() else power
        return tuple(e * power for e in _dims(base, known, t))
    if expr.is_Add:
        terms = [_dims(a, known, t) for a in expr.args]
        if len(set(terms)) > 1:
            raise _Mismatch(expr)
        return terms[0]
    if isinstance(expr, sp.Symbol) or isinstance(expr, sp.core.function.AppliedUndef):
        raise _Unknown(expr)
    if isinstance(expr, sp.Function) or expr.is_Function:
        for arg in expr.args:
            if _dims(arg, known, t) != zero:
                raise _Mismatch(expr)
        return zero
    raise _Unknown(expr)


def check_component_units(component) -> tuple:
    known = _symbol_units(component)
    t = None
    found = []
    for eqn in component.eqs:
        eq = eqn.declared
        terms = [*sp.Add.make_args(eq.lhs), *sp.Add.make_args(eq.rhs)]
        dims = []
        for term in terms:
            if term == 0:
                continue
            try:
                dims.append((term, _dims(term, known, t)))
            except _Unknown:
                continue
            except _Mismatch:
                dims.append((term, None))
        typed = [d for _, d in dims if d is not None]
        if not typed:
            continue
        expected = Counter(typed).most_common(1)[0][0]
        for term, d in dims:
            if d != expected:
                found.append(UnitImbalance(
                    component=component.name, equation=str(eq), term=str(term),
                    units=d if d is not None else (), expected=expected,
                ))
    return tuple(found)
