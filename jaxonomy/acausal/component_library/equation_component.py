# SPDX-License-Identifier: MIT

"""An acausal component written as data, its equations read by a grammar.

:class:`EquationComponent` is what a model document's ``acausal.Component``
node builds (DEC-036), and a Python caller can build one directly instead of
subclassing :class:`ComponentBase`. Each equation is parsed with ``ast``,
checked against the grammar below and turned into a SymPy equation by walking
the checked tree; no source text is built, compiled or run.

The definition has four parts, each a list (as JSON holds it):

* ``ports``: ``{"name", "domain", "side"?, <initial conditions>?}``. The
  domains are those in ``PORT_DOMAINS``; the initial conditions are the
  keywords of ``ComponentBase.declare_<domain>_port`` (``I_ic`` and
  ``I_ic_fixed`` for an electrical pin, ``v_ic``, ``v_ic_fixed``, ``x_ic`` and
  ``x_ic_fixed`` for a translational flange, ...). ``side`` is the node's port
  list the port sits in, ``"inputs"`` (the default) or ``"outputs"``; each
  side keeps the ports in their order.
* ``parameters``: ``{"name", "value", "units"?}``, a number and a unit string
  such as ``"N/m"``.
* ``variables``: ``{"name", "units"?, "ic"?, "ic_fixed"?, "der_of"?}``, where
  ``der_of`` names the variable or port variable this one is the time
  derivative of (the ``int_sym`` of ``ComponentBase.declare_symbol``); it
  names a port variable or a variable listed earlier.
* ``equations``: strings, each ``lhs = rhs``.

Names are ASCII identifiers that start with a letter, unique across the
ports, parameters and variables; ``der``, the function names and names
starting with ``der_`` are reserved. In an equation, a port's variables are
``<port>.<symbol>``, the symbols ``declare_<domain>_port`` declares::

    electrical      V (potential), I (flow)
    hydraulic       P (potential), M (flow)
    rotational      t (flow), ang, w (potential), alpha
    thermal         T (potential), Q (flow)
    translational   f (flow), x, v (potential), a

The grammar, in full:

* An **equation** is two expressions joined by one ``=``. A side may span
  lines inside parentheses.
* An **expression** is an ``int`` or ``float`` literal (finite, at most 63
  bits), a name, ``+`` or ``-`` of an expression, ``+ - * /`` between two
  expressions, ``base ** exponent``, a call of one of ``FUNCTIONS`` on one
  expression, or ``der(name)``.
* The **exponent** of ``**`` is a number of size at most ``MAX_EXPONENT`` or a
  parameter, and its base is not a number (write ``1e-3``, not ``10**-3``).
* ``der(name)`` is the time derivative of a variable or port variable: the
  symbol already declared as its derivative (``der(flange.v)`` is
  ``flange.a``, ``der(y)`` a variable whose ``der_of`` is ``y``), or else a
  variable ``der_<name>`` (``.`` written ``_``) the component declares.

Everything else is refused with the equation's index, the line and column
(both from 1) of the offending syntax, and the reason: a call to any other
function, an attribute other than a port's variable, a subscript, a lambda, a
comparison, ``and`` / ``or`` / ``not``, a conditional expression, a string or
any other literal, a keyword argument, a name the component does not declare,
``der()`` of a parameter or of an expression, a value that is not a finite
real number (``log(0)``), an equation that holds or fails whatever the values
(``0 = 0``), non-ASCII text, and an equation of more than
``MAX_SOURCE_LENGTH`` characters or nested more than ``MAX_DEPTH`` levels.

The grammar bounds what an equation may say, not what compiling it costs:
the acausal compiler expands and solves the equations symbolically, so a
service compiling documents from an untrusted source sets its own time limit.
"""

from __future__ import annotations

import ast
import bisect
import io
import keyword
import math
import numbers
import operator
import re
import tokenize
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from jaxonomy.lazy_loader import LazyLoader

from .base import SymKind
from .component_base import ComponentBase

if TYPE_CHECKING:
    import sympy as sp
else:
    sp = LazyLoader("sp", globals(), "sympy")

__all__ = [
    "FUNCTIONS",
    "MAX_DEPTH",
    "MAX_EXPONENT",
    "MAX_SOURCE_LENGTH",
    "PORT_DOMAINS",
    "ComponentDefinitionError",
    "EquationComponent",
    "EquationGrammarError",
]

MAX_SOURCE_LENGTH = 1000
"""Longest equation, in characters."""

MAX_DEPTH = 32
"""Deepest nesting of an expression."""

MAX_EXPONENT = 16
"""Largest size of a numeric exponent."""

FUNCTIONS = MappingProxyType(
    {
        "abs": "Abs",
        "exp": "exp",
        "log": "log",
        "sin": "sin",
        "sqrt": "sqrt",
        "tanh": "tanh",
    }
)
"""The functions an equation may call, by the SymPy function each builds: the
ones the built-in components' equations call."""

PORT_DOMAINS = MappingProxyType(
    {
        "electrical": ("declare_electrical_port", ("I_ic", "I_ic_fixed")),
        "hydraulic": ("declare_hydraulic_port", ("P_ic", "P_ic_fixed")),
        "rotational": (
            "declare_rotational_port",
            ("w_ic", "w_ic_fixed", "ang_ic", "ang_ic_fixed"),
        ),
        "thermal": ("declare_thermal_port", ("T_ic", "T_ic_fixed")),
        "translational": (
            "declare_translational_port",
            ("v_ic", "v_ic_fixed", "x_ic", "x_ic_fixed"),
        ),
    }
)
"""The port domains, each to the ``ComponentBase`` method that declares the
port and that method's initial-condition keywords. The fluid domain is left
out: its ports take fluid properties from the network."""

_SIDES = ("inputs", "outputs")
_MAX_INT = 2**63 - 1
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_RESERVED = frozenset({"der", *FUNCTIONS})

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_OPERATOR_SYMBOLS = {
    ast.Mod: "%",
    ast.FloorDiv: "//",
    ast.MatMult: "@",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
    ast.Invert: "~",
    ast.Not: "not",
}

_DESCRIPTIONS = {
    ast.Call: "a function call",
    ast.Attribute: "an attribute access",
    ast.Subscript: "an index or slice",
    ast.Lambda: "a lambda",
    ast.IfExp: "a conditional expression",
    ast.List: "a list",
    ast.Tuple: "a tuple",
    ast.Dict: "a dict",
    ast.Set: "a set",
    ast.ListComp: "a comprehension",
    ast.SetComp: "a comprehension",
    ast.DictComp: "a comprehension",
    ast.GeneratorExp: "a comprehension",
    ast.JoinedStr: "an f-string",
    ast.NamedExpr: "an assignment expression",
    ast.Starred: "a starred expression",
    ast.Await: "an await",
    ast.Yield: "a yield",
    ast.YieldFrom: "a yield",
}


class ComponentDefinitionError(ValueError):
    """A component's definition does not hold together.

    ``parameter`` is the part at fault (``ports``, ``parameters``,
    ``variables`` or ``equations``), the node parameter of that name in a
    model document.
    """

    def __init__(self, message: str, parameter: str | None = None):
        super().__init__(message)
        self.parameter = parameter


class EquationGrammarError(ComponentDefinitionError):
    """An equation is outside the grammar.

    Attributes:
        index: The equation's position in ``equations``.
        equation: Its text.
        line, column: Where the offending syntax starts, both from 1.
        reason: What is refused, and what the grammar allows instead.
    """

    def __init__(self, index: int, equation: str, line: int, column: int, reason: str):
        self.index = index
        self.equation = equation
        self.line = line
        self.column = column
        self.reason = reason
        super().__init__(
            f"equations[{index}], line {line}, column {column}: {reason} "
            f"(in {equation!r})",
            "equations",
        )


class _Refused(Exception):
    """Raised at a node of a side's tree; located by :func:`_parse_equation`."""

    def __init__(self, node: ast.AST, reason: str):
        super().__init__(reason)
        self.node = node
        self.reason = reason


def _describe(node: ast.AST) -> str:
    kind = type(node)
    if kind in _DESCRIPTIONS:
        return _DESCRIPTIONS[kind]
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None:
            return "None"
        if isinstance(value, bool):
            return "a true/false literal"
        return f"a {type(value).__name__} literal"
    return f"{kind.__name__} syntax"


def _symbol(op: ast.AST) -> str:
    return _OPERATOR_SYMBOLS.get(type(op), type(op).__name__)


class _Builder:
    """Checks one parsed side of an equation and builds its SymPy expression.

    ``names`` maps each parameter and variable to its symbol, ``ports`` each
    port to its variables' symbols; ``derivative`` returns the symbol of the
    time derivative of a qualified name (``x``, ``pos.I``).
    """

    def __init__(
        self,
        names: Mapping[str, Any],
        ports: Mapping[str, Mapping[str, Any]],
        parameters: frozenset,
        derivative: Callable[[str], Any],
    ):
        self._names = names
        self._ports = ports
        self._parameters = parameters
        self._derivative = derivative
        self._source = ""

    def build(self, tree: ast.Expression, source: str):
        self._source = source
        return self.expr(tree.body)

    def expr(self, node: ast.AST, depth: int = 0):
        if depth > MAX_DEPTH:
            raise _Refused(node, f"an expression nested more than {MAX_DEPTH} levels deep")
        value = self._expr(node, depth)
        # is_finite is None for nan, so a nan is refused too
        if value.is_number and not (value.is_finite and value.is_real):
            raise _Refused(
                node,
                f"{ast.get_source_segment(self._source, node)!r} is not a finite "
                "real number",
            )
        return value

    def _expr(self, node: ast.AST, depth: int):
        if isinstance(node, ast.Constant):
            return self._number(node)
        if isinstance(node, (ast.Name, ast.Attribute)):
            return self._lookup(node)[1]
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -self.expr(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return self.expr(node.operand, depth + 1)
            raise _Refused(
                node, f"the operator {_symbol(node.op)!r} is not allowed (unary + and - only)"
            )
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return self._power(node, depth)
            if type(node.op) not in _BINARY:
                raise _Refused(
                    node,
                    f"the operator {_symbol(node.op)!r} is not allowed (arithmetic "
                    "is + - * / and **)",
                )
            left = self.expr(node.left, depth + 1)
            right = self.expr(node.right, depth + 1)
            if isinstance(node.op, ast.Div) and right == 0:
                raise _Refused(node.right, "division by zero")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.Call):
            return self._call(node, depth)
        if isinstance(node, ast.Compare):
            raise _Refused(node, "a comparison is not allowed: an equation's sides are numbers")
        if isinstance(node, ast.BoolOp):
            raise _Refused(node, "'and' / 'or' is not allowed: an equation's sides are numbers")
        raise _Refused(node, f"{_describe(node)} is not allowed")

    @staticmethod
    def _number(node: ast.Constant):
        value = node.value
        if type(value) is int:
            if abs(value) > _MAX_INT:
                raise _Refused(node, f"the integer {value} does not fit in 63 bits")
            return sp.Integer(value)
        if type(value) is float:
            if not math.isfinite(value):
                raise _Refused(node, "a float literal that is not finite")
            return sp.Float(value)
        raise _Refused(node, f"{_describe(node)} is not allowed")

    def _lookup(self, node: ast.AST) -> tuple[str, Any]:
        """The qualified name of a name or port variable, and its symbol."""
        if isinstance(node, ast.Name):
            name = node.id
            if name in self._names:
                return name, self._names[name]
            if name in self._ports:
                raise _Refused(
                    node,
                    f"{name!r} is a port: name one of its variables "
                    f"({', '.join(f'{name}.{v}' for v in self._ports[name])})",
                )
            if name in _RESERVED:
                raise _Refused(node, f"{name!r} is a function: call it, as {name}(x)")
            raise _Refused(
                node,
                f"the name {name!r} is not a parameter, variable or port of this "
                "component",
            )
        base = node.value
        if isinstance(base, ast.Name) and base.id in self._ports:
            variables = self._ports[base.id]
            if node.attr in variables:
                return f"{base.id}.{node.attr}", variables[node.attr]
            raise _Refused(
                node,
                f"port {base.id!r} has no variable {node.attr!r} (its variables "
                f"are {', '.join(variables)})",
            )
        if isinstance(base, ast.Name):
            raise _Refused(
                node,
                "an attribute access is not allowed: '.' reaches a port's "
                f"variables only, and {base.id!r} is not a port",
            )
        raise _Refused(
            node, "an attribute access is not allowed: '.' reaches a port's variables only"
        )

    def _power(self, node: ast.BinOp, depth: int):
        exponent = self._exponent(node.right)
        base = self.expr(node.left, depth + 1)
        if base.is_number:
            raise _Refused(
                node.left,
                "a number raised to a power is not allowed: write its value "
                "(1e-3, not 10**-3)",
            )
        return base**exponent

    def _exponent(self, node: ast.AST):
        operand, sign = node, 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = node.operand
            sign = -1 if isinstance(node.op, ast.USub) else 1
        if isinstance(operand, ast.Constant) and type(operand.value) in (int, float):
            value = operand.value
            if not math.isfinite(value) or abs(value) > MAX_EXPONENT:
                raise _Refused(
                    node, f"the exponent {value!r} is larger than {MAX_EXPONENT}"
                )
            if type(value) is int:
                return sp.Integer(sign * value)
            return sp.Float(sign * value)
        if isinstance(node, ast.Name) and node.id in self._parameters:
            return self._names[node.id]
        raise _Refused(
            node,
            f"the exponent of ** must be a number of size at most {MAX_EXPONENT} "
            "or a parameter",
        )

    def _call(self, node: ast.Call, depth: int):
        func = node.func
        if not isinstance(func, ast.Name) or func.id not in _RESERVED:
            called = func.id if isinstance(func, ast.Name) else (
                ast.get_source_segment(self._source, func) or _describe(func)
            )
            raise _Refused(
                node,
                f"a call to {called!r} is not allowed (the functions are "
                f"{', '.join(FUNCTIONS)} and der)",
            )
        name = func.id
        if node.keywords:
            arg = node.keywords[0]
            given = f"{arg.arg}=" if arg.arg is not None else "**"
            raise _Refused(arg, f"a keyword argument is not allowed ({given})")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise _Refused(arg, "a starred argument is not allowed")
        if len(node.args) != 1:
            raise _Refused(node, f"{name}() takes one argument, got {len(node.args)}")
        (arg,) = node.args
        if name != "der":
            return getattr(sp, FUNCTIONS[name])(self.expr(arg, depth + 1))
        if not isinstance(arg, (ast.Name, ast.Attribute)):
            raise _Refused(
                arg, "der() takes a variable or a port's variable, not an expression"
            )
        qualified, _ = self._lookup(arg)
        if qualified in self._parameters:
            raise _Refused(
                arg,
                f"der() of the parameter {qualified!r} is not allowed: a "
                "parameter is constant",
            )
        return self._derivative(qualified)


def _parse_equation(source: Any, index: int, builder: _Builder):
    """The SymPy equation for ``source``, the ``index``-th equation.

    Raises :class:`EquationGrammarError` if it is outside the grammar.
    """
    if not isinstance(source, str):
        raise ComponentDefinitionError(
            f"equations[{index}] must be a string, got {type(source).__name__}",
            "equations",
        )
    starts = [0] + [i + 1 for i, char in enumerate(source) if char == "\n"]

    def at(offset: int) -> tuple[int, int]:
        row = bisect.bisect_right(starts, offset)
        return row, offset - starts[row - 1] + 1

    def refuse(line: int, column: int, reason: str):
        raise EquationGrammarError(index, source, line, column, reason)

    if len(source) > MAX_SOURCE_LENGTH:
        refuse(1, 1, f"the equation is {len(source)} characters; the limit is {MAX_SOURCE_LENGTH}")
    for offset, char in enumerate(source):
        if not (char.isascii() and (char.isprintable() or char in "\n\t")):
            refuse(
                *at(offset),
                f"the character {char!r} is not allowed (an equation is ASCII text)",
            )

    # the one '=' outside brackets splits the sides; the tokenizer tells it
    # from '==', '<=', a keyword argument's '=' and an '=' in a string
    equals, depth = [], 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type != tokenize.OP:
                continue
            row, col = token.start
            if token.string in ("(", "[", "{"):
                depth += 1
            elif token.string in (")", "]", "}"):
                depth -= 1
                if depth < 0:
                    refuse(
                        row,
                        col + 1,
                        f"the equation is not valid syntax (unmatched {token.string!r})",
                    )
            elif token.string == "=" and depth == 0:
                equals.append(starts[row - 1] + col)
    except tokenize.TokenError as exc:  # an unclosed bracket
        refuse(
            *at(max(len(source.rstrip()) - 1, 0)),
            f"the equation is not valid syntax ({exc.args[0]})",
        )
    except SyntaxError as exc:
        refuse(exc.lineno or 1, exc.offset or 1, f"the equation is not valid syntax ({exc.msg})")
    if not equals:
        refuse(1, 1, "an equation is two sides joined by one '=' (lhs = rhs)")
    if len(equals) > 1:
        refuse(*at(equals[1]), "an equation has one '=' between its two sides")
    (split,) = equals

    sides = []
    for start, end, which in ((0, split, "left"), (split + 1, len(source), "right")):
        text = source[start:end]
        stripped = text.lstrip()
        if not stripped.strip():
            refuse(*at(split), f"the {which} side of '=' is empty")
        lead = start + len(text) - len(stripped)
        row0, col0 = at(lead)

        def located(lineno: int, col_offset: int) -> tuple[int, int]:
            if lineno <= 1:
                return row0, col0 + col_offset
            return row0 + lineno - 1, col_offset + 1

        try:
            tree = ast.parse(stripped, mode="eval")
        except SyntaxError as exc:
            refuse(*located(exc.lineno or 1, (exc.offset or 1) - 1),
                   f"the equation is not valid syntax ({exc.msg})")
        except (ValueError, RecursionError, MemoryError):
            refuse(row0, col0, "the equation is too deeply nested or malformed")
        try:
            sides.append(builder.build(tree, stripped))
        except _Refused as refused:
            node = refused.node
            refuse(*located(node.lineno, node.col_offset), refused.reason)
        except RecursionError:
            refuse(row0, col0, "the equation is too deeply nested")

    equation = sp.Eq(*sides)
    if equation in (sp.true, sp.false):
        refuse(*at(len(source) - len(source.lstrip())),
               f"the equation reduces to {equation}, so it constrains nothing")
    return equation


def _checked(
    entry: Any, where: str, part: str, required: Sequence[str], optional: Sequence[str]
) -> Mapping:
    if not isinstance(entry, Mapping):
        raise ComponentDefinitionError(
            f"{where} must be an object, got {type(entry).__name__}", part
        )
    missing = [k for k in required if k not in entry]
    unknown = sorted(set(entry) - set(required) - set(optional), key=str)
    if missing:
        raise ComponentDefinitionError(f"{where} has no {', '.join(missing)}", part)
    if unknown:
        raise ComponentDefinitionError(
            f"{where} has the keys {unknown}, which are not part of it (it takes "
            f"{', '.join([*required, *optional])})",
            part,
        )
    return entry


def _number(value: Any, where: str, part: str, optional: bool = False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ComponentDefinitionError(f"{where} must be a finite number, got {value!r}", part)
    return float(value)


def _flag(value: Any, where: str, part: str) -> bool:
    if not isinstance(value, bool):
        raise ComponentDefinitionError(f"{where} must be true or false, got {value!r}", part)
    return value


def _list(value: Any, part: str) -> list:
    if not isinstance(value, (list, tuple)):
        raise ComponentDefinitionError(f"{part} must be a list, got {type(value).__name__}", part)
    return list(value)


class EquationComponent(ComponentBase):
    """An acausal component written as data, its equations as text.

    Its ports, parameters and variables are plain data and its equations
    strings, read by the literal-only grammar of this module.

    Args:
        ports: ``{"name", "domain", "side"?, <initial conditions>?}`` each.
        parameters: ``{"name", "value", "units"?}`` each.
        variables: ``{"name", "units"?, "ic"?, "ic_fixed"?, "der_of"?}`` each.
        equations: ``"lhs = rhs"`` strings.

    Example, a nonlinear spring between two flanges::

        EquationComponent(
            ev, name="spring",
            ports=[{"name": "flange_a", "domain": "translational"},
                   {"name": "flange_b", "domain": "translational", "side": "outputs"}],
            parameters=[{"name": "k", "value": 4.0, "units": "N/m"},
                        {"name": "k3", "value": 40.0, "units": "N/m**3"}],
            variables=[{"name": "x", "units": "m"}],
            equations=["x = flange_a.x - flange_b.x",
                       "flange_a.f = k * x + k3 * x**3",
                       "0 = flange_a.f + flange_b.f"],
        )

    ``definition`` holds the four parts as plain data (numbers as floats,
    defaults left out), which is what the model exporter writes.

    Raises :class:`ComponentDefinitionError` naming the entry at fault, and
    :class:`EquationGrammarError` for an equation outside the grammar.
    """

    def __init__(self, ev, name=None, ports=(), parameters=(), variables=(), equations=()):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__()
        ports = _list(ports, "ports")
        parameters = _list(parameters, "parameters")
        variables = _list(variables, "variables")
        equations = _list(equations, "equations")
        if not ports:
            raise ComponentDefinitionError("a component has at least one port", "ports")
        if not equations:
            raise ComponentDefinitionError("a component has at least one equation", "equations")

        # each symbol's full name -> what declared it, so that no two meet
        # under one SymPy name (a variable 'pos_V' and port pos's V)
        taken: dict[str, str] = {}
        declared: set = set()
        symbols: dict = {}  # qualified name -> Sym
        port_symbols: dict = {}  # port -> {symbol name -> SymPy symbol}
        definition = {"ports": [], "parameters": [], "variables": [], "equations": []}

        def take(name, where, part):
            if not isinstance(name, str) or not _NAME.match(name):
                raise ComponentDefinitionError(
                    f"{where}.name must be an ASCII identifier that starts with a "
                    f"letter, got {name!r}",
                    part,
                )
            if keyword.iskeyword(name) or name in _RESERVED or name.startswith("der_"):
                raise ComponentDefinitionError(
                    f"{where}.name {name!r} is reserved (der, {', '.join(FUNCTIONS)}, "
                    "Python keywords and names starting with der_)",
                    part,
                )
            if name in declared:
                raise ComponentDefinitionError(
                    f"{where}.name {name!r} is declared twice: ports, parameters and "
                    "variables share one namespace",
                    part,
                )
            full = f"{self.name}_{name}"
            if full in taken:
                raise ComponentDefinitionError(
                    f"{where}.name {name!r} is the name of {taken[full]}", part
                )
            declared.add(name)

        def record(sym, what, where, part):
            if sym.name in taken:
                raise ComponentDefinitionError(
                    f"{where}: the symbol {sym.name!r} of {what} is also {taken[sym.name]}",
                    part,
                )
            taken[sym.name] = what

        def units_of(entry, where, part):
            units = entry.get("units")
            if units is not None and not isinstance(units, str):
                raise ComponentDefinitionError(
                    f"{where}.units must be a unit string such as 'N/m', got {units!r}", part
                )
            return units

        def declare(where, part, *args, **kwargs):
            try:
                return self.declare_symbol(ev, *args, **kwargs)
            except (ValueError, TypeError) as exc:
                raise ComponentDefinitionError(f"{where}: {exc}", part) from None

        sides = {side: 0 for side in _SIDES}
        for i, entry in enumerate(ports):
            where = f"ports[{i}]"
            if not isinstance(entry, Mapping):
                raise ComponentDefinitionError(
                    f"{where} must be an object, got {type(entry).__name__}", "ports"
                )
            # the domain says which initial conditions the port takes
            domain = entry.get("domain")
            if not isinstance(domain, str) or domain not in PORT_DOMAINS:
                raise ComponentDefinitionError(
                    f"{where}.domain {domain!r} is not offered; the domains are "
                    f"{', '.join(PORT_DOMAINS)}",
                    "ports",
                )
            method, ic_keys = PORT_DOMAINS[domain]
            _checked(entry, where, "ports", ("name", "domain"), ("side", *ic_keys))
            take(entry["name"], where, "ports")
            side = entry.get("side", "inputs")
            if side not in _SIDES:
                raise ComponentDefinitionError(
                    f"{where}.side must be 'inputs' or 'outputs', got {side!r}", "ports"
                )
            ics = {}
            for key in ic_keys:
                if key in entry:
                    value = entry[key]
                    if key.endswith("_fixed"):
                        ics[key] = _flag(value, f"{where}.{key}", "ports")
                    else:
                        ics[key] = _number(value, f"{where}.{key}", "ports", optional=True)
            port = entry["name"]
            port_syms = getattr(self, method)(ev, port, **ics)
            port_symbols[port] = {}
            for sym in port_syms:
                symbols[f"{port}.{sym.sym_name}"] = sym
                port_symbols[port][sym.sym_name] = sym.s
                record(sym, f"port {port}'s {sym.sym_name}", where, "ports")
            sides[side] += 1
            position = sides[side] if side == "outputs" else -sides[side]
            self.port_idx_to_name[position] = port
            definition["ports"].append({
                "name": port, "domain": domain, "side": side,
                **{k: v for k, v in ics.items() if v is not None and v is not False},
            })

        names: dict = {}
        parameter_names = set()
        for i, entry in enumerate(parameters):
            where = f"parameters[{i}]"
            entry = _checked(entry, where, "parameters", ("name", "value"), ("units",))
            take(entry["name"], where, "parameters")
            value = _number(entry["value"], f"{where}.value", "parameters")
            units = units_of(entry, where, "parameters")
            sym = declare(
                where, "parameters", entry["name"], self.name,
                kind=SymKind.param, val=value, units=units,
            )
            record(sym, f"parameter {entry['name']}", where, "parameters")
            symbols[entry["name"]] = sym
            names[entry["name"]] = sym.s
            parameter_names.add(entry["name"])
            definition["parameters"].append({
                "name": entry["name"], "value": value,
                **({"units": units} if units is not None else {}),
            })

        for i, entry in enumerate(variables):
            where = f"variables[{i}]"
            entry = _checked(
                entry, where, "variables", ("name",), ("units", "ic", "ic_fixed", "der_of")
            )
            take(entry["name"], where, "variables")
            units = units_of(entry, where, "variables")
            ic = _number(entry.get("ic"), f"{where}.ic", "variables", optional=True)
            ic_fixed = _flag(entry.get("ic_fixed", False), f"{where}.ic_fixed", "variables")
            der_of = entry.get("der_of")
            target = None
            if der_of is not None:
                target = symbols.get(der_of) if isinstance(der_of, str) else None
                if target is None:
                    raise ComponentDefinitionError(
                        f"{where}.der_of must name a port variable (pos.I) or a "
                        f"variable listed before it, got {der_of!r}",
                        "variables",
                    )
                if der_of in parameter_names:
                    raise ComponentDefinitionError(
                        f"{where}.der_of names the parameter {der_of!r}: a parameter "
                        "is constant",
                        "variables",
                    )
                if target.der_sym is not None:
                    raise ComponentDefinitionError(
                        f"{where}.der_of: {der_of} already has a derivative, "
                        f"{taken[target.der_sym.name]}",
                        "variables",
                    )
            sym = declare(
                where, "variables", entry["name"], self.name, kind=SymKind.var,
                ic=ic, ic_fixed=ic_fixed, units=units, int_sym=target,
            )
            if target is not None:
                target.der_sym = sym
            record(sym, f"variable {entry['name']}", where, "variables")
            symbols[entry["name"]] = sym
            names[entry["name"]] = sym.s
            definition["variables"].append({
                "name": entry["name"],
                **({"units": units} if units is not None else {}),
                **({"ic": ic} if ic is not None else {}),
                **({"ic_fixed": True} if ic_fixed else {}),
                **({"der_of": der_of} if der_of is not None else {}),
            })

        def derivative(qualified):
            sym = symbols[qualified]
            if sym.der_sym is None:
                der_name = "der_" + qualified.replace(".", "_")
                sym.der_sym = self.declare_symbol(
                    ev, der_name, self.name, kind=SymKind.var, int_sym=sym
                )
                taken[sym.der_sym.name] = f"der({qualified})"
            return sym.der_sym.s

        builder = _Builder(names, port_symbols, frozenset(parameter_names), derivative)
        eqs = [_parse_equation(text, i, builder) for i, text in enumerate(equations)]
        self.add_eqs(eqs)
        definition["equations"] = list(equations)
        self.definition = definition
