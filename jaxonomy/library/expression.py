# SPDX-License-Identifier: MIT

"""A block whose output is one formula over its inputs and parameters.

:class:`Expression` is the library's code block for a model from any source,
in the manner of Simulink's Fcn block, Xcos's EXPRESSION block and the
equations of a Modelica model: a formula over the block's inputs and named
parameters, parsed into the backend's own array operations. The formula is
parsed with :mod:`ast`, checked against the grammar below, and evaluated by
walking the checked tree with the backend's array functions (``jax.numpy``
under JAX); no source text is compiled to code or run, so a document's
formula can say no more than the grammar allows.

The grammar, in full:

* a **number**: an ``int`` or ``float`` literal, finite and of at most 63 bits,
  read as a float;
* a **name**: one of the block's inputs or parameters;
* **arithmetic**: ``+`` and ``-`` of one operand, ``+ - * /`` and ``**`` between
  two;
* **comparisons**: ``< <= > >= == !=``, chained as Python chains them
  (``0 < u < 1``); ``==`` and ``!=`` are exact;
* **logic**: ``and``, ``or``, ``not``, a number counting as true when it is not
  zero;
* a **conditional expression**: ``a if condition else b``, both branches
  computed and one selected element by element;
* **calls** of the functions in :data:`FUNCTIONS`, each on its number of
  positional arguments.

Everything else is refused when the block is built, with the offending node's
class, its line and column (both from 1) and the reason: an attribute (``.``),
a subscript, an import, a statement, a lambda, a name that is not an input or a
parameter, a function not in :data:`FUNCTIONS`, a keyword argument, a string or
true/false literal, an operator outside the list, an expression longer than
:data:`MAX_SOURCE_LENGTH` characters or nested deeper than :data:`MAX_DEPTH`,
non-ASCII text, and a part made of numbers only whose value is not a finite
number (``log(0)``). Another language's operators (``&&``, ``||``, ``!``,
``?``, ``~=``) are refused at their own column, saying what a formula writes
instead (``and``, ``or``, ``not``, ``a if c else b``, ``!=``).

A comparison, and a number read as true or false, is a place where the output
can jump. As a :class:`~jaxonomy.library.Comparator` does, the block declares a
zero-crossing event for each one when its inputs vary with time or continuous
state and its output is read between samples, so the solver stops at the
switching instant (Modelica's rule that relations generate events).
"""

from __future__ import annotations

import ast
import bisect
import io
import keyword
import math
import operator
import re
import tokenize
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, Parameter, parameters
from ..framework.error import BlockParameterError
from .logic import _read_between_samples

__all__ = [
    "FUNCTIONS",
    "MAX_DEPTH",
    "MAX_SOURCE_LENGTH",
    "Expression",
    "ExpressionError",
]

MAX_SOURCE_LENGTH = 1000
"""Longest expression, in characters."""

MAX_DEPTH = 32
"""Deepest nesting of an expression."""

FUNCTIONS = MappingProxyType(
    {
        "abs": ("abs", 1),
        "sqrt": ("sqrt", 1),
        "exp": ("exp", 1),
        "log": ("log", 1),
        "log10": ("log10", 1),
        "sin": ("sin", 1),
        "cos": ("cos", 1),
        "tan": ("tan", 1),
        "asin": ("arcsin", 1),
        "acos": ("arccos", 1),
        "atan": ("arctan", 1),
        "atan2": ("arctan2", 2),
        "sinh": ("sinh", 1),
        "cosh": ("cosh", 1),
        "tanh": ("tanh", 1),
        "min": ("minimum", 2),
        "max": ("maximum", 2),
    }
)
"""The functions an expression may call, each to the backend function it is and
its number of arguments. ``min`` and ``max`` take two values, element by
element."""

_MAX_INT = 2**63 - 1
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
# The block's own keywords, and those a document's loader passes beside the
# parameters.
_RESERVED_WORDS = frozenset({"expression", "input_names", "parameters", "name", "ui_id", "system_id"})

_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: npa.true_divide,  # never Python's 1 / 0
    ast.Pow: operator.pow,
}

_COMPARISONS = {
    ast.Lt: (npa.less, True),
    ast.LtE: (npa.less_equal, True),
    ast.Gt: (npa.greater, True),
    ast.GtE: (npa.greater_equal, True),
    ast.Eq: (npa.equal, False),
    ast.NotEq: (npa.not_equal, False),
}

_SYMBOLS = {
    ast.Mod: "%",
    ast.FloorDiv: "//",
    ast.MatMult: "@",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
    ast.Invert: "~",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
}

_DESCRIPTIONS = {
    ast.Attribute: "an attribute access",
    ast.Subscript: "an index or slice",
    ast.Lambda: "a lambda",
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
    ast.Slice: "a slice",
}


class ExpressionError(BlockParameterError):
    """An :class:`Expression` is refused when it is built.

    Attributes:
        reason: What is refused, and what is allowed instead.
        expression: The expression's text, when the expression is at fault.
        node: The class of the offending syntax (``"Attribute"``, ``"Call"``,
            ``"SyntaxError"``, ``"character"`` ...), or ``None`` when the
            fault is a name or value the block was given.
        line, column: Where the offending syntax starts, both from 1.
    """

    def __init__(
        self,
        reason: str,
        *,
        expression: str | None = None,
        node: str | None = None,
        line: int | None = None,
        column: int | None = None,
        parameter_name: str = "expression",
        system=None,
    ):
        self.reason = reason
        self.expression = expression
        self.node = node
        self.line = line
        self.column = column
        where = []
        if column is not None:
            multiline = expression is not None and "\n" in expression
            where.append(f"line {line}, column {column}" if multiline else f"column {column}")
        if node is not None:
            where.append(node)
        at = f" {', '.join(where)}:" if where else ""
        text = f" (in {expression!r})" if expression is not None and column is not None else ""
        name = getattr(system, "name", None)
        label = f"Expression {name!r}" if name else "Expression"
        super().__init__(f"{label}:{at} {reason}{text}", system=system, parameter_name=parameter_name)


class _Refused(Exception):
    """Raised at a node of the tree; located by :func:`_parse`."""

    def __init__(self, node: ast.AST | None, kind: str, reason: str):
        super().__init__(reason)
        self.node = node
        self.kind = kind
        self.reason = reason


class _Relation(NamedTuple):
    """A place where the output can jump: ``compare(left, right)``, or a
    number read as true or false (``compare`` is ``None`` and ``right`` 0)."""

    compare: Callable | None
    ordering: bool
    left: Callable
    right: Callable


def _zero(env):
    return 0.0


def _describe(node: ast.AST) -> str:
    if type(node) in _DESCRIPTIONS:
        return _DESCRIPTIONS[type(node)]
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None:
            return "None"
        if isinstance(value, bool):
            return "a true/false literal"
        return f"a {type(value).__name__} literal"
    return f"{type(node).__name__} syntax"


def _depth(tree: ast.AST) -> int:
    deepest, stack = 0, [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        deepest = max(deepest, depth)
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return deepest


class _Builder:
    """Checks a parsed expression and builds its evaluator: each node becomes a
    function of the environment (the inputs' and parameters' values by name),
    calling the backend's array functions. Collects the relations."""

    def __init__(self, inputs: Sequence[str], params: Sequence[str], source: str):
        self._inputs = tuple(inputs)
        self._params = tuple(params)
        self._names = frozenset(self._inputs) | frozenset(self._params)
        self._source = source
        self.relations: list[_Relation] = []

    def build(self, node: ast.AST) -> Callable:
        fn, _ = self._expr(node)
        return fn

    # an expression: (its function, whether it is made of numbers only)
    def _expr(self, node: ast.AST):
        if isinstance(node, ast.Constant):
            value = self._number(node)
            return (lambda env: value), True
        if isinstance(node, ast.Name):
            return self._name(node), False
        if isinstance(node, ast.UnaryOp):
            return self._unary(node)
        if isinstance(node, ast.BinOp):
            return self._binary(node)
        if isinstance(node, ast.Compare):
            return self._compare(node)
        if isinstance(node, ast.BoolOp):
            return self._boolean(node)
        if isinstance(node, ast.IfExp):
            return self._conditional(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise _Refused(node, type(node).__name__, f"{_describe(node)} is not allowed")

    def _number(self, node: ast.Constant):
        value = node.value
        if type(value) is int:
            if abs(value) > _MAX_INT:
                raise _Refused(node, "Constant", f"the integer {value} does not fit in 63 bits")
            # A float, as every value the formula computes is (Simulink's Fcn computes in doubles): a power of numbers
            # only overflows at once and is refused, where Python's exact integer power would never end (9**9**9).
            return float(value)
        if type(value) is float:
            if not math.isfinite(value):
                raise _Refused(node, "Constant", "a float literal that is not finite is not allowed")
            return value
        if isinstance(value, bool):
            raise _Refused(node, "Constant", "a true/false literal is not allowed: write 1 or 0")
        raise _Refused(node, "Constant", f"{_describe(node)} is not allowed: an expression's values are numbers")

    def _name(self, node: ast.Name):
        name = node.id
        if name in self._names:
            return lambda env: env[name]
        if name in FUNCTIONS:
            raise _Refused(node, "Name", f"{name!r} is a function: call it, as {name}(x)")
        known = []
        if self._inputs:
            known.append(f"inputs {', '.join(self._inputs)}")
        if self._params:
            known.append(f"parameters {', '.join(self._params)}")
        listed = f" (its {'; '.join(known)})" if known else " (it has none)"
        raise _Refused(node, "Name", f"the name {name!r} is not an input or parameter of this block{listed}")

    def _unary(self, node: ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            operand = self._test(node.operand)
            return (lambda env: npa.logical_not(operand(env))), False
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            operand, constant = self._expr(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand, constant
            return self._checked(node, lambda env: operator.neg(operand(env)), constant)
        raise _Refused(node, "UnaryOp", f"the operator {_SYMBOLS.get(type(node.op), '?')!r} is not allowed")

    def _binary(self, node: ast.BinOp):
        op = _ARITHMETIC.get(type(node.op))
        if op is None:
            symbol = _SYMBOLS.get(type(node.op), type(node.op).__name__)
            raise _Refused(node, "BinOp", f"the operator {symbol!r} is not allowed (arithmetic is + - * / and **)")
        left, left_constant = self._expr(node.left)
        right, right_constant = self._expr(node.right)
        return self._checked(node, lambda env: op(left(env), right(env)), left_constant and right_constant)

    def _compare(self, node: ast.Compare):
        for op in node.ops:
            if type(op) not in _COMPARISONS:
                symbol = _SYMBOLS.get(type(op), type(op).__name__)
                raise _Refused(
                    node, "Compare",
                    f"the comparison {symbol!r} is not allowed (the comparisons are < <= > >= == !=)",
                )
        operands = [self._expr(node.left)[0]] + [self._expr(c)[0] for c in node.comparators]
        pairs = []
        for i, op in enumerate(node.ops):
            compare, ordering = _COMPARISONS[type(op)]
            self.relations.append(_Relation(compare, ordering, operands[i], operands[i + 1]))
            pairs.append((compare, i))
        if len(pairs) == 1:
            compare = pairs[0][0]
            left, right = operands
            return (lambda env: compare(left(env), right(env))), False

        def chain(env):
            values = [f(env) for f in operands]
            result = None
            for compare, i in pairs:
                held = compare(values[i], values[i + 1])
                result = held if result is None else npa.logical_and(result, held)
            return result

        return chain, False

    def _test(self, node: ast.AST) -> Callable:
        """An operand read as true or false; a number is a relation of its own."""
        if isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        ):
            return self._expr(node)[0]
        value, constant = self._expr(node)
        if not constant:
            self.relations.append(_Relation(None, False, value, _zero))
        return lambda env: npa.not_equal(value(env), 0)

    def _boolean(self, node: ast.BoolOp):
        combine = npa.logical_and if isinstance(node.op, ast.And) else npa.logical_or
        operands = [self._test(v) for v in node.values]

        def boolean(env):
            result = operands[0](env)
            for operand in operands[1:]:
                result = combine(result, operand(env))
            return result

        return boolean, False

    def _conditional(self, node: ast.IfExp):
        test = self._test(node.test)
        body, _ = self._expr(node.body)
        orelse, _ = self._expr(node.orelse)
        return (lambda env: npa.where(test(env), body(env), orelse(env))), False

    def _call(self, node: ast.Call):
        func = node.func
        if not isinstance(func, ast.Name):
            if isinstance(func, ast.Attribute):
                raise _Refused(func, "Attribute", "an attribute access is not allowed: call a function by its name, as sin(x)")
            raise _Refused(node, "Call", f"a call of {_describe(func)} is not allowed")
        name = func.id
        if name not in FUNCTIONS:
            raise _Refused(
                node, "Call",
                f"a call to {name!r} is not allowed (the functions are {', '.join(FUNCTIONS)})",
            )
        if node.keywords:
            arg = node.keywords[0]
            given = f"{arg.arg}=" if arg.arg is not None else "**"
            raise _Refused(arg, "keyword", f"a keyword argument is not allowed ({given})")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise _Refused(arg, "Starred", "a starred argument is not allowed")
        backend_name, arity = FUNCTIONS[name]
        if len(node.args) != arity:
            noun = "argument" if arity == 1 else "arguments"
            raise _Refused(node, "Call", f"{name}() takes {arity} {noun}, got {len(node.args)}")
        built = [self._expr(arg) for arg in node.args]
        args = [fn for fn, _ in built]
        function = getattr(npa, backend_name)
        return self._checked(node, lambda env: function(*(a(env) for a in args)), all(c for _, c in built))

    def _checked(self, node: ast.AST, fn: Callable, constant: bool):
        """A part made of numbers only is computed now: its value is a finite
        number, or the part is refused."""
        if constant:
            try:
                with np.errstate(all="ignore"):
                    value = np.asarray(fn({}))
                finite = bool(np.all(np.isfinite(value)))
            except (ArithmeticError, ValueError, TypeError):
                finite = False
            if not finite:
                segment = ast.get_source_segment(self._source, node) or ""
                raise _Refused(node, type(node).__name__, f"{segment!r} is not a finite number")
        return fn, constant


def _environment(names: Sequence[str], inputs: Sequence[Any], parameters: Mapping[str, Any]) -> dict:
    """The values the expression reads, by name: its parameters and inputs."""
    env = dict(parameters)
    env.update(zip(names, inputs))
    return env


def _position(source: str):
    starts = [0] + [i + 1 for i, char in enumerate(source) if char == "\n"]

    def at(offset: int) -> tuple[int, int]:
        row = bisect.bisect_right(starts, offset)
        return row, offset - starts[row - 1] + 1

    return at


# Another language's operators, which Python does not parse, each with what a formula writes instead.
_STRAY = {
    "&&": "'&&' is not an operator of a formula: write and",
    "||": "'||' is not an operator of a formula: write or",
    "!": "'!' is not an operator of a formula: write not",
    "?": "'?' is not an operator of a formula: write a if condition else b",
    "~=": "'~=' is not an operator of a formula: write !=",
}


def _stray_operator(source: str) -> tuple[int, int, str] | None:
    """The first of another language's operators in a formula that does not
    parse, as ``(line, column, reason)``, so the refusal is at it rather than
    where Python's parser gave up."""
    try:
        tokens = [t for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type in (tokenize.OP, tokenize.ERRORTOKEN)]
    except (tokenize.TokenError, SyntaxError):
        return None
    for k, token in enumerate(tokens):
        after = tokens[k + 1] if k + 1 < len(tokens) else None
        joined = after is not None and after.start == (token.end[0], token.end[1])
        pair = token.string + after.string if joined else None
        if pair in ("&&", "||", "~="):
            return token.start[0], token.start[1] + 1, _STRAY[pair]
        if token.string in ("!", "?"):
            return token.start[0], token.start[1] + 1, _STRAY[token.string]
    return None


def _parse(source: Any, inputs: Sequence[str], params: Sequence[str], system=None):
    """The checked expression's evaluator and relations; raises
    :class:`ExpressionError` naming the offending node, line and column."""

    def refuse(kind, line, column, reason):
        raise ExpressionError(reason, expression=source, node=kind, line=line, column=column, system=system)

    if not isinstance(source, str):
        raise ExpressionError(f"the expression is text, got {type(source).__name__}", system=system)
    at = _position(source)
    if len(source) > MAX_SOURCE_LENGTH:
        refuse("expression", 1, 1, f"the expression is {len(source)} characters; the limit is {MAX_SOURCE_LENGTH}")
    for offset, char in enumerate(source):
        if not (char.isascii() and (char.isprintable() or char in "\n\t")):
            refuse("character", *at(offset), f"the character {char!r} is not allowed (an expression is ASCII text)")

    try:
        tree = ast.parse(source, mode="eval").body
    except SyntaxError:
        stray = _stray_operator(source)
        if stray is not None:
            refuse("operator", *stray)
        # The statement form tells an import or an assignment from a typo, and
        # puts a syntax error at its column.
        try:
            module = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            refuse("SyntaxError", exc.lineno or 1, exc.offset or 1, f"the expression is not valid syntax ({exc.msg})")
        if not module.body:
            refuse("expression", 1, 1, "the expression is empty")
        first = module.body[0]
        if isinstance(first, (ast.Import, ast.ImportFrom)):
            stmt, reason = first, "an import is not allowed: the functions an expression calls are built in"
        elif isinstance(first, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            stmt, reason = first, "an assignment is a statement, which is not allowed: the block's output is the expression's value"
        elif isinstance(first, ast.Expr) and len(module.body) > 1:
            stmt, reason = module.body[1], "an expression is one formula; a statement after it is not allowed"
        else:
            stmt, reason = first, f"a statement ({type(first).__name__}) is not allowed: an expression is one formula"
        refuse(type(stmt).__name__, stmt.lineno, stmt.col_offset + 1, reason)

    if _depth(tree) > MAX_DEPTH:
        refuse(type(tree).__name__, tree.lineno, tree.col_offset + 1, f"the expression is nested more than {MAX_DEPTH} levels deep")
    builder = _Builder(inputs, params, source)
    try:
        evaluate = builder.build(tree)
    except _Refused as exc:
        node = exc.node
        refuse(exc.kind, getattr(node, "lineno", 1), getattr(node, "col_offset", 0) + 1, exc.reason)
    return evaluate, builder.relations


def _check_names(inputs: Sequence[str], params: Mapping[str, Any], system=None):
    seen = set()
    for label, names, parameter_name in (
        ("input", inputs, "input_names"),
        ("parameter", list(params), "parameters"),
    ):
        for name in names:
            def refuse(reason):
                raise ExpressionError(reason, parameter_name=parameter_name, system=system)

            if not isinstance(name, str) or not _NAME.match(name):
                refuse(f"the {label} {name!r} is not a name: a letter, then letters, digits or _")
            if keyword.iskeyword(name) or keyword.issoftkeyword(name):
                refuse(f"the {label} {name!r} is reserved: it is a Python keyword")
            if name in FUNCTIONS:
                refuse(f"the {label} {name!r} is reserved: it is a function an expression calls")
            if name in _RESERVED_WORDS:
                refuse(f"the {label} {name!r} is reserved: the block takes it as its own keyword")
            if name in seen:
                refuse(f"{name!r} is named twice among the block's inputs and parameters")
            seen.add(name)
    for name, value in params.items():
        if isinstance(value, Parameter):
            continue
        try:
            kind = np.asarray(value).dtype.kind
        except (TypeError, ValueError):
            kind = None
        if kind not in ("b", "i", "u", "f"):
            raise ExpressionError(
                f"the parameter {name!r} is a number or an array of numbers, got {value!r}",
                parameter_name="parameters", system=system,
            )


class Expression(LeafSystem):
    """The output is one formula over the block's inputs and parameters.

    ``Expression("up if u > limit else down", input_names=("u",),
    parameters={"up": 5.0, "down": -1.0, "limit": 2.5})`` outputs 5 where its
    input is above 2.5 and -1 elsewhere. The formula is parsed with ``ast``
    against the grammar of :mod:`jaxonomy.library.expression` and evaluated by
    walking the checked tree with the backend's array functions; nothing is
    compiled to code or run. Anything outside the grammar is refused when the
    block is built, with an :class:`ExpressionError` naming the offending
    node, its line and column.

    The output is a feedthrough of every input, computed element by element
    (inputs and parameters broadcast as arrays do), a real number (an integer
    or true/false result is given as a float, as Simulink's Fcn gives a
    double; a float input keeps its precision), and is traceable: it works
    under ``jit``, ``vmap`` and ``grad``. A comparison passes no gradient; a
    conditional passes the gradient of the branch it selects. Both branches are
    computed, so a branch that is not finite where it is not selected
    (``sqrt(u) if u > 0 else 0`` at ``u < 0``) still makes the gradient NaN
    there, as ``jnp.where`` does.

    Input ports:
        One per name in ``input_names``, in that order, named so.

    Output ports:
        (0) The expression's value.

    Parameters:
        expression:
            The formula, at most 1000 characters of ASCII text.
        input_names:
            The inputs' names, which the formula reads. Defaults to one input,
            ``in_0``.
        parameters:
            Named values the formula reads, each a number or an array:
            dynamic parameters, so they can be tuned or differentiated
            without rebuilding the block.

    Events:
        For each comparison, and each number read as true or false, a
        zero-crossing event when the inputs vary with time or continuous state
        and the output is read between samples (by an ODE, or by a signal no
        block reads), as for :class:`~jaxonomy.library.Comparator`. Functions
        are continuous where they are defined; ``abs``, ``min`` and ``max``
        have a kink, which is not an event.
    """

    @parameters(static=["expression"])
    def __init__(
        self,
        expression: str,
        input_names: Sequence[str] = ("in_0",),
        parameters: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        params = dict(parameters or {})
        input_names = tuple(input_names)
        _check_names(input_names, params, self)
        self.input_names = input_names
        self.expression_parameters = tuple(params)
        # refused here, when the block is built
        _parse(expression, input_names, tuple(params), self)
        for name, value in params.items():
            if isinstance(value, list):
                value = npa.asarray(value)
            self.declare_dynamic_parameter(name, value)
        for name in input_names:
            self.declare_input_port(name)
        self._output_port_idx = self.declare_output_port()
        self._relations: list[_Relation] = []

    def initialize(self, expression, **params):
        evaluate, self._relations = _parse(
            expression, self.input_names, self.expression_parameters, self
        )
        names = self.input_names

        def _compute_output(_time, _state, *inputs, **parameters):
            value = npa.asarray(evaluate(_environment(names, inputs, parameters)))
            # A real number, as Simulink's Fcn gives a double: an integer or true/false result feeds an integrator.
            return value if npa.issubdtype(value.dtype, npa.floating) else value.astype(float)

        self.configure_output_port(
            self._output_port_idx,
            _compute_output,
            prerequisites_of_calc=[port.ticket for port in self.input_ports],
        )

    def _guards(self, relation: _Relation):
        names = self.input_names

        def residual(_time, _state, *inputs, **parameters):
            env = _environment(names, inputs, parameters)
            return relation.left(env) * 1.0 - relation.right(env) * 1.0

        if not relation.ordering:
            return residual, None

        def guard(_time, _state, *inputs, **parameters):
            # +1 where the comparison holds, -1 where it does not, as for a
            # Comparator: the event is at the first instant the output changed.
            env = _environment(names, inputs, parameters)
            return npa.where(relation.compare(relation.left(env), relation.right(env)), 1.0, -1.0)

        return guard, residual

    def initialize_static_data(self, context):
        tracker = self.output_ports[0].tracker
        varies = tracker.depends_on([DependencyTicket.time, DependencyTicket.xc])
        if (
            self._relations
            and not self.has_zero_crossing_events
            and varies
            and _read_between_samples(self.output_ports[0])
        ):
            for relation in self._relations:
                guard, grad_guard = self._guards(relation)
                self.declare_zero_crossing(guard, direction="crosses_zero", grad_guard=grad_guard)
        return super().initialize_static_data(context)
