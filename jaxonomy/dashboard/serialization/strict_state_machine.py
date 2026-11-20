# SPDX-License-Identifier: MIT

"""A literal-only grammar for the guards and actions of a StateMachine.

The permissive loader turns each guard and action of a ``core.StateMachine``
into Python source that it hands to the interpreter, in an environment that
holds the whole ``block_interface`` module. This module is what
``load_model_strict`` uses in its place: the source is parsed with ``ast``,
checked against the grammar below, and compiled into closures that walk the
checked tree. Nothing in it builds or runs source text.

Names are the machine's declared input and output ports, and nothing else.
The grammar, in full:

* A **guard** is a boolean expression: ``True`` / ``False``, a name, a
  comparison, ``not`` of a boolean expression, or ``and`` / ``or`` of
  boolean expressions.
* A **comparison** has exactly one of ``<  <=  >  >=  ==  !=`` between two
  numeric expressions (no chains).
* A **numeric expression** is an ``int`` or ``float`` literal (finite,
  at most 63 bits), a name, a unary ``+`` or ``-``, or ``+  -  *  /``
  between two numeric expressions.
* An **action** is one line of ``name = expression`` statements separated by
  ``;``. The target is an output of the machine; the expression is numeric
  or boolean. Statements run in order, so a later one sees an earlier one's
  value. Entry actions have the same form, but run before any input or
  output has a value, so they can read only a name they have already
  assigned.

Everything else is refused with the reason: calls, attributes, subscripts,
strings, containers, conditional expressions, ``**``, ``%``, ``//``,
augmented assignment (``x += 1``), assignment to an input or to a name the
machine does not declare, comparison chains, and any source of more than
``MAX_SOURCE_LENGTH`` characters or ``MAX_DEPTH`` nested levels.

Every source the grammar accepts the permissive loader accepts too, with the
same value: the compiled callables take the same arguments (inputs, then
outputs, positionally or by name), return what the permissive ones return (a
bool-like for a guard, a dict of the assigned outputs for an action), and
use the same operators, so a machine behaves identically whichever loader
built it. As there, ``and`` / ``or`` / ``not`` become the backend's logical
functions when the machine runs traced (``trace_safe_bool_ops``).
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable, Sequence

import jaxonomy.library.state_machine as sm_lib

from . import model_json

__all__ = [
    "MAX_DEPTH",
    "MAX_SOURCE_LENGTH",
    "StateMachineGrammarError",
    "compile_action",
    "compile_guard",
    "create_state_machine_data",
]

MAX_SOURCE_LENGTH = 1000
"""Longest guard or action source, in characters."""

MAX_DEPTH = 32
"""Deepest nesting of an expression."""

_MAX_INT = 2**63 - 1

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_ORDERING = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)

_OPERATOR_SYMBOLS = {
    ast.Pow: "**",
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


class StateMachineGrammarError(ValueError):
    """A guard or action is outside the literal-only grammar.

    The message names the state, the transition and the offending text.
    """


def _describe(node: ast.AST) -> str:
    kind = type(node)
    if kind in _DESCRIPTIONS:
        return _DESCRIPTIONS[kind]
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None:
            return "None"
        return f"a {type(value).__name__} literal"
    return f"{kind.__name__} syntax"


def _symbol(op: ast.AST) -> str:
    return _OPERATOR_SYMBOLS.get(type(op), type(op).__name__)


_Expr = Callable[[dict], Any]


class _Compiler:
    """Checks one parsed expression and compiles it to a closure over ``env``."""

    def __init__(
        self,
        names: Sequence[str],
        trace_safe: bool,
        readable: Sequence[str] | None = None,
    ):
        self._declared = frozenset(names)
        # the names that have a value; an entry action starts with none
        self._readable = set(names if readable is None else readable)
        self._trace_safe = trace_safe

    # -- boolean position ---------------------------------------------------

    def boolean(self, node: ast.AST, depth: int = 0) -> _Expr:
        self._depth(depth)
        if isinstance(node, ast.BoolOp):
            operands = [self.boolean(v, depth + 1) for v in node.values]
            return self._bool_op(isinstance(node.op, ast.And), operands)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = self.boolean(node.operand, depth + 1)
            if self._trace_safe:
                logical_not = sm_lib.TRACE_SAFE_BOOL_ENV["__sm_logical_not__"]
                return lambda env: logical_not(operand(env))
            return lambda env: not operand(env)
        if isinstance(node, ast.Compare):
            return self._compare(node, depth)
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            value = node.value
            return lambda env: value
        if isinstance(node, ast.Name):
            return self._name(node)
        if isinstance(node, (ast.BinOp, ast.UnaryOp)) or (
            isinstance(node, ast.Constant) and type(node.value) in (int, float)
        ):
            raise StateMachineGrammarError(
                "a number where a true/false value is needed: compare it "
                "with <, <=, >, >=, == or !="
            )
        raise StateMachineGrammarError(f"{_describe(node)} is not allowed")

    def _bool_op(self, is_and: bool, operands: list[_Expr]) -> _Expr:
        if self._trace_safe:
            # The permissive rewrite: a left fold of the backend's logical
            # functions, every operand evaluated.
            fn = sm_lib.TRACE_SAFE_BOOL_ENV[
                "__sm_logical_and__" if is_and else "__sm_logical_or__"
            ]

            def traced(env):
                result = operands[0](env)
                for operand in operands[1:]:
                    result = fn(result, operand(env))
                return result

            return traced

        def short_circuit(env):
            result = None
            for operand in operands:
                result = operand(env)
                if bool(result) != is_and:
                    return result
            return result

        return short_circuit

    def _compare(self, node: ast.Compare, depth: int) -> _Expr:
        if len(node.ops) != 1:
            raise StateMachineGrammarError(
                "a comparison chain is not allowed: join comparisons with "
                "'and' (write 'a < x and x < b')"
            )
        op = type(node.ops[0])
        if op not in _COMPARE:
            raise StateMachineGrammarError(
                f"the operator '{_symbol(node.ops[0])}' is not allowed in a "
                "comparison (use <, <=, >, >=, == or !=)"
            )
        left = self.numeric(node.left, depth + 1)
        right = self.numeric(node.comparators[0], depth + 1)
        compare = _COMPARE[op]
        return lambda env: compare(left(env), right(env))

    # -- numeric position ---------------------------------------------------

    def numeric(self, node: ast.AST, depth: int = 0) -> _Expr:
        self._depth(depth)
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is bool:
                raise StateMachineGrammarError(
                    "a true/false literal where a number is needed"
                )
            if type(value) is int:
                if abs(value) > _MAX_INT:
                    raise StateMachineGrammarError(
                        f"the integer {value} does not fit in 63 bits"
                    )
            elif type(value) is float:
                if not math.isfinite(value):
                    raise StateMachineGrammarError(
                        "a float literal that is not finite"
                    )
            else:
                raise StateMachineGrammarError(f"{_describe(node)} is not allowed")
            return lambda env: value
        if isinstance(node, ast.Name):
            return self._name(node)
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY:
                raise StateMachineGrammarError(
                    f"the operator '{_symbol(node.op)}' is not allowed on a "
                    "number (unary + and - only)"
                    if not isinstance(node.op, ast.Not)
                    else "'not' gives a true/false value where a number is needed"
                )
            unary = _UNARY[type(node.op)]
            operand = self.numeric(node.operand, depth + 1)
            return lambda env: unary(operand(env))
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY:
                raise StateMachineGrammarError(
                    f"the operator '{_symbol(node.op)}' is not allowed "
                    "(arithmetic is + - * / only)"
                )
            binary = _BINARY[type(node.op)]
            left = self.numeric(node.left, depth + 1)
            right = self.numeric(node.right, depth + 1)
            return lambda env: binary(left(env), right(env))
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            raise StateMachineGrammarError(
                "a true/false expression where a number is needed"
            )
        raise StateMachineGrammarError(f"{_describe(node)} is not allowed")

    # -- either (the right-hand side of an assignment) ----------------------

    def value(self, node: ast.AST) -> _Expr:
        if isinstance(node, (ast.BoolOp, ast.Compare)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        ):
            return self.boolean(node)
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return self.boolean(node)
        return self.numeric(node)

    # -- shared -------------------------------------------------------------

    def assign(self, name: str) -> None:
        """``name`` has a value from here on (an entry action's reads)."""
        self._readable.add(name)

    def _name(self, node: ast.Name) -> _Expr:
        name = node.id
        if name not in self._declared:
            raise StateMachineGrammarError(
                f"the name {name!r} is not an input or output of this state "
                "machine"
            )
        if name not in self._readable:
            raise StateMachineGrammarError(
                f"the name {name!r} has no value yet: an entry action runs "
                "before any input exists, so it can read only a name it has "
                "already assigned"
            )
        return lambda env: env[name]

    @staticmethod
    def _depth(depth: int) -> None:
        if depth > MAX_DEPTH:
            raise StateMachineGrammarError(
                f"expression nested more than {MAX_DEPTH} levels deep"
            )


def _check_source(source: Any, what: str) -> str:
    if not isinstance(source, str):
        raise StateMachineGrammarError(
            f"the {what} must be a string, got {type(source).__name__}"
        )
    if len(source) > MAX_SOURCE_LENGTH:
        raise StateMachineGrammarError(
            f"the {what} is {len(source)} characters; the limit is "
            f"{MAX_SOURCE_LENGTH}"
        )
    if "\n" in source or "\r" in source or "\x00" in source:
        raise StateMachineGrammarError(f"the {what} must be a single line")
    return source


def _parse(source: str, mode: str, what: str) -> ast.AST:
    try:
        return ast.parse(source, mode=mode)
    except SyntaxError as exc:
        raise StateMachineGrammarError(
            f"the {what} is not valid syntax ({exc.msg})"
        ) from None
    except (ValueError, RecursionError, MemoryError):
        raise StateMachineGrammarError(
            f"the {what} is too deeply nested or malformed"
        ) from None


def _binder(names: Sequence[str]) -> Callable[[tuple, dict], dict]:
    names = tuple(names)

    def bind(args: tuple, kwargs: dict) -> dict:
        env = dict(zip(names, args))
        env.update(kwargs)
        if len(env) != len(names) or len(args) > len(names):
            raise TypeError(
                f"expected the {len(names)} values {', '.join(names)}; got "
                f"{len(args)} positional and {len(kwargs)} named"
            )
        return env

    return bind


def compile_guard(
    source: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    trace_safe_bool_ops: bool = False,
) -> tuple[Callable, Callable | None]:
    """The guard callable for ``source``, and its smooth residual.

    The residual is ``left - right`` for a guard that is one ``<``, ``<=``,
    ``>`` or ``>=`` comparison and ``None`` otherwise, as in the permissive
    loader (it is what the event-time gradient differentiates).

    Raises :class:`StateMachineGrammarError` if ``source`` is outside the
    grammar.
    """
    names = [*input_names, *output_names]
    source = _check_source(source, "guard").strip()
    if not source:
        raise StateMachineGrammarError("the guard is empty")
    tree = _parse(source, "eval", "guard")
    compiler = _Compiler(names, trace_safe_bool_ops)
    body = compiler.boolean(tree.body)
    bind = _binder(names)

    def guard(*args, **kwargs):
        return body(bind(args, kwargs))

    residual = None
    node = tree.body
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], _ORDERING)
    ):
        left = compiler.numeric(node.left, 1)
        right = compiler.numeric(node.comparators[0], 1)

        def smooth_residual(*args, **kwargs):
            env = bind(args, kwargs)
            return operator.sub(left(env), right(env))

        residual = smooth_residual

    return guard, residual


def compile_action(
    source: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    trace_safe_bool_ops: bool = False,
    entry: bool = False,
) -> Callable:
    """The action callable for ``source``.

    It takes the inputs then the outputs and returns a dict of the outputs
    the action assigns, in port order. With ``entry=True`` (the entry point's
    actions, which run before any input or output has a value) a name may be
    read only after the action has assigned it.

    Raises :class:`StateMachineGrammarError` if ``source`` is outside the
    grammar.
    """
    names = [*input_names, *output_names]
    source = _check_source(source, "action").strip()
    if source.endswith(";"):
        source = source[:-1]
    source = source.strip()
    if not source:
        raise StateMachineGrammarError("the action is empty")
    tree = _parse(source, "exec", "action")
    compiler = _Compiler(names, trace_safe_bool_ops, readable=() if entry else None)

    steps: list[tuple[str, _Expr]] = []
    for statement in tree.body:
        if isinstance(statement, ast.AugAssign):
            raise StateMachineGrammarError(
                "augmented assignment is not allowed: write 'x = x + 1', not "
                "'x += 1'"
            )
        if not isinstance(statement, ast.Assign):
            raise StateMachineGrammarError(
                f"{type(statement).__name__} statements are not allowed: an "
                "action is 'name = expression' statements separated by ';'"
            )
        if len(statement.targets) != 1:
            raise StateMachineGrammarError("chained assignment is not allowed")
        target = statement.targets[0]
        if not isinstance(target, ast.Name):
            raise StateMachineGrammarError(
                f"cannot assign to {_describe(target)}: assign to an output "
                "name"
            )
        if target.id in input_names:
            raise StateMachineGrammarError(
                f"{target.id!r} is an input and cannot be assigned"
            )
        if target.id not in output_names:
            raise StateMachineGrammarError(
                f"the name {target.id!r} is not an output of this state "
                "machine, so it cannot be assigned"
            )
        steps.append((target.id, compiler.value(statement.value)))
        compiler.assign(target.id)

    assigned = {target for target, _ in steps}
    returned = [name for name in output_names if name in assigned]
    bind = _binder(names)

    def action(*args, **kwargs):
        env = bind(args, kwargs)
        for target, expression in steps:
            env[target] = expression(env)
        return {name: env[name] for name in returned}

    return action


def _located(where: str, error: StateMachineGrammarError) -> StateMachineGrammarError:
    return StateMachineGrammarError(f"{where}: {error}")


def create_state_machine_data(
    load_sm: model_json.StateMachine,
    input_names: Sequence[str],
    output_names: Sequence[str],
    trace_safe_bool_ops: bool = False,
) -> sm_lib.StateMachineData:
    """The strict counterpart of the permissive loader's state machine data.

    The same states, transitions, entry actions and registry order, with
    guards and actions compiled by :func:`compile_guard` and
    :func:`compile_action`. Raises :class:`StateMachineGrammarError`, naming
    the state, transition and text, for anything outside the grammar or a
    definition that does not hold together.
    """
    input_names = list(input_names)
    output_names = list(output_names)
    names = input_names + output_names
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise StateMachineGrammarError(
            f"the names {duplicated} are declared more than once: inputs and "
            "outputs share one namespace in guards and actions"
        )
    if load_sm.entry_point is None:
        raise StateMachineGrammarError("the state machine has no entry point")

    nodes = load_sm.nodes or []
    states_lookup = {node.uuid: idx for idx, node in enumerate(nodes)}
    state_names = {node.uuid: node.name for node in nodes}
    transitions_lookup = {trns.uuid: trns for trns in (load_sm.links or [])}

    registry = sm_lib.StateMachineRegistry()

    initial_actions = []
    for action in load_sm.entry_point.actions or []:
        try:
            fn = compile_action(action, input_names, output_names, entry=True)
        except StateMachineGrammarError as error:
            raise _located(f"entry action {action!r}", error) from None
        initial_actions.append(registry.register_action(fn, source=action))

    states = {}
    initial_state = None
    for node in nodes:
        idx = states_lookup[node.uuid]
        if node.uuid == load_sm.entry_point.dest_id:
            if initial_state is not None:
                raise StateMachineGrammarError(
                    "the state machine has more than one entry point"
                )
            initial_state = idx

        transitions = []
        for exit_uuid in node.exit_priority_list or []:
            transition = transitions_lookup.get(exit_uuid)
            if transition is None:
                raise StateMachineGrammarError(
                    f"state {node.name!r} lists an exit transition the state "
                    "machine does not define"
                )
            dst = states_lookup.get(transition.destNodeId)
            if dst is None:
                raise StateMachineGrammarError(
                    f"a transition out of state {node.name!r} leads to a "
                    "state the state machine does not define"
                )
            where = (
                f"transition {node.name!r} -> "
                f"{state_names[transition.destNodeId]!r}"
            )
            try:
                guard, residual = compile_guard(
                    transition.guard, input_names, output_names, trace_safe_bool_ops
                )
            except StateMachineGrammarError as error:
                raise _located(f"{where}, guard {transition.guard!r}", error) from None
            guard_id = registry.register_guard(guard, residual)

            action_ids = []
            for action in transition.actions or []:
                try:
                    fn = compile_action(
                        action, input_names, output_names, trace_safe_bool_ops
                    )
                except StateMachineGrammarError as error:
                    raise _located(f"{where}, action {action!r}", error) from None
                action_ids.append(registry.register_action(fn))
            transitions.append(
                sm_lib.StateMachineTransition(
                    guard_id=guard_id, action_ids=action_ids, dst=dst
                )
            )
        states[idx] = sm_lib.StateMachineState(name=node.name, transitions=transitions)

    return sm_lib.StateMachineData(
        registry=registry,
        states=states,
        initial_state=initial_state,
        initial_actions=initial_actions,
    )
