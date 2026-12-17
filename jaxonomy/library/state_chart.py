# SPDX-License-Identifier: MIT

"""The chart form of a :class:`~jaxonomy.library.StateMachine`.

A ``StateMachine`` built from a *chart document* (``StateMachine.from_chart``,
or a ``core.StateMachine`` whose definition holds a ``chart``) runs through
this module instead of the flat guard table. A machine without one is not
touched by anything here.

Design, in short:

* **One update is one straight line of masked statements.** The chart's
  structure is walked in Python while the update is traced; every guard is a
  boolean, every write is ``where(mask, new, old)``. Guards and actions
  therefore run in execution order, each seeing the writes before it, and the
  update stays one pure function of (state, inputs) that ``jit``, ``vmap`` and
  ``grad`` take as they take any block's update.
* **Guards and actions are read through a grammar**, never run as source:
  the text is parsed with ``ast``, checked, and compiled to closures, for the
  permissive and the strict loader alike (DEC-035's rule, with a wider
  grammar: a fixed list of functions, indexing, conditional values).
* **Data is declared**, with a type, a shape and a start value, as an output
  port or as internal data. Arithmetic is carried in 64 bits; a value is
  brought to its datum's type when it is assigned (rounded, then saturated
  or wrapped for an integer type).

The semantics of an update are stated in ``docs/state_charts.md``.
"""

from __future__ import annotations

import ast
import copy
import keyword
import operator
from typing import Any, Callable

import numpy as np

from ..backend import numpy_api as npa
from ..framework import event as _event

__all__ = [
    "CHART_DTYPES",
    "CHART_FUNCTIONS",
    "CHART_VERSION",
    "ChartError",
    "ChartProgram",
    "compile_chart",
]

CHART_VERSION = 1

CHART_DTYPES = (
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32",
    "float32", "float64",
)

# Most passes a guard-woken chart makes in one instant unless its document
# states another bound (the flat machine's limit).
DEFAULT_GUARD_PASSES = 1000

ACTIVE_FIELD = "chart_active"
LAST_FIELD = "chart_last"
RESERVED_PREFIXES = ("chart_", "unsettled_")

_MAX_SOURCE_LENGTH = 4000
_MAX_DEPTH = 48


class ChartError(ValueError):
    """A chart document does not hold together, or a guard or action in it is
    outside the grammar. The message names the place and the text."""


# ---------------------------------------------------------------------------
# functions a guard or an action may call
# ---------------------------------------------------------------------------


def _wide(value):
    """``value`` in 64 bits: whole numbers as int64, reals as float64."""
    value = npa.asarray(value)
    kind = value.dtype.kind
    if kind in "iu" and value.dtype != np.int64:
        return npa.asarray(value, dtype=np.int64)
    if kind == "f" and value.dtype != np.float64:
        return npa.asarray(value, dtype=np.float64)
    return value


def _round_half_away(x):
    x = npa.asarray(x)
    if x.dtype.kind != "f":
        return x
    return npa.sign(x) * npa.floor(npa.abs(x) + 0.5)


def _nary(pairwise: str, reduction: str):
    def fn(*args):
        if len(args) == 1:
            return getattr(npa, reduction)(npa.asarray(args[0]))
        result = args[0]
        for arg in args[1:]:
            result = getattr(npa, pairwise)(result, arg)
        return result

    return fn


def _lib(name: str):
    return lambda *args: getattr(npa, name)(*args)


# name -> (callable, fewest arguments, most arguments)
CHART_FUNCTIONS: dict[str, tuple[Callable, int, int]] = {
    "abs": (_lib("abs"), 1, 1),
    "min": (_nary("minimum", "min"), 1, 8),
    "max": (_nary("maximum", "max"), 1, 8),
    "mod": (_lib("mod"), 2, 2),
    "rem": (_lib("fmod"), 2, 2),
    "sqrt": (_lib("sqrt"), 1, 1),
    "exp": (_lib("exp"), 1, 1),
    "log": (_lib("log"), 1, 1),
    "log10": (_lib("log10"), 1, 1),
    "sin": (_lib("sin"), 1, 1),
    "cos": (_lib("cos"), 1, 1),
    "tan": (_lib("tan"), 1, 1),
    "asin": (_lib("arcsin"), 1, 1),
    "acos": (_lib("arccos"), 1, 1),
    "atan": (_lib("arctan"), 1, 1),
    "atan2": (_lib("arctan2"), 2, 2),
    "sinh": (_lib("sinh"), 1, 1),
    "cosh": (_lib("cosh"), 1, 1),
    "tanh": (_lib("tanh"), 1, 1),
    "floor": (_lib("floor"), 1, 1),
    "ceil": (_lib("ceil"), 1, 1),
    "round": (_round_half_away, 1, 1),
    "fix": (_lib("trunc"), 1, 1),
    "sign": (_lib("sign"), 1, 1),
    "pow": (_lib("power"), 2, 2),
    "hypot": (_lib("hypot"), 2, 2),
    "all": (_lib("all"), 1, 1),
    "any": (_lib("any"), 1, 1),
}

# ``active(State)`` in an expression and ``send(event)`` as a statement.
_SPECIAL_CALLS = ("active", "send")

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: lambda a, b: npa.floor_divide(a, b),
    ast.Mod: lambda a, b: npa.mod(a, b),
    ast.Pow: lambda a, b: npa.power(a, b),
}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class _Run:
    """What one traced update threads through the chart."""

    __slots__ = ("env", "act", "last")


def _event_key(name: str) -> str:
    return "event:" + name


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


class _Datum:
    def __init__(self, name, scope, dtype, initial, overflow):
        self.name = name
        self.scope = scope
        self.dtype = np.dtype(dtype)
        self.initial = initial
        self.shape = initial.shape
        self.overflow = overflow

    def bounds(self):
        info = np.iinfo(self.dtype)
        return int(info.min), int(info.max)

    def stored(self, value, where: str, shape=None):
        """``value`` as this datum holds it."""
        shape = self.shape if shape is None else shape
        value = npa.asarray(value)
        try:
            fits = np.broadcast_shapes(value.shape, shape) == tuple(shape)
        except ValueError:
            fits = False
        if not fits:
            raise ChartError(
                f"{where}: a value of shape {tuple(value.shape)} is written to "
                f"{self.name!r}, whose shape is {tuple(shape)}"
            )
        kind = self.dtype.kind
        if kind == "b":
            return value if value.dtype == np.bool_ else value != 0
        if kind == "f":
            return npa.asarray(value, dtype=self.dtype)
        if value.dtype.kind == "f":
            value = npa.where(npa.isnan(value), 0.0, value)
            value = npa.clip(_round_half_away(value), -(2.0**63), 2.0**63 - 1024.0)
        value = npa.asarray(value, dtype=np.int64)
        if self.dtype != np.int64:
            lo, hi = self.bounds()
            if self.overflow == "wrap":
                value = npa.mod(value - lo, hi - lo + 1) + lo
            else:
                value = npa.clip(value, lo, hi)
        return npa.asarray(value, dtype=self.dtype)


# ---------------------------------------------------------------------------
# the grammar
# ---------------------------------------------------------------------------


class _Compiler:
    """Checks parsed guards and actions and compiles them to closures over a
    :class:`_Run`."""

    def __init__(self, inputs, data, events, states):
        self.inputs = set(inputs)
        self.data = data  # name -> _Datum
        self.events = set(events)  # the events an action may send
        self.states = states  # name -> index, the states ``active`` may name

    # -- expressions --------------------------------------------------------

    def expr(self, node: ast.AST, depth: int = 0) -> Callable:
        if depth > _MAX_DEPTH:
            raise ChartError(f"an expression nested more than {_MAX_DEPTH} levels deep")
        sub = lambda n: self.expr(n, depth + 1)  # noqa: E731
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) not in (bool, int, float):
                raise ChartError(f"a {type(value).__name__} literal is not allowed")
            return lambda rt: value
        if isinstance(node, ast.Name):
            return self._read(node.id)
        if isinstance(node, ast.UnaryOp):
            operand = sub(node.operand)
            if isinstance(node.op, ast.Not):
                return lambda rt: npa.logical_not(operand(rt))
            if isinstance(node.op, ast.USub):
                return lambda rt: -operand(rt)
            if isinstance(node.op, ast.UAdd):
                return operand
            raise ChartError("the operator '~' is not allowed (write 'not')")
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY:
                raise ChartError(
                    f"the operator {type(node.op).__name__} is not allowed "
                    "(arithmetic is + - * / // % **)"
                )
            fn, left, right = _BINARY[type(node.op)], sub(node.left), sub(node.right)
            return lambda rt: fn(left(rt), right(rt))
        if isinstance(node, ast.BoolOp):
            fn = npa.logical_and if isinstance(node.op, ast.And) else npa.logical_or
            operands = [sub(v) for v in node.values]

            def bool_op(rt):
                result = operands[0](rt)
                for operand in operands[1:]:
                    result = fn(result, operand(rt))
                return result

            return bool_op
        if isinstance(node, ast.Compare):
            terms = [sub(node.left)] + [sub(c) for c in node.comparators]
            for op in node.ops:
                if type(op) not in _COMPARE:
                    raise ChartError(
                        f"the comparison {type(op).__name__} is not allowed "
                        "(use <, <=, >, >=, == or !=)"
                    )
            fns = [_COMPARE[type(op)] for op in node.ops]

            def compare(rt):
                values = [t(rt) for t in terms]
                result = fns[0](values[0], values[1])
                for k in range(1, len(fns)):
                    result = npa.logical_and(result, fns[k](values[k], values[k + 1]))
                return result

            return compare
        if isinstance(node, ast.IfExp):
            test, body, orelse = sub(node.test), sub(node.body), sub(node.orelse)
            return lambda rt: npa.where(test(rt), body(rt), orelse(rt))
        if isinstance(node, ast.Subscript):
            return self._read_item(node, depth)
        if isinstance(node, ast.Call):
            return self._call(node, depth)
        raise ChartError(f"{type(node).__name__} syntax is not allowed")

    def _read(self, name: str) -> Callable:
        if name not in self.inputs and name not in self.data:
            raise ChartError(
                f"the name {name!r} is not an input or a datum of this chart"
            )
        return lambda rt: _wide(rt.env[name])

    def _indices(self, node: ast.Subscript, depth: int) -> list[Callable]:
        index = node.slice
        parts = index.elts if isinstance(index, ast.Tuple) else [index]
        for part in parts:
            if isinstance(part, ast.Slice):
                raise ChartError("a slice is not allowed: index one element")
        return [self.expr(part, depth + 1) for part in parts]

    def _read_item(self, node: ast.Subscript, depth: int) -> Callable:
        if not isinstance(node.value, ast.Name):
            raise ChartError("only a name can be indexed")
        name = node.value.id
        read, indices = self._read(name), self._indices(node, depth)

        def read_item(rt):
            value = read(rt)
            if len(indices) > value.ndim:
                raise ChartError(
                    f"{name!r} has {value.ndim} dimensions and is read with "
                    f"{len(indices)} indices"
                )
            for index in indices:
                i = npa.asarray(index(rt), dtype=np.int64)
                value = npa.take(value, npa.clip(i, 0, value.shape[0] - 1), axis=0)
            return value

        return read_item

    def _call(self, node: ast.Call, depth: int) -> Callable:
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ChartError("only a call of a listed function by name is allowed")
        name = node.func.id
        if name == "active":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                raise ChartError("active() takes one state name")
            state = node.args[0].id
            if state not in self.states:
                raise ChartError(f"active({state}): the chart has no state {state!r}")
            index = self.states[state]
            return lambda rt: rt.act[index]
        if name == "send":
            raise ChartError("send() is a statement of an action, not a value")
        if name not in CHART_FUNCTIONS:
            raise ChartError(
                f"{name!r} is not a function a guard or action can call "
                f"(those are {', '.join(sorted(CHART_FUNCTIONS))}, and active)"
            )
        fn, fewest, most = CHART_FUNCTIONS[name]
        if not fewest <= len(node.args) <= most:
            raise ChartError(f"{name}() takes {fewest} to {most} arguments")
        args = [self.expr(a, depth + 1) for a in node.args]
        return lambda rt: fn(*[a(rt) for a in args])

    # -- guards and actions -------------------------------------------------

    def guard(self, source: Any, where: str) -> Callable:
        tree = _parse(source, "eval", where)
        try:
            body = self.expr(tree.body)
        except ChartError as error:
            raise ChartError(f"{where} {source!r}: {error}") from None

        def guard(rt):
            value = npa.asarray(body(rt))
            if value.shape != ():
                raise ChartError(
                    f"{where} {source!r}: the test has shape {tuple(value.shape)}; "
                    "reduce it with all() or any()"
                )
            return value if value.dtype == np.bool_ else value != 0

        return guard

    def action(self, source: Any, where: str) -> list[Callable]:
        """The statements of one action, each ``run(rt, mask)``."""
        tree = _parse(source, "exec", where)
        steps = []
        for statement in tree.body:
            try:
                steps.append(self._statement(statement, f"{where} {source!r}"))
            except ChartError as error:
                raise ChartError(f"{where} {source!r}: {error}") from None
        return steps

    def _statement(self, node: ast.stmt, where: str) -> Callable:
        if isinstance(node, ast.Expr):
            call = node.value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "send"
            ):
                if len(call.args) != 1 or not isinstance(call.args[0], ast.Name):
                    raise ChartError("send() takes one event name")
                event = call.args[0].id
                if event not in self.events:
                    raise ChartError(f"send({event}): the chart has no event {event!r}")
                key = _event_key(event)

                def send(rt, mask):
                    rt.env[key] = npa.logical_or(rt.env[key], mask)

                return send
            raise ChartError(
                "an action is assignments and send(event) statements, "
                "separated by ';'"
            )
        if isinstance(node, ast.AugAssign):
            if type(node.op) not in _BINARY:
                raise ChartError(f"the operator {type(node.op).__name__} is not allowed")
            target = node.target
            load = copy.copy(target)
            load.ctx = ast.Load()
            value = ast.BinOp(left=load, op=node.op, right=node.value)
        elif isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise ChartError("chained assignment is not allowed")
            target, value = node.targets[0], node.value
        else:
            raise ChartError(
                f"{type(node).__name__} statements are not allowed: an action "
                "is assignments and send(event) statements, separated by ';'"
            )
        rhs = self.expr(value)
        if isinstance(target, ast.Name):
            datum = self._target(target.id)

            def assign(rt, mask):
                old = rt.env[datum.name]
                new = datum.stored(rhs(rt), where)
                rt.env[datum.name] = npa.where(mask, new, old)

            return assign
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            datum = self._target(target.value.id)
            indices = self._indices(target, 0)
            if len(indices) != len(datum.shape):
                raise ChartError(
                    f"{datum.name!r} has {len(datum.shape)} dimensions and is "
                    f"assigned with {len(indices)} indices"
                )

            def assign_item(rt, mask):
                old = rt.env[datum.name]
                new = datum.stored(rhs(rt), where, shape=())
                chosen = mask
                for axis, index in enumerate(indices):
                    along = [1] * len(datum.shape)
                    along[axis] = -1
                    hit = npa.arange(datum.shape[axis]) == npa.asarray(index(rt))
                    chosen = npa.logical_and(chosen, npa.reshape(hit, along))
                rt.env[datum.name] = npa.where(chosen, new, old)

            return assign_item
        raise ChartError("assign to a datum or to one element of a datum")

    def _target(self, name: str) -> _Datum:
        if name in self.inputs:
            raise ChartError(f"{name!r} is an input and cannot be assigned")
        if name not in self.data:
            raise ChartError(
                f"{name!r} is not a datum of this chart, so it cannot be assigned"
            )
        return self.data[name]


def _parse(source: Any, mode: str, where: str) -> ast.AST:
    if not isinstance(source, str):
        raise ChartError(f"{where}: must be a string, got {type(source).__name__}")
    if len(source) > _MAX_SOURCE_LENGTH:
        raise ChartError(
            f"{where}: {len(source)} characters; the limit is {_MAX_SOURCE_LENGTH}"
        )
    text = source.strip().rstrip(";").strip() if mode == "exec" else source.strip()
    if not text:
        raise ChartError(f"{where}: empty")
    try:
        return ast.parse(text, mode=mode)
    except SyntaxError as error:
        raise ChartError(f"{where} {source!r}: not valid syntax ({error.msg})") from None
    except (ValueError, RecursionError, MemoryError):
        raise ChartError(f"{where}: too deeply nested or malformed") from None


# ---------------------------------------------------------------------------
# the document
# ---------------------------------------------------------------------------


class _State:
    def __init__(self, index, name, parent):
        self.index = index
        self.name = name
        self.parent = parent
        self.children: list[int] = []  # states, in document order
        self.junction = False
        self.parallel = False
        self.history = False
        self.entry: list[Callable] = []
        self.during: list[Callable] = []
        self.exit: list[Callable] = []
        self.has_during = False


class _Segment:
    def __init__(self):
        self.source = None  # a state or junction index; None for a default
        self.parent = None  # the composite a default transition belongs to
        self.dest = None
        self.inner = False
        self.triggers: tuple[str, ...] = ()
        self.guard = None
        self.condition_actions: list[Callable] = []
        self.actions: list[Callable] = []
        self.where = ""


def _fields(obj, where, allowed, required=()):
    if not isinstance(obj, dict):
        raise ChartError(f"{where}: must be an object, got {type(obj).__name__}")
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise ChartError(
            f"{where}: unknown key {unknown[0]!r} (the keys are {', '.join(allowed)})"
        )
    for key in required:
        if obj.get(key) is None:
            raise ChartError(f"{where}: {key!r} is required")
    return obj


def _choice(value, where, options, default):
    if value is None:
        return default
    if value not in options:
        raise ChartError(
            f"{where}: {value!r} is not one of {', '.join(repr(o) for o in options)}"
        )
    return value


def _list(value, where) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ChartError(f"{where}: must be a list")
    return value


class ChartProgram:
    """A compiled chart document; see :func:`compile_chart`."""

    def __init__(self, document: dict, time_mode: str):
        self.document = copy.deepcopy(document)
        self.time_mode = time_mode
        doc = _fields(
            document,
            "chart",
            (
                "version", "inputs", "data", "events", "triggers", "wake",
                "at_start", "transitions_per_update", "junction_visits",
                "decomposition", "states", "transitions", "active_state_outputs",
            ),
            required=("version", "states"),
        )
        if doc["version"] != CHART_VERSION:
            raise ChartError(
                f"chart: version {doc['version']!r} is not read (this is version "
                f"{CHART_VERSION})"
            )
        self._names: dict[str, str] = {}

        self.inputs = [self._name(n, "input") for n in _list(doc.get("inputs"), "inputs")]
        self._read_data(doc)
        self._read_events(doc)
        self._read_wake(doc)
        self._read_states(doc)
        self._read_active_outputs(doc)

        compiler = _Compiler(
            self.inputs,
            self.data,
            self.local_events + self.output_events,
            {s.name: s.index for s in self.states[1:] if not s.junction},
        )
        self._compile_states(doc, compiler)
        self._read_transitions(doc, compiler)
        self._check_paths()

        self.outputs = (
            [d.name for d in self.data.values() if d.scope == "output"]
            + self.output_events
            + [o["name"] for o in self.active_outputs]
        )

    # -- reading ------------------------------------------------------------

    def _name(self, name, kind: str) -> str:
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ChartError(f"{kind} name {name!r} is not an identifier")
        if name.startswith(RESERVED_PREFIXES) or name in CHART_FUNCTIONS or name in _SPECIAL_CALLS:
            raise ChartError(
                f"{kind} name {name!r} is reserved (a function's name, or one "
                "the block keeps for its own state)"
            )
        if name in self._names:
            raise ChartError(
                f"the name {name!r} is used for {self._names[name]} and for {kind}: "
                "inputs, data, events, triggers, states and outputs share one "
                "namespace"
            )
        self._names[name] = kind
        return name

    def _read_data(self, doc):
        self.data: dict[str, _Datum] = {}
        for item in _list(doc.get("data"), "data"):
            where = f"data {item.get('name')!r}" if isinstance(item, dict) else "data"
            _fields(item, where, ("name", "scope", "dtype", "initial", "overflow"), ("name",))
            name = self._name(item["name"], "datum")
            scope = _choice(item.get("scope"), f"{where}, scope", ("output", "local"), "output")
            dtype = _choice(item.get("dtype"), f"{where}, dtype", CHART_DTYPES, "float64")
            integer = np.dtype(dtype).kind in "iu"
            if item.get("overflow") is not None and not integer:
                raise ChartError(f"{where}: overflow is for an integer type, not {dtype}")
            overflow = _choice(
                item.get("overflow"), f"{where}, overflow", ("saturate", "wrap"), "saturate"
            )
            try:
                raw = np.asarray(item.get("initial", 0))
                if raw.dtype.kind not in "biuf":
                    raise ValueError
                initial = raw.astype(dtype)
                exact = np.array_equal(initial.astype(np.float64), raw.astype(np.float64))
            except (ValueError, TypeError):
                raise ChartError(
                    f"{where}: initial must be a number or a rectangular list of numbers"
                ) from None
            if integer and not exact:
                raise ChartError(
                    f"{where}: initial {item.get('initial')!r} is not a value of {dtype}"
                )
            self.data[name] = _Datum(name, scope, dtype, initial, overflow)

    def _read_events(self, doc):
        self.local_events, self.output_events, self.event_form = [], [], {}
        for item in _list(doc.get("events"), "events"):
            where = f"event {item.get('name')!r}" if isinstance(item, dict) else "events"
            _fields(item, where, ("name", "scope", "form"), ("name",))
            name = self._name(item["name"], "event")
            scope = _choice(item.get("scope"), f"{where}, scope", ("local", "output"), "local")
            if scope == "local":
                if item.get("form") is not None:
                    raise ChartError(f"{where}: form is for an output event")
                self.local_events.append(name)
            else:
                self.output_events.append(name)
                self.event_form[name] = _choice(
                    item.get("form"), f"{where}, form", ("pulse", "edge"), "pulse"
                )
        self.triggers = []
        for item in _list(doc.get("triggers"), "triggers"):
            where = f"trigger {item.get('name')!r}" if isinstance(item, dict) else "triggers"
            _fields(item, where, ("name", "input", "edge"), ("name", "input"))
            name = self._name(item["name"], "trigger")
            if item["input"] not in self.inputs:
                raise ChartError(f"{where}: {item['input']!r} is not an input of the chart")
            edge = _choice(
                item.get("edge"), f"{where}, edge", ("rising", "falling", "either"), "rising"
            )
            self.triggers.append((name, item["input"], edge))

    def _read_wake(self, doc):
        discrete = self.time_mode == "discrete"
        options = ("period", "trigger") if discrete else ("trigger", "guard", "step")
        default = "trigger" if self.triggers else options[0 if discrete else 1]
        self.wake = _choice(doc.get("wake"), "wake", options, default)
        if (self.wake == "trigger") != bool(self.triggers):
            raise ChartError(
                "wake: a chart woken by triggers lists them under 'triggers', "
                "and no other chart has any"
            )
        if self.wake == "guard":
            self.at_start = _choice(
                doc.get("at_start"), "at_start", ("enter_and_test",), "enter_and_test"
            )
        else:
            self.at_start = _choice(
                doc.get("at_start"), "at_start", ("enter", "enter_and_test"), "enter"
            )
        passes = doc.get("transitions_per_update")
        if passes is None:
            passes = DEFAULT_GUARD_PASSES if self.wake == "guard" else 1
        if type(passes) is not int or passes < 1:
            raise ChartError("transitions_per_update: must be a whole number, 1 or more")
        self.passes = passes
        visits = doc.get("junction_visits", 1)
        if type(visits) is not int or visits < 1:
            raise ChartError("junction_visits: must be a whole number, 1 or more")
        self.junction_visits = visits
        self._visits_stated = doc.get("junction_visits") is not None

    def _read_states(self, doc):
        root = _State(0, None, None)
        root.parallel = (
            _choice(doc.get("decomposition"), "decomposition", ("exclusive", "parallel"), "exclusive")
            == "parallel"
        )
        self.states = [root]
        index = {}
        items = _list(doc.get("states"), "states")
        for item in items:
            where = f"state {item.get('name')!r}" if isinstance(item, dict) else "states"
            _fields(
                item, where,
                ("name", "parent", "kind", "decomposition", "history", "entry", "during", "exit"),
                ("name",),
            )
            name = self._name(item["name"], "state")
            state = _State(len(self.states), name, None)
            state.junction = (
                _choice(item.get("kind"), f"{where}, kind", ("state", "junction"), "state")
                == "junction"
            )
            if state.junction and any(
                item.get(k) for k in ("decomposition", "history", "entry", "during", "exit")
            ):
                raise ChartError(f"{where}: a junction has no actions, history or decomposition")
            state.parallel = (
                _choice(
                    item.get("decomposition"), f"{where}, decomposition",
                    ("exclusive", "parallel"), "exclusive",
                )
                == "parallel"
            )
            state.history = bool(item.get("history", False))
            self.states.append(state)
            index[name] = state.index
        self.index = index
        for item, state in zip(items, self.states[1:]):
            parent = item.get("parent")
            if parent is None:
                state.parent = 0
            elif parent not in index or self.states[index[parent]].junction:
                raise ChartError(f"state {state.name!r}: its parent {parent!r} is not a state")
            else:
                state.parent = index[parent]
            if not state.junction:
                self.states[state.parent].children.append(state.index)
        for state in self.states[1:]:
            seen, node = set(), state
            while node.parent is not None:
                if node.index in seen:
                    raise ChartError(f"state {state.name!r} is inside itself")
                seen.add(node.index)
                node = self.states[node.parent]
            if state.history and (state.parallel or not state.children):
                raise ChartError(
                    f"state {state.name!r}: history is the memory of an exclusive "
                    "state's last child"
                )
        if not self.states[0].children:
            raise ChartError("states: the chart has no state")

    def _compile_states(self, doc, compiler):
        for item, state in zip(_list(doc.get("states"), "states"), self.states[1:]):
            for kind in ("entry", "during", "exit"):
                steps = []
                for text in _list(item.get(kind), f"state {state.name!r}, {kind}"):
                    steps += compiler.action(text, f"state {state.name!r}, {kind} action")
                setattr(state, kind, steps)
            state.has_during = bool(state.during)
            if state.has_during and self.wake == "guard":
                raise ChartError(
                    f"state {state.name!r}: a chart woken by its guards has no "
                    "update between transitions, so no during action can run"
                )

    def _read_active_outputs(self, doc):
        self.active_outputs = []
        for item in _list(doc.get("active_state_outputs"), "active_state_outputs"):
            where = "active_state_outputs"
            _fields(item, where, ("name", "of", "numbers", "inactive"), ("name", "numbers"))
            name = self._name(item["name"], "active state output")
            of = item.get("of")
            if of is not None and (of not in self.index or self.states[self.index[of]].junction):
                raise ChartError(f"{where} {name!r}: {of!r} is not a state")
            owner = self.states[0 if of is None else self.index[of]]
            if owner.parallel or not owner.children:
                raise ChartError(
                    f"{where} {name!r}: the output numbers the children of an "
                    "exclusive state (or of an exclusive chart)"
                )
            numbers = item["numbers"]
            children = [self.states[c].name for c in owner.children]
            if not isinstance(numbers, dict) or sorted(numbers) != sorted(children):
                raise ChartError(
                    f"{where} {name!r}: numbers must give one number to each of "
                    f"{', '.join(children)}"
                )
            inactive = item.get("inactive", 0)
            for value in [*numbers.values(), inactive]:
                if type(value) is not int or not -(2**31) <= value < 2**31:
                    raise ChartError(f"{where} {name!r}: {value!r} is not a 32-bit whole number")
            self.active_outputs.append(
                {
                    "name": name,
                    "owner": owner.index,
                    "numbers": [(c, numbers[self.states[c].name]) for c in owner.children],
                    "inactive": inactive,
                }
            )

    def _read_transitions(self, doc, compiler):
        n = len(self.states)
        self.outer = [[] for _ in range(n)]  # by source state or junction
        self.inner = [[] for _ in range(n)]
        self.defaults = [[] for _ in range(n)]  # by composite
        flags = set(self.local_events) | {name for name, _, _ in self.triggers}
        for k, item in enumerate(_list(doc.get("transitions"), "transitions")):
            where = f"transition {k}"
            _fields(
                item, where,
                ("source", "dest", "default", "parent", "trigger", "guard",
                 "condition_actions", "actions", "inner"),
                ("dest",),
            )
            seg = _Segment()
            if item["dest"] not in self.index:
                raise ChartError(f"{where}: its dest {item['dest']!r} is not a state")
            seg.dest = self.index[item["dest"]]
            if item.get("default"):
                if item.get("source") is not None or item.get("inner"):
                    raise ChartError(f"{where}: a default transition has no source")
                parent = item.get("parent")
                if parent is not None and parent not in self.index:
                    raise ChartError(f"{where}: its parent {parent!r} is not a state")
                seg.parent = 0 if parent is None else self.index[parent]
                seg.where = f"default transition of {parent or 'the chart'} to {item['dest']}"
                self.defaults[seg.parent].append(seg)
            else:
                if item.get("parent") is not None:
                    raise ChartError(f"{where}: 'parent' is for a default transition")
                if item.get("source") not in self.index:
                    raise ChartError(f"{where}: its source {item.get('source')!r} is not a state")
                seg.source = self.index[item["source"]]
                seg.inner = bool(item.get("inner", False))
                seg.where = f"transition {item['source']} -> {item['dest']}"
                if seg.inner and self.states[seg.source].junction:
                    raise ChartError(f"{seg.where}: a junction has no inner transition")
                (self.inner if seg.inner else self.outer)[seg.source].append(seg)
            trigger = item.get("trigger")
            names = [trigger] if isinstance(trigger, str) else _list(trigger, f"{seg.where}, trigger")
            for name in names:
                if name not in flags:
                    raise ChartError(
                        f"{seg.where}: its trigger {name!r} is not a trigger or a "
                        "local event of the chart"
                    )
            seg.triggers = tuple(names)
            if item.get("guard") is not None:
                seg.guard = compiler.guard(item["guard"], f"{seg.where}, guard")
            for text in _list(item.get("condition_actions"), f"{seg.where}, condition_actions"):
                seg.condition_actions += compiler.action(text, f"{seg.where}, condition action")
            for text in _list(item.get("actions"), f"{seg.where}, actions"):
                seg.actions += compiler.action(text, f"{seg.where}, action")

        for state in self.states:
            if state.junction:
                continue
            if state.children and not state.parallel and not self.defaults[state.index]:
                raise ChartError(
                    f"{state.name or 'the chart'} has no default transition: an "
                    "exclusive state names the child it enters with "
                    '{"default": true, "parent": ..., "dest": ...}'
                )
            if self.defaults[state.index] and (state.parallel or not state.children):
                raise ChartError(
                    f"{state.name or 'the chart'} has a default transition and no "
                    "exclusive children to choose from"
                )

    # -- structure ----------------------------------------------------------

    def _chain(self, top: int, bottom: int):
        """The states from below ``top`` down to ``bottom``, or None when
        ``bottom`` is not strictly inside ``top``."""
        chain, node = [], bottom
        while node is not None and node != top:
            chain.append(node)
            node = self.states[node].parent
        return None if node is None or not chain else tuple(reversed(chain))

    def _scope(self, source: int, dest: int):
        """The lowest state strictly holding both, and its child on the
        source's side."""
        above = []
        node = self.states[source].parent
        while node is not None:
            above.append(node)
            node = self.states[node].parent
        for scope in above:
            if self._chain(scope, dest) is not None:
                return scope, self._chain(scope, source)[0]
        raise ChartError("no state holds both ends of a transition")

    def _check_paths(self):
        """Every path through the junctions ends where its first segment can
        lead; a loop needs a stated bound."""
        cyclic = [False]

        def walk(first, seg, visits):
            dest = self.states[seg.dest]
            if dest.junction:
                count = visits.get(seg.dest, 0)
                if count:
                    cyclic[0] = True
                if count >= self.junction_visits:
                    return
                for nxt in self.outer[seg.dest]:
                    walk(first, nxt, {**visits, seg.dest: count + 1})
                return
            if first.source is None:
                if self._chain(first.parent, seg.dest) is None:
                    raise ChartError(
                        f"{first.where}: it ends at {dest.name!r}, outside the "
                        "state it belongs to"
                    )
            elif first.inner:
                if self._chain(first.source, seg.dest) is None:
                    raise ChartError(
                        f"{first.where}: an inner transition ends inside its "
                        f"source, and {dest.name!r} is not"
                    )
            else:
                scope, _ = self._scope(first.source, seg.dest)
                if self.states[scope].parallel:
                    raise ChartError(
                        f"{first.where}: it leaves one region of "
                        f"{self.states[scope].name or 'the chart'} for another; "
                        "regions that are active together talk through data "
                        "and events"
                    )

        for state in self.states:
            if state.junction:
                continue
            for seg in self.outer[state.index] + self.inner[state.index] + self.defaults[state.index]:
                walk(seg, seg, {})
        if cyclic[0] and not self._visits_stated:
            raise ChartError(
                "junction_visits: the transitions loop through a junction; state "
                "how many times one path may visit a junction"
            )

    # -- state --------------------------------------------------------------

    def initial_fields(self) -> dict:
        """The chart's discrete state at the start, by field name."""
        fields = {name: d.initial for name, d in self.data.items()}
        for name in self.output_events:
            fields[name] = np.asarray(False)
        for out in self.active_outputs:
            fields[out["name"]] = np.asarray(out["inactive"], dtype=np.int32)
        fields[ACTIVE_FIELD] = np.zeros(len(self.states), dtype=bool)
        fields[LAST_FIELD] = np.full(len(self.states), -1, dtype=np.int32)
        return fields

    @property
    def state_names(self) -> list:
        return [s.name for s in self.states[1:] if not s.junction]

    def active_names(self, active) -> list:
        """The names of the states a ``chart_active`` value marks."""
        active = np.asarray(active)
        return [
            s.name for s in self.states[1:] if not s.junction and bool(active[s.index])
        ]

    # -- one update ---------------------------------------------------------

    def update(self, fields: dict, inputs: dict, woke: dict = None, run=True, passes=None):
        """The fields after one update.

        ``woke`` gives the triggers that woke the chart (name -> bool) and
        ``run`` whether it woke at all; with ``run`` false nothing changes.
        Returns the new fields and whether a transition was taken in the
        first pass.
        """
        rt = _Run()
        false = npa.asarray(False)
        run = npa.asarray(run, dtype=bool)
        rt.env = {name: npa.asarray(inputs[name]) for name in self.inputs}
        for name in self.data:
            rt.env[name] = npa.asarray(fields[name])
        for name in self.local_events + self.output_events:
            rt.env[_event_key(name)] = false
        for name, _, _ in self.triggers:
            flag = (woke or {}).get(name, False)
            rt.env[_event_key(name)] = npa.logical_and(run, npa.asarray(flag, dtype=bool))
        rt.act = npa.asarray(fields[ACTIVE_FIELD])
        rt.last = npa.asarray(fields[LAST_FIELD])

        entered = rt.act[0]
        self._enter(rt, 0, npa.logical_and(run, npa.logical_not(entered)), ())
        was_running = npa.logical_and(run, entered)
        test = run if self.at_start == "enter_and_test" else was_running
        first = self._step(rt, 0, test, was_running)

        passes = self.passes if passes is None else passes
        if passes > 1:
            keys = list(rt.env)

            def again(carry):
                values, act, last, took, n = carry
                rt.env, rt.act, rt.last = dict(zip(keys, values)), act, last
                took = self._step(rt, 0, took, false)
                return tuple(rt.env[k] for k in keys), rt.act, rt.last, took, n + 1

            carry = (
                tuple(npa.asarray(rt.env[k]) for k in keys),
                rt.act, rt.last, npa.asarray(first, dtype=bool), npa.asarray(1),
            )
            if _event._SEVER_DISCRETE_COTANGENTS[0] or passes <= 8:
                carry = npa.fori_loop(1, passes, lambda _, c: again(c), carry)
            else:
                carry = npa.while_loop(
                    lambda c: npa.logical_and(c[3], c[4] < passes), again, carry
                )
            values, rt.act, rt.last, _, _ = carry
            rt.env = dict(zip(keys, values))

        new = dict(fields)
        for name in self.data:
            new[name] = rt.env[name]
        for name in self.output_events:
            raised, old = rt.env[_event_key(name)], npa.asarray(fields[name])
            if self.event_form[name] == "pulse":
                new[name] = npa.where(run, raised, old)
            else:
                new[name] = npa.where(raised, npa.logical_not(old), old)
        for out in self.active_outputs:
            number = npa.asarray(out["inactive"], dtype=np.int32)
            for child, value in out["numbers"]:
                number = npa.where(rt.act[child], npa.asarray(value, dtype=np.int32), number)
            new[out["name"]] = npa.where(run, number, npa.asarray(fields[out["name"]]))
        new[ACTIVE_FIELD] = rt.act
        new[LAST_FIELD] = rt.last
        return new, first

    def can_fire(self, fields: dict, inputs: dict):
        """Whether an update now would enter the chart or take a transition."""
        _, first = self.update(fields, inputs, passes=1)
        return npa.logical_or(first, npa.logical_not(npa.asarray(fields[ACTIVE_FIELD])[0]))

    def _run_steps(self, rt, steps, mask):
        for step in steps:
            step(rt, mask)

    def _mark(self, rt, index: int, mask, value: bool):
        here = np.arange(len(self.states)) == index
        rt.act = npa.where(npa.logical_and(mask, here), value, rt.act)

    def _step(self, rt, index: int, mask, during):
        """Test state ``index`` where ``mask`` holds; returns where a
        transition was taken from it or from a state inside it."""
        state = self.states[index]
        mask = npa.logical_and(mask, rt.act[index])
        _, took = self._flow(rt, index, self.outer[index], mask, (), {})
        rest = npa.logical_and(mask, npa.logical_not(took))
        if state.has_during:
            self._run_steps(rt, state.during, npa.logical_and(rest, during))
        if self.inner[index]:
            _, took_inner = self._flow(rt, index, self.inner[index], rest, (), {})
            rest = npa.logical_and(rest, npa.logical_not(took_inner))
            took = npa.logical_or(took, took_inner)
        before = [rt.act[child] for child in state.children]
        for child, was_active in zip(state.children, before):
            took = npa.logical_or(
                took, self._step(rt, child, npa.logical_and(rest, was_active), during)
            )
        return took

    def _flow(self, rt, origin, segments, mask, path, visits):
        """Try ``segments`` in order where ``mask`` holds, through junctions,
        backing up from one whose exits all fail. Returns where the search
        ended (a state reached, or a junction with no exit) and where a state
        was reached."""
        stopped = took = npa.asarray(False)
        remaining = mask
        for seg in segments:
            junction = self.states[seg.dest].junction
            count = visits.get(seg.dest, 0)
            if junction and count >= self.junction_visits:
                continue  # the bound on visits: the segment is not tried
            test = remaining
            if seg.triggers:
                woke = rt.env[_event_key(seg.triggers[0])]
                for name in seg.triggers[1:]:
                    woke = npa.logical_or(woke, rt.env[_event_key(name)])
                test = npa.logical_and(test, woke)
            if seg.guard is not None:
                test = npa.logical_and(test, seg.guard(rt))
            self._run_steps(rt, seg.condition_actions, test)
            if not junction:
                self._commit(rt, origin, path + (seg,), test)
                ended = reached = test
            elif not self.outer[seg.dest]:
                ended, reached = test, npa.asarray(False)
            else:
                ended, reached = self._flow(
                    rt, origin, self.outer[seg.dest], test, path + (seg,),
                    {**visits, seg.dest: count + 1},
                )
            stopped = npa.logical_or(stopped, ended)
            took = npa.logical_or(took, reached)
            remaining = npa.logical_and(remaining, npa.logical_not(ended))
        return stopped, took

    def _commit(self, rt, origin, path, mask):
        """Take the transition made of ``path`` where ``mask`` holds: exit
        actions, the path's transition actions, entry actions."""
        first, dest = path[0], path[-1].dest
        if first.source is None:
            top, exits = first.parent, ()
        elif first.inner:
            top, exits = origin, tuple(reversed(self.states[origin].children))
        else:
            top, below = self._scope(origin, dest)
            exits = (below,)
        for index in exits:
            self._exit(rt, index, mask)
        for seg in path:
            self._run_steps(rt, seg.actions, mask)
        chain = self._chain(top, dest)
        self._enter(rt, chain[0], mask, chain[1:])

    def _exit(self, rt, index: int, mask):
        state = self.states[index]
        mask = npa.logical_and(mask, rt.act[index])
        for child in reversed(state.children):
            self._exit(rt, child, mask)
        self._run_steps(rt, state.exit, mask)
        self._mark(rt, index, mask, False)
        parent = np.arange(len(self.states)) == state.parent
        rt.last = npa.where(
            npa.logical_and(mask, parent), npa.asarray(index, dtype=np.int32), rt.last
        )

    def _enter(self, rt, index: int, mask, chain):
        """Enter state ``index`` where ``mask`` holds, then the states of
        ``chain`` below it, or its default (or remembered) children."""
        state = self.states[index]
        self._mark(rt, index, mask, True)
        self._run_steps(rt, state.entry, mask)
        if not state.children:
            return
        if state.parallel:
            for child in state.children:
                self._enter(rt, child, mask, chain[1:] if chain and chain[0] == child else ())
        elif chain:
            self._enter(rt, chain[0], mask, chain[1:])
        else:
            if state.history:
                for child in state.children:
                    self._enter(rt, child, npa.logical_and(mask, rt.last[index] == child), ())
                mask = npa.logical_and(mask, rt.last[index] < 0)
            self._flow(rt, index, self.defaults[index], mask, (), {})


def compile_chart(document: dict, time_mode: str = "discrete") -> ChartProgram:
    """Check a chart document and compile it.

    Raises :class:`ChartError`, naming the place and the text, for a document
    that does not hold together or a guard or action outside the grammar.
    """
    if time_mode not in ("discrete", "agnostic"):
        raise ChartError(f"time_mode {time_mode!r} is not 'discrete' or 'agnostic'")
    return ChartProgram(document, time_mode)
