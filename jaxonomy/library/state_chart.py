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
  ``grad`` take as they take any block's update. Two things are not
  unrolled: the passes of an update that takes several transitions, and
  the search through junctions that loop with too many paths to walk, which
  runs as a loop of moves (:meth:`ChartProgram._loop_flow`).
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
UPDATES_FIELD = "chart_updates_in"
ENTERED_FIELD = "chart_entered_at"
FAULT_FIELD = "chart_fault"

# A search through looping junctions is walked path by path while its paths
# come to a junction this often at most, and run as a loop of moves beyond.
_WALKED_VISITS = 32

# ``chart_fault`` values.
FAULT_BROADCAST_DEPTH = 1

# Most sends of a broadcast event nested in the handling of another, unless
# the document states another bound.
DEFAULT_BROADCAST_DEPTH = 2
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

# ``active(State)``, ``updates_in(State)`` and ``seconds_in(State)`` in an
# expression, and ``send(event)`` as a statement.
_SPECIAL_CALLS = ("active", "send", "updates_in", "seconds_in")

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

    __slots__ = (
        "env", "act", "last", "ticks", "since", "time", "fault", "bound", "depth",
    )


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

    def __init__(self, inputs, data, events, states, broadcast=None):
        self.inputs = set(inputs)
        self.data = data  # name -> _Datum
        self.events = set(events)  # the events an action may send
        self.states = states  # name -> index, the states ``active`` may name
        # event name -> ``broadcast(rt, mask)``, for the events that run the
        # chart again when they are sent
        self.broadcast = broadcast or {}
        self.timed: dict[int, int] = {}  # state index -> its slot in the timers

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
        if name in ("updates_in", "seconds_in"):
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                raise ChartError(f"{name}() takes one state name")
            state = node.args[0].id
            if state not in self.states:
                raise ChartError(f"{name}({state}): the chart has no state {state!r}")
            index = self.states[state]
            slot = self.timed.setdefault(index, len(self.timed))
            if name == "updates_in":
                return lambda rt: npa.where(rt.act[index], _wide(rt.ticks[slot]), 0)

            def seconds_in(rt):
                if rt.time is None:
                    raise ChartError(
                        f"seconds_in({state}) needs the time of the update, and "
                        "this update was given none"
                    )
                return npa.where(rt.act[index], rt.time - rt.since[slot], 0.0)

            return seconds_in
        if name == "send":
            raise ChartError("send() is a statement of an action, not a value")
        if name not in CHART_FUNCTIONS:
            raise ChartError(
                f"{name!r} is not a function a guard or action can call "
                f"(those are {', '.join(sorted(CHART_FUNCTIONS))}, and active, "
                "updates_in, seconds_in)"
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

    def action(self, source: Any, where: str, broadcast: bool = True) -> list[Callable]:
        """The statements of one action, each ``run(rt, mask)``. With
        ``broadcast`` false the action may not send a broadcast event."""
        tree = _parse(source, "exec", where)
        steps = []
        for statement in tree.body:
            try:
                step = self._statement(statement, f"{where} {source!r}")
                if getattr(step, "sends", False) and not broadcast:
                    raise ChartError(
                        "a broadcast event is sent from an entry, during or on "
                        "action or a condition action; in an exit or transition "
                        "action the chart is between two configurations and has "
                        "none to run for the event"
                    )
                steps.append(step)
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
                if event in self.broadcast:
                    run_chart = self.broadcast[event]

                    def broadcast(rt, mask):
                        run_chart(rt, mask)

                    broadcast.sends = True
                    return broadcast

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
        self.on: list[tuple[str, list[Callable]]] = []  # (event key, steps)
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
        self.order = 0  # its place in the document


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
                "broadcast_depth", "bound_output",
            ),
            required=("version", "states"),
        )
        if doc["version"] != CHART_VERSION:
            raise ChartError(
                f"chart: version {doc['version']!r} is not read (this is version "
                f"{CHART_VERSION})"
            )
        self._names: dict[str, str] = {}
        # What the compiler accepted and set aside, for whoever wrote the
        # document.
        self.notes: list[str] = []

        self.inputs = [self._name(n, "input") for n in _list(doc.get("inputs"), "inputs")]
        self._read_data(doc)
        self._read_events(doc)
        self._read_wake(doc)
        self._read_states(doc)
        self._read_active_outputs(doc)

        self.bound_output = None
        if doc.get("bound_output") is not None:
            self.bound_output = self._name(doc["bound_output"], "bound output")

        compiler = _Compiler(
            self.inputs,
            self.data,
            self.local_events + self.output_events,
            {s.name: s.index for s in self.states[1:] if not s.junction},
            {name: self._broadcaster(name) for name in self.broadcast_events},
        )
        self._compile_states(doc, compiler)
        self._read_transitions(doc, compiler)
        self._check_paths()
        self.timed = dict(compiler.timed)  # state index -> timer slot
        self._loops: dict[int, Any] = {}

        self.outputs = (
            [d.name for d in self.data.values() if d.scope == "output"]
            + self.output_events
            + [o["name"] for o in self.active_outputs]
            + ([self.bound_output] if self.bound_output else [])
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
        self.broadcast_events = []
        for item in _list(doc.get("events"), "events"):
            where = f"event {item.get('name')!r}" if isinstance(item, dict) else "events"
            _fields(item, where, ("name", "scope", "form", "broadcast"), ("name",))
            name = self._name(item["name"], "event")
            scope = _choice(item.get("scope"), f"{where}, scope", ("local", "output"), "local")
            broadcast = item.get("broadcast", False)
            if type(broadcast) is not bool:
                raise ChartError(f"{where}: broadcast is true or false")
            if broadcast and scope != "local":
                raise ChartError(f"{where}: broadcast is for a local event")
            if scope == "local":
                if item.get("form") is not None:
                    raise ChartError(f"{where}: form is for an output event")
                self.local_events.append(name)
                if broadcast:
                    self.broadcast_events.append(name)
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
        depth = doc.get("broadcast_depth")
        if depth is not None and not self.broadcast_events:
            raise ChartError("broadcast_depth: the chart has no broadcast event")
        depth = DEFAULT_BROADCAST_DEPTH if depth is None else depth
        if type(depth) is not int or depth < 1:
            raise ChartError("broadcast_depth: must be a whole number, 1 or more")
        self.broadcast_depth = depth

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
                ("name", "parent", "kind", "decomposition", "history", "entry", "during",
                 "exit", "on"),
                ("name",),
            )
            name = self._name(item["name"], "state")
            state = _State(len(self.states), name, None)
            state.junction = (
                _choice(item.get("kind"), f"{where}, kind", ("state", "junction"), "state")
                == "junction"
            )
            if state.junction and any(
                item.get(k)
                for k in ("decomposition", "history", "entry", "during", "exit", "on")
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
        flags = set(self.local_events) | {name for name, _, _ in self.triggers}
        for item, state in zip(_list(doc.get("states"), "states"), self.states[1:]):
            for kind in ("entry", "during", "exit"):
                steps = []
                for text in _list(item.get(kind), f"state {state.name!r}, {kind}"):
                    steps += compiler.action(
                        text, f"state {state.name!r}, {kind} action", kind != "exit"
                    )
                setattr(state, kind, steps)
            for k, entry in enumerate(_list(item.get("on"), f"state {state.name!r}, on")):
                where = f"state {state.name!r}, on {k}"
                _fields(entry, where, ("event", "actions"), ("event", "actions"))
                if entry["event"] not in flags:
                    raise ChartError(
                        f"{where}: {entry['event']!r} is not a trigger or a local "
                        "event of the chart"
                    )
                steps = []
                for text in _list(entry["actions"], f"{where}, actions"):
                    steps += compiler.action(
                        text, f"state {state.name!r}, on {entry['event']} action"
                    )
                state.on.append((_event_key(entry["event"]), steps))
            state.has_during = bool(state.during)
            if (state.has_during or state.on) and self.wake == "guard":
                kind = "during" if state.has_during else "on"
                raise ChartError(
                    f"state {state.name!r}: a chart woken by its guards has no "
                    f"update between transitions, so no {kind} action can run"
                )

    def _read_active_outputs(self, doc):
        self.active_outputs = []
        for item in _list(doc.get("active_state_outputs"), "active_state_outputs"):
            where = "active_state_outputs"
            _fields(item, where, ("name", "of", "numbers", "inactive"), ("name",))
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
            children = [self.states[c].name for c in owner.children]
            numbers = item.get("numbers")
            if numbers is None:
                # the engine's numbering: the children in document order, from 1
                numbers = {child: k for k, child in enumerate(children, start=1)}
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
                seg.order = k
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
                seg.actions += compiler.action(text, f"{seg.where}, action", False)

        for state in self.states:
            if state.junction:
                continue
            if state.children and not state.parallel and not self.defaults[state.index]:
                raise ChartError(
                    f"{state.name or 'the chart'} has no default transition: an "
                    "exclusive state names the child it enters with "
                    '{"default": true, "parent": ..., "dest": ...}'
                )
            if self.defaults[state.index] and not state.children:
                raise ChartError(
                    f"{state.name or 'the chart'} has a default transition and no "
                    "exclusive children to choose from"
                )
            if self.defaults[state.index] and state.parallel:
                self.notes.append(
                    f"{state.name or 'the chart'} is parallel, so all its children "
                    "are entered and its default transition is never taken"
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

    def _within(self, origin: int, dest: int) -> bool:
        return dest == origin or self._chain(origin, dest) is not None

    def _reach(self, first) -> list:
        """The states a path that starts with ``first`` can end at, whatever
        its guards."""
        dests, seen, todo = [], set(), [first]
        while todo:
            seg = todo.pop(0)
            if not self.states[seg.dest].junction:
                if seg.dest not in dests:
                    dests.append(seg.dest)
            elif seg.dest not in seen:
                seen.add(seg.dest)
                todo.extend(self.outer[seg.dest])
        return dests

    def _has_loop(self, segments) -> bool:
        """Whether the junctions ``segments`` lead to close a loop."""
        done, walk = set(), []
        for start in segments:
            if not self.states[start.dest].junction or start.dest in done:
                continue
            walk.append((start.dest, iter(self.outer[start.dest])))
            on_walk = {start.dest}
            while walk:
                junction, exits = walk[-1]
                for seg in exits:
                    if not self.states[seg.dest].junction or seg.dest in done:
                        continue
                    if seg.dest in on_walk:
                        return True
                    on_walk.add(seg.dest)
                    walk.append((seg.dest, iter(self.outer[seg.dest])))
                    break
                else:
                    walk.pop()
                    on_walk.discard(junction)
                    done.add(junction)
        return False

    def _junctions(self, segments) -> list:
        """The junctions with an exit that ``segments`` lead to."""
        found, todo = [], list(segments)
        while todo:
            dest = todo.pop(0).dest
            if self.states[dest].junction and self.outer[dest] and dest not in found:
                found.append(dest)
                todo.extend(self.outer[dest])
        return found

    def _many_paths(self, segments) -> bool:
        """Whether the paths from ``segments`` are too many to walk one by
        one: whether, over all of them, a junction is come to more often than
        one path may (``junction_visits`` for each junction), or more than
        ``_WALKED_VISITS`` times."""
        room = [min(self.junction_visits * len(self._junctions(segments)), _WALKED_VISITS)]

        def walk(segs, visits):
            for seg in segs:
                dest = seg.dest
                if not (self.states[dest].junction and self.outer[dest]):
                    continue
                count = visits.get(dest, 0)
                if count >= self.junction_visits:
                    continue
                room[0] -= 1
                if room[0] < 0 or walk(self.outer[dest], {**visits, dest: count + 1}):
                    return True
            return False

        return walk(segments, {})

    def _check_paths(self):
        """Every path through the junctions ends where its first segment can
        lead; a loop needs a stated bound. An inner transition that ends at a
        state holding its source is filed with the source's outer ones: it
        leaves the source, and not the holder."""
        cyclic = False
        for state in self.states:
            if state.junction:
                continue
            index = state.index
            for first in self.defaults[index]:
                for dest in self._reach(first):
                    if self._chain(first.parent, dest) is None:
                        raise ChartError(
                            f"{first.where}: it ends at {self.states[dest].name!r}, "
                            "outside the state it belongs to"
                        )
            for first in self.outer[index]:
                for dest in self._reach(first):
                    scope, _ = self._scope(index, dest)
                    if self.states[scope].parallel:
                        raise ChartError(
                            f"{first.where}: it leaves one region of "
                            f"{self.states[scope].name or 'the chart'} for another; "
                            "regions that are active together talk through data "
                            "and events"
                        )
            kept = []
            for first in self.inner[index]:
                dests = self._reach(first)
                inside = [self._within(index, dest) for dest in dests]
                holder = [self._chain(dest, index) is not None for dest in dests]
                for dest, a, b in zip(dests, inside, holder):
                    if not (a or b):
                        raise ChartError(
                            f"{first.where}: an inner transition ends at its "
                            "source, inside it, or at a state that holds it, and "
                            f"{self.states[dest].name!r} is none of these"
                        )
                if all(inside):
                    kept.append(first)
                elif all(holder):
                    self.outer[index].append(first)
                else:
                    raise ChartError(
                        f"{first.where}: its paths end both inside its source and "
                        "at a state that holds it; write two transitions"
                    )
            self.inner[index] = kept
            self.outer[index].sort(key=lambda seg: seg.order)
            for segments in (self.outer[index], self.inner[index], self.defaults[index]):
                cyclic = cyclic or self._has_loop(segments)
        if cyclic and not self._visits_stated:
            raise ChartError(
                "junction_visits: the transitions loop through a junction; state "
                "how many times one path may visit a junction"
            )

    def _plan(self, first, origin: int, dest: int):
        """How a path from ``origin`` that starts with ``first`` and ends at
        ``dest`` is taken: the state that stays active around it, the states
        left, the states entered below it, and whether all the children of
        the first are entered anew."""
        if first.source is None:
            return first.parent, (), self._chain(first.parent, dest), False
        if first.inner:
            top = origin if self._within(origin, dest) else dest
            exits = tuple(reversed(self.states[top].children))
            return top, exits, self._chain(top, dest) or (), True
        top, below = self._scope(origin, dest)
        return top, (below,), self._chain(top, dest), False

    # -- state --------------------------------------------------------------

    def initial_fields(self) -> dict:
        """The chart's discrete state at the start, by field name."""
        fields = {name: d.initial for name, d in self.data.items()}
        for name in self.output_events:
            fields[name] = np.asarray(False)
        for out in self.active_outputs:
            fields[out["name"]] = np.asarray(out["inactive"], dtype=np.int32)
        if self.bound_output:
            fields[self.bound_output] = np.asarray(False)
        fields[ACTIVE_FIELD] = np.zeros(len(self.states), dtype=bool)
        fields[LAST_FIELD] = np.full(len(self.states), -1, dtype=np.int32)
        if self.timed:
            fields[UPDATES_FIELD] = np.zeros(len(self.timed), dtype=np.int32)
            fields[ENTERED_FIELD] = np.zeros(len(self.timed), dtype=np.float64)
        if self.broadcast_events:
            fields[FAULT_FIELD] = np.asarray(0, dtype=np.int32)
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

    def update(
        self, fields: dict, inputs: dict, woke: dict = None, run=True, passes=None,
        time=None,
    ):
        """The fields after one update.

        ``woke`` gives the triggers that woke the chart (name -> bool) and
        ``run`` whether it woke at all; with ``run`` false nothing changes.
        ``time`` is the time of the update, which ``seconds_in`` reads.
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
        if self.timed:
            rt.ticks = npa.asarray(fields[UPDATES_FIELD])
            rt.since = npa.asarray(fields[ENTERED_FIELD])
        else:
            rt.ticks = npa.zeros(0, dtype=np.int32)
            rt.since = npa.zeros(0, dtype=np.float64)
        rt.time = None if time is None else npa.asarray(time, dtype=np.float64)
        rt.fault = npa.asarray(0, dtype=np.int32)
        rt.bound = false
        rt.depth = 0

        entered = rt.act[0]
        was_running = npa.logical_and(run, entered)
        if self.timed:
            # one more update for each timed state that was already active
            timed = np.array(sorted(self.timed, key=self.timed.get))
            counted = npa.logical_and(was_running, npa.take(rt.act, timed))
            top = np.iinfo(np.int32).max - 1
            rt.ticks = npa.where(counted, npa.minimum(rt.ticks, top) + 1, rt.ticks)
        self._enter(rt, 0, npa.logical_and(run, npa.logical_not(entered)), ())
        test = run if self.at_start == "enter_and_test" else was_running
        first = self._step(rt, 0, test, was_running, was_running)

        passes = self.passes if passes is None else passes
        if passes > 1:

            def again(extra):
                return (npa.asarray(self._step(rt, 0, extra[0], false, false), dtype=bool),)

            self._repeat(
                rt, passes - 1, again, (npa.asarray(first, dtype=bool),),
                lambda extra: extra[0],
            )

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
        if self.bound_output:
            old = npa.asarray(fields[self.bound_output])
            new[self.bound_output] = npa.where(run, rt.bound, old)
        new[ACTIVE_FIELD] = rt.act
        new[LAST_FIELD] = rt.last
        if self.timed:
            new[UPDATES_FIELD] = rt.ticks
            new[ENTERED_FIELD] = rt.since
        if self.broadcast_events:
            old = npa.asarray(fields[FAULT_FIELD])
            new[FAULT_FIELD] = npa.where(old > 0, old, rt.fault)
        return new, first

    def can_fire(self, fields: dict, inputs: dict, time=None):
        """Whether an update now would enter the chart or take a transition."""
        _, first = self.update(fields, inputs, passes=1, time=time)
        return npa.logical_or(first, npa.logical_not(npa.asarray(fields[ACTIVE_FIELD])[0]))

    def _repeat(self, rt, count: int, body, extra, live):
        """Run ``body(extra) -> extra`` ``count`` times as a loop of the
        backend, the run threaded through it; where the loop need not be
        differentiated it stops once ``live(extra)`` is false."""
        keys = list(rt.env)

        def pack(extra, n):
            return (
                tuple(npa.asarray(rt.env[k]) for k in keys),
                rt.act, rt.last, rt.ticks, rt.since, rt.fault, rt.bound,
                tuple(extra), n,
            )

        def unpack(carry):
            values, rt.act, rt.last, rt.ticks, rt.since, rt.fault, rt.bound, extra, n = carry
            rt.env = dict(zip(keys, values))
            return extra, n

        def step(carry):
            extra, n = unpack(carry)
            return pack(body(extra), n + 1)

        carry = pack(tuple(npa.asarray(e) for e in extra), npa.asarray(0))
        if _event._SEVER_DISCRETE_COTANGENTS[0] or count <= 8:
            carry = npa.fori_loop(0, count, lambda _, c: step(c), carry)
        else:
            carry = npa.while_loop(
                lambda c: npa.logical_and(live(c[7]), c[8] < count), step, carry
            )
        return unpack(carry)[0]

    def _run_steps(self, rt, steps, mask):
        for step in steps:
            step(rt, mask)

    def _mark(self, rt, index: int, mask, value: bool):
        here = np.arange(len(self.states)) == index
        rt.act = npa.where(npa.logical_and(mask, here), value, rt.act)

    def _still(self, rt, index: int, mask):
        """``mask`` where state ``index`` is still active: a broadcast event
        sent by the action just run may have left it."""
        if not self.broadcast_events:
            return mask
        return npa.logical_and(mask, rt.act[index])

    def _still_empty(self, rt, index: int, mask):
        """``mask`` where state ``index`` is still active with no child
        entered, as a default transition and an entry expect."""
        if not self.broadcast_events:
            return mask
        mask = npa.logical_and(mask, rt.act[index])
        for child in self.states[index].children:
            mask = npa.logical_and(mask, npa.logical_not(rt.act[child]))
        return mask

    def _broadcaster(self, name: str):
        return lambda rt, mask: self._broadcast(rt, name, mask)

    def _broadcast(self, rt, name: str, mask):
        """Run the chart for the event ``name`` where ``mask`` holds: its
        transitions and on actions are tested from the top with this event
        alone set, before the sending action goes on."""
        if rt.depth >= self.broadcast_depth:
            beyond = npa.logical_and(mask, rt.fault == 0)
            rt.fault = npa.where(
                beyond, npa.asarray(FAULT_BROADCAST_DEPTH, dtype=np.int32), rt.fault
            )
            return
        false = npa.asarray(False)
        flags = [_event_key(n) for n in self.local_events]
        flags += [_event_key(n) for n, _, _ in self.triggers]
        saved = {key: rt.env[key] for key in flags}
        for key in flags:
            rt.env[key] = false
        sent = _event_key(name)
        rt.env[sent] = npa.asarray(mask, dtype=bool)
        rt.depth += 1
        try:
            self._step(rt, 0, mask, false, mask)
        finally:
            rt.depth -= 1
        for key in flags:
            # the event is over; flags raised while it was handled stay up
            rt.env[key] = saved[key] if key == sent else npa.logical_or(saved[key], rt.env[key])

    def _step(self, rt, index: int, mask, during, on):
        """Test state ``index`` where ``mask`` holds; returns where a
        transition was taken from it or from a state inside it. During
        actions run where ``during`` holds and on actions where ``on`` does."""
        state = self.states[index]
        mask = npa.logical_and(mask, rt.act[index])
        _, took = self._search(rt, index, self.outer[index], mask)
        rest = self._still(rt, index, npa.logical_and(mask, npa.logical_not(took)))
        if state.has_during:
            self._run_steps(rt, state.during, npa.logical_and(rest, during))
            rest = self._still(rt, index, rest)
        for key, steps in state.on:
            seen = npa.logical_and(npa.logical_and(rest, on), rt.env[key])
            self._run_steps(rt, steps, seen)
            rest = self._still(rt, index, rest)
        if self.inner[index]:
            _, took_inner = self._search(rt, index, self.inner[index], rest)
            rest = npa.logical_and(rest, npa.logical_not(took_inner))
            rest = self._still(rt, index, rest)
            took = npa.logical_or(took, took_inner)
        before = [rt.act[child] for child in state.children]
        for child, was_active in zip(state.children, before):
            took = npa.logical_or(
                took, self._step(rt, child, npa.logical_and(rest, was_active), during, on)
            )
        return took

    def _search(self, rt, origin: int, segments, mask):
        """Try ``segments`` in order where ``mask`` holds and take the first
        path that reaches a state. Returns where the search ended (a state
        reached, or a junction with no exit) and where a state was reached."""
        if not segments:
            return npa.asarray(False), npa.asarray(False)
        key = id(segments)
        if key not in self._loops:
            self._loops[key] = self._has_loop(segments) and self._many_paths(segments)
        if self._loops[key]:
            return self._loop_flow(rt, origin, segments, mask)
        return self._flow(rt, origin, segments, mask, (), {})

    def _passes(self, rt, seg, mask):
        """``mask`` where the segment's trigger woke the chart and its guard
        holds."""
        if seg.triggers:
            woke = rt.env[_event_key(seg.triggers[0])]
            for name in seg.triggers[1:]:
                woke = npa.logical_or(woke, rt.env[_event_key(name)])
            mask = npa.logical_and(mask, woke)
        if seg.guard is not None:
            mask = npa.logical_and(mask, seg.guard(rt))
        return mask

    def _valid(self, rt, origin: int, default: bool, mask):
        """``mask`` where the search from ``origin`` still stands after a
        condition action that may have sent a broadcast event."""
        if default:
            return self._still_empty(rt, origin, mask)
        return self._still(rt, origin, mask)

    def _flow(self, rt, origin, segments, mask, path, visits):
        """The search of :meth:`_search` with its paths walked one by one,
        backing up from a junction whose exits all fail: for the charts whose
        paths are few."""
        stopped = took = npa.asarray(False)
        remaining = mask
        for seg in segments:
            junction = self.states[seg.dest].junction
            count = visits.get(seg.dest, 0)
            if junction and count >= self.junction_visits:
                # the bound on visits: the segment is not tried
                if self.bound_output:
                    rt.bound = npa.logical_or(rt.bound, self._passes(rt, seg, remaining))
                continue
            test = self._passes(rt, seg, remaining)
            self._run_steps(rt, seg.condition_actions, test)
            whole = path + (seg,)
            test = self._valid(rt, origin, whole[0].source is None, test)
            if not junction:
                self._commit(rt, origin, whole, test)
                ended = reached = test
            elif not self.outer[seg.dest]:
                ended, reached = test, npa.asarray(False)
            else:
                ended, reached = self._flow(
                    rt, origin, self.outer[seg.dest], test, whole,
                    {**visits, seg.dest: count + 1},
                )
            stopped = npa.logical_or(stopped, ended)
            took = npa.logical_or(took, reached)
            remaining = npa.logical_and(remaining, npa.logical_not(ended))
        return stopped, took

    def _loop_flow(self, rt, origin, segments, mask):
        """The search of :meth:`_search` where the junctions close a loop.

        The paths are too many to walk one by one, so the search is run as
        its moves: it stands at a junction (or at the start), tries the
        segments it has not tried there in order, and either goes down the
        first that passes or, when none does, backs up to where it came from.
        Each move costs one test of every segment, and the moves are bounded
        by the visits a path may make, so the cost follows ``junction_visits``
        and not the number of paths.
        """
        # node 0 is the start; the others are the junctions with an exit
        node_of = {j: k for k, j in enumerate(self._junctions(segments), start=1)}
        nodes = [segments] + [self.outer[j] for j in node_of]
        flat = [(j, k, seg) for j, segs in enumerate(nodes) for k, seg in enumerate(segs)]
        visits = self.junction_visits
        deepest = visits * (len(nodes) - 1)  # most junctions on one path
        size = deepest + 1
        moves = 4 * deepest + 4  # down every path once and back, twice over
        levels, ids = np.arange(size), np.arange(len(nodes))
        dest_state = np.array(
            [-1 if self.states[seg.dest].junction else seg.dest for _, _, seg in flat],
            dtype=np.int32,
        )
        dest_node = np.array(
            [node_of.get(seg.dest, -1) for _, _, seg in flat], dtype=np.int32
        )
        default = segments[0].source is None
        false = npa.asarray(False)

        def i32(value):
            return npa.asarray(value, dtype=np.int32)

        def at_level(values, level):
            return npa.sum(npa.where(levels == level, values, 0))

        def move(extra):
            depth, node, cursor, taken, counts, live, reached, stopped, dest = extra
            top, tried = at_level(node, depth), at_level(cursor, depth)
            chosen, which, after = false, i32(-1), i32(0)
            for g, (j, k, seg) in enumerate(flat):
                test = npa.logical_and(live, npa.logical_not(chosen))
                test = npa.logical_and(test, npa.logical_and(top == j, tried <= k))
                test = self._passes(rt, seg, test)
                if dest_node[g] >= 0:
                    room = counts[int(dest_node[g])] < visits
                    rt.bound = npa.logical_or(
                        rt.bound, npa.logical_and(test, npa.logical_not(room))
                    )
                    test = npa.logical_and(test, room)
                self._run_steps(rt, seg.condition_actions, test)
                test = self._valid(rt, origin, default, test)
                chosen = npa.logical_or(chosen, test)
                which = npa.where(test, i32(g), which)
                after = npa.where(test, i32(k + 1), after)
            index = npa.maximum(which, 0)
            state = npa.take(npa.asarray(dest_state), index)
            junction = npa.take(npa.asarray(dest_node), index)
            to_state = npa.logical_and(chosen, state >= 0)
            down = npa.logical_and(chosen, junction >= 0)
            # a junction with no exit ends the search where it stands
            end = npa.logical_and(chosen, npa.logical_and(state < 0, junction < 0))
            back = npa.logical_and(live, npa.logical_not(chosen))
            up = npa.logical_and(back, depth > 0)
            here = npa.logical_and(levels == depth, chosen)
            cursor = npa.where(here, after, cursor)
            taken = npa.where(here, which, taken)
            below = npa.logical_and(levels == depth + 1, down)
            node = npa.where(below, junction, node)
            cursor = npa.where(below, 0, cursor)
            counts = (
                counts
                + npa.where(npa.logical_and(ids == junction, down), 1, 0)
                - npa.where(npa.logical_and(ids == top, up), 1, 0)
            )
            reached = npa.logical_or(reached, to_state)
            stopped = npa.logical_or(stopped, npa.logical_or(to_state, end))
            dest = npa.where(to_state, state, dest)
            live = npa.logical_and(
                live,
                npa.logical_not(
                    npa.logical_or(
                        npa.logical_or(to_state, end), npa.logical_and(back, depth == 0)
                    )
                ),
            )
            depth = npa.where(down, depth + 1, npa.where(up, depth - 1, depth))
            return (
                i32(depth), i32(node), i32(cursor), i32(taken), i32(counts),
                npa.asarray(live, dtype=bool), npa.asarray(reached, dtype=bool),
                npa.asarray(stopped, dtype=bool), i32(dest),
            )

        start = (
            i32(0), npa.zeros(size, dtype=np.int32), npa.zeros(size, dtype=np.int32),
            i32(np.full(size, -1)), npa.zeros(len(nodes), dtype=np.int32),
            npa.asarray(mask, dtype=bool), false, false, i32(-1),
        )
        depth, _, _, taken, _, live, reached, stopped, dest = self._repeat(
            rt, moves, move, start, lambda extra: extra[5]
        )
        # out of moves with the search still going: it holds, and says so
        rt.bound = npa.logical_or(rt.bound, live)

        first_taken = taken[0]
        plans = []
        for g, first in enumerate(segments):
            for state in self._reach(first):
                where = npa.logical_and(
                    reached, npa.logical_and(first_taken == g, dest == state)
                )
                plans.append((self._plan(first, origin, state), where))
        for plan, where in plans:
            self._leave(rt, plan, where)
        acting = [(g, seg) for g, (_, _, seg) in enumerate(flat) if seg.actions]
        if acting:

            def replay(extra):
                (level,) = extra
                which = at_level(taken, level)
                on_path = npa.logical_and(reached, level <= depth)
                for g, seg in acting:
                    self._run_steps(rt, seg.actions, npa.logical_and(on_path, which == g))
                return (i32(level + 1),)

            self._repeat(rt, size, replay, (i32(0),), lambda extra: extra[0] <= depth)
        for plan, where in plans:
            self._arrive(rt, plan, where)
        return stopped, reached

    def _commit(self, rt, origin, path, mask):
        """Take the transition made of ``path`` where ``mask`` holds: exit
        actions, the path's transition actions, entry actions."""
        plan = self._plan(path[0], origin, path[-1].dest)
        self._leave(rt, plan, mask)
        for seg in path:
            self._run_steps(rt, seg.actions, mask)
        self._arrive(rt, plan, mask)

    def _leave(self, rt, plan, mask):
        for index in plan[1]:
            self._exit(rt, index, mask)

    def _arrive(self, rt, plan, mask):
        top, _, chain, anew = plan
        if anew:
            self._descend(rt, top, mask, chain)
        else:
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
        slot = self.timed.get(index)
        if slot is not None:
            here = npa.logical_and(mask, np.arange(len(self.timed)) == slot)
            rt.ticks = npa.where(here, 0, rt.ticks)
            if rt.time is not None:
                rt.since = npa.where(here, rt.time, rt.since)
        self._run_steps(rt, state.entry, mask)
        if state.children:
            self._descend(rt, index, self._still_empty(rt, index, mask), chain)

    def _descend(self, rt, index: int, mask, chain):
        """Enter the children of the active state ``index`` where ``mask``
        holds: all of a parallel state's, else the one ``chain`` names, the
        one remembered, or the one the default transitions choose."""
        state = self.states[index]
        if not state.children:
            return
        if state.parallel:
            for child in state.children:
                here = mask
                if self.broadcast_events:
                    # an entry action's event may have left the state, or
                    # entered this child already
                    here = npa.logical_and(
                        self._still(rt, index, mask), npa.logical_not(rt.act[child])
                    )
                self._enter(
                    rt, child, here, chain[1:] if chain and chain[0] == child else ()
                )
        elif chain:
            self._enter(rt, chain[0], mask, chain[1:])
        else:
            if state.history:
                for child in state.children:
                    self._enter(rt, child, npa.logical_and(mask, rt.last[index] == child), ())
                mask = npa.logical_and(mask, rt.last[index] < 0)
            self._search(rt, index, self.defaults[index], mask)


def compile_chart(document: dict, time_mode: str = "discrete") -> ChartProgram:
    """Check a chart document and compile it.

    Raises :class:`ChartError`, naming the place and the text, for a document
    that does not hold together or a guard or action outside the grammar.
    """
    if time_mode not in ("discrete", "agnostic"):
        raise ChartError(f"time_mode {time_mode!r} is not 'discrete' or 'agnostic'")
    return ChartProgram(document, time_mode)
