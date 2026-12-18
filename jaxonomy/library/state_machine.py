# SPDX-License-Identifier: MIT

"""
StateMachine which meets the specification from design.
"""

import ast
from collections import namedtuple
import dataclasses
import json
from dataclasses import dataclass, field
import inspect
from typing import List, Callable, Dict, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jaxonomy.framework import parameters
from jaxonomy.framework.state import LeafState
from jaxonomy.framework.error import (
    StaticError,
    BlockInitializationError,
    BlockRuntimeError,
)
from ..backend import numpy_api as npa
from ..framework import LeafSystem, DependencyTicket
from ..framework import event as _event
from .state_chart import (
    FAULT_FIELD,
    ChartError,
    ChartProgram,
    compile_chart,
)


__all__ = [
    "ChartError",
    "ChartStructure",
    "ChartTransition",
    "StateMachine",
]


ALWAYS_TRUE_GUARD_ID = 1
ALWAYS_FALSE_GUARD_ID = 0

# Most transitions a zero-crossing chart takes in one instant before its guards
# are declared a loop that never settles (Stateflow's default super-step limit).
MAX_TRANSITIONS_PER_INSTANT = 1000

# Fields a zero-crossing chart's discrete state carries besides its outputs: the
# time of a chain of transitions that did not settle and the states it last
# entered (all -1 while every chain settled).  The chart stops there, and the
# run raises from this record once its kernel returns, so the check needs no
# host callback inside the compiled program.
UNSETTLED_FIELDS = ("unsettled_time", "unsettled_loop")

# What a chart built with ``record_coverage=True`` adds: the discrete-state
# field and output that count the transitions taken, and the output that
# reports each exit guard's outcome.
COVERAGE_COUNTS = "transition_counts"
COVERAGE_OUTCOMES = "guard_outcomes"

# A chart-form machine whose triggers are sampled at its period keeps each
# trigger's last sample (positive or not) in this field.
TRIGGER_FIELD = "chart_trigger_previous"

_EDGE_DIRECTIONS = {
    "rising": "negative_then_non_negative",
    "falling": "positive_then_non_positive",
    "either": "crosses_zero",
}


class ChartTransition(NamedTuple):
    """One exit transition of a :class:`StateMachine`, as coverage names it.

    ``label`` is ``"source -> dest"``, with ``" (k)"`` appended for the k-th
    transition between the same two states in priority order (k >= 2).
    ``guard`` is the guard's source text, ``None`` for an unguarded exit.
    """

    label: str
    source: str
    dest: str
    guard: Optional[str]


def unsettled_charts(context) -> dict:
    """``{index: (unsettled_time, unsettled_loop)}`` for each zero-crossing
    ``StateMachine`` in ``context``, ``index`` being its position among the
    leaf contexts (the same in every ``with_parameters`` copy, and a static
    key when the record leaves a compiled kernel)."""
    from ..framework.context import DiagramContext

    subs = (
        context.subcontexts.values()
        if isinstance(context, DiagramContext)
        else (context,)
    )
    return {
        i: (sub.discrete_state.unsettled_time, sub.discrete_state.unsettled_loop)
        for i, sub in enumerate(subs)
        if isinstance(sub.owning_system, StateMachine)
        and hasattr(sub.discrete_state, "unsettled_loop")
    }


def raise_if_unsettled(system, records) -> None:
    """Raise the error of a chart of ``system`` whose record (from
    :func:`unsettled_charts` at the end of a run) holds a chain of transitions
    that did not settle."""
    leaves = getattr(system, "leaf_systems", None) or [system]
    for i, (unsettled_time, unsettled_loop) in (records or {}).items():
        leaves[i]._raise_recorded(unsettled_time, unsettled_loop)


@dataclass(frozen=True)
class StateMachineTransition:
    """
    Attribues:
        guard:
            - must be python expression that evaluates to Bool.
            - may contain any number of <input_name>s or <output_name>s
        actions:
            - must be python statement.
            - may contain any number of <input_name>s or <output_name>s
    """

    guard_id: int = (ALWAYS_TRUE_GUARD_ID,)
    dst: int = 0
    action_ids: List[int] = field(default_factory=list)

    def __repr__(self):
        return f"StateMachineTransition(dst={self.dst}, guard_id={self.guard_id}, action_ids={self.action_ids})"


def smt_tree_flatten(smt: StateMachineTransition):
    children = (smt.dst, smt.guard_id, tuple(smt.action_ids))
    return children, None  # No auxiliary data


def smt_tree_unflatten(aux_data, children):
    dst, guard_id, action_ids = children
    return StateMachineTransition(
        dst=dst, guard_id=guard_id, action_ids=list(action_ids)
    )


jax.tree_util.register_pytree_node(
    StateMachineTransition, smt_tree_flatten, smt_tree_unflatten
)


@dataclass
class StateMachineState:
    """Captures all elements of a state"""

    name: str = None
    # ordered list of exit transitions, ordered by priority
    transitions: List[StateMachineTransition] = field(default_factory=list)

    def with_transitions(self, transitions):
        return dataclasses.replace(self, transitions=transitions)


class StateMachineRegistry:
    """This class is used to store the guards and actions of a state machine.

    To be compatible with jax operations, all guards must have the same signature
    and return type. The same is true for actions.
    """

    def __init__(self):
        self._actions = []
        # The text each action was compiled from, where it is known.
        self._action_sources = []

        # initial guard is always True, so that the first transition is always taken.
        # padded guards should be False, so that they are never taken.
        self._guards = [lambda *args, **kwargs: False, lambda *args, **kwargs: True]

        # Parallel list (same index as ``_guards``) of optional *smooth* guard
        # residuals used only for the event-time (saltation) gradient — the
        # boolean trigger guards above have zero gradient, so a smooth
        # ``lhs - rhs`` residual is supplied here when the guard is a simple
        # comparison.  ``None`` => no smooth surface (no event-time gradient).
        # T-NEW-sm-smooth-guard.
        self._grad_guards = [None, None]

    @property
    def guards(self):
        return self._guards

    @property
    def grad_guards(self):
        return self._grad_guards

    @property
    def actions(self):
        return self._actions

    def register_guard(self, guard: Callable, grad_guard: Callable = None) -> int:
        if _is_lambda_body_true(guard):
            return ALWAYS_TRUE_GUARD_ID
        self._guards.append(guard)
        self._grad_guards.append(grad_guard)
        return len(self._guards) - 1

    def register_action(self, action: Callable, source: str = None) -> int:
        self._actions.append(action)
        self._action_sources.append(source)
        return len(self._actions) - 1

    def action_source(self, action_id: int):
        """The text an action was compiled from, or None."""
        sources = getattr(self, "_action_sources", [])
        return sources[action_id] if action_id < len(sources) else None

    def make_transition(
        self, guard: Callable, dst: int = None, actions: List[Callable] = None
    ):
        if actions is None:
            actions = []
        guard_id = self.register_guard(guard)
        action_ids = [self.register_action(action) for action in actions]
        return StateMachineTransition(guard_id=guard_id, dst=dst, action_ids=action_ids)


@dataclass(frozen=True)
class ChartStructure:
    """A chart's structure check; see :meth:`StateMachine.check_structure`.

    Attributes:
        unreachable: States no run reaches from the initial state.
        dead_ends: States with no exit to another state, which a run that
            enters them never leaves (an intended final state is one).
    """

    unreachable: tuple
    dead_ends: tuple

    @property
    def ok(self) -> bool:
        """No unreachable state (a dead end may be a final state)."""
        return not self.unreachable


@dataclass
class StateMachineData:
    """Captures all elements of a state machine"""

    registry: StateMachineRegistry
    states: Dict[int, StateMachineState]
    initial_state: int
    initial_actions: list[int] = field(default_factory=list)

    def set_unguarded_transition(self, st_idx, trn_idx):
        """Sets the unguarded transition at the end of the list."""
        st = self.states[st_idx]
        transitions_new = st.transitions.copy()
        unguarded_transition = transitions_new.pop(trn_idx)
        transitions_new.append(unguarded_transition)
        st_new = st.with_transitions(transitions=transitions_new)
        states_new = self.states.copy()
        states_new[st_idx] = st_new
        return dataclasses.replace(self, states=states_new)

    def to_padded_arrays(self) -> "StateMachineData":
        """
        Converts the StateMachineData transitions and action_ids lists to padded arrays.
        This is necessary for JIT-compilation with JAX.

        Returns:
            StateMachineData: A new instance with padded transitions and action_ids as arrays.
        """
        # Step 1: Determine maximum lengths
        max_transitions = (
            max(len(state.transitions) for state in self.states.values())
            if self.states
            else 0
        )
        action_ids_lengths = [
            len(transition.action_ids)
            for state in self.states.values()
            for transition in state.transitions
        ] + [len(self.initial_actions)]
        max_action_ids = max(action_ids_lengths) if action_ids_lengths else 0

        # Step 2: Define default transition
        default_transition = StateMachineTransition(
            guard_id=ALWAYS_FALSE_GUARD_ID, dst=-1, action_ids=[-1] * max_action_ids
        )

        # Step 3: Pad transitions and action_ids
        new_states = {}
        for state_id, state in self.states.items():
            # a. Pad transitions
            padded_transitions = []
            for transition in state.transitions:
                # Pad action_ids
                padded_action_ids = transition.action_ids + [-1] * (
                    max_action_ids - len(transition.action_ids)
                )
                padded_transition = StateMachineTransition(
                    guard_id=transition.guard_id,
                    dst=transition.dst,
                    action_ids=padded_action_ids,
                )
                padded_transitions.append(padded_transition)
            # b. Add padding transitions if needed
            num_pads = max_transitions - len(padded_transitions)
            if num_pads > 0:
                padded_transitions += [default_transition] * num_pads
            # c. Convert action_ids to JAX arrays
            padded_transitions = [
                StateMachineTransition(
                    guard_id=trans.guard_id,
                    dst=trans.dst,
                    action_ids=npa.array(trans.action_ids, dtype=npa.int32),
                )
                for trans in padded_transitions
            ]
            # d. Create new StateMachineState with JAX arrays
            new_state = StateMachineState(
                name=state.name, transitions=padded_transitions
            )
            new_states[state_id] = new_state

        # Step 4: Pad initial_actions and convert to JAX array
        if self.initial_actions:
            padded_initial_actions = self.initial_actions + [-1] * (
                max_action_ids - len(self.initial_actions)
            )
        else:
            padded_initial_actions = [-1] * max_action_ids
        padded_initial_actions = npa.array(padded_initial_actions, dtype=npa.int32)

        # Step 5: Create and return the new StateMachineData instance with JAX arrays
        new_data = StateMachineData(
            registry=self.registry,
            states=new_states,
            initial_state=self.initial_state,
            initial_actions=padded_initial_actions,
        )

        return new_data


def _validate_sm_transition(
    registry,
    st,
    st_idx,
    st_idx_list,
    trn_idx,
    t,
    unguarded_idx,
    invalid_guards,
    invalid_actions,
):
    # validate destination
    if t.dst not in st_idx_list:
        # this can only happen due to manual error when creating sm_data from python
        raise ValueError(
            f"StateMachine state[{st.name},{st_idx}] has exit transition with invalid destination index."
        )

    if t.guard_id >= len(registry.guards) or t.guard_id < 0:
        invalid_guards.append(t.guard_id)
    elif not callable(registry.guards[t.guard_id]):
        invalid_guards.append(t.guard_id)

    elif t.guard_id == ALWAYS_TRUE_GUARD_ID:
        if unguarded_idx is not None:
            msg = f"state[{st.name},{st_idx}] has more than one unguarded exit transition."
            raise ValueError(msg)
        else:
            unguarded_idx = trn_idx

    return unguarded_idx, invalid_guards, invalid_actions


def _raise_invalid_code_error(invalid_code):
    if not invalid_code:
        return

    msg_str_list = ["StateMachine has some guard/actions errors:\n"]
    for st_name, data in invalid_code.items():
        if data["guards"] or data["actions"]:
            msg_str_list.append(
                f"State '{st_name}' exit transitions have the following invalid entries:\n"
            )
        if data["guards"]:
            msg_str_list.append("\tguards:\n")
            for g in data["guards"]:
                msg_str_list.append(f"\t\t{g}\n")
        if data["actions"]:
            msg_str_list.append("\tactions:\n")
            for a in data["actions"]:
                msg_str_list.append(f"\t\t{a}\n")
    raise ValueError("".join(msg_str_list))


def _validate_sm_data(sm: StateMachineData):
    # validate states
    st_idx_list = list(sm.states.keys())
    if not st_idx_list:
        raise ValueError("StateMachine must have at least one state.")

    if not all(isinstance(idx, int) for idx in st_idx_list):
        raise ValueError("StateMachine state indices must be of type Int.")

    if sm.initial_state not in st_idx_list:
        raise ValueError(
            f"StateMachine initial_state index {sm.initial_state} does not correspond to a valid state index."
        )

    # validate transitions
    invalid_code = {}
    for st_idx, st in sm.states.items():
        unguarded_idx = None
        invalid_guards = []
        invalid_actions = []
        for trn_idx, t in enumerate(st.transitions):
            (
                unguarded_idx,
                invalid_guards,
                invalid_actions,
            ) = _validate_sm_transition(
                sm.registry,
                st,
                st_idx,
                st_idx_list,
                trn_idx,
                t,
                unguarded_idx,
                invalid_guards,
                invalid_actions,
            )

        if invalid_guards or invalid_actions:
            invalid_code[st.name] = {
                "guards": invalid_guards,
                "actions": invalid_actions,
            }

        if unguarded_idx is not None:
            sm = sm.set_unguarded_transition(st_idx, unguarded_idx)

    _raise_invalid_code_error(invalid_code)
    return sm


def _choose(idx, arr):
    return npa.choose(jnp.array([idx]), arr, mode="clip")


def _is_lambda_body_true(f):
    """
    Checks if the body of the given lambda function is the constant True.

    Args:
        f (function): The lambda function to inspect.

    Returns:
        bool: True if the lambda returns True, False otherwise.
    """
    try:
        # Retrieve the source code of the lambda
        source = inspect.getsource(f).strip()
    except (OSError, TypeError):
        # Source code could not be retrieved
        return False

    # Parse the source code into an AST
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False

    # Traverse the AST to find the Lambda node
    for node in ast.walk(module):
        if isinstance(node, ast.Lambda):
            # Check if the body of the lambda is a Constant with value True
            return isinstance(node.body, ast.Constant) and node.body.value is True

    return False


class _RewriteBoolOps(ast.NodeTransformer):
    """Rewrite python ``and``/``or``/``not`` into ``logical_*`` helper calls.

    Python's short-circuit boolean operators call ``bool()`` on their
    operands, which raises ``TracerBoolConversionError`` when a guard or
    action is evaluated with traced values — as happens in the
    zero-crossing (``time_mode="agnostic"``) execution path and when
    ``accelerate_with_jax=True``. Rewriting to array-safe
    ``logical_and``/``logical_or``/``logical_not`` calls keeps such source
    traceable. Note the rewritten form evaluates all operands (no
    short-circuit) and yields booleans rather than operand values, which
    matches the guard contract (guards must evaluate to Bool).
    """

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        name = (
            "__sm_logical_and__"
            if isinstance(node.op, ast.And)
            else "__sm_logical_or__"
        )
        expr = node.values[0]
        for operand in node.values[1:]:
            expr = ast.Call(
                func=ast.Name(id=name, ctx=ast.Load()),
                args=[expr, operand],
                keywords=[],
            )
        return expr

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.Call(
                func=ast.Name(id="__sm_logical_not__", ctx=ast.Load()),
                args=[node.operand],
                keywords=[],
            )
        return node


def _logical_and(a, b):
    return npa.logical_and(a, b)


def _logical_or(a, b):
    return npa.logical_or(a, b)


def _logical_not(a):
    return npa.logical_not(a)


# Names referenced by source rewritten with ``rewrite_bool_ops``; must be
# merged into the environment that source is eval/exec'd in. The wrappers
# defer to ``npa`` at call time so the active numerical backend is respected.
TRACE_SAFE_BOOL_ENV = {
    "__sm_logical_and__": _logical_and,
    "__sm_logical_or__": _logical_or,
    "__sm_logical_not__": _logical_not,
}


def rewrite_bool_ops(source: str, mode: str = "eval") -> str:
    """Rewrite ``and``/``or``/``not`` in guard/action source to trace-safe calls.

    Args:
        source: Python source for a guard expression or action statement(s).
        mode: ``"eval"`` for expressions (guards), ``"exec"`` for
            statements (actions).

    Returns:
        Source whose boolean operators are replaced by calls to the helper
        names in ``TRACE_SAFE_BOOL_ENV``.
    """
    tree = ast.parse(source, mode=mode)
    tree = _RewriteBoolOps().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


# Besides its machine's inputs and outputs, a guard or action may use these
# array modules (as ``np.abs(x)``) and call these functions (as ``abs(x)``).
SOURCE_MODULES = ("jnp", "np", "npa")
SOURCE_FUNCTIONS = ("abs", "max", "min", "pow", "round")


def _elementwise(xp, pairwise: str, reduction: str):
    def fn(*args):
        if not args:
            raise TypeError(f"{reduction} expected at least 1 argument, got 0")
        if len(args) == 1:
            return getattr(xp, reduction)(xp.asarray(args[0]))
        result = args[0]
        for arg in args[1:]:
            result = getattr(xp, pairwise)(result, arg)
        return result

    return fn


def source_env(traced: bool) -> dict:
    """What ``SOURCE_MODULES`` and ``SOURCE_FUNCTIONS`` name in a guard or action.

    ``traced`` says whether the source runs on traced values (agnostic time
    mode, or ``accelerate_with_jax``) or on concrete ones (discrete time
    without it). ``np`` is NumPy on concrete values and the active backend's
    array module on traced ones, so it works in both; ``jnp`` is
    ``jax.numpy`` and ``npa`` the backend dispatcher everywhere. ``min``,
    ``max`` and ``round`` are that module's elementwise forms, so they agree
    between the two and stay traceable; ``abs`` and ``pow`` are Python's,
    which arrays and tracers implement.
    """
    xp = npa if traced else np
    return {
        "jnp": jnp,
        "np": xp,
        "npa": npa,
        "abs": abs,
        "max": _elementwise(xp, "maximum", "max"),
        "min": _elementwise(xp, "minimum", "min"),
        "pow": pow,
        "round": lambda x, ndigits=0: xp.round(x, ndigits),
    }


def chart_waking_at_steps(chart: dict) -> dict:
    """The chart document with a period wake made a wake at every major step.

    A chart with no ``wake`` or ``"wake": "period"``, and no triggers, wakes on
    a period; with none to give it, it wakes at every major step instead
    (``"wake": "step"``, run in zero-crossing time).  Any other chart is
    returned as it is (the same object).
    """
    if chart.get("triggers") or chart.get("wake") not in (None, "period"):
        return chart
    return {**chart, "wake": "step"}


@parameters(static=["accelerate_with_jax"])
class StateMachine(LeafSystem):
    """Finite State Machine similar to Mealy Machine.
    https://en.wikipedia.org/wiki/Mealy_machine

    The state machine can be executed either periodically or by zero_crossings.

    Each state as 0 or more exit transitions. These are prioritized such that
    when 2 exits are simultaneously valid, the higher priority is executed.
    It is not allowed for a state to have more than one exit transition with no
    guard. Guardless exits only make sense in the periodic case.

    Each transitions may have 0 or more actions. Each action is a python
    statement that modifies the value of an output. When a transitions is executed
    (i.e. it's guard evaluates to true), its actions are then processed.

    If 'time' is needed for guards or actions, pass 'time' in from clock block.

    Whether executed periodically or by zero_crossings, the states are constant
    between transitions executions.
    In the zero_crossing case, all guards for transitions exiting the current
    state are continuously checked, and if any 'triggers', then the earlist point
    in time that any guard becomes true is determined, the actions of the earliest
    (and highest priority if multiple trigger simultaneously) guard are executed at
    that time, and the simulation continues afterwards.

    In the zero_crossing case, a state's exit transitions are also tested when the
    state is entered, as in Stateflow: the initial state at the start of the
    simulation, and every state a transition enters.  A guard that already holds
    on entry fires at once, so the chart passes through several states in one
    instant, with the inputs held at their values at that instant.  At most
    ``MAX_TRANSITIONS_PER_INSTANT`` (1000) transitions are taken in one instant;
    if a guard of the state reached still holds after that, the guards form a
    loop that never settles and the simulation raises an error naming the
    states of the loop.  An unguarded exit therefore fires on entry, and a
    cycle of unguarded exits is such a loop.  The check is part of the
    compiled program: the chart records the loop in its discrete state
    (``unsettled_time``, ``unsettled_loop``, next to its outputs), takes no
    further transition, and the error is raised when the run returns.

    In the periodic case, the chart takes at most one transition per update,
    and the first update is at ``t = dt``: a guard that holds on entry fires at
    the next update, and a cycle of guards that hold steps once per update.

    An output keeps the type its entry action gives it. An integer or a
    boolean written to a float output is widened; a float written to an
    integer output is refused when the action is first run or traced (in
    the run, not when the machine is built). Each entry action of the initial
    state is compiled and run alone: it reads a name only after assigning it
    in the same action string, not what another entry action assigned. Every
    variable an action assigns is an output port.

    **Chart form.** A machine built from a chart document
    (:meth:`from_chart`, or a ``core.StateMachine`` whose definition holds a
    ``chart``) runs by other rules, stated in ``docs/state_charts.md``:
    regions active together, states inside states with memory of the last
    child, junctions, events, a wake on an edge of an input, an update at the
    start time, several transitions per update, data declared with a type
    and a shape (as an output or as internal data that is no port), and
    guards and actions run in execution order. What is written above and
    below describes the flat form, which the chart form leaves as it was.

    Input ports:
        User specified.

    Output ports:
        User specified.

    Parameters:
        dt:
            Either Float or None.
            When not None, state machine is executed periodically.
            When None, the transitions are monitored by zero_crossing
            events.
        accelerate_with_jax:
            Bool. When True, the actions and guards are JIT-compiled with JAX.
            Default is False.
        definition:
            The ``model_json.StateMachine`` document this block was built from
            (states, transitions, guard and action source). ``sm_data`` holds
            compiled callables only, so the definition is what the JSON
            exporter writes; ``StateMachineBuilder`` and the loader set it, a
            block assembled from Python callables has none and cannot be
            exported.
        record_coverage:
            Bool. When True the chart records what coverage reads
            (:func:`jaxonomy.diagnostics.chart_coverage`), on two more
            outputs that :meth:`coverage_signals` returns for recording:
            ``transition_counts``, how many times each exit transition was
            taken (every transition of a chain that passes through several
            states in one instant counts), and ``guard_outcomes``, each exit
            guard evaluated on the present inputs and outputs: 1 true, 0
            false, -1 when its source state is not active. Both are in the
            order of :attr:`exit_transitions`. The guards stay in the chart.
            Default is False.
        chart:
            A chart document, or one compiled by
            :func:`jaxonomy.library.state_chart.compile_chart`: the machine
            is in chart form and ``sm_data``, ``inputs`` and ``outputs`` are
            not read. Use :meth:`from_chart`.
    """

    def __init__(
        self,
        sm_data: StateMachineData,
        inputs: List[str] = None,  # [name]
        outputs: List[str] = None,  # [name]
        dt=None,
        time_mode: str = "agnostic",
        name: str = None,
        ui_id: str = None,
        accelerate_with_jax: bool = False,
        definition=None,
        record_coverage: bool = False,
        chart=None,
        at_steps: bool = False,
        **kwargs,
    ):
        super().__init__(name=name, ui_id=ui_id)
        self.dt = dt
        self.at_steps = bool(at_steps)
        self.definition = definition
        self.record_coverage = bool(record_coverage)
        self._chart = None

        if time_mode not in ["discrete", "agnostic"]:
            raise BlockInitializationError(
                f"Invalid time mode '{time_mode}' for PythonScript block", system=self
            )

        if time_mode == "discrete" and dt is None and not self.at_steps:
            raise BlockInitializationError(
                "When in discrete time mode, dt is required for block; pass "
                "at_steps=True to update it at every major step of the run "
                "instead",
                system=self,
            )
        if self.at_steps and dt is not None:
            raise BlockInitializationError(
                "at_steps=True and dt are exclusive: the block updates at "
                "every major step, or at its period",
                system=self,
            )

        if npa.active_backend == "numpy" and accelerate_with_jax:
            raise BlockInitializationError(
                "Must use JAX numerical backend when accelerate_with_jax=True",
                system=self,
            )

        if chart is not None:
            self._init_chart(chart, time_mode)
            return

        try:
            sm_data = _validate_sm_data(sm_data)
        except ValueError as e:
            raise StaticError(message=str(e), system=self) from e

        self._accelerate_with_jax = accelerate_with_jax

        if accelerate_with_jax:
            # inputs to many jax functions are expected to be jnp.arrays of
            # same shape, so we pad the arrays to the same shapes.
            self._sm = sm_data.to_padded_arrays()

            self._guards = npa.array(
                [
                    [t.guard_id for t in self._sm.states[idx].transitions]
                    for idx in self._sm.states.keys()
                ]
            )

            self._dst = npa.array(
                [
                    [t.dst for t in self._sm.states[idx].transitions]
                    for idx in self._sm.states.keys()
                ]
            )

            self._actions = npa.array(
                [
                    [t.action_ids for t in self._sm.states[idx].transitions]
                    for idx in self._sm.states.keys()
                ]
            )
        else:
            self._sm = sm_data

        # Exit transitions in priority order within each source state,
        # without the padding `to_padded_arrays` adds, and the index of each
        # state's first exit among them.
        self._exits = [
            (st_idx, t)
            for st_idx, st in self._sm.states.items()
            for t in st.transitions
            if not (t.dst == -1 and t.guard_id == ALWAYS_FALSE_GUARD_ID)
        ]
        self._exit_offsets = {}
        for k, (st_idx, _) in reversed(list(enumerate(self._exits))):
            self._exit_offsets[st_idx] = k

        self.time_mode = time_mode
        _is_periodic = time_mode == "discrete"

        if inputs is None:
            inputs = []
        if outputs is None:
            outputs = []
        elif isinstance(outputs, dict):
            outputs = list(outputs.keys())

        # delcare inputs
        self._input_names = inputs
        for name in inputs:
            self.declare_input_port(name)

        self._output_names = outputs

        # Create the default discrete state values
        self._create_discrete_state_type(include_state_idx=_is_periodic)
        default_values = self._create_initial_discrete_state(
            include_state_idx=_is_periodic
        )
        self.declare_discrete_state(default_value=default_values, as_array=False)

        # Declare output ports for each state variable
        def _make_output_callback(o_port_name):
            def _output(time, state, *inputs, **parameters):
                return getattr(state.discrete_state, o_port_name)

            return _output

        for o_port_name in outputs:
            self.declare_output_port(
                _make_output_callback(o_port_name),
                name=o_port_name,
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
            )

        if _is_periodic:
            if self.at_steps:
                # No period: update at the start of every major step.
                self.declare_step_update(self._discrete_update)
            else:
                # delcare the periodic update event
                self.declare_periodic_update(
                    self._discrete_update,
                    period=dt,
                    offset=dt,
                )
            # The active state's index, after the named outputs, where the
            # guard-driven chart declares its mode output.
            self.declare_output_port(
                lambda _time, state, *_inputs, **_params: (
                    state.discrete_state.active_state_index
                ),
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
            )
        else:
            # T-033: in agnostic (zero-crossing) mode, transitions are
            # documented to fire in *priority order* — the lowest-index
            # transition out of a given source state wins when multiple
            # guards are simultaneously True. The discrete-update path
            # honours this by walking the transition list and breaking
            # at the first True guard. The zero-crossing path declares
            # one event per transition, so without explicit gating they
            # all fire and order is implementation-defined.
            #
            # Fix: each guard's effective value is AND-ed with the
            # negation of every higher-priority guard from the same
            # source state. When two guards become True at the same
            # instant, only the lowest-index one's zero-crossing
            # actually flips False -> True; the others' effective
            # truth stays False because a higher-priority guard is
            # already True, so no event fires.
            #
            # Each event is armed in its source state by the mode test in its
            # guard rather than by `start_mode`/`end_mode`, because its reset
            # map decides the state the chart ends in (see `_settle`).  The
            # "non_negative" level trigger tests the guards on entry: at the
            # start of the simulation and after another block's event changed
            # an input at the same instant.  Once a reset has settled the
            # chart, none of its guards holds, so the level trigger fires only
            # on a crossing otherwise.  A chart whose chain did not settle
            # records it in its state and takes no further transition.
            #
            # wrap the callback generation so that they do not get overwritten
            # in subsequent calls to declare_zero_crossing()
            def _eval_guard(guard_id, inputs, outputs):
                return self._sm.registry.guards[guard_id](**inputs, **outputs)

            def _make_guard_callback(src, t, higher_priority_guard_ids):
                def _guard(_time, state, *inputs, **parameters):
                    # Inputs are in order of port declaration, so they match `self._input_names`
                    inputs = dict(zip(self._input_names, inputs))
                    # get the values of the outputs as they are presently.
                    outputs = self._outputs_of(state)
                    my_truth = _eval_guard(t.guard_id, inputs, outputs)
                    # AND-NOT each higher-priority sibling guard so that
                    # the lowest-index simultaneous truth wins.
                    blocked = False
                    for hg in higher_priority_guard_ids:
                        blocked = npa.logical_or(
                            blocked, _eval_guard(hg, inputs, outputs)
                        )
                    effective = npa.logical_and(
                        my_truth, npa.logical_not(blocked)
                    )
                    effective = npa.logical_and(state.mode == src, effective)
                    effective = npa.logical_and(effective, self._settled(state))
                    # we do this so that when a guard goes False-True,
                    # it creates a zero-crossing that can be localized in time.
                    g = npa.where(effective, 1.0, -1.0)
                    return g

                return _guard

            def _make_reset_callback(k, t):
                def _reset(time, state, *inputs, **p):
                    # Inputs are in order of port declaration, so they match `self._input_names`
                    named_inputs = dict(zip(self._input_names, inputs))
                    # get the values of the outputs as they are presently.
                    outputs = self._outputs_of(state)
                    outputs = self._take_exit(t, named_inputs, outputs)
                    mode, outputs, ring, n, unsettled, chain = self._settle(
                        npa.asarray(t.dst, dtype=npa.asarray(state.mode).dtype),
                        named_inputs,
                        outputs,
                    )
                    record = self._record_unsettled(state, unsettled, ring, n, time)
                    if self.record_coverage:
                        record[COVERAGE_COUNTS] = (
                            state.discrete_state.transition_counts
                            + self._one_hot_exit(k)
                            + chain
                        )
                    state = state.with_discrete_state(
                        value=self.DiscreteStateType(**outputs, **record)
                    )
                    return state.with_mode(mode)

                return _reset

            # T-NEW-sm-smooth-guard: a *smooth* guard residual (``lhs - rhs``
            # for a simple comparison guard) the event-time (saltation) gradient
            # can differentiate, since the boolean trigger guard above has zero
            # gradient.  Used only by the reverse-mode saltation paths, never for
            # triggering.  ``None`` when the guard is not a simple comparison.
            grad_guards = self._sm.registry.grad_guards

            def _make_grad_guard_callback(t):
                gg = (
                    grad_guards[t.guard_id]
                    if 0 <= t.guard_id < len(grad_guards)
                    else None
                )
                if gg is None:
                    return None

                def _grad_guard(_time, state, *inputs, **parameters):
                    inputs = dict(zip(self._input_names, inputs))
                    outputs = self._outputs_of(state)
                    return gg(**inputs, **outputs)

                return _grad_guard

            # declare zero-crossing driven events and mode
            self.declare_default_mode(self._sm.initial_state)
            self.declare_mode_output()
            # T-033: walk transitions in priority order; collect each
            # preceding guard's id so the current callback can AND-NOT
            # against it.
            higher_priority: dict = {}
            for k, (src, t) in enumerate(self._exits):
                preceding = higher_priority.setdefault(src, [])
                guard = _make_guard_callback(src, t, list(preceding))
                self.declare_zero_crossing(
                    guard=guard,
                    reset_map=_make_reset_callback(k, t),
                    direction="non_negative",
                    grad_guard=_make_grad_guard_callback(t),
                )
                preceding.append(t.guard_id)

        if self.record_coverage:
            self.declare_output_port(
                self._transition_counts,
                name=COVERAGE_COUNTS,
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
            )
            self.declare_output_port(
                self._guard_outcomes,
                name=COVERAGE_OUTCOMES,
                prerequisites_of_calc=[DependencyTicket.xd, DependencyTicket.mode]
                + [port.ticket for port in self.input_ports],
                requires_inputs=True,
            )

    @classmethod
    def from_chart(
        cls,
        chart: dict,
        dt=None,
        time_mode: str = None,
        name: str = None,
        at_steps: bool = False,
        **kwargs,
    ):
        """A machine in chart form, from a chart document (``docs/state_charts.md``).

        ``dt`` gives the period of a chart that wakes on its period, or the
        period its triggers are sampled at; without it the chart runs in
        zero-crossing time (``time_mode="agnostic"``), woken by its triggers'
        edges or by its guards, each located in time, or at every major step
        of the run.

        ``at_steps=True`` is for a chart that wakes on a period it does not
        have (a model whose sample time is inherited, with no fixed step):
        a chart with no ``wake``, or ``"wake": "period"``, and no triggers
        wakes at every major step instead (``"wake": "step"``). It needs no
        ``dt``, and a ``dt`` with it is refused. A chart that lists triggers
        or names another wake is unchanged.
        """
        from jaxonomy.dashboard.serialization import model_json

        if at_steps and dt is not None:
            raise BlockInitializationError(
                "at_steps=True and dt are exclusive: the chart wakes at every "
                "major step, or on its period",
                system=None,
            )
        if time_mode is None:
            time_mode = "agnostic" if dt is None else "discrete"
        if at_steps:
            chart = chart_waking_at_steps(chart)
        definition = model_json.StateMachine(
            nodes=[], links=[], chart=json.loads(json.dumps(chart))
        )
        return cls(
            sm_data=None, chart=chart, dt=dt, time_mode=time_mode, name=name,
            definition=definition, **kwargs,
        )

    def _init_chart(self, chart, time_mode):
        """Declare the ports, state and events of a chart-form machine."""
        if self.record_coverage:
            raise BlockInitializationError(
                "Coverage is recorded for a flat machine only, not for one in "
                "chart form",
                system=self,
            )
        try:
            program = (
                chart if isinstance(chart, ChartProgram) else compile_chart(chart, time_mode)
            )
        except ChartError as e:
            raise ChartError(f"StateMachine {self.name!r}: {e}") from None
        self._chart = program
        self._sm = None
        self._exits = []
        self._accelerate_with_jax = False
        self.time_mode = time_mode
        discrete = time_mode == "discrete"

        self._input_names = list(program.inputs)
        for name in self._input_names:
            self.declare_input_port(name)
        self._output_names = list(program.outputs)

        fields = {k: jnp.asarray(v) for k, v in program.initial_fields().items()}
        self._chart_sampled = discrete and program.wake == "trigger"
        if self._chart_sampled:
            fields[TRIGGER_FIELD] = jnp.zeros(len(program.triggers), dtype=bool)
        if not discrete or FAULT_FIELD in fields:
            # the record of a chart that did not settle, or of an event sent
            # beyond the chart's broadcast_depth
            fields["unsettled_time"] = jnp.array(0.0)
            fields["unsettled_loop"] = jnp.full(1, -1, dtype=jnp.int32)
        self.DiscreteStateType = namedtuple("DiscreteStateType", list(fields))
        self.output_port_params = {
            k: {"dtype": fields[k].dtype, "shape": fields[k].shape}
            for k in self._output_names
        }
        self.declare_discrete_state(
            default_value=self.DiscreteStateType(**fields), as_array=False
        )

        def _make_output_callback(o_port_name):
            def _output(time, state, *inputs, **parameters):
                return getattr(state.discrete_state, o_port_name)

            return _output

        for o_port_name in self._output_names:
            self.declare_output_port(
                _make_output_callback(o_port_name),
                name=o_port_name,
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
            )

        if discrete:
            self.declare_periodic_update(
                self._chart_periodic, period=self.dt, offset=0.0
            )
        elif program.wake == "trigger":
            for k, (trigger, _, edge) in enumerate(program.triggers):
                guard, reset = self._chart_trigger_callbacks(k)
                self.declare_zero_crossing(
                    guard=guard,
                    reset_map=reset,
                    direction=_EDGE_DIRECTIONS[edge],
                    name=f"trigger:{trigger}",
                )
        elif program.wake == "step":
            self.declare_step_update(self._chart_periodic)
        else:
            self.declare_zero_crossing(
                guard=self._chart_guard,
                reset_map=self._chart_reset,
                direction="non_negative",
            )

    def _chart_faulted(self, new, time):
        """Record, in the fields ``new`` of an update, an event the chart sent
        beyond its ``broadcast_depth``; the run ends with the error."""
        if FAULT_FIELD not in new:
            return new
        fault, loop, at = new[FAULT_FIELD], new["unsettled_loop"], new["unsettled_time"]
        fresh = npa.logical_and(fault > 0, loop[0] < 0)
        loop = npa.where(fresh, npa.asarray(fault, dtype=loop.dtype), loop)
        if not isinstance(fresh, jax.core.Tracer):
            self._report_unsettled(fresh, loop, None, time)
        new["unsettled_time"] = npa.where(fresh, npa.asarray(time, dtype=at.dtype), at)
        new["unsettled_loop"] = loop
        return new

    def _chart_periodic(self, time, state, *inputs, **params):
        program = self._chart
        fields = state.discrete_state._asdict()
        named = dict(zip(self._input_names, inputs))
        woke, run, kept = None, True, {}
        if self._chart_sampled:
            previous = fields.pop(TRIGGER_FIELD)
            now = npa.array(
                [
                    npa.reshape(npa.asarray(named[port]) > 0, ())
                    for _, port, _ in program.triggers
                ]
            )
            woke, run = {}, npa.asarray(False)
            for k, (trigger, _, edge) in enumerate(program.triggers):
                rose = npa.logical_and(now[k], npa.logical_not(previous[k]))
                fell = npa.logical_and(previous[k], npa.logical_not(now[k]))
                woke[trigger] = {
                    "rising": rose,
                    "falling": fell,
                    "either": npa.logical_or(rose, fell),
                }[edge]
                run = npa.logical_or(run, woke[trigger])
            kept[TRIGGER_FIELD] = now
        new, _ = program.update(fields, named, woke, run, time=time)
        new = self._chart_faulted(new, time)
        return self.DiscreteStateType(**new, **kept)

    def _chart_trigger_callbacks(self, k):
        trigger, port, _ = self._chart.triggers[k]

        def _guard(_time, state, *inputs, **parameters):
            value = dict(zip(self._input_names, inputs))[port]
            return npa.where(npa.reshape(npa.asarray(value) > 0, ()), 1.0, -1.0)

        def _reset(time, state, *inputs, **parameters):
            named = dict(zip(self._input_names, inputs))
            new, _ = self._chart.update(
                state.discrete_state._asdict(), named, {trigger: True}, time=time
            )
            new = self._chart_faulted(new, time)
            return state.with_discrete_state(value=self.DiscreteStateType(**new))

        return _guard, _reset

    def _chart_guard(self, time, state, *inputs, **parameters):
        named = dict(zip(self._input_names, inputs))
        fire = self._chart.can_fire(state.discrete_state._asdict(), named, time=time)
        fire = npa.logical_and(fire, self._settled(state))
        return npa.where(fire, 1.0, -1.0)

    def _chart_reset(self, time, state, *inputs, **parameters):
        named = dict(zip(self._input_names, inputs))
        xd = state.discrete_state
        new, _ = self._chart.update(xd._asdict(), named, time=time)
        unsettled = self._chart.can_fire(new, named, time=time)
        if not isinstance(unsettled, jax.core.Tracer):
            self._report_unsettled(unsettled, None, None, time)
        new["unsettled_time"] = npa.where(
            unsettled, npa.asarray(time, dtype=xd.unsettled_time.dtype), xd.unsettled_time
        )
        new["unsettled_loop"] = npa.where(
            unsettled, npa.zeros_like(xd.unsettled_loop), xd.unsettled_loop
        )
        new = self._chart_faulted(new, time)
        return state.with_discrete_state(value=self.DiscreteStateType(**new))

    def _create_discrete_state_type(self, include_state_idx=True):
        if include_state_idx:
            # unique identifier for the state machine state variable.
            # State names must not use a leading underscore due to namedtuple requirements.
            st_name = "active_state_index"

            if st_name in self._input_names or st_name in self._output_names:
                msg = f"StateMachine {self.name} has port with same name as state {st_name}, this is not allowed."
                raise StaticError(message=msg, system=self)

            self._st_name = st_name

            attribs = [st_name] + self._output_names
        else:
            clash = [
                n for n in UNSETTLED_FIELDS
                if n in self._input_names or n in self._output_names
            ]
            if clash:
                msg = f"StateMachine {self.name} has port with same name as state {clash[0]}, this is not allowed."
                raise StaticError(message=msg, system=self)
            attribs = self._output_names + list(UNSETTLED_FIELDS)
        if self.record_coverage:
            clash = [
                n for n in (COVERAGE_COUNTS, COVERAGE_OUTCOMES)
                if n in self._input_names or n in self._output_names
            ]
            if clash:
                msg = (
                    f"StateMachine {self.name} has a port named {clash[0]!r}, "
                    "the name of a coverage output; rename the port or build "
                    "the chart without record_coverage."
                )
                raise StaticError(message=msg, system=self)
            attribs = attribs + [COVERAGE_COUNTS]
        # declare the discrete_state as a namedtuple
        self.DiscreteStateType = namedtuple("DiscreteStateType", attribs)

    def _create_initial_discrete_state(self, include_state_idx=True):
        # execute the entry point actions
        # Inputs at initialization are undefined, so we populate them with `None`.
        # This aligns with the Jaxonomy execution model; attempts to use undefined inputs will fail out downstream.
        inputs = {n: None for n in self._input_names}
        outputs = {n: None for n in self._output_names}

        try:
            initial_outputs = self._exec_actions(
                self._sm.initial_actions, inputs, outputs
            )
        except (TypeError, ValueError) as exc:
            raise self._initial_action_error(inputs, outputs) from exc

        # check if any initial_outputs is NaN
        for k, v in initial_outputs.items():
            if np.any(np.isnan(v)):
                msg = (
                    "StateMachine has NaN values in the initial outputs. "
                    "Inputs can't be used in initial actions."
                )
                raise BlockInitializationError(message=msg, system=self)

        # enforce that all outputs have been initialized
        initialized_output_names = set(initial_outputs.keys())
        all_output_names = set(self._output_names)
        uninitialized_output_names = all_output_names.difference(
            initialized_output_names
        )
        if uninitialized_output_names:
            msg = f"StateMachine does not initialize the following output values in the entry point actions: {uninitialized_output_names}"
            raise BlockInitializationError(message=msg, system=self)

        # get and save the output dtype,shape for use in creating the jax.pure_callback
        self.output_port_params = {
            o_port_name: {"dtype": jnp.array(val).dtype, "shape": jnp.array(val).shape}
            for o_port_name, val in initial_outputs.items()
        }

        coverage = {}
        if self.record_coverage:
            coverage[COVERAGE_COUNTS] = jnp.zeros(len(self._exits), dtype=jnp.int32)

        # prepare the initial state
        if include_state_idx:
            return self.DiscreteStateType(
                active_state_index=self._sm.initial_state,
                **initial_outputs,
                **coverage,
            )

        return self.DiscreteStateType(
            **initial_outputs,
            unsettled_time=jnp.array(0.0),
            unsettled_loop=jnp.full(len(self._sm.states) + 1, -1, dtype=jnp.int32),
            **coverage,
        )

    def _initial_action_error(self, inputs, outputs):
        """The error for an initial entry action that cannot run when the
        chart is built, naming the chart, its initial state, the action and
        the inputs it reads."""
        import ast

        state = self._sm.states[self._sm.initial_state].name
        failing = None
        for action_id in self._sm.initial_actions:
            if action_id == -1:
                continue
            try:
                self._exec_actions([action_id], inputs, outputs)
            except (TypeError, ValueError):
                failing = action_id
                break
        source = None if failing is None else self._sm.registry.action_source(failing)
        read = []
        if source is not None:
            try:
                names = {
                    n.id for n in ast.walk(ast.parse(source.strip().rstrip(";")))
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
                read = [n for n in self._input_names if n in names]
            except SyntaxError:
                pass
        action = f"the entry action {source!r}" if source else "an entry action"
        what = (
            "input " + ", ".join(repr(n) for n in read) if read
            else "an input (" + ", ".join(repr(n) for n in self._input_names) + ")"
        )
        msg = (
            f"StateMachine {self.name!r}: {action} of its initial state "
            f"{state!r} reads {what}, which has no value when the chart is "
            "built: the initial state's entry actions run before any input "
            "arrives. Give the variable a constant there, and take the input "
            "in a transition's action or a state's 'during' action."
        )
        return BlockInitializationError(message=msg, system=self)

    def _outputs_of(self, state):
        """The chart's outputs held in ``state`` (its discrete state also
        carries the record of a chain that did not settle)."""
        return {k: getattr(state.discrete_state, k) for k in self._output_names}

    def _settled(self, state):
        """False once a chain of transitions did not settle (zero-crossing)."""
        return state.discrete_state.unsettled_loop[0] < 0

    def _record_unsettled(self, state, unsettled, ring, n, time):
        """The fields of ``UNSETTLED_FIELDS`` after a chain that started at
        ``time``: unchanged if it settled, else the time and the states it
        last entered.  On concrete values (no tracing) it raises at once."""
        if not isinstance(unsettled, jax.core.Tracer):
            self._report_unsettled(unsettled, ring, n, time)
        xd = state.discrete_state
        return {
            "unsettled_time": npa.where(
                unsettled,
                npa.asarray(time, dtype=xd.unsettled_time.dtype),
                xd.unsettled_time,
            ),
            "unsettled_loop": npa.where(
                unsettled,
                npa.asarray(ring, dtype=xd.unsettled_loop.dtype),
                xd.unsettled_loop,
            ),
        }

    def _filter_locals(self, local_env):
        # remove any bindings from locals that are not outputs.
        filtered_locals = {}
        for key, value in local_env.items():
            if key in self._output_names:
                filtered_locals[key] = value
        return filtered_locals

    def _exec_actions(self, action_ids, inputs, outputs):
        # execute actions, in context with inputs values, when done
        # all actions, filter out any variable bindings that do
        # not correspond to outputs, then repack as dict of jnp.arrays
        updated_outputs = {}
        for action_id in action_ids:
            if action_id == -1:  # padded actions are -1
                continue
            input_args = [inputs[k] for k in self._input_names]
            output_args = [outputs[k] for k in self._output_names]
            output = self._sm.registry.actions[action_id](*input_args, *output_args)
            updated_outputs.update(output)

        updated_outputs = self._filter_locals(updated_outputs)
        updated_outputs = {
            k: self._written(k, jnp.array(v), outputs.get(k))
            for k, v in updated_outputs.items()
        }
        return updated_outputs

    def _written(self, name, value, before):
        """``value`` in the type of the output it replaces (``before``; ``None``
        while the entry actions give the outputs their types). An integer or a
        boolean written to a float output is widened, as Modelica widens an
        Integer assigned to a Real; a write that would narrow the output's
        type is refused, since the chart's outputs keep one type."""
        if before is None:
            return value
        value, target = npa.asarray(value), npa.asarray(before).dtype
        if value.dtype == target:
            return value
        if not np.can_cast(value.dtype, target, casting="same_kind"):
            raise TypeError(
                f"StateMachine {self.name!r}: an action writes output {name!r} as "
                f"{value.dtype}, but its entry action made it {target}, and the "
                f"output keeps one type. Write a {target} value there, or start "
                f"{name!r} as {value.dtype} in the entry action."
            )
        return value.astype(target)

    def _exec_actions_jax(self, action_ids, inputs, outputs):
        """Execute actions in a JAX-compatible way."""

        # A switch's branches return one structure, and each action assigns only
        # the outputs it writes: each branch returns every output, the ones its
        # action does not write unchanged (Stateflow's data semantics: data an
        # action does not write keeps its value), and which of them its action
        # wrote (each write in its output's type, `_written`), so an exit's
        # actions, each computed from the outputs before it, keep the last
        # write of each.
        keys = list(outputs)

        def _whole(action):
            def run(*args):
                written = action(*args)
                values = {
                    k: self._written(k, written[k], outputs[k]) if k in written else outputs[k]
                    for k in keys
                }
                return values, {k: npa.asarray(k in written) for k in keys}

            return run

        branches = [_whole(a) for a in self._sm.registry.actions]
        none_written = {k: npa.asarray(False) for k in keys}

        def _exec_action(action_id):
            input_args = [inputs[k] for k in self._input_names]
            output_args = [outputs[k] for k in self._output_names]
            return npa.cond(
                action_id == -1,  # padded actions are -1
                lambda: ({k: v for k, v in outputs.items()}, none_written),
                lambda: npa.switch(action_id, branches, *input_args, *output_args),
            )

        # TODO: npa.vmap (implement numpy version)
        action_outputs = jax.vmap(_exec_action)(action_ids)

        def _accumulate_outputs(carry, step):
            values, wrote = step
            carry = {k: npa.where(wrote[k], values[k], carry[k]) for k in carry}
            return carry, carry

        init = {**outputs}
        updated_outputs, _ = npa.scan(_accumulate_outputs, init, action_outputs)

        updated_outputs = self._filter_locals(updated_outputs)

        return updated_outputs

    def _take_exit(self, t, inputs, outputs):
        """Outputs after the actions of transition ``t``."""
        if self._accelerate_with_jax:
            updated = self._exec_actions_jax(t.action_ids, inputs, outputs)
        else:
            updated = self._exec_actions(t.action_ids, inputs, outputs)
        # Actions only assign a subset of the outputs; carry the untouched
        # ones over (mirrors the merge in the discrete-update callbacks).
        return {
            k: updated[k] if k in updated else outputs[k] for k in self._output_names
        }

    def _exit_index(self, mode, inputs, outputs):
        """Index in ``self._exits`` of the transition the chart takes from
        state ``mode`` (its first exit whose guard holds), or
        ``len(self._exits)`` when none does."""
        taken = []
        held = {}  # source state -> whether a higher-priority guard holds
        for src, t in self._exits:
            g = npa.reshape(
                npa.asarray(
                    self._sm.registry.guards[t.guard_id](**inputs, **outputs),
                    dtype=bool,
                ),
                (),
            )
            before = held.get(src, False)
            taken.append(
                npa.logical_and(
                    mode == src, npa.logical_and(g, npa.logical_not(before))
                )
            )
            held[src] = npa.logical_or(before, g)
        return npa.argmax(npa.array(taken + [True]))

    def _settle(self, mode, inputs, outputs):
        """Take the transitions whose guards hold on entry, from state ``mode``.

        Stateflow tests a state's exits when the state is entered, so a guard
        that already holds fires in the same instant.  At most
        ``MAX_TRANSITIONS_PER_INSTANT - 1`` follow the transition that entered
        ``mode``; the inputs are held.  The chain is a `while_loop` that stops
        once settled, or a `fori_loop` over the whole limit when the program
        may be reverse-differentiated (the flag event handling uses for the
        same question), so the reset map stays vmap-safe and differentiable.

        Returns:
            The state reached, its outputs, the last states entered (a ring
            indexed by entry count), the number of transitions taken, whether
            a guard of the state reached still holds, and how many times each
            exit was taken in the chain (in the order of ``self._exits``).
        """
        names = self._output_names
        n_exits = len(self._exits)
        limit = MAX_TRANSITIONS_PER_INSTANT
        # Enough of the recent states to hold one turn of any loop.
        ring_size = len(self._sm.states) + 1

        def _make_branch(t):
            def _branch(mode, outs):
                outs = self._take_exit(t, inputs, dict(zip(names, outs)))
                return (
                    npa.asarray(t.dst, dtype=mode.dtype),
                    tuple(outs[k] for k in names),
                )

            return _branch

        branches = [_make_branch(t) for _, t in self._exits]
        branches.append(lambda mode, outs: (mode, outs))  # no guard holds

        def _step(carry):
            mode, outs, ring, n, k, counts = carry
            mode, outs = npa.switch(k, branches, mode, outs)
            fired = k < n_exits
            slot = npa.arange(ring_size) == n % ring_size
            ring = npa.where(npa.logical_and(fired, slot), mode, ring)
            n = n + npa.where(fired, 1, 0)
            counts = counts + self._one_hot_exit(k)
            k = self._exit_index(mode, inputs, dict(zip(names, outs)))
            return mode, outs, ring, n, k, counts

        carry = (
            mode,
            tuple(outputs[k] for k in names),
            npa.where(npa.arange(ring_size) == 0, mode, -1),
            npa.asarray(1, dtype=npa.int32),
            self._exit_index(mode, inputs, outputs),
            npa.zeros(n_exits, dtype=npa.int32),
        )
        if _event._SEVER_DISCRETE_COTANGENTS[0]:
            carry = npa.fori_loop(1, limit, lambda _, c: _step(c), carry)
        else:
            carry = npa.while_loop(
                lambda c: npa.logical_and(c[4] < n_exits, c[3] < limit), _step, carry
            )
        mode, outs, ring, n, k, counts = carry
        return mode, dict(zip(names, outs)), ring, n, k < n_exits, counts

    def _one_hot_exit(self, k):
        """Counts of one take of exit ``k`` (none when ``k`` is
        ``len(self._exits)``, the index of no exit)."""
        return npa.where(npa.arange(len(self._exits)) == k, 1, 0).astype(npa.int32)

    def _raise_recorded(self, unsettled_time, unsettled_loop):
        """Raise for the record a run left in this chart's state, if any.

        Host side after the run; under an outer jit or vmap, where the record
        is traced, through ``jax.debug.callback`` outside the compiled kernel.
        """
        unsettled = unsettled_loop[..., 0] >= 0
        # A chain that did not settle took every transition it was allowed.
        n = MAX_TRANSITIONS_PER_INSTANT
        if isinstance(unsettled_loop, jax.core.Tracer):
            jax.debug.callback(
                self._report_unsettled, unsettled, unsettled_loop, n, unsettled_time
            )
        else:
            self._report_unsettled(unsettled, unsettled_loop, n, unsettled_time)

    def _report_unsettled(self, unsettled, ring, n, time):
        """Raise the error for a chain of transitions that does not settle.

        Runs on the host. Under vmap the arguments may carry a batch axis;
        the first offending member is reported.
        """
        flags = np.atleast_1d(np.asarray(unsettled))
        if not flags.any():
            return
        i = int(np.argmax(flags))
        if self._chart is not None:
            times = np.atleast_1d(np.asarray(time, dtype=float)).reshape(-1)
            t = times[i] if times.size == flags.size else times[0]
            codes = (
                np.zeros(flags.size, dtype=int) if ring is None
                else np.asarray(ring).reshape(flags.size, -1)[:, 0]
            )
            if codes[i] > 0:
                depth = self._chart.broadcast_depth
                raise BlockRuntimeError(
                    f"StateMachine {self.name!r} sent a broadcast event at "
                    f"t={t:g} from within the handling of {depth} others, and "
                    f"broadcast_depth is {depth}. Break the chain of sends, or "
                    "state a larger broadcast_depth.",
                    system=self,
                )
            raise BlockRuntimeError(
                f"StateMachine {self.name!r} made {self._chart.passes} passes at "
                f"t={t:g} and a transition can still be taken, so the chart "
                "never settles. Make one guard of the loop false after its "
                "transition, or state a larger transitions_per_update.",
                system=self,
            )

        def _member(x):
            x = np.atleast_1d(np.asarray(x))
            return x.reshape(flags.size, -1)[i] if x.size % flags.size == 0 else x

        ring, n, t = _member(ring), int(_member(n)[0]), float(_member(time)[0])
        size = ring.size
        entered = [int(ring[(j - 1) % size]) for j in range(max(1, n - size + 1), n + 1)]

        def _names(states):
            return " -> ".join(
                repr(self._sm.states[s].name)
                if self._sm.states[s].name is not None
                else f"state {s}"
                for s in states
            )

        # The loop runs from the previous entry of the last state entered.
        last = entered[-1]
        earlier = [j for j in range(len(entered) - 1) if entered[j] == last]
        if earlier:
            where = f"its guards hold all around the loop {_names(entered[earlier[-1]:])}"
        else:
            where = f"it last passed through {_names(entered)}"
        raise BlockRuntimeError(
            f"StateMachine {self.name!r} took {MAX_TRANSITIONS_PER_INSTANT} "
            f"transitions at t={t:g} and an exit guard of {_names([last])} still "
            f"holds: {where}, so the chart never settles. Make one guard of the "
            "loop false after its transition, for example with an action that "
            "changes an output the guard reads.",
            system=self,
        )

    def _numpy_callback(self, present_state_index, inputs, outputs):
        """
        The concept here is to evaluate all possible exit transitions from
        the active state, and then just return the updated (state,output values)
        for the successful transition. In the case no transitions are successful,
        we just return the present state and presen_outputs. Since we have ordered
        the possible transitions in order of priority, executing the lowest index
        successful trasition is 'correct' behavior.

        jax-compatible version of this function is `_jax_callback`.
        """
        # get the active state index, and the possible exit transitions
        present_state_index = int(present_state_index)
        actv_trns = self._sm.states[present_state_index].transitions

        # evaluate the guard for each possible exit transition.
        evaluated_guards = [
            self._sm.registry.guards[transition.guard_id](**inputs, **outputs)
            for transition in actv_trns
        ]

        if np.any(evaluated_guards):
            taken = evaluated_guards.index(True)
            actv_trn = actv_trns[taken]
            new_state = actv_trn.dst
            updated_outputs = self._exec_actions(actv_trn.action_ids, inputs, outputs)
            new_outputs = []
            for k in self._output_names:
                output = updated_outputs[k] if k in updated_outputs else outputs[k]
                new_outputs.append(np.array(output))
            taken = self._exit_offsets[present_state_index] + taken
            retval = [np.array(new_state), new_outputs, np.array(taken, np.int32)]
        else:
            outputs = [np.array(outputs[k]) for k in self._output_names]
            retval = [
                np.array(present_state_index),
                outputs,
                np.array(len(self._exits), np.int32),
            ]

        return retval

    def _jax_callback(self, present_state_index, inputs, outputs):
        """
        The concept here is to evaluate all possible exit transitions from
        the active state, and then just return the updated (state,output values)
        for the successful transition. In the case no transitions are successful,
        we just return the present state and present_outputs. Since we have ordered
        the possible transitions in order of priority, executing the lowest index
        successful trasition is 'correct' behavior.
        """

        active_guards = _choose(present_state_index, self._guards)

        input_args = [inputs[k] for k in self._input_names]
        output_args = [outputs[k] for k in self._output_names]
        # evaluate the guard for each possible exit transition.
        evaluated_guards = npa.array(
            [
                npa.switch(
                    guard_id,
                    self._sm.registry.guards,
                    *input_args,
                    *output_args,
                )
                for guard_id in active_guards
            ]
        )

        def on_true():
            # Find the first active transition where the guard is True
            active_dst = _choose(present_state_index, self._dst)
            active_actions = _choose(present_state_index, self._actions)

            no_exit = npa.asarray(len(self._exits), dtype=npa.int32)
            if np.size(evaluated_guards) == 0:
                # no guards are True, so we return the present state and outputs
                # note that adding jnp.size(evaluated_guards) > 0 to the npa.cond
                # still evaluates the true branch, so we need to check the size
                # here.
                new_outputs = [jnp.array(outputs[k]) for k in self._output_names]
                return npa.array(present_state_index), new_outputs, no_exit

            idx = npa.argmax(
                evaluated_guards
            )  # TODO: check that it returns the first index (lowest priority)

            new_state = _choose(idx, active_dst)
            action_ids = _choose(idx, active_actions)

            updated_outputs = self._exec_actions_jax(action_ids, inputs, outputs)
            new_outputs = []
            for k in self._output_names:
                output = updated_outputs[k] if k in updated_outputs else outputs[k]
                new_outputs.append(npa.array(output))
            offsets = npa.array(
                [self._exit_offsets.get(st, 0) for st in self._sm.states],
                dtype=npa.int32,
            )
            taken = _choose(present_state_index, offsets).squeeze() + idx
            return new_state.squeeze(), new_outputs, npa.asarray(taken, dtype=npa.int32)

        def on_false():
            new_outputs = [jnp.array(outputs[k]) for k in self._output_names]
            return (
                npa.array(present_state_index),
                new_outputs,
                npa.asarray(len(self._exits), dtype=npa.int32),
            )

        return npa.cond(
            npa.any(evaluated_guards),
            on_true,
            on_false,
        )

    def _discrete_update(self, _time, state: LeafState, *inputs, **params):
        # persent state index
        actv_state = state.discrete_state.active_state_index

        # Inputs are in order of port declaration, so they match `self._input_names`
        inputs = dict(zip(self._input_names, inputs))

        # get the values of the outputs as they are presently.
        outputs = self._outputs_of(state)

        if self._accelerate_with_jax:
            new_state, new_outputs, taken = self._jax_callback(
                actv_state, inputs, outputs
            )
        else:
            # build jax.pure_callback result_shape_dtypes
            # its a nested list like: [actv_st, [outp0, ... outpN], taken exit]
            result_shape_dtypes = [jax.ShapeDtypeStruct((), jnp.int64)]  # actv_state
            result_shape_dtypes_outps = []
            for var in self._output_names:
                port = self.output_port_params[var]
                result_shape_dtypes_outps.append(
                    jax.ShapeDtypeStruct(port["shape"], np.dtype(port["dtype"]))
                )
            result_shape_dtypes.append(result_shape_dtypes_outps)
            result_shape_dtypes.append(jax.ShapeDtypeStruct((), np.int32))

            if npa.active_backend == "numpy":
                new_state, new_outputs, taken = self._numpy_callback(
                    actv_state,
                    inputs,
                    outputs,
                )
            else:
                # TODO: implement jax.custom_jvp to raise useful error when trying
                # to differentiate when accelerate_with_jax is False
                # Guards and actions run on one member's concrete values, so
                # a vmapped batch calls them member by member.
                new_state, new_outputs, taken = jax.pure_callback(
                    self._numpy_callback,
                    result_shape_dtypes,
                    actv_state,
                    inputs,
                    outputs,
                    vmap_method="sequential",
                )

        outputs_dict = {k: v for k, v in zip(self._output_names, new_outputs)}
        if self.record_coverage:
            outputs_dict[COVERAGE_COUNTS] = (
                state.discrete_state.transition_counts + self._one_hot_exit(taken)
            )

        return self.DiscreteStateType(
            active_state_index=new_state,
            **outputs_dict,
        )

    def _transition_counts(self, _time, state, *_inputs, **_params):
        return state.discrete_state.transition_counts

    def _guard_outcomes(self, _time, state, *inputs, **_params):
        if self.time_mode == "discrete":
            active = state.discrete_state.active_state_index
        else:
            active = state.mode
        inputs = dict(zip(self._input_names, inputs))
        outputs = self._outputs_of(state)
        traced_guards = self.time_mode == "agnostic" or self._accelerate_with_jax
        if traced_guards or npa.active_backend == "numpy":
            return self._outcomes_of(npa, active, inputs, outputs)
        # Guards compiled for the discrete path without accelerate_with_jax
        # run on concrete values only, as in `_discrete_update`.
        return jax.pure_callback(
            lambda *args: self._outcomes_of(np, *args),
            jax.ShapeDtypeStruct((len(self._exits),), np.int32),
            active,
            inputs,
            outputs,
            vmap_method="sequential",
        )

    def _outcomes_of(self, xp, active, inputs, outputs):
        """Each exit guard on ``inputs`` and ``outputs``: 1 true, 0 false,
        -1 when its source state is not ``active``."""
        outcomes = [
            xp.where(
                active == src,
                xp.where(
                    xp.reshape(
                        xp.asarray(
                            self._sm.registry.guards[t.guard_id](**inputs, **outputs),
                            dtype=bool,
                        ),
                        (),
                    ),
                    1,
                    0,
                ),
                -1,
            )
            for src, t in self._exits
        ]
        return xp.asarray(xp.array(outcomes), dtype=np.int32)

    @property
    def state_names(self) -> list:
        """The chart's state names, in state index order."""
        if self._chart is not None:
            return self._chart.state_names
        return [
            st.name if st.name is not None else f"state {idx}"
            for idx, st in self._sm.states.items()
        ]

    def check_structure(self) -> "ChartStructure":
        """The chart's states no run can reach from its initial state, and
        those it can never leave once in them (no exit to another state),
        by name. Read from the compiled chart, whether it was built or
        loaded; a transition whose guard is the constant false is no exit."""
        self._flat_only("check_structure")
        names = dict(zip(self._sm.states, self.state_names))
        exits = {
            idx: {
                t.dst for t in st.transitions
                if t.dst is not None and t.dst != idx and t.guard_id != ALWAYS_FALSE_GUARD_ID
            }
            for idx, st in self._sm.states.items()
        }
        seen, todo = {self._sm.initial_state}, [self._sm.initial_state]
        while todo:
            for nxt in exits.get(todo.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return ChartStructure(
            unreachable=tuple(names[i] for i in self._sm.states if i not in seen),
            dead_ends=tuple(names[i] for i in self._sm.states if not exits[i]),
        )

    def _flat_only(self, what: str) -> None:
        if self._chart is not None:
            raise ValueError(
                f"StateMachine {self.name!r} is in chart form; {what} reads a "
                "flat machine's transition table."
            )

    @property
    def initial_state_name(self) -> str:
        self._flat_only("initial_state_name")
        return dict(zip(self._sm.states, self.state_names))[self._sm.initial_state]

    @property
    def exit_transitions(self) -> list:
        """Every exit transition as a :class:`ChartTransition`, in priority
        order within each source state: the order of the coverage signals."""
        self._flat_only("exit_transitions")
        names = dict(zip(self._sm.states, self.state_names))
        guards = {}
        if self.definition is not None:
            links = {str(link.uuid): link for link in self.definition.links}
            for idx, node in enumerate(self.definition.nodes):
                for k, uuid in enumerate(node.exit_priority_list or []):
                    guards[(idx, k)] = links[str(uuid)].guard
        table, pairs, position = [], {}, {}
        for src, t in self._exits:
            k = position.get(src, 0)
            position[src] = k + 1
            source, dest = names[src], names[t.dst]
            pairs[(source, dest)] = pairs.get((source, dest), 0) + 1
            label = f"{source} -> {dest}"
            if pairs[(source, dest)] > 1:
                label += f" ({pairs[(source, dest)]})"
            if t.guard_id == ALWAYS_TRUE_GUARD_ID:
                guard = None
            else:
                guard = guards.get((src, k), f"guard {t.guard_id}")
            table.append(ChartTransition(label, source, dest, guard))
        return table

    def coverage_signals(self) -> dict:
        """The two signals :func:`jaxonomy.diagnostics.chart_coverage` reads,
        keyed as it looks them up, to merge into ``recorded_signals``."""
        if not self.record_coverage:
            raise ValueError(
                f"StateMachine {self.name!r} records no coverage: build it with "
                "record_coverage=True (StateMachineBuilder.build or StateMachine)."
            )
        path = self.name_path_str
        return {
            f"{path}.{COVERAGE_COUNTS}": self.get_output_port(COVERAGE_COUNTS),
            f"{path}.{COVERAGE_OUTCOMES}": self.get_output_port(COVERAGE_OUTCOMES),
        }
