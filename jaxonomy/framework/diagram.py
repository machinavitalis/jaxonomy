# SPDX-License-Identifier: MIT

"""Composite block-diagram representation of a dynamical system.

A Diagram is a collection of Systems connected together to form a larger hybrid
dynamical system. Diagrams can be nested to any depth, creating a tree-structured
block diagram.

As with the LeafSystem, the Diagram comprises a a collection of pure functions that
can be evaluated given a corresponding Context object containing the composite
states, parameters, etc.
"""

from __future__ import annotations
import contextvars
import copy
import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    Set,
    Tuple,
    Hashable,
    Iterator,
)
from collections import OrderedDict

import numpy as np

from ..logging import logger
from .event import DiagramEventCollection, FlatEventCollection
from .error import InputNotConnectedError, LoopItem, StaticError
from .system_base import SystemBase, UpstreamEvalError, next_system_id
from .leaf_system import _check_values_compatible, LeafSystem
from .context_factory import DiagramContextFactory
from .dependency_graph import DependencyTicket, DiagramDependencyGraphFactory
from .parameter import Parameter
from .pprint import pprint_fancy

if TYPE_CHECKING:
    from .error import ErrorCollector
    from .port import (
        PortBase,
        InputPortLocator,
        OutputPortLocator,
        DirectedPortLocator,
    )

__all__ = [
    "AlgebraicLoopError",
    "Diagram",
    "ImplicitLoopSolve",
    "LoopFix",
]

if TYPE_CHECKING:
    from .cache import SystemCallback
    from .port import InputPortLocator, OutputPortLocator
    from .state import LeafState
    from .context import DiagramContext
    from ..backend.typing import Array


def _diagram_rewrite_child_refs(
    diagram: "Diagram", old_child: SystemBase, new_child: SystemBase
) -> None:
    """Swap ``old_child`` for ``new_child`` in all port locator maps."""

    def swap(loc: Tuple[SystemBase, int]) -> Tuple[SystemBase, int]:
        sys_, idx = loc
        return (new_child, idx) if sys_ is old_child else loc

    diagram.connection_map = {
        swap(inp): swap(outp) for inp, outp in diagram.connection_map.items()
    }
    diagram._input_port_map = {
        swap(k): v for k, v in diagram._input_port_map.items()
    }
    diagram._output_port_map = {
        swap(k): v for k, v in diagram._output_port_map.items()
    }
    diagram._inv_output_port_map = {
        k: swap(v) for k, v in diagram._inv_output_port_map.items()
    }


def _diagram_refresh_exported_outputs_for_child(
    diagram: "Diagram", child: SystemBase
) -> None:
    """Re-bind diagram-level output callbacks to ports on ``child``."""
    for loc, d_port_idx in diagram._output_port_map.items():
        sys_, sub_idx = loc
        if sys_ is not child:
            continue
        src = child.output_ports[sub_idx]
        diagram.configure_output_port(
            d_port_idx,
            src.eval,
            prerequisites_of_calc=[src.ticket],
        )


# The values torn inputs take while their loop is solved:
# {(diagram, input locator): value}, or None outside a solve.
_TEAR_VALUES: contextvars.ContextVar = contextvars.ContextVar("implicit_loop_tears", default=None)


def _diagram_rebuild_leaf_systems(d: "Diagram") -> None:
    """Rebuild ``leaf_systems`` like :meth:`Diagram.__post_init__`."""
    d.leaf_systems = []
    for sys in d.nodes:
        if isinstance(sys, Diagram):
            _diagram_rebuild_leaf_systems(sys)
            d.leaf_systems.extend(sys.leaf_systems or [])
            sys.leaf_systems = None
        else:
            d.leaf_systems.append(sys)


@dataclasses.dataclass(frozen=True)
class ImplicitLoopSolve:
    """Solve the algebraic loops a diagram closes, at every evaluation.

    Passed as ``DiagramBuilder.build(implicit_loops=ImplicitLoopSolve())``,
    or set as ``diagram.implicit_loops`` on a built or loaded diagram before
    its context is created. Each loop is torn at one input port (the first input port of the loop
    :class:`AlgebraicLoopError` reports); at every evaluation the value
    ``z`` arriving there solves ``z = f(z)``, ``f`` the rest of the loop, by
    Newton's method from ``z = 0``, until ``max |f(z) - z| <= tolerance *
    max(1, max |z|)``. A loop that does not converge in ``max_iterations``
    gives NaN, which the run reports as a non-finite value. Gradients flow
    through the solution by the implicit function theorem
    (``jax.lax.custom_root``), not through the iterations. JAX backend only.

    Attributes:
        tolerance: The residual the solve stops at.
        max_iterations: Newton steps at most per evaluation.
    """

    tolerance: float = 1e-10
    max_iterations: int = 50


@dataclasses.dataclass(frozen=True)
class LoopFix:
    """A way out of an algebraic loop; see :attr:`AlgebraicLoopError.fixes`.

    Attributes:
        rank: 1 for the fix to try first.
        kind: ``"implicit"``, ``"restructure"`` or ``"delay"``.
        text: The fix in words, as the error's message gives it.
        ports: For ``"implicit"`` and ``"delay"``, the input port where the
            loop is torn or the delay goes; for ``"restructure"``, the
            ``(input, output)`` port pairs of each direct feedthrough on the
            loop, any one of which removed breaks it.
        changes_answer: Whether the fix changes what the model computes.
    """

    rank: int
    kind: str
    text: str
    ports: tuple
    changes_answer: bool


def _port_str(loc) -> str:
    return f"{loc[0].name_path_str}.{loc[1]}[{loc[2]}]"


def _loop_item(loc) -> LoopItem:
    return LoopItem(
        name_path=loc[0].name_path, ui_id_path=loc[0].ui_id_path,
        port_direction=loc[1], port_index=loc[2],
    )


def _tear_of(cycle):
    """The input port a cycle is torn at: its first input port."""
    return next(loc for loc in cycle if loc[1] == "in")


def _loop_fixes(cycle) -> list:
    """The ranked ways out of one loop."""
    tear = _tear_of(cycle)
    feed = [
        (a, b) for a, b in zip(cycle, cycle[1:])
        if a[1] == "in" and b[1] == "out" and a[0] is b[0]
    ]
    names = ", ".join(f"{_port_str(a)} -> {_port_str(b)}" for a, b in feed)
    return [
        LoopFix(
            rank=1, kind="implicit", changes_answer=False, ports=(_loop_item(tear),),
            text=(
                "solve the loop implicitly: build the diagram with DiagramBuilder.build("
                "implicit_loops=ImplicitLoopSolve(tolerance=...)), which solves it by Newton's "
                f"method at {_port_str(tear)} at every evaluation; the answer is unchanged "
                "within that tolerance"
            ),
        ),
        LoopFix(
            rank=2, kind="restructure", changes_answer=False,
            ports=tuple((_loop_item(a), _loop_item(b)) for a, b in feed),
            text=(
                f"restructure: remove one of the loop's direct feedthroughs ({names}), "
                "for instance by solving the loop's algebra by hand"
            ),
        ),
        LoopFix(
            rank=3, kind="delay", changes_answer=True, ports=(_loop_item(tear),),
            text=(
                f"add a delay or a state at {_port_str(tear)} (a UnitDelay, a filter): this "
                "breaks the loop but changes the answer, since that port then sees its "
                "signal late"
            ),
        ),
    ]


class AlgebraicLoopError(StaticError):
    """An algebraic loop: a cycle of direct feedthrough with no state on it.

    ``loop`` lists the ports of one cycle in order, from its canonical port
    (the smallest by block name path, direction and index) back to that
    port, and ``loops`` holds one such cycle for every independent loop of
    the diagram (every strongly connected component of the feedthrough graph).
    ``fixes`` ranks the ways out of the first loop (:class:`LoopFix`), best
    first, and ``loop_fixes`` those of each loop; the message lists them.
    """

    def __init__(
        self,
        name: str,
        loop: list[DirectedPortLocator],
        loops: list[list[DirectedPortLocator]] = None,
    ):
        # Each loop is a list of ports that form a cycle. From there, we can
        # recover system, direction and index as port[0], port[1], port[2].
        loops = [loop] if loops is None else loops

        def _str(cycle):
            return " \u2192 ".join(
                f"{port[0].name_path_str}.{port[1]}[{port[2]}]" for port in cycle
            )

        if len(loops) == 1:
            message = f"Algebraic loop detected in {name}: {_str(loops[0])}"
        else:
            message = f"Algebraic loop detected in {name}: {len(loops)} algebraic loops: " + "; ".join(
                f"({i}) {_str(c)}" for i, c in enumerate(loops, 1)
            )
        loop_fixes = [_loop_fixes(c) for c in loops]
        for i, fixes in enumerate(loop_fixes, 1):
            which = "" if len(loops) == 1 else f" of loop ({i})"
            message += f". Fixes{which}, best first: " + "; ".join(
                f"{f.rank}. {f.text}" for f in fixes
            )
        super().__init__(
            message,
            loop=loops[0],
            system=None,  # Not applicable since this involves multiple systems
        )
        self.loops = [
            [LoopItem(
                name_path=loc[0].name_path,
                ui_id_path=loc[0].ui_id_path,
                port_direction=loc[1],
                port_index=loc[2],
            ) for loc in cycle]
            for cycle in loops
        ]
        self.loop = self.loops[0]
        self.loop_fixes = loop_fixes
        self.fixes = loop_fixes[0]


def _canonical_loops(nodes, edges) -> list[list[DirectedPortLocator]]:
    """One cycle per strongly connected component of the port graph, each
    from its canonical port (smallest by name path, direction, index) back to
    it along a shortest path, components ordered by that port. Independent of
    set iteration order, so the report is the same in every interpreter."""

    def key(port):
        return (port.system.name_path_str, port.direction, port.index)

    order = sorted(nodes, key=key)
    succ = {n: sorted(edges.get(n, ()), key=key) for n in order}

    # Tarjan's algorithm, iterative (diagrams can be deep).
    index, low, on_stack, stack, sccs, counter = {}, {}, set(), [], [], [0]
    for root in order:
        if root in index:
            continue
        work = [(root, iter(succ[root]))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter[0]
                    counter[0] += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(succ[nxt])))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = set()
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    comp.add(member)
                    if member is node:
                        break
                if len(comp) > 1 or node in succ[node]:
                    sccs.append(comp)

    loops = []
    for comp in sccs:
        start = min(comp, key=key)
        parent, queue, last = {}, [start], None
        while queue and last is None:
            node = queue.pop(0)
            for nxt in succ[node]:
                if nxt not in comp:
                    continue
                if nxt is start:
                    last = node
                    break
                if nxt not in parent:
                    parent[nxt] = node
                    queue.append(nxt)
        path = [last]  # walk back from the port that closes the cycle
        while path[-1] is not start:
            path.append(parent[path[-1]])
        cycle = path[::-1] + [start]
        loops.append((key(start), [p.directed_locator for p in cycle]))
    return [cycle for _, cycle in sorted(loops, key=lambda item: item[0])]


@dataclasses.dataclass
class Diagram(SystemBase):
    """Composite block-diagram representation of a dynamical system.

    A Diagram is a collection of Systems connected together to form a larger hybrid
    dynamical system. Diagrams can be nested to any depth, creating a tree-structured
    block diagram.

    NOTE: The Diagram class is not intended to be constructed directly.  Instead,
    use the `DiagramBuilder` to construct a Diagram, which will pass the appropriate
    information to this constructor.
    """

    # Redefine here to make pylint happy
    system_id: Hashable = dataclasses.field(default_factory=next_system_id, init=False)
    name: str = None  # Human-readable name for this system (optional)
    ui_id: str = None  # UUID of the block when loaded from JSON (optional)

    # None of these attributes are intended to be modified or accessed directly after
    # construction.  Instead, use the interface defined by `SystemBase`.

    # Direct children of this Diagram
    nodes: List[SystemBase] = dataclasses.field(default_factory=list)

    # Mapping from input ports to output ports of child subsystems
    connection_map: Mapping[InputPortLocator, OutputPortLocator] = dataclasses.field(
        default_factory=dict,
    )

    # Optional identifier for "reference diagrams"
    ref_id: str = None
    # The version of the reference diagram it was built from: a
    # ``reference_subdiagram.PartUse``, set by ``create_diagram``.
    ref_part: Any = None

    # for serialization
    instance_parameters: set[str] = dataclasses.field(default_factory=set)

    # Solve the algebraic loops this diagram closes (an ImplicitLoopSolve),
    # or None: a loop raises AlgebraicLoopError.
    implicit_loops: Any = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name}, {len(self.nodes)} nodes)"

    def _pprint(self, prefix="", fancy=True) -> str:
        if fancy:
            return pprint_fancy(prefix, self)
        return f"{prefix}|-- {self.name}\n"

    def _pprint_helper(self, prefix="", fancy=True) -> str:
        s = self._pprint(prefix=prefix, fancy=fancy)
        for _, substate in enumerate(self.nodes):
            s += substate._pprint_helper(prefix=f"{prefix}    ", fancy=fancy)
        return s

    def __hash__(self) -> Hashable:
        return hash(self.system_id)

    def __getitem__(self, name: str) -> SystemBase:
        # Access by name - for convenient user interface only.  Programmatic
        #  access should use the nodes directly, e.g. `self.nodes[idx]`
        lookup = {node.name: node for node in self.nodes}
        return lookup[name]

    def __iter__(self) -> Iterator[SystemBase]:
        return iter(self.nodes)

    def print_schedule(
        self,
        *,
        format: str = "text",
        file=None,
        ensure_initialized: bool = True,
    ) -> None:
        """Print the inferred sample-time schedule of this diagram.

        Renders one entry per rate group — period (for discrete blocks),
        the leaves that fire at that rate, any detected rate mismatches,
        and the deterministic execution order. Pure inspection helper;
        does not mutate the diagram or its contexts.

        T-105-followup-print-schedule-pre-context: by default,
        ``print_schedule()`` lazily calls :meth:`create_context()` first
        so that discrete blocks whose periodic events are registered in
        their :meth:`initialize` hook (e.g. :class:`PIDDiscrete`,
        :class:`Decimator`, :class:`UnitDelay`, :class:`ZeroOrderHold`)
        are bucketed into the correct rate group. Pre-fix those blocks
        showed up as ``constant`` when ``print_schedule()`` ran before
        any context had been created, because the periodic event hadn't
        yet been declared. The lazy ``create_context()`` call is
        idempotent and cheap on already-initialised diagrams; if it
        fails (e.g. the diagram has missing connections), the schedule
        is rendered anyway with a one-line warning explaining the
        rate-group output may be incomplete. Pass
        ``ensure_initialized=False`` to opt out and use the pre-fix
        behaviour (useful for debugging the initialisation path
        itself).

        Args:
            format: ``"text"`` (default), ``"markdown"``, or ``"json"``.
            file: Destination file-like object. Defaults to ``sys.stdout``
                when None.
            ensure_initialized: If True (default), call
                :meth:`create_context` once before rendering so all
                discrete blocks have registered their periodic events.
                Set to False to render against the current
                (possibly pre-init) state.

        Examples:
            >>> diagram.print_schedule()
            rate groups:
              discrete(period=0.001, offset=0.0): ctrl_inner
              discrete(period=0.01,  offset=0.0): ctrl_outer
              continuous: plant
            execution order: ...

            >>> with open("schedule.md", "w") as f:
            ...     diagram.print_schedule(format="markdown", file=f)

        See also:
            :func:`jaxonomy.simulation.rate_groups.rate_summary` — the
                underlying string formatter, useful when you want the
                result as a string for embedding in a manifest or PR body.
            :func:`jaxonomy.simulation.rate_groups.rate_summary_dot` — the
                DOT-format companion for graphviz visualization.
        """
        import sys
        import warnings
        from ..simulation.rate_groups import rate_summary

        if ensure_initialized:
            try:
                # Drop the returned context — we don't need it; we just
                # want the side effect of running every leaf's
                # ``initialize()`` so periodic events register.
                self.create_context()
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    "print_schedule(): create_context() failed during "
                    f"the lazy initialisation step ({type(exc).__name__}: "
                    f"{exc}). Rendering the rate-group summary anyway, "
                    "but blocks whose periodic events are registered in "
                    "initialize() (PIDDiscrete, Decimator, UnitDelay, "
                    "ZeroOrderHold) may be misbucketed as 'constant'. "
                    "Fix the underlying error and re-run, or pass "
                    "ensure_initialized=False to silence this warning.",
                    UserWarning,
                    stacklevel=2,
                )

        text = rate_summary(self, format=format)
        print(text, file=file if file is not None else sys.stdout)

    def __post_init__(self):
        super().__post_init__()

        # Set parent for all the immediate child systems
        for node in self.nodes:
            node.parent = self

        # The map of subsystem inputs/outputs to inputs/outputs of this Diagram.
        self._input_port_map: Mapping[InputPortLocator, int] = {}
        self._output_port_map: Mapping[OutputPortLocator, int] = {}

        # Also need the inverse output map, for determining feedthrough paths.
        self._inv_output_port_map: Mapping[int, OutputPortLocator] = {}

        # With implicit_loops: {torn input locator: its cycle (directed
        # locators)}, set by check_no_algebraic_loops, and a value of each
        # from the type pass, for its shape.
        self._tears: dict = {}
        self._tear_values: dict = {}

        # Leaves of the system tree (not necessarily the same as the direct
        # children of this Diagram, which may themselves be Diagrams)
        self.leaf_systems: List[LeafSystem] = []
        for sys in self.nodes:
            if isinstance(sys, Diagram):
                # FIXME: In case of 'param estimation' optimization run, we end
                # up here and sys.leaf_systems is now None. Using or [] fixes
                # the crash but something is a bit fishy.
                self.leaf_systems.extend(sys.leaf_systems or [])
                # No longer need the child leaf systems, since methods using this
                # should only be called from the top level.
                sys.leaf_systems = None
            else:
                self.leaf_systems.append(sys)

    def post_simulation_finalize(self) -> None:
        """Perform any post-simulation cleanup for this system."""
        for system in self.nodes:
            system.post_simulation_finalize()

    # Inherits docstrings from SystemBase
    @property
    def has_feedthrough_side_effects(self) -> bool:
        # See explanation in `SystemBase.has_feedthrough_side_effects`.
        return any(sys.has_feedthrough_side_effects for sys in self.nodes)

    # Inherits docstrings from SystemBase
    @property
    def has_ode_side_effects(self) -> bool:
        # Return true if either of the following are true:
        # 1. At least one subsystem has ODE side effects
        # 2. At least one subsystem has feedthrough side effects and the output
        #    ports of the diagram are used as ODE inputs.

        if self.dependency_graph is None:
            raise ValueError("Must create dependency graph first.")

        # If no subsystems have feedthrough side effects, we're done.
        if not self.has_feedthrough_side_effects:
            return False

        # If any subsystem is already known to have this property, we're done.
        if any(sys.has_ode_side_effects for sys in self.nodes):
            return True

        # If we get here, we need to actually test the dependency graph.
        for sys in self.nodes:
            if sys.has_feedthrough_side_effects:
                for port in sys.output_ports:
                    tracker = port.tracker
                    if tracker.is_prerequisite_of([DependencyTicket.xcdot]):
                        return True
        return False

    @property
    def has_continuous_state(self) -> bool:
        return any(sys.has_continuous_state for sys in self.nodes)

    @property
    def has_discrete_state(self) -> bool:
        return any(sys.has_discrete_state for sys in self.nodes)

    @property
    def has_zero_crossing_events(self) -> bool:
        return any(sys.has_zero_crossing_events for sys in self.nodes)

    @property
    def num_systems(self) -> int:
        # Number of subsystems _at this level_
        return len(self.nodes)

    def check_types(
        self,
        context: DiagramContext,
        error_collector: ErrorCollector = None,
    ) -> None:
        """Perform any system-specific static analysis."""
        for system in self.nodes:
            system.check_types(
                context,
                error_collector=error_collector,
            )

    #
    # Simulation interface
    #

    # Inherits docstrings from SystemBase
    def eval_time_derivatives(self, root_context: DiagramContext) -> List[Array]:
        leaf_systems = [
            subctx.owning_system for subctx in root_context.continuous_subcontexts
        ]
        return [sys.eval_time_derivatives(root_context) for sys in leaf_systems]

    @property
    def mass_matrix(self) -> List[Array]:
        return [sys.mass_matrix for sys in self.leaf_systems]

    @property
    def has_mass_matrix(self) -> bool:
        return any(sys.has_mass_matrix for sys in self.leaf_systems)

    @property
    def continuous_substep_vector(self) -> List[Array]:
        """T-133: per-leaf multirate substep vectors, in ``leaf_systems``
        order (the same ordering ``mass_matrix`` relies on for alignment
        with the flattened continuous state)."""
        return [sys.continuous_substep_vector for sys in self.leaf_systems]

    @property
    def has_multirate_substeps(self) -> bool:
        return any(sys.has_multirate_substeps for sys in self.leaf_systems)

    #
    # Event handling
    #
    @property
    def state_update_events(self) -> FlatEventCollection:
        assert self.parent is None, (
            "Can only get periodic events from top-level Diagram, not "
            f"{self.system_id} with parent {self.parent.system_id}"
        )
        # One pass: summing collections re-copies the growing tuple per leaf.
        return FlatEventCollection(
            tuple(
                event
                for sys in self.leaf_systems
                for event in sys.state_update_events.events
            )
        )

    @property
    def zero_crossing_events(self) -> DiagramEventCollection:
        assert self.parent is None, (
            "Can only get zero-crossing events from top-level Diagram, not "
            f"{self.system_id} with parent {self.parent.system_id}"
        )
        return DiagramEventCollection(
            OrderedDict(
                {sys.system_id: sys.zero_crossing_events for sys in self.leaf_systems}
            )
        )

    # Inherits docstrings from SystemBase
    def determine_active_guards(
        self, root_context: DiagramContext
    ) -> DiagramEventCollection:
        assert self.parent is None, (
            "Can only get zero-crossing events from top-level Diagram, not "
            f"{self.system_id} with parent {self.parent.system_id}"
        )
        return DiagramEventCollection(
            OrderedDict(
                {
                    sys.system_id: sys.determine_active_guards(root_context)
                    for sys in self.leaf_systems
                }
            )
        )

    # Inherits docstrings from SystemBase
    def eval_zero_crossing_updates(
        self,
        root_context: DiagramContext,
        events: DiagramEventCollection,
    ) -> dict[Hashable, LeafState]:
        substates = OrderedDict()
        for system_id, subctx in root_context.subcontexts.items():
            sys = subctx.owning_system
            substates[system_id] = sys.eval_zero_crossing_updates(root_context, events)

        return substates

    #
    # I/O ports
    #
    @property
    def _flat_callbacks(self) -> List[SystemCallback]:
        """Return a flat list of all SystemCallbacks in the Diagram."""
        return [cb for sys in self.nodes for cb in sys._flat_callbacks]

    @property
    def exported_input_ports(self):
        return self._input_port_map

    @property
    def exported_output_ports(self):
        return self._output_port_map

    def eval_subsystem_input_port(
        self, context: DiagramContext, port_locator: InputPortLocator
    ) -> Array:
        """Evaluate the input port for a child of this system given the root context.

        Args:
            context (ContextBase): root context for this system
            port_locator (InputPortLocator): tuple of (system, port_index) identifying
                the input port to evaluate

        Returns:
            Array: Value returned from evaluating the subsystem port.

        Raises:
            InputNotConnectedError: if the input port is not connected
        """

        is_exported = port_locator in self._input_port_map
        if is_exported:
            # The upstream source is an input to this whole Diagram; evaluate that
            # input port and use the result as the value for this one.
            port_index = self._input_port_map[port_locator]  # Diagram-level index
            return self.input_ports[port_index].eval(context)  # Return upstream value

        if port_locator in self._tears:
            return self._eval_torn_input(context, port_locator)

        is_connected = port_locator in self.connection_map
        if is_connected:
            # The upstream source is an output port of one of this Diagram's child
            # subsystems; evaluate the upstream output.
            upstream_locator = self.connection_map[port_locator]

            # This will return the value of the upstream port
            return self.eval_subsystem_output_port(context, upstream_locator)

        block, port_index = port_locator
        raise InputNotConnectedError(
            system=block,
            port_index=port_index,
            port_direction="in",
            message=f"Input port {block.name}[{port_index}] is not connected",
        )

    def eval_subsystem_output_port(
        self, context: DiagramContext, port_locator: OutputPortLocator
    ) -> Array:
        """ "Evaluate the output port for a child of this system given the root context.

        Args:
            context (ContextBase): root context for this system
            port_locator (OutputPortLocator): tuple of (system, port_index) identifying
                the output port to evaluate

        Returns:
            Array: Value returned from evaluating the subsystem port.
        """
        system, port_index = port_locator
        port = system.output_ports[port_index]

        # During simulation all we should need to do is evaluate the port.
        if context.is_initialized:
            return port.eval(context)

        # If the context is not initialized, we have to determine the signal data type.
        # In the easy case, the port has a default value, so we can just use that.
        if port.default_value is not None:
            logger.debug(
                "Using default output value of %s for %s",
                port.default_value,
                port_locator[0].name,
            )
            return port.default_value

        logger.debug(
            "Evaluating output port %s for system %s. Context initialized: %s",
            port_locator,
            port_locator[0].name,
            context.is_initialized,
        )

        # If there is no default value, try to evaluate the port to pull a "template"
        # value with an appropriate data type from upstream.  This will return None if
        # the port is not yet connected (e.g. if its upstream is an exported input of)
        # a Diagram, so we can defer evaluation.

        # Try again to evaluate the port
        val = port.eval(context)
        logger.debug(
            "  ---> %s returns %s", (port_locator[0].name, port_locator[1]), val
        )

        # If there is still no value, the port is not connected to anything.
        # Post-initialization this would be an error, but pre-initialization
        # it may be the case that the upstream is an exported input port of
        # the Diagram, so we can defer evaluation. Expect the block that is
        # doing this to handle the UpstreamEvalError appropriately.
        if val is None:
            system_name = system.name_path_str
            logger.debug(
                "Upstream evaluation of %s.out[%s] returned None. Deferring evaluation.",
                system_name,
                port_index,
            )
            raise UpstreamEvalError(port_locator=(system, "out", port_index))
        return val

    #
    # System-level declarations (should be done via DiagramBuilder)
    #
    def export_input(self, locator: InputPortLocator, port_name: str) -> int:
        """Export a subsystem input port as a diagram-level input.

        This should typically only be called during construction by DiagramBuilder.
        The standard workflow will be to call export_input on the _builder_ object,
        which will automatically call this method on the Diagram once created.

        Args:
            locator (InputPortLocator): tuple of (system, port_index) identifying
                the input port to export
            port_name (str): name of the new exported input port

        Returns:
            int: index of the exported input port in the diagram input_ports list
        """
        diagram_port_index = self.declare_input_port(name=port_name)
        self._input_port_map[locator] = diagram_port_index

        return diagram_port_index

    def export_output(self, locator: OutputPortLocator, port_name: str) -> int:
        """Export a subsystem output port as a diagram-level output.

        This should typically only be called during construction by DiagramBuilder.
        The standard workflow will be to call export_input on the _builder_ object,
        which will automatically call this method on the Diagram once created.

        Args:
            locator (OutputPortLocator): tuple of (system, port_index) identifying
                the output port to export
            port_name (str): name of the new exported output port

        Returns:
            int: index of the exported output port in the diagram output_ports list
        """
        subsystem, subsystem_port_index = locator
        source_port = subsystem.output_ports[subsystem_port_index]
        diagram_port_index = self.declare_output_port(
            source_port.eval,
            name=port_name,
            prerequisites_of_calc=[source_port.ticket],
        )
        self._output_port_map[locator] = diagram_port_index
        self._inv_output_port_map[diagram_port_index] = locator

        return diagram_port_index

    #
    # Initialization
    #
    @property
    def context_factory(self) -> DiagramContextFactory:
        return DiagramContextFactory(self)

    @property
    def dependency_graph_factory(self) -> DiagramDependencyGraphFactory:
        return DiagramDependencyGraphFactory(self)

    def initialize_static_data(self, context: DiagramContext) -> DiagramContext:
        """Perform any system-specific static analysis."""
        for system in self.nodes:
            context = system.initialize_static_data(context)
        return context

    def _has_feedthrough(self, input_port_index: int, output_port_index: int) -> bool:
        """Check if there is a direct-feedthrough path from the input port to the output port.

        Internal function used by `get_feedthrough`.  Should not typically need to
        be called directly.
        """
        # TODO: Would this be simpler if the input port map was inverted?
        input_ids = []
        for locator, index in self._input_port_map.items():
            if index == input_port_index:
                input_ids.append(locator)

        input_ids = set(input_ids)

        # Search graph for a direct-feedthrough connection from the output_port
        # to the input_port.  Maintain a set of the output port identifiers that
        # are known to have a direct-feedthrough path to the output_port
        active_set: Set[OutputPortLocator] = set()
        active_set.add(self._inv_output_port_map[output_port_index])
        seen: Set[OutputPortLocator] = set()  # an implicitly solved loop is a cycle

        while len(active_set) > 0:
            sys, sys_output = active_set.pop()
            seen.add((sys, sys_output))
            for u, v in sys.get_feedthrough():
                if v == sys_output:
                    curr_input_id = (sys, u)
                    if curr_input_id in input_ids:
                        # Found a direct-feedthrough path to the input_port
                        return True
                    elif curr_input_id in self.connection_map:
                        # Intermediate input port has a direct-feedthrough path to
                        # output_port. Add the upstream output port (if there
                        # is one) to the active set.
                        upstream = self.connection_map[curr_input_id]
                        if upstream not in seen:
                            active_set.add(upstream)

        # If there are no intermediate output ports with a direct-feedthrough path
        # to the output port, there is no direct feedthrough from the input port
        return False

    # Inherits docstring from SystemBase.get_feedthrough
    def get_feedthrough(self) -> List[Tuple[int, int]]:
        if self.feedthrough_pairs is not None:
            return self.feedthrough_pairs

        pairs = []
        for u in range(self.num_input_ports):
            for v in range(self.num_output_ports):
                if self._has_feedthrough(u, v):
                    pairs.append((u, v))

        self.feedthrough_pairs = pairs
        return self.feedthrough_pairs

    def find_system_with_path(self, path: str | list[str]) -> SystemBase:
        if isinstance(path, str):
            path = path.split(".")

        def _find_in_children():
            for child in self.nodes:
                if child.name == path[0]:
                    if len(path) == 1:
                        return child
                    if isinstance(child, Diagram):
                        return child.find_system_with_path(path[1:])
                    return None
            return None

        if self.parent is None:
            return _find_in_children()

        if self.name == path[0] and len(path) == 1:
            return self

        return _find_in_children()

    def _get_block_by_name(self, name: str):
        """Return the immediate child subsystem with the given name, or ``None``."""
        for system in self.nodes:
            if system.name == name:
                return system
        return None

    def get_parameter(self, path: str):
        """Get a parameter by dot-separated path (child blocks and nested diagrams).

        For a path ``"block.param"``, ``block`` must be a direct child name of
        this diagram; the remainder is resolved on that child (recursively for
        nested diagrams). A single segment refers to this diagram's own
        parameters (same as :meth:`SystemBase.get_parameter`).

        Examples:
            ``diagram.get_parameter("gain.gain")`` for a child named ``gain``
            with parameter ``gain``.

        Raises:
            KeyError: If a segment does not match a child or parameter.
        """
        parts = path.split(".", 1)
        if len(parts) == 1:
            return super().get_parameter(path)

        block_name, remainder = parts
        block = self._get_block_by_name(block_name)
        if block is None:
            available = [s.name for s in self.nodes]
            raise KeyError(
                f"Block {block_name!r} not found in diagram {self.name!r}. "
                f"Available blocks: {available}"
            )
        return block.get_parameter(remainder)

    def subsystem(self, path: str) -> Diagram:
        """A copy of the subsystem at ``path`` (its dot path below this
        diagram) as a model of its own, at the top level: its exported ports
        are its inputs and outputs, so :func:`~jaxonomy.linearize`,
        :func:`~jaxonomy.library.findop` and :func:`~jaxonomy.simulate` take
        it (fix or connect its inputs as for any model), and its periodic
        events read as a top-level diagram's do (a nested one refuses them). This diagram is
        unchanged; parameters of the subsystem that are expressions of a
        parameter above it keep the value they have here.

        Raises:
            KeyError: no block has that path.
            TypeError: the path names a block that is not a subsystem.
        """
        target = self
        for part in path.split("."):
            nxt = (
                next((n for n in target.nodes if n.name == part), None)
                if isinstance(target, Diagram) else None
            )
            if nxt is None:
                names = [n.name for n in target.nodes] if isinstance(target, Diagram) else []
                raise KeyError(
                    f"No subsystem {path!r} in {self.name!r}: {part!r} is not one of "
                    f"{names}"
                )
            target = nxt
        if not isinstance(target, Diagram):
            raise TypeError(f"{path!r} in {self.name!r} is a block, not a subsystem")
        new = copy.deepcopy(target)  # the copy of its parent tree is dropped
        new.system_id = next_system_id()
        new.parent = None
        new._dependency_graph = None
        new.feedthrough_pairs = None
        new._cache_update_events = None
        _diagram_rebuild_leaf_systems(new)
        return new

    def with_parameters(self, updates: dict[str, Any]) -> Diagram:
        """Return a new diagram with parameters replaced (dot-notation paths).

        Grouping is by top-level block name; nested paths are forwarded recursively.
        The original diagram is unchanged.

        Args:
            updates: Map from dot paths to new values, e.g.
                ``{"motor.R": jnp.array(2.3), "controller.Kp": jnp.array(1.5)}``.

        Returns:
            New :class:`Diagram` instance.

        Raises:
            KeyError: Unknown block or parameter.
            TypeError: Attempt to replace a static parameter.
        """
        # Taken before the updates: one that reaches a static parameter moves
        # the static epoch on, which ends the lineage (see ``_KernelLineage``).
        lineage = self._kernel_lineage_token()
        new = copy.deepcopy(self)
        new.system_id = next_system_id()
        new.parent = None
        new._dependency_graph = None
        new.feedthrough_pairs = None
        new._cache_update_events = None
        new._kernel_lineage = lineage

        if not updates:
            _diagram_rebuild_leaf_systems(new)
            return new

        own: dict[str, Any] = {}
        by_child: dict[str, dict[str, Any]] = {}
        for path, val in updates.items():
            parts = path.split(".", 1)
            if len(parts) == 1:
                own[parts[0]] = val
            else:
                block_name, remainder = parts
                by_child.setdefault(block_name, {})[remainder] = val

        for pname, val in own.items():
            if pname in new._static_parameters:
                raise TypeError(
                    f"Parameter {pname!r} is static on {new.name!r}; static "
                    "parameters cannot be replaced at runtime without recompilation."
                )
            if pname not in new._dynamic_parameters:
                available = sorted(
                    {*new._static_parameters.keys(), *new._dynamic_parameters.keys()}
                )
                raise KeyError(
                    f"Parameter {pname!r} not found on diagram {new.name!r}. "
                    f"Available: {available}"
                )
            old_p = new._dynamic_parameters[pname]
            try:
                val = _check_values_compatible(Parameter.unwrap(old_p), val)
            except ValueError as e:
                raise ValueError(
                    f"{e} (parameter {pname!r} on {new.name!r})"
                ) from None
            if isinstance(old_p, Parameter):
                # Mutate the (copied) Parameter in place rather than swapping
                # in a fresh object: blocks that reference this parameter as a
                # shared alias (directly, or via a deserialized string
                # expression) are registered as ParameterCache dependents of
                # *this* object, and set() is what invalidates them. Replacing
                # the dict entry would update the diagram-level name only and
                # silently leave every referencing block at its stale value
                # (T-141).
                old_p.set(val)
            else:
                new._dynamic_parameters[pname] = Parameter(value=val, name=pname)

        for block_name, subupdates in by_child.items():
            idx = None
            for i, node in enumerate(self.nodes):
                if node.name == block_name:
                    idx = i
                    break
            if idx is None:
                available = [s.name for s in self.nodes]
                raise KeyError(
                    f"Block {block_name!r} not found in diagram {self.name!r}. "
                    f"Available blocks: {available}"
                )

            old_child = new.nodes[idx]
            orig_child = self.nodes[idx]
            if isinstance(orig_child, Diagram):
                repl = orig_child.with_parameters(subupdates)
            elif isinstance(orig_child, LeafSystem):
                repl = orig_child
                for subpath, v in subupdates.items():
                    if "." in subpath:
                        raise KeyError(
                            f"Invalid parameter path {block_name!r}.{subpath!r}: "
                            f"block {block_name!r} is a leaf system."
                        )
                    repl = repl.with_parameter(subpath, v)
            else:
                raise TypeError(
                    f"Unsupported system type for with_parameters: {type(orig_child)}"
                )

            new.nodes[idx] = repl
            repl.parent = new
            _diagram_rewrite_child_refs(new, old_child, repl)
            _diagram_refresh_exported_outputs_for_child(new, repl)

        _diagram_rebuild_leaf_systems(new)
        return new

    def list_parameters(self, prefix: str = "") -> dict:
        """Flatten parameters under this diagram with dot-notation keys.

        Includes this diagram's own parameters (if any), then each child's
        parameters prefixed by ``child_name.``. Nested diagrams recurse.

        Args:
            prefix: Internal use: prepend to every key (non-empty when called
                recursively from a parent diagram).
        """
        result = {}
        for name, value in super().list_parameters().items():
            key = f"{prefix}{name}" if prefix else name
            result[key] = value

        for system in self.nodes:
            sub_prefix = f"{prefix}{system.name}." if prefix else f"{system.name}."
            if isinstance(system, Diagram):
                result.update(system.list_parameters(prefix=sub_prefix))
            else:
                for pname, pval in system.list_parameters().items():
                    result[f"{sub_prefix}{pname}"] = pval

        return result

    def declare_dynamic_parameter(
        self, name: str, parameter: Array | Parameter
    ) -> None:
        """Declare a parameter for this system.

        Parameters:
            name (str): The name of the parameter.
            parameter (Parameter): The parameter object.
        """
        # Force the parameter to have the correct name, all diagram parameters
        # should be named.
        parameter.name = name
        # do not wrap in a new Parameter object like we do for LeafSystem because
        # the parameter could be used in multiple places.
        self._dynamic_parameters[name] = parameter

    def check_no_algebraic_loops(self):
        """Check for algebraic loops in the diagram.

        This is a more or less direct port of the Drake method
        DiagramBuilder::ThrowIfAlgebraicLoopExists. Some comments are verbatim
        explanations of the algorithm implemented there.

        Feedthrough is read from each block's dependency graph; a block that
        has none yet (no context was created) is configured and given one
        first, as ``create_context`` does.

        Raises:
            AlgebraicLoopError: naming every loop at this level.
        """
        for leaf in self.leaf_systems or ():
            if leaf.dependency_graph is None:
                leaf.context_factory.create_node_context()

        # The nodes in the graph are the input/output ports defined as part of
        # the diagram's internal connections.  Ports that are not internally
        # connected cannot participate in a cycle at this level, so we don't include them
        # in the nodes set.
        nodes: Set[PortBase] = set()

        # For each `value` in `edges[key]`, the `key` directly influences `value`.
        edges: Mapping[PortBase, Set[PortBase]] = {}

        # Add the diagram's internal connections to the digraph nodes and edges
        for input_port_locator, output_port_locator in self.connection_map.items():
            # Directly using the port locator does not result in a unique identifier
            # since (sys, 0) represents both input port 0 and output port 0.  Instead,
            # use the port directly as a key, since it is a unique hashable object.
            input_system, input_index = input_port_locator
            input_port = input_system.input_ports[input_index]
            logger.debug("Adding locator %s to nodes", input_port)
            nodes.add(input_port)

            output_system, output_index = output_port_locator
            output_port = output_system.output_ports[output_index]
            logger.debug("Adding locator %s to nodes", output_port)
            nodes.add(output_port)

            if output_port not in edges:
                edges[output_port] = set()

            logger.debug("Adding edge[%s] = %s", output_port, input_port)
            edges[output_port].add(input_port)

        # Add more edges based on each System's direct feedthrough.
        # input -> output port iff there is direct feedthrough from input -> output
        # If a feedthrough edge refers to a port not in `nodes`, omit it because ports
        # that are not connected inside the diagram cannot participate in a cycle at
        # the level of this diagram (higher-level diagrams will test for cycles at
        # their level).
        for system in self.nodes:
            logger.debug("Checking feedthrough for system %s", system.name)
            for input_index, output_index in system.get_feedthrough():
                input_port = system.input_ports[input_index]
                output_port = system.output_ports[output_index]
                logger.debug("Feedthrough from %s to %s", input_port, output_port)
                if input_port in nodes and output_port in nodes:
                    if input_port not in edges:
                        edges[input_port] = set()
                    edges[input_port].add(output_port)

        def _graph_has_cycle(
            start: PortBase,
            visited: Set[DirectedPortLocator],
            stack: List[DirectedPortLocator],
        ) -> bool:
            # Helper to do the algebraic loop test by depth-first search on the graph
            # to find cycles. Modifies `visited` and `stack` in place.
            #
            # The search is *iterative* (explicit work stack) rather than recursive:
            # the DFS descends one level per feedthrough edge, so the recursive form
            # burned one interpreter frame per block along a serial signal path and
            # overflowed the stack with ``RecursionError`` on diagrams of a few
            # hundred serially-connected blocks. Set iteration order made the
            # threshold nondeterministic run to run.
            #
            # Semantics are unchanged: ``visited`` is permanent (a node already
            # fully explored cannot start a new cycle), ``stack`` mirrors the
            # current DFS path so an edge back into it is a back-edge, and ``stack``
            # is deliberately left holding the offending path when a cycle is found
            # so the caller can report it.

            # Each work entry is (node, iterator over its out-edges, on_stack).
            work: List[Tuple[PortBase, Iterator[PortBase], bool]] = []

            def _enter(node: PortBase) -> None:
                logger.debug("Checking node %s", node)
                visited.add(node.directed_locator)
                if node in edges:
                    stack.append(node.directed_locator)
                    work.append((node, iter(edges[node]), True))
                else:
                    work.append((node, iter(()), False))

            _enter(start)
            while work:
                _node, edge_iter, on_stack = work[-1]
                descended = False
                for target in edge_iter:
                    # Anything on `stack` was added to `visited` on entry, so a
                    # not-yet-visited target cannot be a back-edge; testing
                    # `stack` first is equivalent to the recursive ordering.
                    if target.directed_locator in stack:
                        logger.debug("Found target %s in stack %s", target, stack)
                        return True
                    if target.directed_locator not in visited:
                        _enter(target)
                        descended = True
                        break
                if descended:
                    continue
                work.pop()
                if on_stack:
                    stack.pop()

            # If we get this far there is no cycle
            return False

        # Evaluate the graph for cycles
        visited: Set[DirectedPortLocator] = set()
        stack: List[DirectedPortLocator] = []
        for node in nodes:
            if node.directed_locator in visited:
                continue
            if _graph_has_cycle(node, visited, stack):
                loops = _canonical_loops(nodes, edges)
                if self.implicit_loops is None:
                    raise AlgebraicLoopError(self.name, loops[0], loops=loops)
                self._tear_loops(nodes, edges)
                return

    def _implicit_loop_slots(self) -> frozenset:
        """Port-cache slots of the output ports on the implicitly solved loops
        of this diagram and the diagrams in it (cached per dependency graph)."""
        if self.parent is not None:
            return frozenset()
        graph = self._dependency_graph
        cached = self.__dict__.get("_implicit_loop_slot_cache")
        if cached is not None and cached[0] is graph:
            return cached[1]
        ports = []

        def visit(d):
            for cycle in d._tears.values():
                ports.extend(loc[0].output_ports[loc[2]] for loc in cycle if loc[1] == "out")
            for child in d.nodes:
                if isinstance(child, Diagram):
                    visit(child)

        visit(self)
        table = self._port_cache_slots() if ports else {}
        slots = frozenset(table[id(p)] for p in ports if id(p) in table)
        self._implicit_loop_slot_cache = (graph, slots)
        return slots

    def _tear_loops(self, nodes, edges):
        """Tear every loop at its first input port, until none is left: the
        connection into each torn port is solved for instead of followed."""
        by_locator = {p.directed_locator: p for p in nodes}
        self._tears = {}
        while True:
            loops = _canonical_loops(nodes, edges)
            if not loops:
                return
            for cycle in loops:
                tear = _tear_of(cycle)
                upstream_sys, upstream_index = self.connection_map[(tear[0], tear[2])]
                edges[upstream_sys.output_ports[upstream_index]].discard(by_locator[tear])
                self._tears[(tear[0], tear[2])] = cycle

    def _eval_torn_input(self, context, locator):
        """The value at a torn input: the root of ``z -> f(z) - z``, ``f``
        the rest of its loop evaluated with ``z`` arriving there."""
        import jax
        import jax.numpy as jnp
        from .cache import _eval_memo

        values = _TEAR_VALUES.get()
        if values is not None and (self, locator) in values:
            return values[(self, locator)]
        upstream = self.connection_map[locator]

        # The loop is evaluated afresh from z: none of its ports is read from
        # the port cache.
        slots = context.owning_system._implicit_loop_slots()
        if slots and context.port_cache:
            fresh = context.with_port_cache(
                {k: v for k, v in context.port_cache.items() if k not in slots}
            )
        else:
            fresh = context

        def loop(z):
            inner = dict(values or {})
            inner[(self, locator)] = z
            token, memo = _TEAR_VALUES.set(inner), _eval_memo.set({})
            try:
                return self.eval_subsystem_output_port(fresh, upstream)
            finally:
                _eval_memo.reset(memo)
                _TEAR_VALUES.reset(token)

        if not context.is_initialized:
            # The type pass: one evaluation from 0 gives the shape and dtype.
            value = loop(jnp.zeros(()))
            self._tear_values[locator] = value
            return value

        like = self._tear_values.get(locator)
        like = jnp.asarray(loop(jnp.zeros(())) if like is None else like)
        shape = like.shape
        dtype = like.dtype if jnp.issubdtype(like.dtype, jnp.inexact) else jnp.float64
        size = int(np.prod(shape)) if shape else 1
        settings = self.implicit_loops

        def residual(zf):
            y = jnp.asarray(loop(zf.reshape(shape))).reshape(-1)
            return y.astype(zf.dtype) - zf

        def converged(z, r):
            scale = jnp.maximum(1.0, jnp.max(jnp.abs(z)))
            return jnp.max(jnp.abs(r)) <= settings.tolerance * scale

        def newton(f, z0):
            def cond(state):
                k, z, r = state
                return (k < settings.max_iterations) & ~converged(z, r)

            def body(state):
                k, z, r = state
                z = z - jnp.linalg.solve(jax.jacfwd(f)(z), r)
                return k + 1, z, f(z)

            _, z, r = jax.lax.while_loop(cond, body, (0, z0, f(z0)))
            return jnp.where(converged(z, r), z, jnp.nan)

        def tangent(g, y):
            return jnp.linalg.solve(jax.jacfwd(g)(y), y)

        z = jax.lax.custom_root(residual, jnp.zeros(size, dtype), newton, tangent)
        return z.reshape(shape)

    @property
    def has_dirty_static_parameters(self) -> bool:
        """Check if any static parameters have been modified."""
        return any(n.has_dirty_static_parameters for n in self.nodes)
