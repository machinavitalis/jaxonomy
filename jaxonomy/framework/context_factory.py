# SPDX-License-Identifier: MIT

"""Factory classes for generating context classes.

These should not be used directly by users.  Instead, use the `create_context`
method on `SystemBase` objects.  These classes are broken out because they contain
significant logic that is not relevant to the user-facing System API and is only used
for context creation.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING
from collections import OrderedDict

from .error import StaticError, ErrorCollector
from ..logging import logger
from .context import LeafContext, DiagramContext
from .port import OutputPort

if TYPE_CHECKING:
    from ..backend.typing import Scalar
    from .system_base import SystemBase
    from .context import ContextBase
    from .diagram import Diagram
    from .leaf_system import LeafSystem


class ContextFactory(metaclass=abc.ABCMeta):
    """Abstract base class for creating context objects."""

    def __init__(self, system: SystemBase):
        """Initialize the ContextFactory with the given system.

        To actually create the context, call the ContextFactory object as a function.
        This should happen automatically when calling `system.create_context`.

        Args:
            system (SystemBase):
                The system for which the context is being created.
        """
        self.system = system

    def __call__(
        self,
        time: Scalar = 0.0,
        check_types=False,
        error_collector: ErrorCollector = None,
    ) -> ContextBase:
        """Create a context object for the system.

        Args:
            time (Scalar):
                The initial simulation time for the context.  Can also be used
                to determine the dtype of the time variable. Defaults to 0.0 (a float).
            check_types (bool):
                Whether to perform basic type checking.  Should only be set to True
                when creating the root context.

        Returns:
            The created context object.
        """
        logger.debug("Creating context for %s", self.system.name)
        ctx = self.create_node_context()
        ctx = ctx.with_time(time)

        # At this point the call should be "untraced", meaning we can change
        # attributes of the owning system based on the context.  This is useful
        # when the system has an internal state with dtype or shape that must be
        # determined based on what it's connected to (see `DerivativeDiscrete` block
        # for an example).
        ctx = self.initialize_static_data(ctx)

        # Optionally, perform basic type checking by evaluating all the cache sources.
        # Systems are allowed to define any implementation-specific type checking.
        # Since this won't make sense on partially-constructed digrams, it should only
        # be done for the root context.
        if check_types:
            self.check_types(ctx, error_collector=error_collector)

        port_cache = {}
        for slot, port in enumerate(self.system._sorted_output_ports()):
            if port.default_value is None:
                # FIXME there are situations where we end up here, due to
                # changes between the original PR for the port cache and later
                # changes to fix param evaluation
                with ErrorCollector.context(error_collector):
                    port.default_value = port.calc(ctx)
            port_cache[slot] = port.default_value

        ctx = ctx.with_port_cache(port_cache)

        ctx = ctx.mark_initialized()
        return ctx

    @abc.abstractmethod
    def create_node_context(self) -> ContextBase:
        """Create a generic context for this system

        This will not perform any type checking or static analysis, but does initialize
        state and parameters, cache, etc.

        Returns:
            The created node context.
        """
        pass

    def initialize_static_data(self, root_context: ContextBase) -> ContextBase:
        """Perform any system-specific static analysis.

        For example, this could be used to determine the dtype of a system's internal
        state based on the types of its inputs.  This is called after the context is
        created, but before any type checking is performed.
        """
        return self.system.initialize_static_data(root_context)

    def check_types(
        self, root_context: ContextBase, error_collector: ErrorCollector = None
    ):
        """Perform basic type checking by evaluating cache sources.

        All cache sources (ports, ODE right-hand-side functions, etc) are evaluated
        to ensure that there are no shape mismatches, etc.  Sources with default values
        are skipped.  If any exceptions arise, they are caught and re-raised as a
        StaticError.

        Args:
            root_context: The root context object.

        Raises:
            StaticError: If any exceptions are raised during type checking.
        """
        system = self.system
        logger.debug("Cache sources: %s", system.callbacks)

        # Do any system-specific type checking
        system.check_types(root_context, error_collector=error_collector)

        for source in system.callbacks:
            if source.default_value is None:
                value = None
                try:
                    value = source.eval(root_context)

                    if value is None:
                        logger.error(
                            "Cache source %s was not initialized by source.eval", source
                        )

                except StaticError as exc:
                    with ErrorCollector.context(error_collector):
                        raise exc
                except BaseException as exc:
                    with ErrorCollector.context(error_collector):
                        raise StaticError(system=system) from exc

                logger.debug(
                    "    ---> check_types for %s returns %s with value: %s",
                    source,
                    root_context,
                    value,
                )


class LeafContextFactory(ContextFactory):
    """ContextFactory for leaf systems."""

    # Inherit docstring from ContextFactory
    def create_node_context(self) -> LeafContext:
        system: LeafSystem = self.system

        try:
            system.initialize(**system.parameters)
        except StaticError:
            raise
        except BaseException as exc:
            raise StaticError(system=system) from exc

        # Make sure the child system has a dependency graph so that we can
        # subscribe trackers to its ports and callbacks.
        system.create_dependency_graph()

        dynamic_parameters = {}
        for name, param in system.dynamic_parameters.items():
            dynamic_parameters[name] = param.get()

        state = system.create_state()

        logger.debug(
            "Created state %s and parameters %s for %s",
            state,
            system.parameters,
            system.name,
        )

        return LeafContext(
            owning_system=system,
            state=state,
            parameters=dynamic_parameters,
        )


class DiagramContextFactory(ContextFactory):
    """ContextFactory for diagram systems."""

    # Inherit docstring from ContextFactory
    def create_node_context(self) -> DiagramContext:
        system: Diagram = self.system

        subcontext_nodes = [
            sys.context_factory.create_node_context() for sys in system.nodes
        ]

        # Create the dependency graph for the diagram
        system.create_dependency_graph()

        system.check_no_algebraic_loops()

        subcontexts = OrderedDict()
        for ctx in subcontext_nodes:
            if isinstance(ctx, DiagramContext):
                subcontexts.update(ctx.subcontexts)
            else:
                subcontexts[ctx.owning_system.system_id] = ctx

        parameters = {}
        for name, param in system.parameters.items():
            parameters[name] = param.get()

        return DiagramContext(
            owning_system=system,
            subcontexts=subcontexts,
            parameters=parameters,
        )

    # Inherit docstring from ContextFactory
    def initialize_static_data(self, root_context: DiagramContext) -> DiagramContext:
        system: Diagram = self.system

        # First sort the systems according to whether they have cached computations.
        # These need to be done in the appropriate order.
        # Multiple events may refer to the same system, we need to keep the order
        # with regards to the last occuring event of a system.
        nodes = []
        seen = set()
        for cb in reversed(system.sorted_callbacks):
            if cb.system not in seen:
                seen.add(cb.system)
                nodes.append(cb.system)
        nodes = list(reversed(nodes))

        for sys in system.nodes:
            if sys not in seen:
                nodes.append(sys)

        for sys in nodes:
            root_context = sys.context_factory.initialize_static_data(root_context)

        from .diagram import Diagram

        if type(system).initialize_static_data is Diagram.initialize_static_data:
            # The default Diagram.initialize_static_data only runs the children
            # again, which were just initialized above in dependency order.
            return root_context
        return super().initialize_static_data(root_context)

    # Inherit docstring from ContextFactory
    def check_types(
        self, root_context: DiagramContext, error_collector: ErrorCollector = None
    ):
        system: Diagram = self.system
        for sys in system.nodes:
            logger.debug("**** Initializing cache for %s ****", sys.name)
            sys.context_factory.check_types(
                root_context,
                error_collector=error_collector,
            )
        super().check_types(
            root_context,
            error_collector=error_collector,
        )

    def __call__(
        self,
        time: Scalar = 0.0,
        check_types: bool = True,
        error_collector: ErrorCollector = None,
    ) -> ContextBase:
        # ctx = super().__call__(time)
        ctx = self.create_node_context()
        ctx = ctx.with_time(time)

        # At this point the call should be "untraced", meaning we can change
        # attributes of the owning system based on the context.  This is useful
        # when the system has an internal state with dtype or shape that must be
        # determined based on what it's connected to (see `DerivativeDiscrete` block
        # for an example).
        ctx = self.initialize_static_data(ctx)

        # Optionally, perform basic type checking by evaluating all the cache sources.
        # Systems are allowed to define any implementation-specific type checking.
        # Since this won't make sense on partially-constructed digrams, it should only
        # be done for the root context.
        # NOTE: Must check types only after the full graph has finished initializing in
        # order to be able to call the callbacks of ports.
        if check_types:
            from .error import DtypeMismatchError, ShapeMismatchError

            collected = len(error_collector.errors) if error_collector is not None else 0
            try:
                self.check_types(ctx, error_collector=error_collector)
            except (ShapeMismatchError, DtypeMismatchError) as exc:
                _locate_mismatch(exc, self.system, ctx)
                raise
            if error_collector is not None:
                for exc in error_collector.errors[collected:]:
                    if isinstance(exc, (ShapeMismatchError, DtypeMismatchError)):
                        _locate_mismatch(exc, self.system, ctx)

        port_cache = {}
        for slot, port in enumerate(self.system._sorted_output_ports()):
            if port.default_value is None:
                # FIXME there are situations where we end up here, due to
                # changes between the original PR for the port cache and later
                # changes to fix param evaluation
                with ErrorCollector.context(error_collector):
                    port.default_value = port.calc(ctx)
            port_cache[slot] = port.default_value

        ctx = ctx.with_port_cache(port_cache)

        ctx = ctx.mark_initialized()

        return ctx


def _driver(system, index):
    """The leaf output port that drives input ``index`` of ``system``,
    across subsystem boundaries; None if none does."""
    from .diagram import Diagram

    loc, parent = (system, index), system.parent
    while parent is not None:
        if loc in parent.connection_map:
            src, k = parent.connection_map[loc]
            while isinstance(src, Diagram):
                src, k = src._inv_output_port_map[k]
            return src.output_ports[k]
        if loc in parent._input_port_map:
            loc, parent = (parent, parent._input_port_map[loc]), parent.parent
            continue
        break
    return None


def _locate_mismatch(exc, root, context):
    """Fill in the input port where a shape or dtype mismatch was found, and
    trace the value upstream, through the blocks that pass it on unchanged
    (a direct feedthrough carrying the same shape or dtype), to the output
    port it starts at."""
    import numpy as np

    from .diagram import Diagram
    from .error import LoopItem, ShapeMismatchError

    if exc.origin is not None or not isinstance(root, Diagram) or exc.system_id is None:
        return
    block = next((s for s in root.leaf_systems or () if s.system_id == exc.system_id), None)
    if block is None:
        return
    shape_error = isinstance(exc, ShapeMismatchError)
    bad = exc.actual_shape if shape_error else exc.actual_dtype

    def carries(value):
        value = np.asarray(value)
        return tuple(value.shape) == tuple(bad) if shape_error else value.dtype == bad

    def value_of(port):
        try:
            return port.eval(context)
        except Exception:  # an input that cannot be evaluated is not the one
            return None

    receiving = None
    if exc.port_direction in (None, "in"):
        candidates = (
            [block.input_ports[exc.port_index]] if exc.port_index is not None else block.input_ports
        )
        receiving = next(
            (p for p in candidates if value_of(p) is not None and carries(value_of(p))), None
        )
    if receiving is None:
        return

    def item(port):
        return LoopItem(
            name_path=port.system.name_path, ui_id_path=port.system.ui_id_path,
            port_direction=port.direction, port_index=port.index,
        )

    path = [receiving]
    out = _driver(block, receiving.index)
    seen = set()
    while out is not None and id(out) not in seen:
        seen.add(id(out))
        path.append(out)
        leaf = out.system
        passing = [
            leaf.input_ports[u] for u, v in leaf.get_feedthrough()
            if v == out.index and value_of(leaf.input_ports[u]) is not None
            and carries(value_of(leaf.input_ports[u]))
        ]
        if not passing:
            break
        path.append(passing[0])
        out = _driver(leaf, passing[0].index)
    if len(path) < 2:
        return
    path.reverse()
    exc.port_index, exc.port_direction = receiving.index, "in"
    exc.path = [item(p) for p in path]
    exc.origin = exc.path[0]
