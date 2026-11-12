# SPDX-License-Identifier: MIT

"""Context classes for storing 'dynamic' data for the system (state, parameters, etc).

These should be created using ContextFactory classes by calling
`system.create_context()`. All contexts are immutable, so any changes should be made by
calling `context.with_*`, which will return a new context with the updated value.

DiagramContexts have the same basic interface as leaf contexts (e.g. `context.state`),
but they can also be indexed using system IDs to get the corresponding LeafContext.
This dict-like access is 'flat', meaning that all leaf contexts are at the same level,
regardless of their depth in the associated Diagram.

For example, if you have a diagram structured like

root[system_id=0]
|-- submodel[system_id=1]
|   |-- leaf1[system_id=2]
|   |-- leaf2[system_id=3]
|-- leaf3[system_id=4]

then the DiagramContext can be indexed with any of the _leaf_ system IDs (2, 3, or 4),
and the result will be a LeafContext. The intermediate submodel (1) does not have a
context of its own, since it cannot have any state or parameters.

In order to update an attribute of a leaf system that is a child of a diagram, you must
first get the LeafContext for that system, update the attribute, and then update the
DiagramContext with the new LeafContext using `with_subcontext`. For example:

```python
# Get the LeafContext for leaf1 from the root DiagramContext
leaf_context = root_context[2]

# Update the continuous state of leaf1
leaf_context = leaf_context.with_continuous_state(new_value)

# Update the root DiagramContext with the new LeafContext
root_context = root_context.with_subcontext(2, leaf_context)
```
"""

from __future__ import annotations
import abc

from typing import TYPE_CHECKING, List, Hashable, Mapping, Optional
from collections import OrderedDict
import dataclasses

import numpy as np

import jax.numpy as jnp
from jax import tree_util

from ..backend import numpy_api as npa
from .error import StaticParameterError
from .parameter import ParameterCache


def _coerce_param_for_jit_cache(orig_val, new_val):
    """Promote a Python scalar / 0-d numpy array to ``jnp.asarray`` matching the
    original parameter's dtype.

    Without this, ``ctx.with_parameter("k", 0.4)`` stores ``0.4`` as a Python
    float leaf in the context pytree; ``jax.jit`` then treats it as a concrete
    static argument and retraces from scratch on every distinct value, making
    naive parameter sweeps quadratic in N
    (T-008-followup-with-parameter-trace-cache).
    """
    if npa.active_backend != "jax":
        return new_val
    if isinstance(new_val, (bool, int, float, complex, np.generic, np.ndarray)):
        dtype = getattr(orig_val, "dtype", None)
        if dtype is not None:
            if getattr(orig_val, "weak_type", False) and np.ndim(new_val) == 0:
                # A parameter declared from a Python scalar is weakly typed, and
                # weak vs. strong is part of a compiled function's signature.
                # Keep the new value weak as well, or the first changed value
                # traces and compiles the whole kernel a second time.
                py_type = _PY_SCALAR_OF_KIND.get(np.dtype(dtype).kind)
                try:
                    weak = jnp.asarray(py_type(new_val)) if py_type else None
                except (TypeError, ValueError):
                    weak = None
                if weak is not None and weak.dtype == dtype:
                    return weak
            return jnp.asarray(new_val, dtype=dtype)
        return jnp.asarray(new_val)
    return new_val


_PY_SCALAR_OF_KIND = {"f": float, "i": int, "u": int, "c": complex, "b": bool}

if TYPE_CHECKING:
    from ..backend.typing import (
        ArrayLike,
        Array,  # Array (or possibly, nested containers of arrays)
        Scalar,  # float, int, or array with `shape=()`
    )
    from .system_base import SystemBase
    from .state import (
        LeafState,
        State,
        StateComponent,
        LeafStateComponent,
        Mode,
    )

    PortCache = Mapping[Hashable, Array]


__all__ = [
    "ContextBase",
    "LeafContext",
    "DiagramContext",
]


def _reject_port_key(key) -> None:
    """Raise a helpful error if a context is indexed with a port.

    ``context[some_output_port]`` is a common mistake — a context is keyed by
    *system id*, not by port. Indexing with an ``OutputPort`` / ``InputPort``
    otherwise surfaces a confusing "System ID ... not found" assertion. Detect
    the port (by duck-typing, to avoid a circular import) and point the user at
    ``port.eval(context)`` instead. (T-B2-followup-context-port-key)
    """
    # An InputPort / OutputPort exposes ``.eval`` and ``.system``; a system id
    # (the valid key type) does not.
    if hasattr(key, "eval") and hasattr(key, "system") and hasattr(key, "direction"):
        name = getattr(key, "name", repr(key))
        direction = getattr(key, "direction", "")
        if direction == "out":
            raise TypeError(
                f"Context is keyed by system id, not by port. To read output "
                f"port {name!r}, call `port.eval(context)` (e.g. "
                f"`results.context` → `my_block.output_ports[i].eval(context)`), "
                f"not `context[port]`."
            )
        raise TypeError(
            f"Context is keyed by system id, not by port. You indexed it with "
            f"input port {name!r}; index by a system id (e.g. "
            f"`context[block.system_id]`) or read an output via "
            f"`block.output_ports[i].eval(context)`."
        )


@dataclasses.dataclass(frozen=True)
class ContextBase(metaclass=abc.ABCMeta):
    """Context object containing state, parameters, etc for a system.

    NOTE: Type hints in ContextBase indicate the union between what would be returned
    by a LeafContext and a DiagramContext. See type hints of the subclasses for
    the specific argument and return types.

    Attributes:
        owning_system (SystemBase):
            The owning system of the context.
        time (Scalar):
            The time associated with the context. Will be None unless the context
            is the root context.
        is_initialized (bool):
            Flag indicating if the context is initialized. This should only be set
            by the ContextFactory during creation.
        static_key (Hashable):
            What a program traced for this context depends on besides values:
            the static-parameter epoch and the order in which the system
            evaluates its output ports when the root context was created (see
            ``SystemBase._structure_key``). It is part of the context's
            structure, not a value, so a compiled function is traced again
            when it is handed a context made for another configuration,
            instead of running the program it compiled for the old one.
    """

    owning_system: SystemBase
    time: Optional[Scalar] = None
    is_initialized: bool = False
    parameters: Optional[Mapping[str, Array]] = None
    port_cache: Optional[PortCache] = None
    static_key: Hashable = None

    @abc.abstractmethod
    def __getitem__(self, key: Hashable) -> LeafContext:
        """Get the subcontext associated with the given system ID.

        For leaf contexts, this will return `self`, but the method is provided
        so that there is a consistent interface for working with either an
        individual LeafSystem or tree-structured Diagram.

        For nested diagrams, intermediate diagrams do not have associated contexts,
        so indexing will fail.
        """
        pass

    @abc.abstractmethod
    def with_subcontext(self, key: Hashable, ctx: LeafContext) -> ContextBase:
        """Create a copy of this context, replacing the specified subcontext."""
        pass

    def with_time(self, value: Scalar) -> ContextBase:
        """Create a copy of this context, replacing time with the given value.

        This should only be called on the root context, since it is expected that all
        subcontexts will have a time value of None to avoid any conflicts.
        """
        return dataclasses.replace(self, time=value)

    @property
    @abc.abstractmethod
    def state(self) -> State:
        pass

    @abc.abstractmethod
    def with_state(self, state: State) -> ContextBase:
        """Create a copy of this context, replacing the entire state."""
        pass

    @abc.abstractmethod
    def with_new_state(self) -> ContextBase:
        """Create a copy of this context, replacing the state with a new state."""
        pass

    @property
    @abc.abstractmethod
    def continuous_state(self) -> StateComponent:
        pass

    @abc.abstractmethod
    def with_continuous_state(self, value: StateComponent) -> ContextBase:
        """Create a copy of this context, replacing the continuous state."""
        pass

    @property
    @abc.abstractmethod
    def num_continuous_states(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def has_continuous_state(self) -> bool:
        pass

    @property
    @abc.abstractmethod
    def discrete_state(self) -> StateComponent:
        pass

    @abc.abstractmethod
    def with_discrete_state(self, value: StateComponent) -> ContextBase:
        """Create a copy of this context, replacing the discrete state."""
        pass

    @property
    @abc.abstractmethod
    def num_discrete_states(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def has_discrete_state(self) -> bool:
        pass

    @property
    @abc.abstractmethod
    def mode(self) -> Mode:
        pass

    @property
    @abc.abstractmethod
    def has_mode(self) -> bool:
        pass

    @abc.abstractmethod
    def with_mode(self, value: Mode) -> ContextBase:
        """Create a copy of this context, replacing the mode."""
        pass

    def mark_initialized(self) -> ContextBase:
        return dataclasses.replace(
            self, is_initialized=True, static_key=self.owning_system._structure_key()
        )

    @abc.abstractmethod
    def with_updated_parameters(self) -> ContextBase:
        """Create a copy of this context, updating all parameters to their current values."""
        pass

    def with_parameter(self, name: str, value: ArrayLike) -> ContextBase:
        """Create a copy of this context, replacing the specified parameter."""
        return self.with_parameters({name: value})

    @abc.abstractmethod
    def with_parameters(self, new_parameters: Mapping[str, ArrayLike]) -> ContextBase:
        """Create a copy of this context, replacing only the specified parameters."""
        pass

    def with_port_cache(self, cache: PortCache) -> ContextBase:
        return dataclasses.replace(self, port_cache=cache)

    def with_port_cache_entry(self, key: Hashable, val: Array) -> ContextBase:
        return dataclasses.replace(self, port_cache={**self.port_cache, key: val})

    def refresh_port_cache(self) -> ContextBase:
        if not self.owning_system.cache_enabled:
            return self
        return self.owning_system.recompute_port_cache(self)


@dataclasses.dataclass(frozen=True)
class LeafContext(ContextBase):
    state: Optional[LeafState] = None

    @property
    def system_id(self) -> Hashable:
        return self.owning_system.system_id

    def __getitem__(self, key: Hashable) -> LeafContext:
        """Dummy indexing for compatibility with DiagramContexts, returning self."""
        _reject_port_key(key)
        assert key == self.system_id, f"Attempting to get subcontext {key} from {self}"
        return self

    def with_subcontext(self, key: Hashable, ctx: LeafContext) -> LeafContext:
        """Dummy replacement for compatibility with DiagramContexts, returning ctx."""
        assert (
            key == self.system_id
        ), f"System ID {key} does not match leaf ID {self.system_id}"
        assert (
            key == ctx.system_id
        ), f"System ID {key} does not match leaf ID {ctx.system_id}"
        return ctx

    def __repr__(self) -> str:
        return f"{type(self).__name__}(sys={self.system_id})"

    def with_state(self, state: LeafState) -> LeafContext:
        return dataclasses.replace(self, state=state)

    @property
    def continuous_state(self) -> LeafStateComponent:
        return self.state.continuous_state

    def with_continuous_state(self, value: LeafStateComponent) -> LeafContext:
        return dataclasses.replace(self, state=self.state.with_continuous_state(value))

    @property
    def num_continuous_states(self) -> int:
        return self.state.num_continuous_states

    @property
    def has_continuous_state(self) -> bool:
        return self.state.has_continuous_state

    @property
    def discrete_state(self) -> LeafStateComponent:
        return self.state.discrete_state

    def with_discrete_state(self, value: LeafStateComponent) -> LeafContext:
        return dataclasses.replace(self, state=self.state.with_discrete_state(value))

    @property
    def num_discrete_states(self) -> int:
        return self.state.num_discrete_states

    @property
    def has_discrete_state(self) -> bool:
        return self.state.has_discrete_state

    @property
    def mode(self) -> int:
        return self.state.mode

    @property
    def has_mode(self) -> bool:
        return self.state.has_mode

    def with_mode(self, value: int) -> LeafContext:
        return dataclasses.replace(self, state=self.state.with_mode(value))

    @property
    def cache(self) -> tuple[Array]:
        return self.state.cache

    @property
    def num_cached_values(self) -> int:
        return self.state.num_cached_values

    @property
    def has_cache(self) -> bool:
        return self.state.has_cache

    def with_cached_value(self, index: int, value: Array) -> LeafContext:
        return dataclasses.replace(
            self, state=self.state.with_cached_value(index, value)
        )

    def with_updated_parameters(self) -> ContextBase:
        params = self.owning_system.dynamic_parameters
        new_parameters = {}
        for name, param in params.items():
            new_parameters[name] = param.get()
        return dataclasses.replace(self, parameters=new_parameters)

    def with_new_state(self) -> ContextBase:
        """Create a copy of this context with the default state its parameters give.

        The state is computed from this context's parameter values; the block
        keeps its declared values and the defaults they give.
        """
        system = self.owning_system
        declared = system.dynamic_parameters
        overrides = {
            declared[name]: value
            for name, value in self.parameters.items()
            if name in declared
        }
        # ``create_state`` stores the defaults it computes in the block (its
        # attributes, its default cache, its ports' default values); put back
        # what was there so no context value, or tracer, stays in the block.
        attributes = dict(system.__dict__)
        cache = list(system._default_cache)
        port_defaults = [(port, port.default_value) for port in system.output_ports]
        try:
            with ParameterCache.overrides(overrides):
                state = system.create_state()
        finally:
            system.__dict__.clear()
            system.__dict__.update(attributes)
            system._default_cache[:] = cache
            for port, value in port_defaults:
                port.default_value = value
        return dataclasses.replace(self, state=state)

    def with_parameters(self, new_parameters: Mapping[str, ArrayLike]) -> ContextBase:
        """Create a copy of this context, replacing only the specified parameters.

        The block's own parameters are not changed: its declared values stay
        what the next ``create_context`` starts from.
        """
        parameters = {**self.parameters}
        declared = self.owning_system.dynamic_parameters
        overrides = {
            declared[name]: _coerce_param_for_jit_cache(parameters.get(name), value)
            for name, value in new_parameters.items()
        }
        with ParameterCache.overrides(overrides):
            for name in new_parameters:
                parameters[name] = declared[name].get()
        return dataclasses.replace(self, parameters=parameters)

    def _with_affected_parameters(self, affected) -> ContextBase:
        """Re-read the parameters in ``affected`` (inside an override scope)."""
        declared = self.owning_system.dynamic_parameters
        parameters = {
            name: (declared[name].get() if declared.get(name) in affected else v)
            for name, v in self.parameters.items()
        }
        return dataclasses.replace(self, parameters=parameters)


@dataclasses.dataclass(frozen=True)
class DiagramContext(ContextBase):
    subcontexts: OrderedDict[Hashable, LeafContext] = dataclasses.field(
        default_factory=OrderedDict
    )

    def _check_key(self, key: Hashable) -> None:
        _reject_port_key(key)
        assert key == self.owning_system.system_id or key in self.subcontexts, (
            f"System ID {key} not found in DiagramContext {self}.\nIf this ID "
            "references an intermediate diagram, note that intermediate diagrams do "
            "not have associated contexts. Only the root diagram and leaf systems have "
            "contexts."
        )

    def __getitem__(self, key: Hashable) -> LeafContext:
        self._check_key(key)
        if key == self.owning_system.system_id:
            return self
        return self.subcontexts[key]

    def find_context_with_path(self, path: list[str]) -> ContextBase:
        system = self.owning_system.find_system_with_path(path)
        if system is None:
            raise ValueError(
                f"No system with path {path} found in {self.owning_system}"
            )
        return self[system.system_id]

    def with_subcontext(self, key: Hashable, ctx: LeafContext) -> DiagramContext:
        self._check_key(key)
        subcontexts = self.subcontexts.copy()
        subcontexts[key] = ctx
        return dataclasses.replace(self, subcontexts=subcontexts)

    #
    # Simulation interface
    #
    @property
    def state(self) -> Mapping[Hashable, LeafState]:
        return OrderedDict(
            {system_id: subctx.state for system_id, subctx in self.subcontexts.items()}
        )

    @property
    def continuous_subcontexts(self) -> List[LeafContext]:
        return [
            subctx
            for subctx in self.subcontexts.values()
            if subctx.has_continuous_state
        ]

    @property
    def continuous_state(self) -> List[Array]:
        return [subctx.continuous_state for subctx in self.continuous_subcontexts]

    def with_continuous_state(self, sub_xcs: List[Array]) -> DiagramContext:
        # Shallow copy the subcontexts - only modify the ones that have continuous states
        new_subcontexts = self.subcontexts.copy()
        for subctx, sub_xc in zip(self.continuous_subcontexts, sub_xcs):
            new_subcontexts[subctx.system_id] = subctx.with_continuous_state(sub_xc)
        return dataclasses.replace(self, subcontexts=new_subcontexts)

    @property
    def num_continuous_states(self) -> int:
        return sum(
            [subctx.num_continuous_states for subctx in self.subcontexts.values()]
        )

    @property
    def has_continuous_state(self) -> bool:
        return self.num_continuous_states > 0

    @property
    def discrete_subcontexts(self) -> List[LeafContext]:
        return [
            subctx for subctx in self.subcontexts.values() if subctx.has_discrete_state
        ]

    @property
    def discrete_state(self) -> List[List[Array]]:
        return [subctx.discrete_state for subctx in self.discrete_subcontexts]

    def with_discrete_state(self, sub_xds: List[List[Array]]) -> DiagramContext:
        # Shallow copy the subcontexts - only modify the ones that have discrete states
        new_subcontexts = self.subcontexts.copy()
        for subctx, sub_xd in zip(self.discrete_subcontexts, sub_xds):
            new_subcontexts[subctx.system_id] = subctx.with_discrete_state(sub_xd)
        return dataclasses.replace(self, subcontexts=new_subcontexts)

    @property
    def num_discrete_states(self) -> int:
        return sum([subctx.num_discrete_states for subctx in self.subcontexts.values()])

    @property
    def has_discrete_state(self) -> bool:
        return self.num_discrete_states > 0

    @property
    def mode_subcontexts(self) -> List[LeafContext]:
        return [subctx for subctx in self.subcontexts.values() if subctx.has_mode]

    @property
    def mode(self) -> List[int]:
        return [subctx.mode for subctx in self.mode_subcontexts]

    def with_mode(self, sub_modes: List[int]) -> DiagramContext:
        new_subcontexts = self.subcontexts.copy()
        for subctx, sub_mode in zip(self.mode_subcontexts, sub_modes):
            new_subcontexts[subctx.system_id] = subctx.with_mode(sub_mode)
        return dataclasses.replace(self, subcontexts=new_subcontexts)

    @property
    def has_mode(self) -> bool:
        return any([subctx.has_mode for subctx in self.subcontexts.values()])

    def with_state(self, sub_states: Mapping[Hashable, LeafState]) -> DiagramContext:
        new_subcontexts = OrderedDict()
        for system_id, sub_state in sub_states.items():
            new_subcontexts[system_id] = dataclasses.replace(
                self.subcontexts[system_id], state=sub_state
            )
        return dataclasses.replace(self, subcontexts=new_subcontexts)

    def with_new_state(self) -> ContextBase:
        new_subcontexts = OrderedDict()
        for system_id, subctx in self.subcontexts.items():
            new_subcontexts[system_id] = subctx.with_new_state()
        return dataclasses.replace(self, subcontexts=new_subcontexts)

    def with_updated_parameters(self) -> ContextBase:
        new_parameters = {
            name: param.get()
            for name, param in self.owning_system.dynamic_parameters.items()
        }
        new_subcontexts = {}
        for k, v in self.subcontexts.items():
            new_subcontexts[k] = v.with_updated_parameters()

        return dataclasses.replace(
            self, subcontexts=new_subcontexts, parameters=new_parameters
        )

    def with_parameters(self, new_parameters: Mapping[str, ArrayLike]) -> ContextBase:
        """Create a copy of this context, replacing only the specified parameters."""
        parameters = {**self.parameters}

        # First validate that all parameters exist and are dynamic
        for name, value in new_parameters.items():
            if name not in self.owning_system.dynamic_parameters:
                raise ValueError(
                    f"Parameter {name} not found in {self.owning_system.name}"
                )
            param = self.owning_system.dynamic_parameters[name]

            if param.static_dependents:
                static_dependents = ", ".join(
                    [f"{dep.system.name}" for dep in param.static_dependents]
                )
                raise StaticParameterError(
                    f"Parameter {name} is used in static parameters"
                    " and cannot be updated dynamically. Please create a new context."
                    f" Static dependents in blocks: {static_dependents}"
                )

        declared = self.owning_system.dynamic_parameters
        overrides = {
            declared[name]: _coerce_param_for_jit_cache(parameters.get(name), value)
            for name, value in new_parameters.items()
        }
        # Recompute the replaced parameters and everything computed from them
        # (expressions in blocks below); the declared values stay unchanged.
        with ParameterCache.overrides(overrides) as affected:
            return self._with_affected_parameters(affected)

    def _with_affected_parameters(self, affected) -> ContextBase:
        """Re-read the parameters in ``affected`` (inside an override scope)."""
        declared = self.owning_system.dynamic_parameters
        parameters = {
            name: (declared[name].get() if declared.get(name) in affected else v)
            for name, v in self.parameters.items()
        }
        subcontexts = OrderedDict(
            (k, v._with_affected_parameters(affected))
            for k, v in self.subcontexts.items()
        )
        return dataclasses.replace(
            self, subcontexts=subcontexts, parameters=parameters
        )


#
# Register as custom pytree nodes
#    https://jax.readthedocs.io/en/latest/pytrees.html#extending-pytrees
#
# Even though this is a JAX utility, it can also be useful for generally working
# with tree-structured data, so we can also use these with other math backends.
#
def _leaf_context_flatten(context: LeafContext):
    children = (
        context.state,
        context.parameters,
        context.time,
        context.port_cache,
    )
    aux_data = (
        context.owning_system,
        context.is_initialized,
        context.static_key,
    )
    return children, aux_data


def _leaf_context_unflatten(aux_data, children):
    owning_system, is_initialized, static_key = aux_data
    state, parameters, time, port_cache = children
    return LeafContext(
        owning_system=owning_system,
        is_initialized=is_initialized,
        static_key=static_key,
        state=state,
        parameters=parameters,
        time=time,
        port_cache=port_cache,
    )


tree_util.register_pytree_node(
    LeafContext,
    _leaf_context_flatten,
    _leaf_context_unflatten,
)


def _diagram_context_flatten(context: DiagramContext):
    keys = context.subcontexts.keys()
    vals = list(context.subcontexts.values())
    children = (
        vals,
        context.time,
        context.parameters,
        context.port_cache,
    )
    aux_data = (
        keys,
        context.owning_system,
        context.is_initialized,
        context.static_key,
    )
    return children, aux_data


def _diagram_context_unflatten(aux_data, children):
    keys, owning_system, is_initialized, static_key = aux_data
    vals, time, parameters, port_cache = children
    subcontexts = OrderedDict(zip(keys, vals))
    return DiagramContext(
        owning_system=owning_system,
        is_initialized=is_initialized,
        static_key=static_key,
        subcontexts=subcontexts,
        parameters=parameters,
        time=time,
        port_cache=port_cache,
    )


tree_util.register_pytree_node(
    DiagramContext,
    _diagram_context_flatten,
    _diagram_context_unflatten,
)
