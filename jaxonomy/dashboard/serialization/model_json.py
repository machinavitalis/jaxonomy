# SPDX-License-Identifier: MIT

"""
This module contains types that map directly to Jaxonomy's JSON model format.
"""

import dataclasses
import typing
import warnings
from typing import Optional
from uuid import uuid4

# FIXME DataClassJsonMixin outputs null which is not compatible with the frontend
# in some cases (checks against undefined).
from dataclasses_json import DataClassJsonMixin, config, dataclass_json

from jaxonomy.simulation import ResultsOptions, SimulatorOptions
from .ui_types import ToApiMixin


# The use of uuid.UUID causes issues with json [de]serialization, so we instead
# use str everywhere, and this type name is just for clarity.
UUID = str


@dataclass_json
@dataclasses.dataclass
class Port:
    node: UUID
    port: int
    port_side: Optional[str] = None


@dataclass_json
@dataclasses.dataclass
class Link:
    uuid: Optional[UUID] = None
    src: Optional[Port] = None
    dst: Optional[Port] = None
    uiprops: Optional[dict] = None


@dataclass_json
@dataclasses.dataclass
class Parameter:
    value: str
    is_string: Optional[bool] = False
    # The value's physical unit, as ``parse_unit`` reads it; written only
    # when there is one, so a document without units is unchanged.
    units: Optional[str] = dataclasses.field(
        default=None, metadata=config(exclude=lambda v: v is None)
    )


@dataclass_json
@dataclasses.dataclass
class IOPortVariant:
    variant_kind: Optional[str] = None  # acausal
    acausal_domain: Optional[str] = None  # electrical, rotational, translational


@dataclass_json
@dataclasses.dataclass
class IOPort:
    name: str
    record: Optional[bool] = None  # record_mode='all' ignores this
    parameters: Optional[dict[str, Parameter]] = dataclasses.field(default_factory=dict)

    # Maybe be enhanced at load time (WIP)
    # index: int = None

    # UI props
    kind: Optional[str] = "static"  # static or dynamic
    variant: Optional[IOPortVariant] = dataclasses.field(default_factory=dict)
    # The signal's physical unit, written only when the port declares one.
    units: Optional[str] = dataclasses.field(
        default=None, metadata=config(exclude=lambda v: v is None)
    )
    # The signal's dtype and shape at the model's start, written only when
    # the document is exported with ``port_types=True``.
    dtype: Optional[str] = dataclasses.field(
        default=None, metadata=config(exclude=lambda v: v is None)
    )
    shape: Optional[list[int]] = dataclasses.field(
        default=None, metadata=config(exclude=lambda v: v is None)
    )


@dataclass_json
@dataclasses.dataclass
class Node:
    name: str
    type: str
    uuid: UUID
    inputs: list[IOPort] = dataclasses.field(default_factory=list)
    outputs: list[IOPort] = dataclasses.field(default_factory=list)
    parameters: dict[str, Parameter] = dataclasses.field(default_factory=dict)
    submodel_reference_uuid: Optional[UUID] = None
    state_machine_diagram_id: Optional[UUID] = None
    time_mode: Optional[str] = "agnostic"

    # UI props
    uiprops: Optional[dict] = None


@dataclass_json
@dataclasses.dataclass
class Diagram:
    links: list[Link]
    nodes: list[Node]
    uuid: UUID = dataclasses.field(default_factory=lambda: str(uuid4()))
    annotations: Optional[list[dict]] = None

    def find_node(self, uuid: str):
        for node in self.nodes:
            if node.uuid == uuid:
                return node


@dataclass_json
@dataclasses.dataclass
class Reference:
    diagram_uuid: UUID


@dataclass_json
@dataclasses.dataclass
class ParameterDefinition:
    name: str
    default_value: str
    uuid: Optional[UUID] = dataclasses.field(default_factory=lambda: str(uuid4()))
    # display_name: Optional[str] = None
    # description: Optional[str] = None


@dataclass_json
@dataclasses.dataclass
class WorkspaceDataFile:
    file_name: str


@dataclass_json
@dataclasses.dataclass
class Workspace:
    init_scripts: Optional[list[WorkspaceDataFile]] = dataclasses.field(
        default_factory=list
    )


@dataclass_json
@dataclasses.dataclass
class SolverConfig:
    method: Optional[str] = "non-stiff"
    max_step: Optional[float] = 1e6
    min_step: Optional[float] = 0
    relative_tolerance: Optional[float] = 1e-3
    absolute_tolerance: Optional[float] = 1e-6
    max_checkpoints: Optional[int] = 16


@dataclass_json
@dataclasses.dataclass
class Configuration:
    stop_time: Optional[float] = 10.0
    start_time: Optional[float] = 0.0
    sample_time: Optional[float] = 0.1
    numerical_backend: Optional[str] = "auto"  # one of "auto", "numpy", "jax"
    solver: Optional[SolverConfig] = dataclasses.field(default_factory=SolverConfig)
    max_major_steps: Optional[int] = None
    sim_output_mode: Optional[str] = "auto"
    max_results_interval: Optional[float] = None
    fixed_results_interval: Optional[float] = None
    record_mode: Optional[str] = "all"  # "all" or "selected"
    workspace: Optional[Workspace] = dataclasses.field(default_factory=Workspace)

    @staticmethod
    def from_jaxonomy_config(
        sim_options: SimulatorOptions,
        results_options: ResultsOptions,
        stop_time: float = 10.0,
        sample_time: float = 0.1,
        workspace: Workspace = None,
    ):
        return Configuration(
            record_mode="all",
            solver=SolverConfig(
                method=sim_options.ode_solver_method,
                absolute_tolerance=sim_options.atol,
                relative_tolerance=sim_options.rtol,
                min_step=sim_options.min_minor_step_size,
                max_step=sim_options.max_minor_step_size,
                max_checkpoints=sim_options.max_checkpoints,
            ),
            sample_time=sample_time,
            stop_time=stop_time,
            max_major_steps=sim_options.max_major_steps,
            sim_output_mode=results_options.mode.name,
            max_results_interval=results_options.max_results_interval,
            fixed_results_interval=results_options.fixed_results_interval,
            numerical_backend=sim_options.math_backend,
            workspace=workspace or Workspace(),
        )


@dataclass_json
@dataclasses.dataclass
class Subdiagrams:
    diagrams: dict[UUID, Diagram]
    references: dict[UUID, Reference]

    def get_diagram(self, group_block_uuid: UUID) -> Diagram:
        diagram_uuid = self.references[group_block_uuid].diagram_uuid
        return self.diagrams[diagram_uuid]


@dataclass_json
@dataclasses.dataclass
class StateMachineState:
    name: str = None
    uuid: UUID = None
    exit_priority_list: list[str] = None
    uiprops: Optional[dict] = None


@dataclass_json
@dataclasses.dataclass
class StateMachineTransition:
    uuid: UUID = None
    guard: str = None
    actions: list[str] = None
    destNodeId: str = None  # pylint: disable=invalid-name
    sourceNodeId: str = None  # pylint: disable=invalid-name
    uiprops: Optional[dict] = None


@dataclass_json
@dataclasses.dataclass
class StateMachineEntryPoint:
    actions: list[str] = None
    dest_id: str = None

    # UI props
    dest_coord: int = None
    dest_side: str = None


@dataclass_json
@dataclasses.dataclass
class StateMachine:
    uuid: UUID = None
    links: list[StateMachineTransition] = None
    nodes: list[StateMachineState] = None
    entry_point: StateMachineEntryPoint = None
    # The chart document of a machine in chart form (docs/state_charts.md),
    # which then has no nodes, links or entry point. Left out of a flat
    # machine's document, so those are written as before.
    chart: Optional[dict] = dataclasses.field(
        default=None, metadata=config(exclude=lambda value: value is None)
    )


@dataclasses.dataclass
class Model(DataClassJsonMixin, ToApiMixin):  # explicit inheritance makes pylint happy
    # intended to load model.json and submodel-uuid.ver.json
    diagram: Diagram
    subdiagrams: Subdiagrams = dataclasses.field(
        default_factory=lambda: Subdiagrams({}, {})
    )
    state_machines: Optional[dict[UUID, StateMachine]] = dataclasses.field(
        default_factory=dict
    )
    parameters: Optional[dict[str, Parameter]] = dataclasses.field(default_factory=dict)
    parameter_definitions: Optional[list[ParameterDefinition]] = dataclasses.field(
        default_factory=list
    )
    configuration: Optional[Configuration] = dataclasses.field(
        default_factory=Configuration
    )
    schema_version: int = 1

    kind: Optional[str] = "Model"
    uuid: Optional[UUID] = dataclasses.field(default_factory=lambda: str(uuid4()))
    name: Optional[str] = dataclasses.field(default_factory=lambda: "root")
    version: Optional[int] = 1  # used by models
    edit_id: Optional[str] = None  # used by ref submodels

    # TODO:
    # submodel_configuration

    # FIXME API still uses "submodels" instead of "subdiagrams"
    @classmethod
    def from_dict(cls, kvs, *, infer_missing=False, legacy_subdiagrams_name=True):
        if legacy_subdiagrams_name:
            if "submodels" in kvs and "subdiagrams" not in kvs:
                kvs["subdiagrams"] = kvs.pop("submodels")
        if infer_missing:
            return super().from_dict(kvs, infer_missing=infer_missing)
        return _decode_instance(cls, kvs)

    def to_dict(self, encode_json=False, legacy_subdiagrams_name=True):
        d = super().to_dict(encode_json=encode_json)
        if legacy_subdiagrams_name:
            if "subdiagrams" in d and "submodels" not in d:
                d["submodels"] = d.pop("subdiagrams")
        return d


# A decoder per dataclass, built once from its type hints, with the rules
# ``dataclasses_json`` applies (``DataClassJsonMixin.from_dict``): a missing
# field takes its default, which is decoded like a given value; a scalar is
# coerced to its annotated type; unknown keys are dropped; ``None`` in a field
# that is not optional is kept, with its warning. ``from_dict`` resolves the
# type hints of every field of every node instead, a large share of a load.
_DECODERS: dict = {}
_PLANS: dict = {}


def _identity(value):
    return value


def _is_optional_type(tp) -> bool:
    return tp is typing.Any or (
        typing.get_origin(tp) is typing.Union and type(None) in typing.get_args(tp)
    )


def _decoder(tp):
    """``value -> decoded value`` for the annotation ``tp``."""
    if tp in _DECODERS:
        return _DECODERS[tp]
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        def fn(value, _cls=tp):
            return _decode_instance(_cls, value)
    elif origin is typing.Union:
        options = [a for a in args if a is not type(None)]
        if len(options) != 1:
            raise TypeError(f"no decoder for {tp!r}")
        inner = _decoder(options[0])

        def fn(value, _inner=inner):
            return None if value is None else _inner(value)
    elif tp is list or origin is list:
        inner = _decoder(args[0]) if args else _identity

        def fn(value, _inner=inner):
            return [_inner(x) for x in value]
    elif tp is dict or origin is dict:
        key, val = (_decoder(args[0]), _decoder(args[1])) if args else (_identity, _identity)

        def fn(value, _key=key, _val=val):
            return {_key(k): _val(v) for k, v in value.items()}
    elif tp in (int, float, str, bool):
        def fn(value, _tp=tp):
            return value if isinstance(value, _tp) else _tp(value)
    elif tp is typing.Any:
        fn = _identity
    else:
        raise TypeError(f"no decoder for {tp!r}")
    _DECODERS[tp] = fn
    return fn


def _plan(cls):
    if cls not in _PLANS:
        hints = typing.get_type_hints(cls)
        plan = []
        for f in dataclasses.fields(cls):
            if not f.init:
                continue
            tp = hints[f.name]
            if dataclasses.is_dataclass(tp):
                def decode(value, _cls=tp):
                    return value if dataclasses.is_dataclass(value) else _decode_instance(_cls, value)
            else:
                decode = _decoder(tp)
            plan.append((f.name, f.default, f.default_factory, decode, _is_optional_type(tp)))
        _PLANS[cls] = plan
    return _PLANS[cls]


def _decode_instance(cls, kvs):
    if isinstance(kvs, cls):
        return kvs
    init_kwargs = {}
    for name, default, factory, decode, optional in _plan(cls):
        if name in kvs:
            value = kvs[name]
        elif default is not dataclasses.MISSING:
            value = default
        elif factory is not dataclasses.MISSING:
            value = factory()
        else:
            raise KeyError(name)
        if value is None:
            if not optional:
                warnings.warn(
                    f"'NoneType' object value of non-optional type {name} "
                    f"detected when decoding {cls.__name__}.",
                    RuntimeWarning,
                )
            init_kwargs[name] = None
        else:
            init_kwargs[name] = decode(value)
    return cls(**init_kwargs)
