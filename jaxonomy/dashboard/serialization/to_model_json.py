# SPDX-License-Identifier: MIT

"""This file contains conversion logic from jaxonomy to jaxonomy model.json.
Jaxonomy model.json to jaxonomy conversion is done in model_interface.py.

Exporting the same diagram twice yields the same document: every id that is
not carried by the diagram (`ui_id`) is derived from the node's path from the
root, so the output is a function of the diagram's structure and parameters
only (DEC-025 addresses nodes by parent path).

Two block families are written in the form the loader reads rather than as
the leaf the diagram holds:

- a `StateMachine` block is a `core.StateMachine` node plus its definition
  (states, transitions, guard and action source) under `Model.state_machines`,
  taken from the block's `definition`;
- a compiled `AcausalSystem` is written as the component nodes and links it
  was compiled from (`acausal.<domain>.<Component>` kinds), which the loader
  compiles again into one `AcausalSystem`.

A container block (`EnabledSubsystem`, `TriggeredSubsystem`,
`ZeroCrossingTriggeredSubsystem`) is written as its node plus its submodel
diagram, held under `submodels` and referenced by the node's uuid as a
`core.Group`'s sub-diagram is. A nonlinear Kalman filter built with
`for_continuous_plant` (`ExtendedKalmanFilter`, `UnscentedKalmanFilter`) is
written the same way, its plant as the sub-diagram and the arguments it was
built from as the node's parameters.

A `TruthTable`'s rows are written as JSON text in its `rows` parameter, which
the loader parses with `json` and never evaluates; so are the ports,
parameters, variables and equations of an `EquationComponent`, an
`acausal.Component` node (DEC-036). A block made by `RateTransition` is
written as a `core.RateTransition` node with the rates and hold it was made
from, rather than as the hold, decimator or delay it chose.
"""

import copy
import contextvars
import dataclasses
import json
import logging
import warnings
from uuid import NAMESPACE_OID, uuid5

import numpy as np

from jaxonomy.dashboard.serialization.model_json import (
    Configuration,
    Diagram,
    Link,
    Model,
    Node,
    Parameter,
    ParameterDefinition,
    Port,
    Reference,
    StateMachine as StateMachineDefinition,
    StateMachineEntryPoint,
    StateMachineState,
    StateMachineTransition,
    Subdiagrams,
)
from jaxonomy.dashboard.serialization.from_model_json import CURRENT_SCHEMA_VERSION
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.acausal.acausal_compiler import AcausalSystem
from jaxonomy.acausal.component_library.base import SymKind
from jaxonomy.acausal.component_library.equation_component import EquationComponent
from jaxonomy.library.ros2 import _attr2name
from jaxonomy.framework import (
    Diagram as JaxonomyDiagram,
    Parameter as SystemParameter,
    SystemBase,
    SystemCallback,
)
from jaxonomy.library import (
    CustomJaxBlock,
    Demultiplexer,
    Demux,
    PyTorch,
    TensorFlow,
    IOPort,
    MLP,
    PID,
    RandomNumber,
    ReduceBlock,
    ReferenceSubdiagram,
    Ros2Publisher,
    Ros2Subscriber,
    RuntimeAssurance,
    StateMachine,
    TransferFunction,
    TransferFunctionDiscrete,
    TruthTable,
    VideoSink,
)

logger = logging.getLogger(__name__)

# Map of jaxonomy block param names to jaxonomy block param names.
_PARAM_NAME_MAP = {
    "Integrator": {
        "initial_state": "initial_states",
    },
    "IntegratorDiscrete": {
        "initial_state": "initial_states",
    },
    "PIDDiscrete": {
        "kp": "Kp",
        "ki": "Ki",
        "kd": "Kd",
    },
    "PID": {
        "kp": "Kp",
        "ki": "Ki",
        "kd": "Kd",
        "n": "N",
    },
    "TransferFunction": {
        "num": "numerator_coefficients",
        "den": "denominator_coefficients",
    },
    "TransferFunctionDiscrete": {
        "num": "numerator_coefficients",
        "den": "denominator_coefficients",
    },
    "LTISystem": {
        "initialize_states": "initial_states",
    },
    "LTISystemDiscrete": {
        "initialize_states": "initial_states",
    },
}

_NODE_NAMESPACE = uuid5(NAMESPACE_OID, "jaxonomy.model_json.node")

_VIDEO_SINK_DIRECTORY = "artifacts/"


class IOPortExportError(Exception):
    pass


class StateMachineExportError(Exception):
    """A StateMachine block has no definition to write."""


class AcausalExportError(Exception):
    """A compiled acausal network cannot be written as component nodes."""


class Ros2ExportError(Exception):
    """A ROS 2 block's message type cannot be written as ``package/msg/Type``."""


class ContainerExportError(Exception):
    """A container block's submodel or dynamics are Python callables."""


class PlantExportError(Exception):
    """A nonlinear Kalman filter was built from Python functions, not from a
    plant diagram and literal noise arrays."""


class TruthTableExportError(Exception):
    """A TruthTable row output or its default output is a Python callable."""


class RuntimeAssuranceExportError(Exception):
    """A RuntimeAssurance's safe set is a barrier function ``h``, a callable."""


def _derive_uuid(*path: str) -> str:
    """A uuid that is a function of a node's name path from the root."""
    return str(uuid5(_NODE_NAMESPACE, json.dumps(list(path))))


def _link_uuid(src: Port, dst: Port) -> str:
    # Acausal endpoints carry a side; a causal endpoint's key is unchanged.
    def _end(port: Port) -> str:
        key = f"{port.node}:{port.port}"
        return key if port.port_side is None else f"{key}:{port.port_side}"

    return str(uuid5(NAMESPACE_OID, f"{_end(src)}->{_end(dst)}"))


def _param_name(block, param_name):
    block_cls = block.__class__.__name__
    if block_cls in _PARAM_NAME_MAP:
        if param_name in _PARAM_NAME_MAP[block_cls]:
            return _PARAM_NAME_MAP[block_cls][param_name]
    return param_name


def _jaxonomy_to_model_model_parameters(block: JaxonomyDiagram) -> dict[str, Parameter]:
    """Converts top-level model parameters to API format"""
    # Only top-level models are supported here. Blocks that contain subdiagrams
    # (that is: core.Group) don't have parameters. Submodels serialize to
    # reference submodels and have ParameterDefinition lists.
    # NOTE: Hopefully one day we can migrate model parameters to align with
    # submodels ParameterDefinitions.
    assert isinstance(block, JaxonomyDiagram)

    all_parameters = {
        param_name: block.parameters[param_name]
        for param_name in (block.instance_parameters or [])
    }

    params: dict[str, Parameter] = {}
    for name, param in all_parameters.items():
        # Top-level model parameters must be fully defined by their expression
        # and can not be marked as 'is_string'.
        expr, _ = param.value_as_api_param(
            allow_param_name=False, allow_string_literal=False
        )
        params[name] = Parameter(value=expr, is_string=False)

    return params


def _unit_text(unit) -> str | None:
    """A unit as ``parse_unit`` reads it back, or None."""
    if unit is None:
        return None
    if isinstance(unit, str):
        return unit
    return unit.name or repr(unit)[len("Unit("):-1]


def _api_parameter(value) -> Parameter:
    """A block parameter value in the document's form (see `Parameter.__str__`)."""
    if not isinstance(value, SystemParameter):
        value = SystemParameter(value=value)
    is_string = isinstance(value.value, str) and not value.is_python_expr
    return Parameter(
        value=str(value), is_string=is_string,
        units=_unit_text(getattr(value, "units", None)),
    )


def _ros2_msg_type(block) -> str:
    """The ``package/msg/Type`` string the loader resolves a message class from.

    A ROS 2 Python message class lives in ``<package>.msg._<name>`` and is
    re-exported from ``<package>.msg``.
    """
    msg_type = block.msg_type
    package, sep, _ = msg_type.__module__.partition(".msg")
    if not sep or not package:
        raise Ros2ExportError(
            f"{block.name_path_str}: {msg_type.__module__}.{msg_type.__qualname__} "
            "is not a ROS 2 message class (expected <package>.msg.<Type>)"
        )
    return f"{package}/msg/{msg_type.__name__}"


def _ros2_port_parameters(block) -> dict[str, dict[str, Parameter]]:
    """Each port's message field and data type, which is where the loader reads
    them from: the block's ``fields`` map in port order."""
    return {
        _attr2name(field): {
            "field_name": Parameter(value=field, is_string=True),
            "dtype": Parameter(value=np.dtype(dtype).name, is_string=True),
        }
        for field, dtype in block.fields.items()
    }


def _truth_table_parameters(block: TruthTable) -> dict[str, Parameter]:
    """The rows as JSON text, one ``{"pattern": [true, "X", false], "output":
    1.0}`` per row (an array output as a nested list), and the default output
    as a literal; the inputs are the node's ports."""
    path = block.name_path_str
    if block._default_output_is_callable:
        raise TruthTableExportError(
            f"TruthTable {path!r} default_output is a Python callable, which "
            f"has no document form; give it a constant default to export it"
        )
    rows = []
    for i, (pattern, output, is_callable) in enumerate(block._rows):
        if is_callable:
            raise TruthTableExportError(
                f"TruthTable {path!r} row {i} outputs a Python callable, which "
                f"has no document form; give the row a constant output to "
                f"export it"
            )
        rows.append({
            "pattern": [p if isinstance(p, str) else bool(p) for p in pattern],
            "output": np.asarray(output).tolist(),
        })
    return {
        "rows": Parameter(value=json.dumps(rows), is_string=True),
        "default_output": _api_parameter(block._default_output),
    }


def _jaxonomy_to_model_parameters(block: SystemBase) -> dict[str, Parameter]:
    """Parse parameters of a jaxonomy block to a Jaxonomy-compatible format"""

    if isinstance(block, JaxonomyDiagram):
        return _jaxonomy_to_model_model_parameters(block)

    rate_transition = getattr(block, "rate_transition_arguments", None)
    if rate_transition is not None:
        params = {k: _api_parameter(v) for k, v in rate_transition.items()}
        if "dtype" in rate_transition:
            dtype = np.dtype(rate_transition["dtype"]).name
            params["dtype"] = Parameter(value=dtype, is_string=True)
        return params

    def written(name):
        # the parameter's value as written before, with its unit
        param = block.parameters[name]
        return Parameter(value=str(param), units=_unit_text(getattr(param, "units", None)))

    # Following blocks are instances of LTISystem so we want to ignore A, B, C, D
    # TFDiscrete is not an instance of LTISystem, but needs the same treatment as TF.
    if isinstance(block, PID):
        params = {
            "Kp": written("kp"),
            "Ki": written("ki"),
            "Kd": written("kd"),
            "N": written("n"),
            "initial_state": written("initial_state"),
        }
        if block.initial_state_index is not None:
            # the port it adds is linked to in the document
            params["enable_external_initial_state"] = Parameter(value="True")
        for name in ("output_min", "output_max", "anti_windup_method", "anti_windup_gain"):
            if name in block.parameters:
                params[name] = _api_parameter(block.parameters[name])
        return params
    elif isinstance(block, TruthTable):
        return _truth_table_parameters(block)
    elif isinstance(block, RuntimeAssurance) and block._h is not None:
        raise RuntimeAssuranceExportError(
            f"RuntimeAssurance {block.name_path_str!r} takes its safe set from a "
            f"barrier function h, which has no document form; give the set as "
            f"lower/upper bounds to export it"
        )
    elif block_interface.kind_for_class(type(block)) in block_interface.PLANT_KINDS:
        # its parameters are the functions derived from these literals
        return {k: _api_parameter(v) for k, v in block.plant_arguments.items()}
    elif isinstance(block, TransferFunction) or isinstance(
        block, TransferFunctionDiscrete
    ):
        params = {
            "numerator_coefficients": written("num"),
            "denominator_coefficients": written("den"),
        }
        if isinstance(block, TransferFunctionDiscrete):
            # its period is not a declared parameter
            params["dt"] = _api_parameter(block.dt)
        return params

    all_parameters = {**block.dynamic_parameters, **block.static_parameters}

    params = {}
    for k, p in all_parameters.items():
        params[_param_name(block, k)] = _api_parameter(p)

    if isinstance(block, VideoSink):
        # The loader puts a sink's file under `artifacts/`; writing the prefix
        # back would stack another one on every load.
        name = params["file_name"].value
        if name.startswith(_VIDEO_SINK_DIRECTORY):
            params["file_name"] = Parameter(
                value=name[len(_VIDEO_SINK_DIRECTORY):], is_string=True
            )

    if isinstance(block, RandomNumber):
        # its period is not a declared parameter
        params["dt"] = _api_parameter(block.dt)

    if isinstance(block, MLP):
        # The network's parameters, which the block holds once built, are
        # written as the flat weights the loader reads. Its sizes and seed are
        # integers, which a loaded block holds as floats.
        params.pop("mlp_params", None)
        for name in ("in_size", "out_size", "width_size", "depth", "seed"):
            value = block.static_parameters[name].get()
            if value is not None and not isinstance(value, str):
                params[name] = _api_parameter(int(value))
        weights = block.document_weights()
        if weights is not None:
            params["weights"] = _api_parameter(weights)

    if isinstance(block, (Ros2Publisher, Ros2Subscriber)):
        # The message class and the field map are not literals: the first is a
        # name, the second lives on the ports.
        del params["fields"]
        params["msg_type"] = Parameter(value=_ros2_msg_type(block), is_string=True)
        params["dt"] = _api_parameter(block.dt)

    return params


def _jaxonomy_to_model_ports(
    ports: list[SystemCallback], kind, params: dict = None
) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    if params is None:
        params = {}
    entries = []
    for port in ports:
        entry = {
            "name": port.name,
            "kind": kind,
            "parameters": params[port.name] if port.name in params else {},
        }
        units = _unit_text(getattr(port, "units", None))
        if units is not None:
            entry["units"] = units
        types = _PORT_TYPES.get()
        if types is not None and id(port) in types:
            entry["dtype"], entry["shape"] = types[id(port)]
        entries.append(entry)
    return entries


# Each port's (dtype, shape) by id, while ``convert(..., port_types=True)`` runs.
_PORT_TYPES = contextvars.ContextVar("port_types", default=None)


def _port_types(diagram) -> dict:
    """Each port's dtype and shape at the model's start, by ``id(port)``: its
    value in a context made for the diagram. A port whose value cannot be
    computed there (an input nothing feeds) or that carries no single array
    (a bus) is left out."""
    import jax

    context = diagram.create_context()
    found = {}

    def visit(system):
        for port in list(system.input_ports) + list(system.output_ports):
            # The port's own evaluation (``SystemCallback.eval``), called by a
            # name: the package's text check keeps Python's eval to the
            # permissive loader.
            evaluate = port.eval
            try:
                value = evaluate(context)
            except Exception:  # noqa: BLE001 - such a port carries no type here
                continue
            leaves = jax.tree_util.tree_leaves(value)
            if len(leaves) == 1:
                leaf = leaves[0]
                dtype = getattr(leaf, "dtype", None) or np.asarray(leaf).dtype
                found[id(port)] = (np.dtype(dtype).name, [int(n) for n in np.shape(leaf)])
        for child in getattr(system, "nodes", ()):
            visit(child)

    visit(diagram)
    return found


def _jaxonomy_to_model_iports(node: SystemBase) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    dyn_blocks = (ReduceBlock, PyTorch, TensorFlow)
    kind = "dynamic" if isinstance(node, dyn_blocks) else "static"
    params = _ros2_port_parameters(node) if isinstance(node, Ros2Publisher) else None
    return _jaxonomy_to_model_ports(node.input_ports, kind, params)


def _jaxonomy_to_model_oports(node: SystemBase) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    dyn_blocks = (Demultiplexer, Demux, CustomJaxBlock, PyTorch, TensorFlow)
    kind = "dynamic" if isinstance(node, dyn_blocks) else "static"
    params = _ros2_port_parameters(node) if isinstance(node, Ros2Subscriber) else None
    return _jaxonomy_to_model_ports(node.output_ports, kind, params)


def _container_submodel(node: SystemBase) -> JaxonomyDiagram | None:
    """The sub-diagram a node owns: a container block's submodel or a
    nonlinear Kalman filter's plant; ``None`` for other blocks."""
    kind = block_interface.kind_for_class(type(node))
    if kind in block_interface.PLANT_KINDS:
        if node.plant_diagram is None:
            raise PlantExportError(
                f"{type(node).__name__} {node.name_path_str!r} was built from "
                f"Python functions (operators, or G, Q or R given as functions "
                f"of time), which have no document form; build it with "
                f"for_continuous_plant on a Diagram plant with G, Q and R as "
                f"arrays to export it"
            )
        return node.plant_diagram
    if kind not in block_interface.CONTAINER_KINDS:
        return None
    if node.submodel_diagram is None:
        raise ContainerExportError(
            f"{type(node).__name__} {node.name_path_str!r} runs a Python "
            f"callable as its submodel, which has no document form; give it a "
            f"Diagram as its submodel to export it"
        )
    if getattr(node, "_state_dynamics", None) is not None:
        raise ContainerExportError(
            f"{type(node).__name__} {node.name_path_str!r} has Python "
            f"state_dynamics, which have no document form"
        )
    return node.submodel_diagram


def _get_block_type(node: SystemBase) -> str:
    if isinstance(node, JaxonomyDiagram):
        if node.ref_id is not None:
            return "core.ReferenceSubmodel"
        else:
            return "core.Group"
    if getattr(node, "rate_transition_arguments", None) is not None:
        return "core.RateTransition"
    return block_interface.kind_for_class(type(node))


def _get_ref_submodel_uuid(node: JaxonomyDiagram) -> str:
    if not isinstance(node, JaxonomyDiagram):
        return None
    return node.ref_id


def _jaxonomy_to_model_block(node: SystemBase, path: tuple[str, ...]) -> Node:
    block_type = _get_block_type(node)
    parameters = _jaxonomy_to_model_parameters(node)

    if block_type is None:
        warnings.warn(
            f"Block type '{node.__class__.__name__}' is not in the "
            f"known block library. It is serialized as core.CustomLeafSystem "
            f"with its module path and class name, which only the permissive "
            f"loader accepts, and only where that module is importable.",
            UserWarning,
            stacklevel=2,
        )
        block_type = "core.CustomLeafSystem"
        file_path = node.__class__.__module__.replace(".", "/")
        file_path = f"{file_path}.py"
        parameters["file_path"] = Parameter(value=file_path, is_string=True)
        parameters["class_name"] = Parameter(
            value=node.__class__.__name__, is_string=True
        )

    time_mode = time_mode = (
        parameters.pop("time_mode").value if "time_mode" in parameters else None
    )

    inputs = _jaxonomy_to_model_iports(node)
    outputs = _jaxonomy_to_model_oports(node)
    state_machine_diagram_id = None
    if isinstance(node, StateMachine):
        # The loader reads the time mode from the node and `dt` from the
        # parameters; neither is a declared block parameter. The ports are
        # the machine's variables: the zero-crossing path adds a mode output
        # the loader must not take for one.
        time_mode = node.time_mode
        if node.time_mode == "discrete":
            parameters["dt"] = _api_parameter(node.dt)
        state_machine_diagram_id = _derive_uuid(*path, node.name, "state_machine")
        inputs = inputs[: len(node._input_names)]
        outputs = outputs[: len(node._output_names)]

    # T-037c: prefer the block's existing ui_id (set by load_model from the
    # JSON node uuid) so round-trip serialization is idempotent.
    return Node(
        name=node.name,
        type=block_type,
        inputs=inputs,
        outputs=outputs,
        parameters=parameters,
        uuid=node.ui_id or _derive_uuid(*path, node.name),
        submodel_reference_uuid=_get_ref_submodel_uuid(node),
        state_machine_diagram_id=state_machine_diagram_id,
        time_mode=time_mode,
    )


def _export_state_machine(
    node: StateMachine, path: tuple[str, ...], uuid: str
) -> StateMachineDefinition:
    """The block's definition with every state and transition id derived from
    the node path (by position), so a builder-made machine, whose ids are
    drawn at random, exports the same bytes every time."""
    definition = node.definition
    if definition is None:
        raise StateMachineExportError(
            f"StateMachine {node.name!r} carries no definition (states, "
            f"transitions, guard and action source): it was assembled from "
            f"Python callables. Build it with StateMachineBuilder or load it "
            f"from a document to export it."
        )
    if getattr(definition, "chart", None) is not None:
        return StateMachineDefinition(
            uuid=uuid, links=[], nodes=[], chart=copy.deepcopy(definition.chart)
        )
    state_ids = {
        str(state.uuid): _derive_uuid(*path, node.name, "state", str(i))
        for i, state in enumerate(definition.nodes)
    }
    transition_ids = {
        str(transition.uuid): _derive_uuid(*path, node.name, "transition", str(i))
        for i, transition in enumerate(definition.links)
    }
    states = [
        StateMachineState(
            name=state.name,
            uuid=state_ids[str(state.uuid)],
            exit_priority_list=[
                transition_ids[str(t)] for t in (state.exit_priority_list or [])
            ],
        )
        for state in definition.nodes
    ]
    transitions = [
        StateMachineTransition(
            uuid=transition_ids[str(transition.uuid)],
            guard=transition.guard,
            actions=list(transition.actions or []),
            destNodeId=state_ids[str(transition.destNodeId)],
            sourceNodeId=state_ids[str(transition.sourceNodeId)],
        )
        for transition in definition.links
    ]
    entry = definition.entry_point
    return StateMachineDefinition(
        uuid=uuid,
        links=transitions,
        nodes=states,
        entry_point=StateMachineEntryPoint(
            actions=list(entry.actions or []),
            dest_id=state_ids[str(entry.dest_id)],
        ),
    )


@dataclasses.dataclass
class _AcausalNodes:
    """What one compiled AcausalSystem is written as."""

    nodes: list[Node]
    links: list[Link]  # between acausal ports
    inputs: dict[int, Port]  # system input port index -> component causal port
    outputs: dict[int, Port]


def _acausal_side(
    acausal: dict[int, str], causal: list[str], domains: dict[str, str]
) -> tuple[list[dict], dict[str, int]]:
    """One side's port list and name -> index map.

    An acausal port sits at the 1-based position the component declares in
    ``port_idx_to_name`` (the loader maps a link's port index back through
    it); causal ports take the positions left free, then follow.
    """
    causal = list(causal)
    ports, index = [], {}
    position = 0
    while position < max(acausal, default=0) or causal:
        name = acausal.get(position + 1)
        if name is not None:
            port = {
                "name": name,
                "kind": "static",
                "parameters": {},
                "variant": {"variant_kind": "acausal", "acausal_domain": domains[name]},
            }
        elif causal:
            name = causal.pop(0)
            port = {"name": name, "kind": "static", "parameters": {}}
        else:
            raise AcausalExportError(
                f"port position {position + 1} is declared by no port: "
                f"{acausal}"
            )
        index[name] = len(ports)
        ports.append(port)
        position += 1
    return ports, index


def _component_node(comp, system: AcausalSystem, path: tuple[str, ...]):
    """The node for one component and a map ``port name -> Port`` on it."""
    kind = block_interface.kind_for_class(type(comp))
    if kind is None:
        raise AcausalExportError(
            f"acausal component {comp.name!r} is a {type(comp).__name__}, "
            f"which has no JSON kind (block_interface._fcn_map); the network "
            f"cannot be written as component nodes"
        )
    init_kwargs = getattr(comp, "init_kwargs", None)
    if init_kwargs is None:
        raise AcausalExportError(
            f"acausal component {comp.name!r} did not record its constructor "
            f"arguments; it was not built through its class"
        )
    domains = {name: str(port.domain) for name, port in comp.ports.items()}
    unplaced = sorted(set(domains) - set(comp.port_idx_to_name.values()))
    if unplaced:
        raise AcausalExportError(
            f"acausal component {comp.name!r} declares ports {unplaced} "
            f"without a position in port_idx_to_name"
        )
    left = {-i: name for i, name in comp.port_idx_to_name.items() if i < 0}
    right = {i: name for i, name in comp.port_idx_to_name.items() if i > 0}
    causal_in = [s.sym_name for s in comp.syms if s.kind == SymKind.inp]
    causal_out = [s.sym_name for s in comp.syms if s.kind == SymKind.outp]
    inputs, in_index = _acausal_side(left, causal_in, domains)
    outputs, out_index = _acausal_side(right, causal_out, domains)

    if isinstance(comp, EquationComponent):
        parameters = _equation_component_parameters(comp, system)
    else:
        parameters = {}
        for key, value in init_kwargs.items():
            # The compiled system's parameter is what simulates; it moves when
            # the diagram's parameters are replaced after compilation. Its value
            # is the recorded argument itself (a model-parameter reference stays
            # one) or the replacement.
            live = system.dynamic_parameters.get(f"{comp.name}_{key}")
            parameters[key] = _api_parameter(value if live is None else live.value)

    uuid = _derive_uuid(*path, comp.name)
    node = Node(
        name=comp.name,
        type=kind,
        inputs=inputs,
        outputs=outputs,
        parameters=parameters,
        uuid=uuid,
    )
    ports = {name: Port(node=uuid, port=i, port_side="inputs") for name, i in in_index.items()}
    ports.update(
        {name: Port(node=uuid, port=i, port_side="outputs") for name, i in out_index.items()}
    )
    return node, ports


def _equation_component_parameters(
    comp: EquationComponent, system: AcausalSystem
) -> dict[str, Parameter]:
    """The definition an EquationComponent was built from, one JSON text per
    part; a parameter's value is the compiled system's, as for any component."""
    definition = dict(comp.definition)
    parameters = []
    for entry in definition["parameters"]:
        live = system.dynamic_parameters.get(f"{comp.name}_{entry['name']}")
        if live is not None:
            value = SystemParameter.unwrap(live)
            entry = {**entry, "value": float(np.asarray(value))}
        parameters.append(entry)
    definition["parameters"] = parameters
    return {
        field: Parameter(value=json.dumps(definition[field]), is_string=True)
        for field in block_interface.ACAUSAL_COMPONENT_FIELDS
    }


def _export_acausal_system(system: AcausalSystem, path: tuple[str, ...]) -> _AcausalNodes:
    """The component nodes and links a compiled AcausalSystem was built from.

    The compiler keeps the components (with their constructor arguments and
    ports) and the connections on ``system.dp.diagram``, and maps each causal
    port of the system to the component symbol it carries.
    """
    diagram = system.dp.diagram
    if getattr(diagram, "neural_blocks", None):
        raise AcausalExportError(
            f"acausal network {system.name!r} carries a neural correction "
            f"block, which has no JSON form"
        )
    nodes, ports = [], {}
    for comp in diagram.comps:
        node, comp_ports = _component_node(comp, system, path)
        nodes.append(node)
        ports[comp] = comp_ports

    links = []
    for (cmp_a, port_a), (cmp_b, port_b) in diagram.connections:
        src = dataclasses.replace(ports[cmp_a][port_a])
        dst = dataclasses.replace(ports[cmp_b][port_b])
        links.append(Link(uuid=_link_uuid(src, dst), src=src, dst=dst))

    def _causal(sym_to_portid) -> dict[int, Port]:
        return {
            port_id: ports[diagram.sym_to_cmp[sym]][sym.sym_name]
            for sym, port_id in (sym_to_portid or {}).items()
        }

    return _AcausalNodes(
        nodes=nodes,
        links=links,
        inputs=_causal(system.insym_to_portid),
        outputs=_causal(system.outsym_to_portid),
    )


def _endpoint(nodes: dict, system: SystemBase, index: int, side: str) -> Port:
    """The document port for port ``index`` on ``system`` (``side`` is
    ``inputs`` or ``outputs``); on a compiled acausal network, the component
    causal port behind it."""
    entry = nodes[system]
    if not isinstance(entry, _AcausalNodes):
        return Port(node=entry.uuid, port=index)
    table = entry.inputs if side == "inputs" else entry.outputs
    if index not in table:
        raise AcausalExportError(
            f"port {index} of acausal network {system.name!r} is its "
            f"continuous-state output, which no component port carries; "
            f"connect a sensor component instead"
        )
    return dataclasses.replace(table[index])


def _jaxonomy_to_model_links(diagram: JaxonomyDiagram, nodes: dict) -> list[Link]:
    links = []
    for iport, oport in diagram.connection_map.items():
        input_sys, input_idx = iport
        output_sys, output_idx = oport
        logger.debug(
            "Connecting %s:%s to %s:%s",
            output_sys.name,
            output_idx,
            input_sys.name,
            input_idx,
        )
        # T-037c: derive a deterministic uuid from the src/dst combination so
        # round-trip serialization is idempotent. Links don't preserve their
        # uuid through load (DiagramBuilder.connect doesn't take one), so we
        # rebuild a stable id from the endpoints.
        src = _endpoint(nodes, output_sys, output_idx, "outputs")
        dst = _endpoint(nodes, input_sys, input_idx, "inputs")
        links.append(Link(uuid=_link_uuid(src, dst), src=src, dst=dst))
    return links


def _ioport_entry(name: str, units: str | None) -> dict:
    entry = {"name": name, "kind": "static", "parameters": {}}
    if units is not None:
        entry["units"] = units
    return entry


def _ioport_units(node: IOPort, shown: int) -> str | None:
    """An Inport's or Outport's unit, on the port its node shows (an
    Inport's output, ``shown=1``; an Outport's input, ``shown=0``) or, if
    only the other one has it, that one: the block is the identity."""
    ports = (node.input_ports[0], node.output_ports[0])
    unit = getattr(ports[shown], "units", None)
    if unit is None:
        unit = getattr(ports[1 - shown], "units", None)
    return _unit_text(unit)


def _make_inport(name: str, uuid: str, units: str | None = None) -> Node:
    return Node(
        name=name,
        type="core.Inport",
        outputs=[_ioport_entry("out_0", units)],
        parameters={
            "description": Parameter(is_string=True, value=""),
            "port_id": Parameter(value="0"),
        },
        uuid=uuid,
    )


def _make_outport(name: str, uuid: str, units: str | None = None) -> Node:
    return Node(
        name=name,
        type="core.Outport",
        inputs=[_ioport_entry("in_0", units)],
        parameters={
            "description": Parameter(is_string=True, value=""),
            "port_id": Parameter(value="0"),
        },
        uuid=uuid,
    )


def _make_inport_and_link(name: str, uuid: str, dst: Port) -> tuple[Node, Link]:
    inport = _make_inport(name, uuid)
    src = Port(node=inport.uuid, port=0)
    return inport, Link(uuid=_link_uuid(src, dst), src=src, dst=dst)


def _make_outport_and_link(name: str, uuid: str, src: Port) -> tuple[Node, Link]:
    outport = _make_outport(name, uuid)
    dst = Port(node=outport.uuid, port=0)
    return outport, Link(uuid=_link_uuid(src, dst), src=src, dst=dst)


def _check_ioports_export_error(diagram: JaxonomyDiagram) -> bool:
    for node in diagram:
        if isinstance(node, IOPort):
            loc = (node, 0)
            is_input_port = loc in diagram.exported_input_ports
            is_output_port = loc in diagram.exported_output_ports

            if not is_input_port and not is_output_port:
                raise IOPortExportError(
                    f"IOPort {node.name} is not exported as input or output"
                )
            elif is_input_port and is_output_port:
                raise IOPortExportError(
                    f"IOPort {node.name} is exported as both input and output"
                )


def _check_node_names_unique(nodes: list[Node], path: tuple[str, ...]):
    names = [node.name for node in nodes]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Diagram {'/'.join(path)!r} has more than one node named "
            f"{duplicates}; node names must be unique within a parent so "
            f"that exported ids are stable"
        )


RefId = str


def _jaxonomy_to_model_diagram(
    diagram: JaxonomyDiagram, path: tuple[str, ...] = None, uuid: str = None
) -> tuple[Model, dict[RefId, Model]]:
    if path is None:
        path = (diagram.name,)
    _check_ioports_export_error(diagram)
    groups = [node for node in diagram if isinstance(node, JaxonomyDiagram)]
    containers = {
        node: submodel
        for node in diagram
        if (submodel := _container_submodel(node)) is not None
    }

    # TODO: check that the diagrams corresponding to the same submodel references
    # are the same

    # Convert all non IOPort nodes. A compiled acausal network is written as
    # the component nodes it was built from (an _AcausalNodes entry).
    nodes: dict[SystemBase, Node | _AcausalNodes] = {}
    state_machines: dict[str, StateMachineDefinition] = {}
    for node in diagram:
        if isinstance(node, IOPort):
            continue
        if isinstance(node, AcausalSystem):
            nodes[node] = _export_acausal_system(node, path)
            continue
        nodes[node] = _jaxonomy_to_model_block(node, path)
        if isinstance(node, StateMachine):
            sm_id = nodes[node].state_machine_diagram_id
            state_machines[sm_id] = _export_state_machine(node, path, sm_id)

    ioports_links = []
    # Inports and Outports for exported ports, in exported-port order: the
    # loader numbers a group's ports by the order of these nodes.
    ioports = []
    for node, idx in diagram.exported_input_ports:
        if isinstance(node, IOPort):
            nodes[node] = _make_inport(
                node.name,
                node.ui_id or _derive_uuid(*path, node.name),
                _ioport_units(node, shown=1),
            )
            ioports.append(nodes[node])
        else:
            name = f"{node.name}_inport_{idx}"
            inport, link = _make_inport_and_link(
                name, _derive_uuid(*path, name), _endpoint(nodes, node, idx, "inputs")
            )
            ioports.append(inport)
            ioports_links.append(link)

    for node, idx in diagram.exported_output_ports:
        if isinstance(node, IOPort):
            nodes[node] = _make_outport(
                node.name,
                node.ui_id or _derive_uuid(*path, node.name),
                _ioport_units(node, shown=0),
            )
            ioports.append(nodes[node])
        else:
            name = f"{node.name}_outport_{idx}"
            outport, link = _make_outport_and_link(
                name, _derive_uuid(*path, name), _endpoint(nodes, node, idx, "outputs")
            )
            ioports.append(outport)
            ioports_links.append(link)

    port_nodes = {id(port) for port in ioports}
    all_nodes, acausal_links = [], []
    for entry in nodes.values():
        if isinstance(entry, _AcausalNodes):
            all_nodes.extend(entry.nodes)
            acausal_links.extend(entry.links)
        elif id(entry) not in port_nodes:
            all_nodes.append(entry)
    all_nodes += ioports
    _check_node_names_unique(all_nodes, path)

    # process reference submodels
    ref_subdiagrams = {}
    for node in diagram:
        if (
            not isinstance(node, JaxonomyDiagram)
            or node.ref_id is None
            or node.ref_id in ref_subdiagrams
        ):
            continue
        # A submodel definition is addressed by its ref_id, not by the path
        # of whichever instance was met first.
        ref_subdiagram, ref_ref_subdiagrams = _jaxonomy_to_model_diagram(
            node, path=("submodel", node.ref_id)
        )
        ref_subdiagrams.update(ref_ref_subdiagrams)
        ref_subdiagrams[node.ref_id] = ref_subdiagram

    subdiagrams = {}
    references = {}
    for group in groups:
        subdiagram, ref_ref_subdiagrams = _jaxonomy_to_model_diagram(
            group, path=path + (group.name,)
        )
        ref_subdiagrams.update(ref_ref_subdiagrams)
        references[nodes[group].uuid] = Reference(diagram_uuid=subdiagram.diagram.uuid)
        subdiagrams[subdiagram.diagram.uuid] = subdiagram.diagram
        subdiagrams.update(subdiagram.subdiagrams.diagrams)
        references.update(subdiagram.subdiagrams.references)
        # A model holds the state machines of every group in one map.
        state_machines.update(subdiagram.state_machines)

    # A container's submodel is held as a group's sub-diagram is, under the
    # container node's uuid (the id the loader gives the diagram it builds).
    for container, submodel in containers.items():
        node_uuid = nodes[container].uuid
        subdiagram, ref_ref_subdiagrams = _jaxonomy_to_model_diagram(
            submodel, path=path + (container.name,), uuid=node_uuid
        )
        ref_subdiagrams.update(ref_ref_subdiagrams)
        references[node_uuid] = Reference(diagram_uuid=subdiagram.diagram.uuid)
        subdiagrams[subdiagram.diagram.uuid] = subdiagram.diagram
        subdiagrams.update(subdiagram.subdiagrams.diagrams)
        references.update(subdiagram.subdiagrams.references)
        state_machines.update(subdiagram.state_machines)

    # T-037c: tie the inner Diagram.uuid to the root Diagram's ui_id (when set)
    # so that serialize -> load -> serialize is idempotent. Without a ui_id the
    # id is derived from the path, which is what a loaded diagram carries as
    # ui_id after one round trip (load_model sets a group's ui_id to its node
    # uuid), so a fresh export and a re-export agree.
    root_uuid = uuid or diagram.ui_id or _derive_uuid(*path)
    root_diagram = Diagram(
        uuid=root_uuid,
        links=_jaxonomy_to_model_links(diagram, nodes) + acausal_links + ioports_links,
        nodes=all_nodes,
        annotations=None,
    )
    parameter_definitions = None
    if diagram.ref_id is not None:
        params = ReferenceSubdiagram.get_parameter_definitions(diagram.ref_id)
        parameter_definitions = [
            ParameterDefinition(
                name=param.name,
                default_value=str(param.value),
                uuid=_derive_uuid(*path, "parameter_definitions", param.name),
            )
            for param in params
        ]

    parameters = _jaxonomy_to_model_model_parameters(diagram)

    return (
        Model(
            uuid=root_uuid,
            name=diagram.name,
            diagram=root_diagram,
            subdiagrams=Subdiagrams(
                diagrams=subdiagrams,
                references=references,
            ),
            schema_version=CURRENT_SCHEMA_VERSION,
            state_machines=state_machines,
            parameters=parameters,
            parameter_definitions=parameter_definitions,
        ),
        ref_subdiagrams,
    )


def convert(
    wc_diagram: JaxonomyDiagram,
    configuration: Configuration = None,
    port_types: bool = False,
) -> tuple[Model, dict[str, Model]]:
    """Convert a Jaxonomy diagram to a Jaxonomy model.json.

    With ``port_types=True`` each port is written with the dtype and shape of
    its value at the model's start (``dtype``, ``shape``), computed in a
    context made for the diagram; a port that has no value there, or carries
    a bus, is written without them.

    Two calls on the same diagram return equal documents: ids are taken from
    the blocks' ``ui_id`` where set and otherwise derived from each node's
    name path, so node names must be unique within their parent.

    Raises :class:`StateMachineExportError` for a ``StateMachine`` block
    without a definition, :class:`AcausalExportError` for an acausal
    network the component kinds cannot describe,
    :class:`ContainerExportError` for a container block whose submodel is a
    Python callable and :class:`PlantExportError` for a nonlinear Kalman
    filter built from Python functions.
    """
    token = _PORT_TYPES.set(_port_types(wc_diagram) if port_types else None)
    try:
        model, reference_submodels = _jaxonomy_to_model_diagram(wc_diagram)
    finally:
        _PORT_TYPES.reset(token)
    if configuration is not None:
        model.configuration = configuration
    return model, reference_submodels
