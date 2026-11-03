# SPDX-License-Identifier: MIT

"""This file contains conversion logic from jaxonomy to jaxonomy model.json.
Jaxonomy model.json to jaxonomy conversion is done in model_interface.py.

Exporting the same diagram twice yields the same document: every id that is
not carried by the diagram (`ui_id`) is derived from the node's path from the
root, so the output is a function of the diagram's structure and parameters
only (DEC-025 addresses nodes by parent path).
"""

import json
import logging
import warnings
from uuid import NAMESPACE_OID, uuid5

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
    Subdiagrams,
)
from jaxonomy.dashboard.serialization.from_model_json import CURRENT_SCHEMA_VERSION
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.framework import (
    Diagram as JaxonomyDiagram,
    SystemBase,
    SystemCallback,
)
from jaxonomy.library import (
    CustomJaxBlock,
    Demultiplexer,
    PyTorch,
    TensorFlow,
    IOPort,
    PID,
    ReduceBlock,
    ReferenceSubdiagram,
    TransferFunction,
    TransferFunctionDiscrete,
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
    "LTISystem": {
        "initialize_states": "initial_states",
    },
}

_NODE_NAMESPACE = uuid5(NAMESPACE_OID, "jaxonomy.model_json.node")


class IOPortExportError(Exception):
    pass


def _derive_uuid(*path: str) -> str:
    """A uuid that is a function of a node's name path from the root."""
    return str(uuid5(_NODE_NAMESPACE, json.dumps(list(path))))


def _link_uuid(src_uuid: str, src_port: int, dst_uuid: str, dst_port: int) -> str:
    return str(uuid5(NAMESPACE_OID, f"{src_uuid}:{src_port}->{dst_uuid}:{dst_port}"))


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


def _jaxonomy_to_model_parameters(block: SystemBase) -> dict[str, Parameter]:
    """Parse parameters of a jaxonomy block to a Jaxonomy-compatible format"""

    if isinstance(block, JaxonomyDiagram):
        return _jaxonomy_to_model_model_parameters(block)

    # Following blocks are instances of LTISystem so we want to ignore A, B, C, D
    # TFDiscrete is not an instance of LTISystem, but needs the same treatment as TF.
    if isinstance(block, PID):
        kp = str(block.parameters["kp"])
        ki = str(block.parameters["ki"])
        kd = str(block.parameters["kd"])
        n = str(block.parameters["n"])
        initial_state = str(block.parameters["initial_state"])
        return {
            "Kp": Parameter(value=kp),
            "Ki": Parameter(value=ki),
            "Kd": Parameter(value=kd),
            "N": Parameter(value=n),
            "initial_state": Parameter(value=initial_state),
        }
    elif isinstance(block, TransferFunction) or isinstance(
        block, TransferFunctionDiscrete
    ):
        num = str(block.parameters["num"])
        den = str(block.parameters["den"])
        return {
            "numerator_coefficients": Parameter(value=num),
            "denominator_coefficients": Parameter(value=den),
        }

    all_parameters = {**block.dynamic_parameters, **block.static_parameters}

    params = {}
    for k, p in all_parameters.items():
        pname = _param_name(block, k)
        is_string = isinstance(p.value, str) and not p.is_python_expr
        params[pname] = Parameter(value=str(p), is_string=is_string)

    return params


def _jaxonomy_to_model_ports(
    ports: list[SystemCallback], kind, params: dict = None
) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    if params is None:
        params = {}
    return [
        {
            "name": port.name,
            "kind": kind,
            "parameters": params[port.name] if port.name in params else {},
        }
        for port in ports
    ]


def _jaxonomy_to_model_iports(node: SystemBase) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    dyn_blocks = (ReduceBlock, PyTorch, TensorFlow)
    kind = "dynamic" if isinstance(node, dyn_blocks) else "static"
    return _jaxonomy_to_model_ports(node.input_ports, kind)


def _jaxonomy_to_model_oports(node: SystemBase) -> list[dict]:
    """Parse input ports of a Jaxonomy block to a Jaxonomy-compatible format"""
    dyn_blocks = (Demultiplexer, CustomJaxBlock, PyTorch, TensorFlow)
    kind = "dynamic" if isinstance(node, dyn_blocks) else "static"
    return _jaxonomy_to_model_ports(node.output_ports, kind)


def _get_block_type(node: SystemBase) -> str:
    if isinstance(node, JaxonomyDiagram):
        if node.ref_id is not None:
            return "core.ReferenceSubmodel"
        else:
            return "core.Group"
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

    # T-037c: prefer the block's existing ui_id (set by load_model from the
    # JSON node uuid) so round-trip serialization is idempotent.
    return Node(
        name=node.name,
        type=block_type,
        inputs=_jaxonomy_to_model_iports(node),
        outputs=_jaxonomy_to_model_oports(node),
        parameters=parameters,
        uuid=node.ui_id or _derive_uuid(*path, node.name),
        submodel_reference_uuid=_get_ref_submodel_uuid(node),
        time_mode=time_mode,
    )


def _jaxonomy_to_model_links(
    diagram: JaxonomyDiagram, nodes: dict[SystemBase, Node]
) -> list[dict[Link]]:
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
        src_uuid = nodes[output_sys].uuid
        dst_uuid = nodes[input_sys].uuid
        links.append(
            Link(
                uuid=_link_uuid(src_uuid, output_idx, dst_uuid, input_idx),
                src=Port(node=src_uuid, port=output_idx),
                dst=Port(node=dst_uuid, port=input_idx),
            )
        )
    return links


def _make_inport(name: str, uuid: str) -> Node:
    return Node(
        name=name,
        type="core.Inport",
        outputs=[
            {
                "name": "out_0",
                "kind": "static",
                "parameters": {},
            }
        ],
        parameters={
            "description": Parameter(is_string=True, value=""),
            "port_id": Parameter(value="0"),
        },
        uuid=uuid,
    )


def _make_outport(name: str, uuid: str) -> Node:
    return Node(
        name=name,
        type="core.Outport",
        inputs=[
            {
                "name": "in_0",
                "kind": "static",
                "parameters": {},
            }
        ],
        parameters={
            "description": Parameter(is_string=True, value=""),
            "port_id": Parameter(value="0"),
        },
        uuid=uuid,
    )


def _make_inport_and_link(
    name: str, uuid: str, node_uuid: str, idx: int
) -> tuple[Node, Link]:
    inport = _make_inport(name, uuid)
    link = Link(
        uuid=_link_uuid(inport.uuid, 0, node_uuid, idx),
        src=Port(node=inport.uuid, port=0),
        dst=Port(node=node_uuid, port=idx),
    )
    return inport, link


def _make_outport_and_link(
    name: str, uuid: str, node_uuid: str, idx: int
) -> tuple[Node, Link]:
    outport = _make_outport(name, uuid)
    link = Link(
        uuid=_link_uuid(node_uuid, idx, outport.uuid, 0),
        src=Port(node=node_uuid, port=idx),
        dst=Port(node=outport.uuid, port=0),
    )
    return outport, link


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
    diagram: JaxonomyDiagram, path: tuple[str, ...] = None
) -> tuple[Model, dict[RefId, Model]]:
    if path is None:
        path = (diagram.name,)
    _check_ioports_export_error(diagram)
    groups = [node for node in diagram if isinstance(node, JaxonomyDiagram)]

    # TODO: check that the diagrams corresponding to the same submodel references
    # are the same

    # Convert all non IOPort nodes
    nodes = {
        node: _jaxonomy_to_model_block(node, path)
        for node in diagram
        if not isinstance(node, IOPort)
    }

    ioports_links = []
    ioports = []
    # create Inports and Outports for exported ports
    for node, idx in diagram.exported_input_ports:
        if isinstance(node, IOPort):
            nodes[node] = _make_inport(
                node.name, node.ui_id or _derive_uuid(*path, node.name)
            )
        else:
            name = f"{node.name}_inport_{idx}"
            inport, link = _make_inport_and_link(
                name, _derive_uuid(*path, name), nodes[node].uuid, idx
            )
            ioports.append(inport)
            ioports_links.append(link)

    for node, idx in diagram.exported_output_ports:
        if isinstance(node, IOPort):
            nodes[node] = _make_outport(
                node.name, node.ui_id or _derive_uuid(*path, node.name)
            )
        else:
            name = f"{node.name}_outport_{idx}"
            outport, link = _make_outport_and_link(
                name, _derive_uuid(*path, name), nodes[node].uuid, idx
            )
            ioports.append(outport)
            ioports_links.append(link)

    all_nodes = list(nodes.values()) + ioports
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

    # T-037c: tie the inner Diagram.uuid to the root Diagram's ui_id (when set)
    # so that serialize -> load -> serialize is idempotent. Without a ui_id the
    # id is derived from the path, which is what a loaded diagram carries as
    # ui_id after one round trip (load_model sets a group's ui_id to its node
    # uuid), so a fresh export and a re-export agree.
    root_uuid = diagram.ui_id or _derive_uuid(*path)
    root_diagram = Diagram(
        uuid=root_uuid,
        links=_jaxonomy_to_model_links(diagram, nodes) + ioports_links,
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
            # The exporter does not emit state-machine diagrams: a StateMachine
            # block becomes a core.StateMachine node with no
            # state_machine_diagram_id, so load_model cannot rebuild it
            # (KNOWN_GAPS).
            state_machines={},
            parameters=parameters,
            parameter_definitions=parameter_definitions,
        ),
        ref_subdiagrams,
    )


def convert(
    wc_diagram: JaxonomyDiagram,
    configuration: Configuration = None,
) -> tuple[Model, dict[str, Model]]:
    """Convert a Jaxonomy diagram to a Jaxonomy model.json.

    Two calls on the same diagram return equal documents: ids are taken from
    the blocks' ``ui_id`` where set and otherwise derived from each node's
    name path, so node names must be unique within their parent.
    """
    model, reference_submodels = _jaxonomy_to_model_diagram(wc_diagram)
    if configuration is not None:
        model.configuration = configuration
    return model, reference_submodels
