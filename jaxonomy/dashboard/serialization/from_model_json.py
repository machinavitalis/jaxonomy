# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import contextvars
import copy
import dataclasses
import json
import math
import os
import sys
import traceback
import warnings
from typing import Any, Callable, Mapping
from uuid import uuid4

import jax.numpy as jnp
import numpy as np

import jaxonomy
from jaxonomy import backend
from jaxonomy.backend import numpy_api as npa
from jaxonomy.logging import logger
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.component_library.equation_component import (
    ComponentDefinitionError,
)
from jaxonomy.framework import (
    Diagram,
    DiagramBuilder,
    LeafSystem,
    Parameter,
    ParameterCache,
    SystemBase,
    SystemCallback,
)
from jaxonomy.framework.error import (
    BlockInitializationError,
    BlockParameterError,
    JaxonomyError,
    LegacyBlockConfigurationError,
    ModelInitializationError,
    StaticError,
)
from jaxonomy.framework.parameter import resolve_parameters
from jaxonomy.lazy_loader import LazyLoader
from jaxonomy.library import ExpressionError, ReferenceSubdiagram
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

from . import block_interface, model_json
from .strict_state_machine import StateMachineGrammarError
from jaxonomy.library.state_chart import ChartError

control = LazyLoader("control", globals(), "control")

CURRENT_SCHEMA_VERSION = 1


"""
Layer between the Jaxonomy app JSON output and the sim engine.
Presently, this works for model.json+list[submodel-uuid-ver.json] content
from both simworkerpy (historically "jaxonomy"; now jaxonomy) and simworker(go)(cmlc).

Processing steps:
1] The classes in types.py are used to "read" the json, packaging convinently
Not ideal, but there is some transformation that happen here.
Specifically, model.json.parameters dict is transformed to match List[ParameterDefinition]
so that the top level diagram and all submodel diagrams can be treated identically
w.r.t. parameter namespace handling at later loading stages.

2] visit all the model subdiagrams by depth first search through the json.
create node name_path ids, and a dict diagrams[subdiagram_node_id]=LoadCtxtDiagram (e.g. most the raw json content).

3] visit all the elements of diagrams dict, and build a jaxonomy diagram object for each, composing them as we go.

"""


@dataclasses.dataclass
class SimulationContext:
    model_uuid: str
    diagram: Diagram
    results_options: ResultsOptions
    recorded_signals: dict[str, SystemCallback]
    simulator_options: SimulatorOptions = None
    start_time: float = 0.0
    stop_time: float = 10.0
    model_parameters: dict[str, Parameter] = None
    init_script: str = None


@dataclasses.dataclass
class AcausalNetwork:
    blocks: dict[str, model_json.Node]
    acausal_links: dict[str, model_json.Link]
    causal_inlinks: dict[str, model_json.Link]
    causal_outlinks: dict[str, model_json.Link]


class StrictLoadError(JaxonomyError):
    """A document was refused by :func:`load_model_strict`.

    The message names the offending node (by name path) or field, so a service
    can relay it to the author of the document.
    """


# Kinds whose inputs were once unnamed and took the default names ``in_0``,
# ``in_1``, ... A document that still writes those names loads with the
# block's names and a DeprecationWarning until the release given here
# (DEC-037).
_OLD_INPUT_NAMES_UNTIL = {"core.PIDController2DOF": "3.8.0"}


def _input_port_names(block_spec, block, name_path) -> list[str]:
    """The names the document gives the block's inputs, an old default name read as the block's own."""
    names = [port.name for port in block_spec.inputs]
    until = _OLD_INPUT_NAMES_UNTIL.get(block_spec.type)
    if until is None:
        return names
    renamed = []
    for k, (name, port) in enumerate(zip(names, block.input_ports)):
        if name == f"in_{k}" and port.name != name:
            names[k] = port.name
            renamed.append(f"'{name}' is now '{port.name}'")
    if renamed:
        warnings.warn(
            f"{'.'.join(name_path)} ({block_spec.type}): the document writes the "
            f"block's old input names; {', '.join(renamed)}. The old names load "
            f"until jaxonomy {until}; save the document again to write the new ones.",
            DeprecationWarning,
            stacklevel=_caller_stacklevel(),
        )
    return names


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the first frame outside jaxonomy, for the function calling ``warnings.warn``.

    The default filters show a DeprecationWarning only when it is attributed to
    the caller's code, so the warning is attributed to whoever called the loader.
    """
    root = os.path.dirname(os.path.abspath(jaxonomy.__file__)) + os.sep
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(root):
        frame, level = frame.f_back, level + 1
    return level


def loads_model(
    model_json_str: str,
    namespace: dict[str, Any] = None,
    block_overrides: dict[str, SystemBase] = None,
    model_parameter_overrides: dict[str, model_json.Parameter] = None,
) -> SimulationContext:
    """Load a model from a JSON string.

    Reference submodels must be registered before calling this function.
    Runs code from the document: see :func:`load_model`.
    """
    model_dict = json.loads(model_json_str)
    return load_model(
        model_dict,
        namespace=namespace,
        block_overrides=block_overrides,
        model_parameter_overrides=model_parameter_overrides,
    )


def load_model(
    model_json_obj: dict,
    namespace: dict[str, Any] = None,
    block_overrides: dict[str, SystemBase] = None,
    model_parameter_overrides: dict[str, model_json.Parameter] = None,
) -> SimulationContext:
    """Load a model from a parsed JSON object.

    Reference submodels must be registered before calling this function.

    This loader runs code from the document and is only for documents you
    trust (your own files, a local tool): parameter values are Python
    expressions passed to ``eval``, an init script named in the configuration
    is read and ``exec``'d, ``core.PythonScript`` and ``core.StateMachine``
    nodes carry Python source, and ``core.CustomLeafSystem`` imports a module
    or execs a class body named by the document. For a document from an
    untrusted source use :func:`load_model_strict`.
    """
    return _load_model(
        model_json_obj,
        namespace=namespace,
        block_overrides=block_overrides,
        model_parameter_overrides=model_parameter_overrides,
        strict=False,
    )


def loads_model_strict(
    model_json_str: str, *, kinds: Mapping[str, Callable[..., SystemBase]] | None = None
) -> SimulationContext:
    """Load a model from a JSON string without running any of its code.

    See :func:`load_model_strict`.
    """
    return load_model_strict(json.loads(model_json_str), kinds=kinds)


# Kinds a caller of ``load_model_strict`` supplies, for the duration of the call.
_SUPPLIED_KINDS: contextvars.ContextVar = contextvars.ContextVar(
    "jaxonomy_supplied_kinds", default=None
)
_RESERVED_KIND_PREFIXES = ("core.", "acausal.")


def _supplied_kinds(kinds) -> dict:
    """Check the ``kinds`` argument: callables, under names the engine does
    not use, so a supplied constructor never stands in for a built-in one."""
    checked = {}
    for name, build in dict(kinds).items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"kinds[{name!r}]: a kind is named by a non-empty string")
        if (
            name in block_interface._fcn_map
            or name in block_interface.STRICT_EXCLUDED
            or name.startswith(_RESERVED_KIND_PREFIXES)
        ):
            raise ValueError(
                f"kinds[{name!r}] would shadow the engine's own kinds: "
                f"{', '.join(repr(p + '*') for p in _RESERVED_KIND_PREFIXES)} "
                f"are reserved. Name the kind under a namespace of your own."
            )
        if not callable(build):
            raise TypeError(
                f"kinds[{name!r}] is a {type(build).__name__}, not a callable "
                f"that builds the block"
            )
        checked[name] = build
    return checked


def _supplied_block_fcn(build):
    """A supplied constructor gets the node's literal parameters and its name,
    never the node itself or anything else of the loader's."""

    def _block(*, block_spec=None, discrete_interval=None, **literals):
        return build(**literals)

    return _block


def _apply_units(block, block_spec) -> None:
    """Give ``block``'s ports and parameters the units its node records."""
    from jaxonomy.framework.units import parse_unit
    from .to_model_json import _PARAM_NAME_MAP

    for specs, ports in (
        (block_spec.inputs, block.input_ports),
        (block_spec.outputs, block.output_ports),
    ):
        for spec, port in zip(specs or [], ports):
            if getattr(spec, "units", None):
                port.units = parse_unit(spec.units)
    if block_spec.type in ("core.Inport", "core.Outport"):
        # The node shows one port (an Inport's output, an Outport's input),
        # and the block is the identity: its unit is the other port's too,
        # where the group exports it.
        shown, other = block.output_ports, block.input_ports
        if block_spec.type == "core.Outport":
            shown, other = other, shown
        if shown and other and shown[0].units is not None and other[0].units is None:
            other[0].units = shown[0].units
    names = {v: k for k, v in _PARAM_NAME_MAP.get(type(block).__name__, {}).items()}
    declared = {
        **getattr(block, "static_parameters", {}),
        **getattr(block, "dynamic_parameters", {}),
    }
    for name, param in (block_spec.parameters or {}).items():
        units = getattr(param, "units", None)
        target = declared.get(names.get(name, name))
        if units and target is not None:
            target.units = parse_unit(units)


def load_model_strict(
    model_json_obj: dict, *, kinds: Mapping[str, Callable[..., SystemBase]] | None = None
) -> SimulationContext:
    """Load a model from a parsed JSON object without running any of its code.

    For documents from an untrusted source. Compared with :func:`load_model`:

    - a parameter value must be a literal: a number, a boolean, a string, a
      list or nested list of those, or the typed spellings the exporter
      writes (``np.array([...], dtype=np.float32)``, ``np.float64(2.0)``). A
      name, an operator, a call or a subscript is refused; nothing is passed
      to ``eval``.
    - an init script named in the configuration is refused, not run.
    - a block kind resolves through ``block_interface.STRICT_KINDS`` only.
      Kinds that run code or open files named by the document
      (``core.CustomLeafSystem``, ``core.PythonScript``, file-backed blocks,
      ROS 2) are refused with the reason from
      ``block_interface.STRICT_EXCLUDED``; so is a
      ``core.ReferenceSubmodel`` node, since registered submodels come from
      the permissive path, and a ``core.ExtendedKalmanFilter`` or
      ``core.UnscentedKalmanFilter`` node that names a registered plant
      instead of holding its plant as a sub-diagram.
    - a ``core.StateMachine`` loads when every guard and action is inside
      the literal-only grammar of ``strict_state_machine`` (comparisons of
      the machine's ports with numbers, ``and`` / ``or`` / ``not``, and
      ``output = <arithmetic>`` assignments); a call, an attribute, a name
      the machine does not declare or any other syntax is refused naming
      the state, transition and text. Nothing is passed to ``eval`` or
      ``exec``.
    - an ``acausal.Component`` node (a component written as data) loads when
      its definition holds together and every equation is inside the
      grammar of ``equation_component`` (arithmetic on the component's own
      names, ``der()`` and a few functions); anything else is refused naming
      the equation, its line and column. The permissive loader reads the
      kind the same way, never evaluating it.
    - a ``core.Expression`` node loads when its formula is inside the
      grammar of ``jaxonomy.library.expression`` (numbers, the block's
      input and parameter names, arithmetic, comparisons, ``and`` / ``or``
      / ``not``, a conditional expression and a fixed list of math
      functions); anything else is refused naming the node, then the
      syntax and its column. Both loaders read it so, never evaluating it.
    - a ``core.SINDy`` node loads when it holds its coefficients and feature
      names and names no file (no ``file_name`` or
      ``pretrained_file_path``) and no ``custom_basis_functions``; its
      feature names are read by the block's feature grammar
      (``jaxonomy.library.sindy.parse_feature``), never by SymPy.
    - a node carrying a ``file_path``, ``class_name``, ``source_code``,
      ``init_script``, ``user_statements`` or ``finalize_script`` field is
      refused whatever its kind.
    - there is no ``namespace`` or override argument: nothing from the
      process is visible to the document.

    Args:
        model_json_obj: The parsed document.
        kinds: Kinds defined outside the engine, as ``{kind name: callable}``
            supplied in code by the caller; a document only names a kind, it
            never says where to find it. A node of a supplied kind is built by
            calling the callable with the node's ``name`` and ``ui_id`` and its
            parameters, parsed by the same literal grammar, as keyword
            arguments, and nothing else; the fields refused above stay refused.
            The callable returns the block, whose ports the node's links must
            match. A name that is a built-in kind, or under the engine's
            ``core.`` and ``acausal.`` namespaces, raises ``ValueError``; a
            value that is not callable, ``TypeError``. A kind that is neither
            built in nor supplied is refused as without ``kinds``. The kinds
            hold for this call only.

    Raises :class:`StrictLoadError` naming the offending node or field.
    """
    supplied = _supplied_kinds(kinds) if kinds else None
    token = _SUPPLIED_KINDS.set(supplied)
    try:
        return _load_model(model_json_obj, strict=True)
    finally:
        _SUPPLIED_KINDS.reset(token)


class ParameterUpdateRefused(StrictLoadError):
    """A built diagram cannot take a document's parameters in place (:func:`update_parameters_strict`).

    The message names the node and why; nothing was set, and the caller loads
    the document again.
    """


# The node kinds whose block the strict loader builds from the node alone (its
# parameters and the model's sample time); the others need a sub-diagram, a
# state machine, a plant or an acausal network the update does not rebuild.
_UPDATE_REFUSED_KINDS = frozenset(
    {"core.StateMachine", "core.ModelicaFMU"}
    | set(block_interface.PLANT_KINDS)
    | set(block_interface.CONTAINER_KINDS)
)


def _document_nodes(model: model_json.Model) -> dict[str, tuple[model_json.Node, list[str]]]:
    """Every node of ``model`` by its ``uuid``, with its name path, the sub-diagrams' too."""
    out: dict[str, tuple[model_json.Node, list[str]]] = {}

    def walk(diagram: model_json.Diagram, path: list[str]) -> None:
        for node in diagram.nodes or []:
            out[node.uuid] = (node, [*path, node.name])
            subdiagrams = model.subdiagrams
            if subdiagrams is not None and node.uuid in (subdiagrams.references or {}):
                walk(subdiagrams.get_diagram(node.uuid), [*path, node.name])

    walk(model.diagram, [])
    return out


def _parameter_identity(value: Any) -> bytes:
    """A parameter's value as the provenance fingerprint reads it: two values are the same when these bytes are."""
    from jaxonomy.simulation.canonical import canonical_dumps
    from jaxonomy.simulation.provenance import _fingerprint_value

    return canonical_dumps(_fingerprint_value(value))


def update_parameters_strict(diagram: SystemBase, model_json_obj: dict, ui_ids: list[str]) -> list[str]:
    """Set the parameters of ``diagram``'s blocks ``ui_ids`` to the values the document gives them.

    ``diagram`` was built by :func:`load_model_strict` from a version of the
    document whose nodes ``ui_ids`` may have moved parameters. Each node's
    block is built again as the strict loader builds it (its kind's block
    function, its parameters read as literals, never evaluated), and the
    built diagram's dynamic parameters that differ are set to its values
    (:meth:`Parameter.set`): the diagram then fingerprints, makes its context
    (each block's ``initialize`` runs again with the new values) and
    simulates as a fresh :func:`load_model_strict` of the document does.

    Returns the parameters set, as ``"<ui_id>/<name>"``. Raises
    :class:`ParameterUpdateRefused`, with nothing set, for a node the
    document does not hold, one that is not exactly one block of the
    diagram, a kind built from more than its node (a state machine, a
    plant, a container, an acausal network), a value the strict loader
    refuses, or a static parameter that moved (the engine bakes it into a
    compiled program: the document is loaded again).
    """
    model = model_json.Model.from_dict(copy.deepcopy(model_json_obj))
    nodes = _document_nodes(model)
    plan: list[tuple[Parameter, Parameter, str]] = []
    for ui_id in ui_ids:
        found = nodes.get(ui_id)
        if found is None:
            raise ParameterUpdateRefused(f"{ui_id!r} names no node of the document")
        node, name_path = found
        where = f"node {'.'.join(name_path)!r}"
        fields = {"name_path": name_path, "ui_id_path": [ui_id]}
        leaves = [leaf for leaf in diagram.leaf_systems if leaf.ui_id == ui_id]
        if len(leaves) != 1:
            raise ParameterUpdateRefused(f"{where} is no block of the diagram ({len(leaves)} blocks carry its id)", **fields)
        leaf = leaves[0]
        if node.type in _UPDATE_REFUSED_KINDS or node.type.startswith("acausal."):
            raise ParameterUpdateRefused(f"{where} ({node.type}) is built from more than its node; load the document again", **fields)
        try:
            block_fcn = _resolve_block_fcn(node, True, name_path, [ui_id])
            parameters = _evaluate_parameters(True, instance_parameters=node.parameters, name_path=name_path, ui_id_path=[ui_id])
            built = block_fcn(
                block_spec=node,
                discrete_interval=model.configuration.sample_time,
                name=leaf.name,
                ui_id=ui_id,
                **parameters,
            )
        except StrictLoadError as error:
            raise ParameterUpdateRefused(str(error), **fields) from None
        except (ExpressionError, BlockParameterError, ValueError, TypeError) as error:
            raise ParameterUpdateRefused(f"{where} ({node.type}): {error}", **fields) from None
        if type(built) is not type(leaf):
            raise ParameterUpdateRefused(f"{where} builds a {type(built).__name__}, not the diagram's {type(leaf).__name__}", **fields)
        if set(built.static_parameters) != set(leaf.static_parameters):
            raise ParameterUpdateRefused(f"{where} declares other static parameters than the diagram's block", **fields)
        for name in sorted(built.static_parameters):
            if _parameter_identity(built.static_parameters[name]) != _parameter_identity(leaf.static_parameters[name]):
                raise ParameterUpdateRefused(
                    f"static parameter {name!r} of {where} moved; the engine bakes it into the compiled program, so the document is loaded again",
                    parameter_name=name,
                    **fields,
                )
        if set(built.dynamic_parameters) != set(leaf.dynamic_parameters):
            raise ParameterUpdateRefused(f"{where} declares other parameters than the diagram's block", **fields)
        for name in sorted(built.dynamic_parameters):
            new, old = built.dynamic_parameters[name], leaf.dynamic_parameters[name]
            if _parameter_identity(new) == _parameter_identity(old):
                continue
            shapes = [(np.shape(v), getattr(np.asarray(v), "dtype", None)) for v in (old.get(), new.get())]
            if shapes[0] != shapes[1]:
                raise ParameterUpdateRefused(
                    f"parameter {name!r} of {where} changed from {shapes[0][1]}{list(shapes[0][0])} to "
                    f"{shapes[1][1]}{list(shapes[1][0])}; a compiled program takes its values, not another shape, so the "
                    "document is loaded again",
                    parameter_name=name,
                    **fields,
                )
            plan.append((old, new, f"{ui_id}/{name}"))
    kept = [(target, target.value) for target, _, _ in plan]
    try:
        for target, source, _ in plan:
            target.set(source.value)
        moved = [path for target, source, path in plan if _parameter_identity(target) != _parameter_identity(source)]
    except Exception as error:  # noqa: BLE001 - any failure leaves the diagram as it was
        moved = [f"({type(error).__name__}: {error})"]
    if moved:
        for back, value in kept:
            back.set(value)
        raise ParameterUpdateRefused(f"{', '.join(moved)} reads otherwise in the built block; the document is loaded again")
    return [path for _, _, path in plan]


def _load_model(
    model_json_obj: dict,
    namespace: dict[str, Any] = None,
    block_overrides: dict[str, SystemBase] = None,
    model_parameter_overrides: dict[str, model_json.Parameter] = None,
    strict: bool = False,
) -> SimulationContext:
    if namespace is None:
        namespace = {}

    _sv_raw = model_json_obj.get("schema_version", 0)
    if isinstance(_sv_raw, str):
        # Legacy Collimator/dashboard models stored schema_version as a string
        # (e.g. "3", "4"). Treat these as the legacy format without version-gating.
        import warnings

        warnings.warn(
            f"Model has a legacy string schema_version ({_sv_raw!r}) — "
            "assuming legacy format. Some features may not load correctly.",
            UserWarning,
        )
        schema_version = 0
    else:
        schema_version = int(_sv_raw) if _sv_raw else 0

    if schema_version > CURRENT_SCHEMA_VERSION:
        raise ValueError(
            f"Model schema version {schema_version} is newer "
            f"than this version of Jaxonomy supports "
            f"(max: {CURRENT_SCHEMA_VERSION}). "
            f"Please upgrade Jaxonomy."
        )
    if schema_version < 1:
        import warnings

        warnings.warn(
            "Model has no schema_version field — assuming "
            "legacy format. Some features may not load correctly.",
            UserWarning,
        )

    # T-016: apply any registered forward migrations to bring older
    # models up to the current schema version.  When no migrations are
    # registered (the steady-state case) this is a no-op.
    if schema_version < CURRENT_SCHEMA_VERSION:
        from .migrations import migrate_to_current, registered_versions

        if registered_versions():
            model_json_obj = migrate_to_current(
                model_json_obj, current_version=CURRENT_SCHEMA_VERSION,
            )

    model = model_json.Model.from_dict(model_json_obj)

    backend_name = model.configuration.numerical_backend
    if strict and backend_name not in ("auto", "numpy", "jax"):
        raise StrictLoadError(
            f"configuration.numerical_backend is {backend_name!r}; "
            f"expected 'auto', 'numpy' or 'jax'"
        )

    # MUST be set before diagram creation and param eval
    if model.configuration.numerical_backend == "auto":
        model.configuration.numerical_backend = npa.active_backend
    jaxonomy.set_backend(model.configuration.numerical_backend)

    model_parameters_json = model.parameters
    if model_parameter_overrides:
        model_parameters_json.update(model_parameter_overrides)

    # evaluate model params
    model_parameters_py = _evaluate_parameters(
        strict,
        default_parameters=model.parameter_definitions,
        instance_parameters=model_parameters_json,
        name_path=[],
        ui_id_path=[],
    )

    # NOTE: model parameters are available in init scripts and output of init scripts
    # are accessible in block parameters (not model parameters).
    init_script_namespace = {}
    init_script = None
    if model.configuration.workspace:
        # if it's not an empty dict, it should have a ref to the init script.
        # Not ideal, but works: detect the init-script ref via the workspace dict.
        if model.configuration.workspace.init_scripts:
            init_script = model.configuration.workspace.init_scripts[0].file_name
            if strict:
                raise StrictLoadError(
                    f"configuration.workspace names an init script "
                    f"({init_script!r}); load_model_strict does not run "
                    f"scripts. Remove it, or load a trusted document with "
                    f"load_model."
                )
            init_script_namespace = eval_init_script(
                init_script,
                model_parameters_py,
                name_path=[],
                ui_id_path=[],
            )
            # makes it easier to debug when printed and
            # we don't need those in the namespace
            init_script_namespace.pop("__builtins__")

            # check if the init script overwrites model parameters
            for param_name, param in model_parameters_py.items():
                init_script_param = init_script_namespace.get(param_name, None)
                # np.array_equal is element-wise and returns a plain bool, so
                # it is safe for array-valued parameters (a bare ``!=`` raises
                # "truth value of an array is ambiguous" for multi-element
                # arrays) while preserving scalar/None behaviour.
                if not np.array_equal(init_script_param, param):
                    logger.warning(
                        "Init script tried to change value of model parameter '%s'. This change will NOT apply.",
                        param_name,
                    )

    model_parameters = {}
    for param_name, param in model_parameters_py.items():
        if (
            param_name in model_parameters_json
            and model_parameters_json[param_name].is_string
        ):
            model_parameters[param_name] = model_parameters_json[param_name].value
        else:
            model_parameters[param_name] = Parameter(name=param_name, value=param)

    root_namespace = namespace
    # order is important because we don't want the init script to overwrite
    # model parameters
    root_namespace.update(init_script_namespace)
    root_namespace.update(model_parameters)

    root_id = "root"

    # traverse the entire model, and extract the blocks/links/etc.
    # of each acausal network.
    # NOTE: when isolating AcausalNetworks, we need to identify them
    # with name_path that starts with 'root' because otherwise the
    # name_path for a AcausalNetwork at the root level would have empty
    # string as id.
    acausal_networks = identify_acausal_networks(
        name=root_id,
        diagram=model.diagram,
        subdiagrams=model.subdiagrams,
        parent_ui_id_path=[root_id],
        parent_path=[root_id],
        ui_id=root_id,
    )

    recorded_signals = {}
    # T-037c: preserve the round-trip-stable Model.name and Model.uuid on the
    # reloaded Diagram, so subsequent serialize -> load -> serialize cycles
    # produce identical JSON. Fall back to the legacy defaults when a model
    # carries neither field (e.g. older saved formats).
    root_name = model.name or root_id
    root_ui_id = model.uuid or model.diagram.uuid
    diagram = make_subdiagram(
        root_name,
        model.diagram,
        model.subdiagrams,
        model.state_machines,
        acausal_networks,
        parent_path=[],
        parent_ui_id_path=[],
        ui_id=root_ui_id,
        namespace_params=root_namespace,
        block_overrides=block_overrides,
        global_discrete_interval=model.configuration.sample_time,
        record_mode=model.configuration.record_mode,
        recorded_signals=recorded_signals,
        start_time=float(model.configuration.start_time),
        model_parameters=model_parameters,
        strict=strict,
    )

    results_options = None
    if model.configuration:
        results_options, simulator_options = simulation_settings(
            model.configuration, recorded_signals=recorded_signals
        )

    return SimulationContext(
        model_uuid=model.uuid,
        diagram=diagram,
        results_options=results_options,
        recorded_signals=recorded_signals,
        simulator_options=simulator_options,
        start_time=model.configuration.start_time,
        stop_time=model.configuration.stop_time,
        model_parameters=model_parameters,
        init_script=init_script,
    )


def eval_parameter(value: str, _globals: dict, _locals: dict):
    # Block parameters can be left empty, but JSON may contain null or "None"
    if not value or value == "None":
        return None

    # NOTE: These are passed correctly when called from `eval_parameters`, but
    # not when called directly from `load_model`, so when pulling a model from the
    # dashboard anything with `np` or `jnp` will fail.  Is there a better way to
    # ensure these are always available in both cases?
    _locals = {
        # how the exporter writes a non-finite float; a model name wins
        "inf": math.inf,
        "nan": math.nan,
        **_locals,
        "np": np,
        "jnp": jnp,
        "math": math,
        "false": False,
        "true": True,
    }

    # Resolve parameters used in the expression
    params_in_global, _ = resolve_parameters(value, _globals)
    params_in_local, _ = resolve_parameters(value, _locals)

    parameters = params_in_global | params_in_local

    # Value is a python expression that depends on parameters.
    # We should wrap it in a Parameter object to track dependencies.
    if len(parameters) > 0:
        p = Parameter(
            value=value,
            is_python_expr=True,
            py_namespace={**_globals, **_locals},
        )
        for param in parameters:
            ParameterCache.add_dependent(param, p)
        return p

    p = eval(value, _globals, _locals)
    return _coerce_parameter_value(p)


def _coerce_parameter_value(p):
    # NOTE: Implicit casting is not generalizable to some blocks, e.g. Sindy
    # poly_order param expects an integer, but this will convert it to a float.
    # Rules for user-input parameters:
    # - if explicitly given as an array with dtype, use that dtype
    # - if boolean or dict, use as given
    # - otherwise, convert to a numpy array
    if not hasattr(p, "dtype") and not isinstance(p, (bool, dict)):
        p = np.array(p)
        # if the array has integer dtype convert to float. Note that
        # this case will still not be reached if the parameter is explicitly
        # declared as an array with integer datatype.  However, this will
        # promote inputs like `"0"` or `"[1, 0]"` to floats.
        if issubclass(p.dtype.type, np.integer):
            p = p.astype(float)
    return p


# --- literal parameters (the strict loader's replacement for eval) ----------

_LITERAL_NAMES = {
    "True": True,
    "False": False,
    "None": None,
    "true": True,
    "false": False,
    "null": None,
    "inf": math.inf,
    "nan": math.nan,
}

_LITERAL_DTYPES = frozenset(
    {
        "bool",
        "bool_",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)

_ARRAY_CALLS = frozenset({"np.array", "jnp.array", "numpy.array"})

_FORBIDDEN_FIELDS = (
    "file_path",
    "class_name",
    "source_code",
    "init_script",
    "user_statements",
    "finalize_script",
)

# Fields of one kind that only code fills: a RuntimeAssurance's barrier
# function ``h`` (the document form is the box), a SINDy block's custom basis
# functions.
_FORBIDDEN_KIND_FIELDS = {
    "core.RuntimeAssurance": ("h",),
    "core.SINDy": ("custom_basis_functions",),
}

# Fields of one kind that name a file when not left empty (``file_name`` is
# checked on every kind): a SINDy block's pretrained model.
_FILE_KIND_FIELDS = {"core.SINDy": ("pretrained_file_path",)}


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _literal_dtype(node: ast.AST, text: str) -> np.dtype:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value
    else:
        name = _dotted_name(node) or ""
        name = name.split(".")[-1]
    if name not in _LITERAL_DTYPES:
        raise ValueError(f"not a literal: {text!r} (dtype {name!r} is not allowed)")
    return np.dtype(name)


def _literal(node: ast.AST, text: str):
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(
            node.value, (bool, int, float, complex, str)
        ):
            return node.value
    elif isinstance(node, ast.Name) and node.id in _LITERAL_NAMES:
        return _LITERAL_NAMES[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _literal(node.operand, text)
        if isinstance(operand, bool) or not isinstance(operand, (int, float, complex)):
            raise ValueError(f"not a literal: {text!r} (sign on a non-number)")
        return -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, (ast.List, ast.Tuple)):
        items = [_literal(item, text) for item in node.elts]
        return items if isinstance(node, ast.List) else tuple(items)
    elif isinstance(node, ast.Call):
        name = _dotted_name(node.func)
        if name in _ARRAY_CALLS and len(node.args) == 1:
            dtype = None
            for keyword in node.keywords:
                if keyword.arg != "dtype":
                    raise ValueError(
                        f"not a literal: {text!r} (keyword {keyword.arg!r})"
                    )
                dtype = _literal_dtype(keyword.value, text)
            return np.array(_literal(node.args[0], text), dtype=dtype)
        if (
            name is not None
            and name.startswith(("np.", "numpy."))
            and name.split(".", 1)[1] in _LITERAL_DTYPES
            and len(node.args) == 1
            and not node.keywords
        ):
            scalar = _literal(node.args[0], text)
            if not isinstance(scalar, (bool, int, float, complex)):
                raise ValueError(f"not a literal: {text!r} (typed non-number)")
            return np.dtype(name.split(".", 1)[1]).type(scalar)
    raise ValueError(f"not a literal: {text!r}")


def parse_literal(text: str):
    """The value of a parameter string made of literals only; never evaluated.

    Accepts what the exporter writes for a literal parameter: numbers,
    booleans, ``None``, quoted strings, lists and tuples of those (nested),
    ``np.array(<list>[, dtype=np.<dtype>])`` and ``np.<dtype>(<number>)``.
    Anything else (a name, an operator, a call, a subscript) raises
    ``ValueError``.
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not a literal: {text!r}") from exc
    return _literal(tree.body, text)


def _json_literal(value, text):
    """A parameter given as a JSON number, boolean or (nested) list of those."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, list):
        return [_json_literal(item, text) for item in value]
    raise ValueError(f"not a literal: {text!r}")


def parse_literal_parameters(
    default_parameters: list[model_json.ParameterDefinition] = None,
    instance_parameters: dict[str, model_json.Parameter] = None,
    name_path: list[str] = None,
    ui_id_path: list[str] = None,
) -> dict[str, Any]:
    """:func:`eval_parameters` for the strict loader: literals only, no names."""

    def _parse(param_name, value):
        try:
            if isinstance(value, str):
                # Block parameters can be left empty, but JSON may contain
                # null or "None"
                if not value or value == "None":
                    return None
                parsed = parse_literal(value)
            else:
                parsed = _json_literal(value, value)
            return _coerce_parameter_value(parsed)
        except (ValueError, TypeError) as exc:
            where = (
                f"block {'.'.join(name_path)!r}" if name_path else "the model"
            )
            raise StrictLoadError(
                f"parameter {param_name!r} of {where} is not a literal "
                f"({value!r}): load_model_strict accepts numbers, booleans, "
                f"strings, lists of those and np.array(...) only",
                name_path=name_path,
                ui_id_path=ui_id_path,
                parameter_name=param_name,
            ) from exc

    values = {}
    for p in default_parameters or []:
        values[p.name] = _parse(p.name, p.default_value) if p.default_value != "" else None
    for name, p in (instance_parameters or {}).items():
        values[name] = str(p.value) if p.is_string else _parse(name, p.value)
    return values


def _evaluate_parameters(strict: bool, **kwargs):
    if strict:
        kwargs.pop("call_site_namespace", None)
        return parse_literal_parameters(**kwargs)
    return eval_parameters(**kwargs)


def _resolve_block_fcn(
    block_spec: model_json.Node,
    strict: bool,
    name_path: list[str],
    ui_id_path: list[str],
):
    kind = block_spec.type
    if strict:
        path = ".".join(name_path)
        supplied = _SUPPLIED_KINDS.get()
        if supplied and kind in supplied:
            _check_strict_fields(block_spec, name_path, ui_id_path)
            return _supplied_block_fcn(supplied[kind])
        if kind not in block_interface.STRICT_KINDS:
            reason = block_interface.STRICT_EXCLUDED.get(kind, "unknown block kind")
            raise StrictLoadError(
                f"block {path!r} has kind {kind!r}, which load_model_strict "
                f"refuses: {reason}",
                name_path=name_path,
                ui_id_path=ui_id_path,
            )
        _check_strict_fields(block_spec, name_path, ui_id_path)
    return block_interface.get_block_fcn(kind)


def _check_strict_fields(
    block_spec: model_json.Node, name_path: list[str], ui_id_path: list[str]
):
    parameters = block_spec.parameters or {}
    forbidden = [f for f in _FORBIDDEN_FIELDS if f in parameters]
    forbidden += [
        f for f in _FORBIDDEN_KIND_FIELDS.get(block_spec.type, ()) if f in parameters
    ]
    # A file name is refused when it names a file; the exporter writes an
    # empty one for a block that loads nothing (an MLP built from its seed
    # or its literal ``weights``).
    for field in ("file_name", *_FILE_KIND_FIELDS.get(block_spec.type, ())):
        if _names_something(parameters.get(field)):
            forbidden.append(field)
    if forbidden:
        raise StrictLoadError(
            f"block {'.'.join(name_path)!r} carries {forbidden}; "
            f"load_model_strict refuses fields that name code or a file",
            name_path=name_path,
            ui_id_path=ui_id_path,
            parameter_name=forbidden[0],
        )
    if block_spec.type == "core.SINDy":
        _check_strict_sindy(parameters, name_path, ui_id_path)


def _names_something(parameter) -> bool:
    """A parameter that is present and not left empty."""
    if parameter is None:
        return False
    value = getattr(parameter, "value", parameter)
    return str(value).strip() not in ("", "None", '""', "''")


def _check_strict_sindy(parameters, name_path, ui_id_path):
    """A SINDy block loads strictly from the model it holds: its coefficients
    and feature names, which the block reads by its feature grammar. One that
    would train from a file, or names a pretrained file, is refused above."""
    missing = [
        f
        for f in ("coefficients", "feature_names", "base_feature_names")
        if not _names_something(parameters.get(f))
    ]
    if missing:
        raise StrictLoadError(
            f"block {'.'.join(name_path)!r} is a core.SINDy without {missing}: "
            f"load_model_strict takes a SINDy block that holds its "
            f"coefficients and feature names, not one that trains from a file",
            name_path=name_path,
            ui_id_path=ui_id_path,
            parameter_name=missing[0],
        )


def eval_parameters(
    default_parameters: list[model_json.ParameterDefinition] = None,
    instance_parameters: dict[str, model_json.Parameter] = None,
    call_site_namespace: dict[str, Any] = None,
    name_path: list[str] = None,
    ui_id_path: list[str] = None,
):
    # parameter handling.
    # at this point we have the following:
    # 1] diagrams[block_id].dynamic_parameters
    #   these are from the submodel-uuid-ver.json[parameter_definitions].
    #   these are the definitions and defaults for all parameters in the name space of the submodel
    # 2] instance_parameters
    #   these are the parameter values from the instance of the submodel. this must be a subset of 1]
    #   this dict is typically limited to those params which have been modified from their default value.
    #   the values of these should have been evaluated in the context of the parent of the instance.
    # 3] call_site_namespace
    #   these are the parameters in the name space of the parent.
    #   these are only used here because before getting here, only the instance parameters
    #   have been evaluated in the parent name space. if a parameters has not been modified,
    #   then we use the default value from 1] but we need to evaluate it in the parent name space.
    #
    # Note: reference submodels have a 'protected' parameter names space. parents can only pass
    # parameter values through the submodels defined parameters. i.e. there is no shared name space
    # between the reference submodel instance and its parent.

    if default_parameters is None:
        default_parameters = []
    if call_site_namespace is None:
        call_site_namespace = {}
    if instance_parameters is None:
        instance_parameters = {}

    # We don't technically need to pass np and jnp here, but it makes them explicitly
    # available in the local `eval` environment.
    _locals = {
        **call_site_namespace,
        "np": np,
        "jnp": jnp,
        "math": math,
        "false": False,
        "true": True,
    }

    def _eval(param_name, value: str):
        try:
            return eval_parameter(value, globals(), _locals)
        # We will probably want to be much more discriminating with respect to what gets
        # caught here. This uses exception chaining to record the offending block id
        # and parameter name.
        except Exception as exc:
            traceback.print_exc()
            raise BlockParameterError(
                name_path=name_path, ui_id_path=ui_id_path, parameter_name=param_name
            ) from exc

    # multi round eval is required in case we have parameters that reference other parameters.
    # NOTE: WC-112 this should not be allowed
    def _multi_round_eval(params, eval_fn):
        eval_results = {}
        max_eval_depth = 10
        for i in range(max_eval_depth):
            need_eval = False
            for pname, p in params.items():
                try:
                    eval_results[pname] = eval_fn(pname, p)
                except BlockParameterError as exc:
                    if i == max_eval_depth - 1:
                        raise exc
                    need_eval = True
            _locals.update(eval_results)
            if not need_eval:
                break
        return eval_results

    def _eval_param_def(pname, p):
        if p.default_value != "":
            return _eval(pname, p.default_value)
        return None

    def _eval_param(pname, p):
        if p.is_string:
            return p.value
        return _eval(pname, p.value)

    default_values = _multi_round_eval(
        {p.name: p for p in default_parameters},
        _eval_param_def,
    )
    instance_values = _multi_round_eval(
        instance_parameters,
        _eval_param,
    )

    default_values.update(instance_values)
    return default_values


def eval_init_script(
    init_script_file_name: str,
    namespace_params: dict = None,
    name_path: list[str] = None,
    ui_id_path: list[str] = None,
) -> dict:
    # NOTE: don't do this:
    # We don't technically need to pass np and jnp here, but it makes them explicitly
    # available in the local `exec` environment. a user could also do these imports.
    # "__main__": {} is necessary for script of the form
    #   imports ...
    #   a = 1
    #   def f(b):
    #       return a+b
    #   out_0 = f(2)
    # withotu getting "a not defined" error.

    namespace_params = namespace_params or {}

    _locals = {
        **namespace_params,
        "np": np,
        "jnp": jnp,
        "control": control,
        "__main__": {},
    }

    with open(init_script_file_name, "r") as file:
        _init_script_code = file.read()

    try:
        exec(_init_script_code, _locals, _locals)
    except Exception as e:
        raise ModelInitializationError(
            f"Failed to execute init_script {init_script_file_name}",
            name_path=name_path,
            ui_id_path=ui_id_path,
        ) from e

    # _locals will be pretty messy after exec() since it wil contain all the stuff
    # python puts in globals for any execution. doesn't matter, this globals env
    # is only retained for parameter evaluation.
    return _locals


def GroupBlock(
    block_spec: model_json.Node,
    global_discrete_interval: float,
    subdiagrams: dict[str, model_json.Diagram],
    state_machines: dict[str, model_json.LoadStateMachine],
    acausal_networks: dict[str, AcausalNetwork],
    parent_path: list[str],
    parent_ui_id_path: list[str],
    record_mode: str = "selected",
    namespace_params: dict[str, Any] = None,
    block_overrides=None,
    recorded_signals=None,
    start_time: float = 0.0,
    strict: bool = False,
    port_names: tuple[list[str], list[str]] = None,
) -> Diagram:
    return make_subdiagram(
        block_spec.name,
        subdiagrams.get_diagram(block_spec.uuid),
        subdiagrams,
        state_machines,
        acausal_networks,
        ui_id=block_spec.uuid,
        parent_path=parent_path,
        parent_ui_id_path=parent_ui_id_path,
        global_discrete_interval=global_discrete_interval,
        namespace_params=namespace_params or {},
        block_overrides=block_overrides,
        record_mode=record_mode,
        recorded_signals=recorded_signals,
        start_time=start_time,
        strict=strict,
        port_names=port_names,
    )


def _exported_port_names(node_names: list[str], block_names: list[str]) -> list[str]:
    """A group's port names: those of its node when they name each exported
    port once, else the names of its Inport (Outport) blocks. The exporter
    writes the exported names on the node; an Inport it adds for a port
    exported straight from a block is named after that block."""
    if (
        len(node_names) == len(block_names)
        and all(node_names)
        and len(set(node_names)) == len(node_names)
    ):
        return list(node_names)
    return block_names


def register_reference_submodel(ref_id: str, model: model_json.Model):
    def _make_subdiagram_instance(
        instance_name: str,
        parameters,
        uuid: str | None = None,
        parent_path: list[str] = None,
        parent_ui_id_path: list[str] = None,
        record_mode: str = "selected",
        recorded_signals: dict[str, SystemCallback] = None,
        global_discrete_interval: float = 0.1,
        start_time: float = 0.0,
    ):
        if uuid is None:
            uuid = str(uuid4())
        diagram = dataclasses.replace(model.diagram, uuid=uuid)

        acausal_parent_ui_id_path = (
            ["root"] if parent_ui_id_path is None else ["root"] + parent_ui_id_path
        )
        acausal_networks = identify_acausal_networks(
            name=instance_name,
            diagram=diagram,
            subdiagrams=model.subdiagrams,
            parent_path=parent_path,
            parent_ui_id_path=acausal_parent_ui_id_path,
            ui_id=uuid,
            acausal_networks=None,
        )

        return make_subdiagram(
            instance_name,
            diagram,
            model.subdiagrams,
            model.state_machines,
            acausal_networks=acausal_networks,
            namespace_params=parameters,
            ui_id=uuid,
            parent_path=parent_path,
            parent_ui_id_path=parent_ui_id_path,
            global_discrete_interval=global_discrete_interval,
            record_mode=record_mode,
            recorded_signals=recorded_signals,
            start_time=start_time,
        )

    parameter_definitions = None
    if model.parameter_definitions:
        parameter_definitions = model.parameter_definitions
    elif model.parameters:
        # NOTE: simworker-go instantiates the submodel with parameters (dict of parameters)
        # see test_0080a.py for example.
        # So here we convert to parameter definitions (list of ParameterDefinition).
        logger.debug("Converting instantiated parameters to parameter definitions.")
        parameter_definitions = [
            model_json.ParameterDefinition(name=k, default_value=v.value)
            for k, v in model.parameters.items()
        ]

    parameters = eval_parameters(default_parameters=parameter_definitions)
    parameters = [
        Parameter(name=name, value=value) for name, value in parameters.items()
    ]

    ReferenceSubdiagram.register(
        _make_subdiagram_instance,
        parameter_definitions=parameters,
        ref_id=ref_id,
    )


# NOTE: simplify this function. it's too long.
# pylint: disable=too-complex
# flake8: noqa: C901
def make_subdiagram(
    name: str,
    diagram: model_json.Diagram,
    subdiagrams: dict[str, model_json.Diagram],
    state_machines: dict[str, model_json.LoadStateMachine],
    acausal_networks: dict[str, AcausalNetwork],
    parent_ui_id_path: list[str] = None,
    parent_path: list[str] = None,
    ui_id: str = None,
    namespace_params=None,
    block_overrides: dict[str, SystemBase] = None,
    record_mode: str = "selected",
    recorded_signals: dict[str, SystemCallback] = None,
    global_discrete_interval: float = 0.1,
    start_time: float = 0.0,
    model_parameters: dict[str, Parameter] = None,
    strict: bool = False,
    port_names: tuple[list[str], list[str]] = None,
) -> Diagram:
    if namespace_params is None:
        namespace_params = {}

    if parent_path is None:
        parent_path = []

    if parent_ui_id_path is None:
        parent_ui_id_path = []

    # The "node_spec" passed here is the "node" specification that doesn't
    # contain the actual blocks. the info about the block tat constains the
    # subdiagram, e.g. submodel instance.

    # NOTE: correctly handle RefSubmodelConfiguration features
    # (atomic, discrete_step)

    builder = DiagramBuilder()

    # I/O ports are considered "blocks" in the UI, so they need to be tracked
    # specificially (lists of block names)
    exported_inputs: list[str] = []
    exported_outputs: list[str] = []

    # Goto/From blocks are considered as different ways of drawing links.
    # These blocks are collected here, and once all blocks and links are processed,
    # new links are added to the diagram to effect the connection defined by the
    # sets of Goto/From blocks.
    goto_blocks = {}  # block uuid to signal name
    from_blocks = {}  # block uuid to signal name

    # needed for dereferencing node ids in link specs. this map is local to a
    # canvas.
    block_uuid_to_name: dict[str, str] = {}

    # block name to created object
    blocks: dict[str, SystemBase | Diagram] = {}

    # check if this canvas has an acausal diagram.
    if acausal_networks is not None:
        # NOTE: when isolating AcausalDiagrams, we need to identify then
        # with name_path that starts with 'root' because otherwise the
        # name_path for a AcausalNetwork at the root level would have empty
        # string as id.
        acausal_network_key = ".".join(["root"] + parent_ui_id_path)
        acausal_network = acausal_networks.get(acausal_network_key, None)
    else:
        acausal_network = None
    # if this canavas has an acausal diagram, produce the equivalent acausal_system
    if acausal_network is not None:
        acausal_system = build_acausal_system(
            acausal_network,
            namespace_params,
            name="_".join(["root"] + parent_path + ["acausal_system"]),
            parent_path=parent_path,
            parent_ui_id_path=parent_ui_id_path,
            strict=strict,
        )
        blocks[acausal_system.name] = acausal_system
        builder.add(acausal_system)
        acausal_links = acausal_network.acausal_links
        causal_inlinks = acausal_network.causal_inlinks
        causal_outlinks = acausal_network.causal_outlinks
    else:
        acausal_links = {}
        causal_inlinks = {}
        causal_outlinks = {}

    # process causal blocks
    for block_spec in diagram.nodes:
        block: SystemBase | Diagram = None

        # block names are used as locally (in this canvas) unique identifiers
        block_name = block_spec.name
        block_ui_id = block_spec.uuid
        block_uuid_to_name[block_ui_id] = block_name

        # these are used for rich errors before the block is created
        block_name_path = parent_path + [block_name]
        block_ui_id_path = parent_ui_id_path + [block_ui_id]

        if strict:
            _check_strict_fields(block_spec, block_name_path, block_ui_id_path)

        if block_spec.type == "core.Inport":
            exported_inputs.append(block_name)
        elif block_spec.type == "core.Outport":
            exported_outputs.append(block_name)
        elif block_spec.type == "core.Goto":
            goto_signal_name = block_spec.parameters["signal"].value
            goto_blocks[block_spec.uuid] = goto_signal_name
            continue
        elif block_spec.type == "core.From":
            goto_signal_name = block_spec.parameters["signal"].value
            from_blocks[block_spec.uuid] = goto_signal_name
            continue

        is_phealf_block = False

        try:
            # NOTE: refactor below contents of try into a function

            if block_overrides and block_name in block_overrides:
                # NOTE this was probably broken inside subdiagrams and looks extremely hacky anyway
                block_name_path_str = ".".join(block_name_path)
                block = block_overrides[block_name_path_str]

            # branches for recursing into subdiagrams
            elif block_spec.type == "core.ReferenceSubmodel":
                if strict:
                    raise StrictLoadError(
                        f"block {'.'.join(block_name_path)!r} is a "
                        f"core.ReferenceSubmodel; load_model_strict does not "
                        f"use registered submodels. Inline it as a core.Group.",
                        name_path=block_name_path,
                        ui_id_path=block_ui_id_path,
                    )
                logger.debug(
                    "Creating reference submodel %s (ref id: %s) "
                    "with instance_parameters: %s, call_site_namespace: %s",
                    block_name,
                    block_spec.submodel_reference_uuid,
                    block_spec.parameters,
                    namespace_params,
                )

                # Note: only expressions are supported here, no string literals

                parameters = eval_parameters(
                    instance_parameters=block_spec.parameters,
                    call_site_namespace=namespace_params,
                    name_path=block_name_path,
                    ui_id_path=block_ui_id_path,
                )

                block = ReferenceSubdiagram.create_diagram(
                    block_spec.submodel_reference_uuid,
                    instance_parameters=parameters,
                    global_discrete_interval=global_discrete_interval,
                    record_mode=record_mode,
                    instance_name=block_name,
                    recorded_signals=recorded_signals,
                    parent_path=parent_path + [block_name],
                    parent_ui_id_path=parent_ui_id_path + [block_ui_id],
                    uuid=block_spec.uuid,
                    start_time=start_time,
                )
            elif block_spec.type in ("core.Group", "core.Submodel"):
                block = GroupBlock(
                    block_spec,
                    global_discrete_interval,
                    subdiagrams,
                    state_machines,
                    acausal_networks,
                    parent_path=parent_path + [block_name],
                    parent_ui_id_path=parent_ui_id_path + [block_ui_id],
                    namespace_params=namespace_params,
                    record_mode=record_mode,
                    recorded_signals=recorded_signals,
                    start_time=start_time,
                    strict=strict,
                    port_names=(
                        [port.name for port in block_spec.inputs],
                        [port.name for port in block_spec.outputs],
                    ),
                )
            # branch for normal 'blocks'. not subdiagrams.
            else:
                common_kwargs = {
                    "name": block_name,
                    "ui_id": block_ui_id,
                }
                if "finalize_script" in block_spec.parameters:
                    import warnings
                    warnings.warn(
                        f"Block '{block_name}' has a finalize_script "
                        f"parameter. finalize_script execution is not "
                        f"currently implemented and will be ignored.",
                        UserWarning,
                    )
                if block_spec.type.startswith("acausal."):
                    # NOTE: the above condition is terrible
                    # NOTE: acausal blocks were already isolated and processed, nothing to do here.
                    # NOTE: we need to flag that the 'block' being processed is not a 'LeafSystem'
                    # to avoid further processing (only applicable to LeafSystems) being applied to it.
                    is_phealf_block = True
                else:
                    # resolved before the parameters so that a refused kind is
                    # reported as such, not as its first non-literal parameter
                    block_fcn = _resolve_block_fcn(
                        block_spec, strict, block_name_path, block_ui_id_path
                    )
                parameters = _evaluate_parameters(
                    strict,
                    instance_parameters=block_spec.parameters,
                    call_site_namespace=namespace_params,
                    name_path=block_name_path,
                    ui_id_path=block_ui_id_path,
                )
                # branches for 'special' blocks
                if is_phealf_block:
                    pass
                elif block_spec.type == "core.StateMachine":
                    state_machine = state_machines.get(
                        block_spec.state_machine_diagram_id
                    )
                    if strict:
                        if state_machine is None:
                            raise StrictLoadError(
                                f"block {'.'.join(block_name_path)!r} names a "
                                "state machine definition that the document "
                                "does not hold",
                                name_path=block_name_path,
                                ui_id_path=block_ui_id_path,
                            )
                        try:
                            block = block_fcn(
                                block_spec=block_spec,
                                discrete_interval=global_discrete_interval,
                                state_machine_diagram=state_machine,
                                strict=True,
                                **common_kwargs,
                                **parameters,
                            )
                        except (StateMachineGrammarError, ChartError) as error:
                            raise StrictLoadError(
                                f"block {'.'.join(block_name_path)!r} "
                                f"(core.StateMachine): {error}",
                                name_path=block_name_path,
                                ui_id_path=block_ui_id_path,
                            ) from None
                    else:
                        block = block_fcn(
                            block_spec=block_spec,
                            discrete_interval=global_discrete_interval,
                            state_machine_diagram=state_machines[
                                block_spec.state_machine_diagram_id
                            ],
                            **common_kwargs,
                            **parameters,
                        )
                elif block_spec.type == "core.ModelicaFMU":
                    block = block_fcn(
                        block_spec=block_spec,
                        discrete_interval=global_discrete_interval,
                        start_time=start_time,
                        **common_kwargs,
                        **parameters,
                    )
                elif block_spec.type in block_interface.PLANT_KINDS:
                    plant = None
                    if block_spec.uuid in subdiagrams.references:
                        # The plant is evaluated inside the filter, not part
                        # of this diagram, so none of its signals is recorded.
                        plant = GroupBlock(
                            block_spec,
                            global_discrete_interval,
                            subdiagrams,
                            state_machines,
                            acausal_networks,
                            parent_path=block_name_path,
                            parent_ui_id_path=block_ui_id_path,
                            namespace_params=namespace_params,
                            record_mode=record_mode,
                            recorded_signals=None,
                            start_time=start_time,
                            strict=strict,
                        )
                    elif strict:
                        raise StrictLoadError(
                            f"block {'.'.join(block_name_path)!r} "
                            f"({block_spec.type}) holds no plant sub-diagram; "
                            "load_model_strict does not use a registered "
                            "reference submodel as its plant. Give the node "
                            "its plant as a sub-diagram.",
                            name_path=block_name_path,
                            ui_id_path=block_ui_id_path,
                        )
                    block = block_fcn(
                        plant=plant,
                        block_spec=block_spec,
                        discrete_interval=global_discrete_interval,
                        **common_kwargs,
                        **parameters,
                    )
                elif block_spec.type in block_interface.CONTAINER_KINDS:
                    if block_spec.uuid not in subdiagrams.references:
                        message = (
                            f"block {'.'.join(block_name_path)!r} "
                            f"({block_spec.type}) names no sub-diagram for "
                            "its submodel"
                        )
                        if strict:
                            raise StrictLoadError(
                                message,
                                name_path=block_name_path,
                                ui_id_path=block_ui_id_path,
                            )
                        raise ValueError(message)
                    # The submodel is evaluated inside the block, not part of
                    # this diagram, so none of its signals is recorded.
                    submodel = GroupBlock(
                        block_spec,
                        global_discrete_interval,
                        subdiagrams,
                        state_machines,
                        acausal_networks,
                        parent_path=block_name_path,
                        parent_ui_id_path=block_ui_id_path,
                        namespace_params=namespace_params,
                        record_mode=record_mode,
                        recorded_signals=None,
                        start_time=start_time,
                        strict=strict,
                    )
                    block = block_fcn(
                        submodel=submodel,
                        block_spec=block_spec,
                        discrete_interval=global_discrete_interval,
                        **common_kwargs,
                        **parameters,
                    )
                elif block_spec.type == block_interface.EXPRESSION_KIND:
                    # The formula is read by the block's own grammar on both
                    # paths, never evaluated; a refusal names the node, then
                    # the syntax and its column.
                    try:
                        block = block_fcn(
                            block_spec=block_spec,
                            discrete_interval=global_discrete_interval,
                            **common_kwargs,
                            **parameters,
                        )
                    except ExpressionError as error:
                        message = (
                            f"block {'.'.join(block_name_path)!r} "
                            f"({block_spec.type}): {error.message}"
                        )
                        fields = dict(
                            name_path=block_name_path,
                            ui_id_path=block_ui_id_path,
                            parameter_name=error.parameter_name,
                        )
                        if strict:
                            raise StrictLoadError(message, **fields) from None
                        raise BlockParameterError(message=message, **fields) from None
                else:
                    block = block_fcn(
                        block_spec=block_spec,
                        discrete_interval=global_discrete_interval,
                        **common_kwargs,
                        **parameters,
                    )

                if block_spec.inputs and not is_phealf_block:
                    input_port_names = _input_port_names(block_spec, block, block_name_path)
                    for port_name, port in zip(input_port_names, block.input_ports):
                        port.name = port_name

                if block_spec.outputs and not is_phealf_block:
                    output_port_names = [port.name for port in block_spec.outputs]
                    for port_name, port in zip(output_port_names, block.output_ports):
                        port.name = port_name

                if not is_phealf_block:
                    _apply_units(block, block_spec)

            # NOTE: Here we assume that the port order is the same in the frontend and jaxonomy
            # Log anything with record=True
            if block_spec.outputs and recorded_signals is not None:
                for i, port in enumerate(block_spec.outputs):
                    if port.record or record_mode == "all":
                        if is_phealf_block:
                            if block_ui_id in acausal_system.outports_maps.keys():
                                if (
                                    i
                                    in acausal_system.outports_maps[block_ui_id].keys()
                                ):
                                    # when the block is part of a acausal_system, we map its 'recorded'
                                    # ports to the corresponding acausal_system port.
                                    port_id = acausal_system.outports_maps[block_ui_id][
                                        i
                                    ]
                                    port_path = parent_path + [block_name, port.name]
                                    port_path = ".".join(port_path)
                                    logger.debug("Recording %s", port_path)
                                    recorded_signals[port_path] = (
                                        acausal_system.output_ports[port_id]
                                    )
                            else:
                                # this port is an acausal port, do nothing.
                                continue
                        else:
                            port_path = parent_path + [block_name, port.name]
                            port_path = ".".join(port_path)
                            logger.debug("Recording %s", port_path)

                            if i < 0 or i >= len(block.output_ports):
                                # This unlikely error can happen when for instance there's
                                # an invalid JSON with more i/o ports than what jaxonomy
                                # defines (eg. old StateSpace blocks)
                                raise LegacyBlockConfigurationError(
                                    message=f"Output port index {i} out of range "
                                    f"(0-{len(block.output_ports)-1})",
                                    name_path=block_name_path,
                                    ui_id_path=block_ui_id_path,
                                    port_index=i,
                                    port_name=port.name,
                                    port_direction="out",
                                )

                            recorded_signals[port_path] = block.output_ports[i]

            if not is_phealf_block:
                builder.add(block)
                blocks[block_name] = block

        except (StaticError, BlockInitializationError, StrictLoadError) as exc:
            raise exc
        except Exception as exc:
            traceback.print_exc()
            if isinstance(exc, JaxonomyError):
                # Avoid repetition in the error message by only keeping this info in
                # the top-level error
                exc.name_path = None
                exc.system_id = None
            path = ".".join(block_name_path)
            raise BlockInitializationError(
                message=f"Failed to create block {path} of type {block_spec.type}",
                system=block,
                name_path=block_name_path,
                ui_id_path=block_ui_id_path,
            ) from exc

    # Export the input port of any Inport
    inport_names = [blocks[key].name for key in exported_inputs]
    outport_names = [blocks[key].name for key in exported_outputs]
    if port_names is not None:
        inport_names = _exported_port_names(port_names[0], inport_names)
        outport_names = _exported_port_names(port_names[1], outport_names)
    for input_port_id_key, inport_name in zip(exported_inputs, inport_names):
        builder.export_input(blocks[input_port_id_key].input_ports[0], name=inport_name)

    # Export the output port of any Outport
    for output_port_id_key, outport_name in zip(exported_outputs, outport_names):
        builder.export_output(
            blocks[output_port_id_key].output_ports[0], name=outport_name
        )

    # find the links associated with Goto and From blocks
    # so that eventually we have a maps like:
    #   signal_name->(src_node,src_port)
    #   signal_name->list[(dst_node,dst_port)]
    goto_src_map = {}
    from_dst_map = {}
    goto_from_links = []
    if goto_blocks:
        for link in diagram.links:
            if not link.dst or not link.src:
                continue
            if link.dst.node in goto_blocks.keys():
                # this makes the map: signal_name->(src_node,src_port)
                signal_name = goto_blocks[link.dst.node]
                goto_src_map[signal_name] = (
                    link.src.node,
                    int(link.src.port),
                )
                # take note that this link will not create a jaxonomy diagram connection
                goto_from_links.append(link.uuid)
            if link.src.node in from_blocks.keys():
                # this makes the map: signal_name->list[(dst_node,dst_port)]
                signal_name = from_blocks[link.src.node]
                dst_tuple = (link.dst.node, int(link.dst.port))
                if signal_name in from_dst_map.keys():
                    from_dst_map[from_blocks[link.src.node]].append(dst_tuple)
                else:
                    from_dst_map[from_blocks[link.src.node]] = [dst_tuple]
                # take note that this link will not create a jaxonomy diagram connection
                goto_from_links.append(link.uuid)

        # finally run through all the From block destinations, and connect them to their
        # corresponding Goto block sources
        for signal_name, dst_list in from_dst_map.items():
            src_node, src_port_index = goto_src_map[signal_name]
            src_block_name = block_uuid_to_name[src_node]
            for dst_node, dst_port_index in dst_list:
                dst_block_name = block_uuid_to_name[dst_node]
                builder.connect(
                    blocks[src_block_name].output_ports[src_port_index],
                    blocks[dst_block_name].input_ports[dst_port_index],
                )

    for link in diagram.links:
        if (
            (link.src is None)
            or (link.dst is None)
            or (link.src.node not in block_uuid_to_name)
            or (link.dst.node not in block_uuid_to_name)
            or link.uuid in acausal_links.keys()  # handled in build_acausal_system()
            or link.uuid in goto_from_links  # handled above
        ):
            continue

        src_block_name = block_uuid_to_name[link.src.node]
        dst_block_name = block_uuid_to_name[link.dst.node]
        src_port_index = int(link.src.port)
        dst_port_index = int(link.dst.port)

        if acausal_network is not None:
            if link.uuid in causal_inlinks.keys():
                dst_block_name = acausal_system.name
                dst_port_index = acausal_system.inports_maps[link.dst.node][
                    dst_port_index
                ]
            elif link.uuid in causal_outlinks.keys():
                src_block_name = acausal_system.name
                src_port_index = acausal_system.outports_maps[link.src.node][
                    src_port_index
                ]
        else:
            # These unlikely errors can happen when for instance there's
            # an invalid JSON with more i/o ports than what jaxonomy
            # defines (eg. old StateSpace blocks)
            # NOTE: these errors cannot happen for phealf related links.
            if src_port_index < 0 or src_port_index >= len(
                blocks[src_block_name].output_ports
            ):
                raise LegacyBlockConfigurationError(
                    f"Invalid src port index {src_port_index} for block {blocks[src_block_name].name}",
                    name_path=block_name_path,
                    ui_id_path=block_ui_id_path,
                )
            elif dst_port_index < 0 or dst_port_index >= len(
                blocks[dst_block_name].input_ports
            ):
                raise LegacyBlockConfigurationError(
                    f"Invalid dst port index {dst_port_index} for block {blocks[dst_block_name].name}",
                    name_path=block_name_path,
                    ui_id_path=block_ui_id_path,
                )

        builder.connect(
            blocks[src_block_name].output_ports[src_port_index],
            blocks[dst_block_name].input_ports[dst_port_index],
        )

    return builder.build(name=name, ui_id=ui_id, parameters=model_parameters)


def identify_acausal_networks(
    name: str,
    diagram: model_json.Diagram,
    subdiagrams: dict[str, model_json.Diagram],
    parent_ui_id_path: list[str] = None,
    parent_path: list[str] = None,
    ui_id: str = None,
    acausal_networks: dict[str, AcausalNetwork] = None,
) -> dict[str, AcausalNetwork]:
    """
    Acausal diagrams are a subset of the diagram on a canvas. The subset is made up of
    all the acausal component blocks on the canvas, and all the link between two acausal
    ports of those blocks.
    Acausal diagrams cannot be processed the same way as causal diagrams, e.g. create one
    LeafSystem at a time, connect the inputs/outputs, and then 'build' the diagram. Acausal
    diagrams must have all components and network equations collection into one equation
    set, and from thei equation set a single LeafSystem (acausal_system) is produce.
    Therefore, before the model traversal for creating LeafSystems and building diagrams,
    we have this model traversal which collects the acausal blocks and links that make
    up the acausal diagram in a given canvas. this data is retained, and then when the
    same canvas is reached in the second model traversal, first we will process the acausal
    block/inks to create the Acausal LeafSystem (acausal_system), and integrate that into the
    rest of the diagram on that canvas replacing the acausal blocks and links that were
    there in the UI representation.
    In this traversal, there is no attempt to evaluate parameters, nor create class
    instances for blocks. The goal is only to isolate the subset of the diagram that is
    the acausal diagram. As such, we can treat submodels the same as groups.
    """

    if parent_path is None:
        parent_path = []

    if parent_ui_id_path is None:
        parent_ui_id_path = []

    # The "node_spec" passed here is the "node" specification that doesn't
    # contain the actual blocks. the info about the block that constains the
    # subdiagram, e.g. submodel instance.

    # acausal networks only supported within a single canvas for now
    if acausal_networks is None:
        acausal_networks = {}
    # this data is retained for use in the next model traversal.
    blocks = {}  # dict{acausal_block_uuid:block_spec}
    acausal_links = {}  # links between two acausal ports
    causal_inlinks = {}  # links between causal_block and actuator_causal_port
    causal_outlinks = {}  # links between sensor_causal_port and causal_block

    # this data is only used here locally, and tossed on departure.
    acausal_system_input_ui_ids = {}  # dict{block_ui_id:list(port_idx)}
    acausal_system_output_ui_ids = {}  # dict{block_ui_id:list(port_idx)}
    block_uuid_to_name = {}

    for block_spec in diagram.nodes:
        # block names are used as locally (in this canvas) unique identifiers
        block_name = block_spec.name
        block_ui_id = block_spec.uuid
        block_uuid_to_name[block_ui_id] = block_name

        # these are used for rich errors before the block is created
        block_name_path = parent_path + [block_name]
        block_ui_id_path = parent_ui_id_path + [block_ui_id]

        # branche for recursing into subdiagrams
        if block_spec.type == "core.ReferenceSubmodel":
            # acausal diagrams under submodels are processed in RegisterSubmodel.
            continue
        elif block_spec.type in (
            "core.Group",
            "core.Submodel",
            *block_interface.CONTAINER_KINDS,
        ) or (
            block_spec.type in block_interface.PLANT_KINDS
            and block_spec.uuid in subdiagrams.references
        ):
            acausal_networks = identify_acausal_networks(
                name=block_name,
                diagram=subdiagrams.get_diagram(block_spec.uuid),
                subdiagrams=subdiagrams,
                parent_path=block_name_path,
                parent_ui_id_path=block_ui_id_path,
                ui_id=block_ui_id,
                acausal_networks=acausal_networks,
            )

        # branch for identifying acausal component blocks
        elif block_spec.type.startswith("acausal."):
            # NOTE: the above condition is terrible
            blocks[block_ui_id] = block_spec
            # print(f"acausal block inputs: {block_spec.inputs}")
            if block_spec.inputs:
                for idx, ioport in enumerate(block_spec.inputs):
                    # NOTE, we need a more explicit way to identify explicit ports of acausal blocks
                    if ioport.variant.variant_kind is None:
                        if block_ui_id not in acausal_system_input_ui_ids.keys():
                            acausal_system_input_ui_ids[block_ui_id] = []
                        port_ids = acausal_system_input_ui_ids[block_ui_id]
                        port_ids.append(idx)
                        acausal_system_input_ui_ids[block_ui_id] = port_ids

            # print(f"acausal block outputs: {block_spec.outputs}")
            if block_spec.outputs:
                for idx, ioport in enumerate(block_spec.outputs):
                    # NOTE, we need a more explicit way to identify explicit ports of acausal blocks
                    if ioport.variant.variant_kind is None:
                        if block_ui_id not in acausal_system_output_ui_ids.keys():
                            acausal_system_output_ui_ids[block_ui_id] = []
                        port_ids = acausal_system_output_ui_ids[block_ui_id]
                        port_ids.append(idx)
                        acausal_system_output_ui_ids[block_ui_id] = port_ids

    acausal_system_block_ui_ids = set(blocks.keys())
    for link in diagram.links:
        if (
            (link.src is None)
            or (link.dst is None)
            or (link.src.node not in block_uuid_to_name)
            or (link.dst.node not in block_uuid_to_name)
        ):
            continue

        src_block_name = block_uuid_to_name[link.src.node]
        dst_block_name = block_uuid_to_name[link.dst.node]
        src_port_index = int(link.src.port)
        dst_port_index = int(link.dst.port)

        node_ui_id_set = set([link.src.node, link.dst.node])
        # when the dst of a link is a block in the acausal_system network, this is a acausal_system
        # input, and vice versa for output. Ah, but not quite, read comments below.
        is_acausal_system_input = False
        is_acausal_system_output = False

        # this logic identifies when the dst port of this link has previously been identified
        # as a causal inport of an acausal source block. Since we only want to find causal links,
        # it is imperative that the port_side='inputs', since if port_side='outputs' means by
        # definition that this port cannot be a causal inport.
        if link.dst.node in acausal_system_input_ui_ids.keys():
            port_side_ok = True
            if link.dst.port_side:
                if link.dst.port_side != "inputs":
                    port_side_ok = False
            if (
                port_side_ok
                and dst_port_index in acausal_system_input_ui_ids[link.dst.node]
            ):
                is_acausal_system_input = True
        # similar to the above comment, but for sensor blocks, and hence causal outports, and
        # port_side (if present) must be 'outputs'.
        elif link.src.node in acausal_system_output_ui_ids.keys():
            port_side_ok = True
            if link.src.port_side:
                if link.src.port_side != "outputs":
                    port_side_ok = False
            if (
                port_side_ok
                and src_port_index in acausal_system_output_ui_ids[link.src.node]
            ):
                is_acausal_system_output = True

        if is_acausal_system_output and is_acausal_system_input:
            raise NotImplementedError(
                f"Direct causal connections between acausal sensors and actuators is not supported."
                f"Offending blocks: {src_block_name}, {dst_block_name}"
            )

        if (
            node_ui_id_set.issubset(acausal_system_block_ui_ids)
            and not is_acausal_system_input
            and not is_acausal_system_output
        ):
            # when both src and dst blocks are blocks in the physical network, and neither
            # has been identified as an explicit connection to the physical network, this
            # means this link is between two acausal ports.
            acausal_links[link.uuid] = link
        elif is_acausal_system_input and link.src.node not in blocks.keys():
            # dst node is a acausal_system actuator block, and the other is not an acausal block.
            # this case can only be a causal input to the acausal_system.
            causal_inlinks[link.uuid] = link
        elif is_acausal_system_output and link.dst.node not in blocks.keys():
            # src node is a acausal_system sensor block, and the other is not an acausal block.
            # this case can only be a causal output from the acausal_system.
            causal_outlinks[link.uuid] = link

    if blocks:
        acausal_network = AcausalNetwork(
            blocks=blocks,
            acausal_links=acausal_links,
            causal_inlinks=causal_inlinks,
            causal_outlinks=causal_outlinks,
        )
        parent_ui_id_path_str = ".".join(parent_ui_id_path)
        acausal_networks[parent_ui_id_path_str] = acausal_network

    return acausal_networks


def build_acausal_system(
    acausal_network: AcausalNetwork,
    namespace_params,
    name: str,
    parent_path: list[str],
    parent_ui_id_path: list[str],
    strict: bool = False,
) -> LeafSystem:
    """
    this builds an AcausalDiagram object using the data for blocks and links that was collected
    for the acausal_system during the model traversal in identify_acausal_networks().
    """
    blocks = acausal_network.blocks
    links = acausal_network.acausal_links

    # create acausal component objects from block_specs
    uuid_to_comp = {}
    comp_to_uuid = {}
    comp_to_inports_map = {}
    comp_to_outports_map = {}
    ev = EqnEnv()
    for block_spec in blocks.values():
        block_name_path = parent_path + [block_spec.name]
        block_ui_id_path = parent_ui_id_path + [block_spec.uuid]
        common_kwargs = {"name": block_spec.name}
        if block_spec.type == block_interface.ACAUSAL_COMPONENT_KIND:
            # JSON text read by the component's own grammar on both paths,
            # never evaluated (DEC-036)
            parameters = {
                k: p.value for k, p in (block_spec.parameters or {}).items()
            }
        else:
            parameters = _evaluate_parameters(
                strict,
                instance_parameters=block_spec.parameters,
                call_site_namespace=namespace_params,
                name_path=block_name_path,
                ui_id_path=block_ui_id_path,
            )
        block_fcn = _resolve_block_fcn(
            block_spec, strict, block_name_path, block_ui_id_path
        )
        try:
            comp = block_fcn(
                ev,
                block_spec=block_spec,
                **common_kwargs,
                **parameters,
            )
        except ComponentDefinitionError as error:
            message = f"block {'.'.join(block_name_path)!r} ({block_spec.type}): {error}"
            fields = dict(
                name_path=block_name_path,
                ui_id_path=block_ui_id_path,
                parameter_name=error.parameter,
            )
            if strict:
                raise StrictLoadError(message, **fields) from None
            raise BlockParameterError(message=message, **fields) from None
        uuid_to_comp[block_spec.uuid] = comp
        comp_to_uuid[comp] = block_spec.uuid

        # make a maps between json port index and component port name
        inports_map = {}
        for i, port in enumerate(block_spec.inputs):
            if port.variant.variant_kind is None:
                # this means it is a causal port
                # inports_map[i] = port.name
                inports_map[port.name] = i
        if inports_map:
            comp_to_inports_map[comp] = inports_map

        outports_map = {}
        for i, port in enumerate(block_spec.outputs):
            if port.variant.variant_kind is None:
                # this means it is a causal port
                # outports_map[i] = port.name
                outports_map[port.name] = i
        if outports_map:
            comp_to_outports_map[comp] = outports_map

    # print(f"\n\n{comp_to_inports_map=}\n\n")
    # print(f"\n\n{comp_to_outports_map=}\n\n")

    # create acausal diagram object
    ad = AcausalDiagram(name=name, comp_list=uuid_to_comp.values())

    # define connections in the acausal network
    for link_uuid, link in links.items():
        cmp_a = uuid_to_comp[link.src.node]
        cmp_b = uuid_to_comp[link.dst.node]

        src_port_index = int(link.src.port)
        dst_port_index = int(link.dst.port)

        # NOTE: this is a garnly nasty hack on top of the one below.
        # the UI has peculiar way of recording how links are connected when
        # they are between acausal ports (in order to deal with the any to any freedom).
        # normally, 'src' means the round exit port, and 'dst' means the triangle
        # entry port. but for acausal connections, this doesn't necessarily hold.
        # there is an optional qualifier in end point (e.g. 'src') called 'port_side'.
        # port_side overrides the src->round and dst->triangle rule, so that it becomes
        # port_side='outputs'->round, port_side='inputs'->triangle.
        # this means that the 'sign' of the hacky +/- index used below is controlled
        # by the port_side field when it is present.
        cmp_a_port_index_sign = 1
        if link.src.port_side == "inputs":
            cmp_a_port_index_sign = -1
        cmp_b_port_index_sign = -1
        if link.dst.port_side == "outputs":
            cmp_b_port_index_sign = 1

        # NOTE: this is a wicked nasty hack
        # acausal components ports should really be referred to by name, but json
        # links refer to ports by src/dst+index. acausal components do not have src/dst,
        # so to differentiate here we make dst index negative, that way components can
        # use the index only to know which port is connected.
        # as such, we have to index starting at one because we cant differentiate between
        # 0 and -0.
        cmp_a_port_idx = (src_port_index + 1) * cmp_a_port_index_sign
        cmp_b_port_idx = (dst_port_index + 1) * cmp_b_port_index_sign
        # print(f"{cmp_a=} {cmp_a_port_idx=} {cmp_a.port_idx_to_name=}")
        # print(f"{cmp_b=} {cmp_b_port_idx=} {cmp_b.port_idx_to_name=}")
        port_a = cmp_a.port_idx_to_name[cmp_a_port_idx]
        port_b = cmp_b.port_idx_to_name[cmp_b_port_idx]
        ad.connect(cmp_a, port_a, cmp_b, port_b)

    # create an acausal compiler object, and generate the acausal_system
    compiler = AcausalCompiler(ev, ad, verbose=False)
    acausal_system = compiler.generate_acausal_system(name=name)

    # This creats a map of the form {cmp_ui_id: {cmp_port_id: acausal_system_port_id}} which is
    # required for:
    #   1] reconnecting any out going links from the original diagram components'
    #   causal out ports, to the acausal_system out ports.
    #   2] asserting that a acausal_system out port should be recorded by checking if the
    #   corresponding component casual out port was requested to be recorded.
    # NOTE: the reason why we create the map by iterating over acausal_system.outsym_to_portid
    # as opposed to acausal_network.causal_outlinks is because a sensor component causal
    # outport is not necessarily connected to any thing, but we still need this map for
    # item 2 above.
    outports_maps: dict[str, dict[int, int]] = {}
    if acausal_system.outsym_to_portid is not None:
        for sym, acausal_system_port_id in acausal_system.outsym_to_portid.items():
            cmp = ad.sym_to_cmp[sym]
            cmp_ui_id = comp_to_uuid[cmp]
            ports_map = comp_to_outports_map[cmp]
            # NOTE: this is very hacky. should have the Sym object retain the
            # base string that is also the component port name.
            port_name = sym.name.replace(cmp.name + "_", "")
            cmp_port_id = ports_map[port_name]
            cmp_port_map = outports_maps.get(cmp_ui_id, {})
            cmp_port_map[cmp_port_id] = acausal_system_port_id
            outports_maps[cmp_ui_id] = cmp_port_map

    # This repeats the above, but for in ports. Obvioulsy, the 'recorded' part
    # doesn't apply.
    # NOTE: here we could iterate over acausal_network.causal_inlinks, but that
    # would require that comp_to_inports_map be made the other way around. So to
    # keep things simple, we just produce the map the same way for both in and out.
    inports_maps: dict[str, dict[int, int]] = {}
    if acausal_system.insym_to_portid is not None:
        for sym, acausal_system_port_id in acausal_system.insym_to_portid.items():
            cmp = ad.sym_to_cmp[sym]
            cmp_ui_id = comp_to_uuid[cmp]
            ports_map = comp_to_inports_map[cmp]
            # NOTE: this is very hacky. should have the Sym object retain the
            # base string that is also the component port name.
            port_name = sym.name.replace(cmp.name + "_", "")
            cmp_port_id = ports_map[port_name]
            cmp_port_map = inports_maps.get(cmp_ui_id, {})
            cmp_port_map[cmp_port_id] = acausal_system_port_id
            inports_maps[cmp_ui_id] = cmp_port_map

    # save these maps for later lookups when writing signal_types.json
    # NOTE: saving in the object is pretty hacky but way simpler than passing around
    acausal_system.acausal_network = acausal_network
    acausal_system.outports_maps = outports_maps
    acausal_system.inports_maps = inports_maps

    return acausal_system


def simulation_settings(
    config: model_json.Configuration, recorded_signals: dict[str, SystemCallback] = None
):
    sim_output_mode_lookup = {
        "auto": ResultsMode.auto,
        "discrete_steps_only": ResultsMode.discrete_steps_only,
        "fixed_interval": ResultsMode.fixed_interval,
    }
    sim_output_mode = sim_output_mode_lookup.get(
        config.sim_output_mode, ResultsMode.auto
    )

    method = config.solver.method
    if method in ["auto", "non-stiff"]:
        pass
    elif method in ["RK45"]:
        method = "non-stiff"
    elif method in ["stiff", "BDF", "Kvaerno5"]:
        method = "stiff"
    else:
        raise ValueError(f"Unsupported solver method: {config.solver.method}")

    # NOTE: Rename to max_checkpoints
    max_checkpoints = config.solver.max_checkpoints

    numerical_backend = config.numerical_backend or "auto"
    if numerical_backend not in ["auto", "numpy", "jax"]:
        raise ValueError(f"Unsupported numerical backend: {config.numerical_backend}")
    if numerical_backend == "auto":
        numerical_backend = backend.active_backend

    results_options = ResultsOptions(
        mode=sim_output_mode,
        max_results_interval=config.max_results_interval,
        fixed_results_interval=config.fixed_results_interval,
    )

    simulator_options = SimulatorOptions(
        math_backend=numerical_backend,
        max_major_steps=config.max_major_steps,
        max_major_step_length=config.sample_time,
        min_minor_step_size=config.solver.min_step,
        max_minor_step_size=config.solver.max_step,
        max_checkpoints=max_checkpoints,
        atol=config.solver.absolute_tolerance,
        rtol=config.solver.relative_tolerance,
        ode_solver_method=method,
        return_context=False,
        recorded_signals=recorded_signals,
        save_time_series=recorded_signals is not None and len(recorded_signals) > 0,
    )

    logger.info("Simulation settings: %s", simulator_options)
    logger.info("Results settings: %s", results_options)

    return results_options, simulator_options
