# SPDX-License-Identifier: MIT
"""`load_model_strict` loads literal documents and runs nothing from them.

Three lines of evidence:

- documents carrying code (an `eval` payload, an init script, a
  `core.PythonScript` or `core.CustomLeafSystem` node, a `file_path` field, a
  state machine guard or action outside the literal grammar) are refused with
  an error that names the node, and the payload never runs;
- every example document under `test/app` that uses literal parameters only
  loads, with the same block parameters the permissive loader produces, and
  so does the exporter's output for every kind the strict loader accepts;
- `eval` and `exec` are confined to the permissive loader: a static pass over
  the serialization package, and a run of the strict loader with both
  builtins replaced by a function that raises.
"""

from __future__ import annotations

import ast
import builtins
import copy
import glob
import json
import os
import re
import sys

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, Parameter, library, simulate
from jaxonomy.dashboard import serialization
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
    loads_model_strict,
    parse_literal,
)
from jaxonomy.dashboard.serialization.to_model_json import convert

from .test_registry_conformance import CANNOT_ROUND_TRIP, FACTORIES

pytestmark = pytest.mark.minimal

_PACKAGE = os.path.dirname(serialization.__file__)
_APP_DIR = os.path.join(os.path.dirname(__file__), "..", "app")


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _node(name, kind, parameters=None, uuid=None, **extra):
    return {
        "name": name,
        "type": kind,
        "uuid": uuid or f"00000000-0000-4000-8000-{abs(hash(name)) % 10**12:012d}",
        "inputs": extra.pop("inputs", []),
        "outputs": extra.pop("outputs", [{"name": "out_0", "kind": "static"}]),
        "parameters": {
            k: ({"value": v} if not isinstance(v, dict) else v)
            for k, v in (parameters or {}).items()
        },
        **extra,
    }


def _document(nodes, links=(), **top):
    return {
        "schema_version": 1,
        "uuid": "00000000-0000-4000-8000-000000000000",
        "name": "doc",
        "diagram": {
            "uuid": "00000000-0000-4000-8000-000000000001",
            "nodes": list(nodes),
            "links": list(links),
        },
        "submodels": {"diagrams": {}, "references": {}},
        "state_machines": {},
        "parameters": {},
        "configuration": {},
        **top,
    }


def _constant(value):
    return _document([_node("c", "core.Constant", {"value": value})])


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_eval_payload_is_refused_and_not_run(tmp_path):
    marker = tmp_path / "ran"
    payload = f"__import__('os').system('touch {marker}')"
    with pytest.raises(StrictLoadError, match=r"parameter 'value' of block 'c'"):
        load_model_strict(_constant(payload))
    assert not marker.exists(), "the strict loader executed the document"
    # the same document runs under the permissive loader, which is the point
    load_model(_constant("1.0"))


@pytest.mark.parametrize(
    "value",
    ["a", "2 * k", "np.eye(3)", "[0.0, a]", "x[0]", "lambda: 0", "(1).real", "{}"],
)
def test_names_calls_and_operators_are_refused(value):
    with pytest.raises(StrictLoadError, match="not a literal"):
        load_model_strict(_constant(value))


def test_init_script_is_refused(tmp_path):
    script = tmp_path / "init.py"
    script.write_text("raise RuntimeError('ran')\n")
    document = _constant("1.0")
    document["configuration"] = {
        "workspace": {"init_scripts": [{"file_name": str(script)}]}
    }
    with pytest.raises(StrictLoadError, match="init script"):
        load_model_strict(document)


def _text(value):
    return {"value": value, "is_string": True}


@pytest.mark.parametrize(
    "kind, parameters",
    [
        ("core.CustomLeafSystem", {"file_path": _text("x.py"), "class_name": _text("X")}),
        ("core.CustomLeafSystem", {"inline": "true", "source_code": _text(""), "class_name": _text("X")}),
        ("core.PythonScript", {"init_script": _text(""), "user_statements": _text("y = 1")}),
        ("core.ModelicaFMU", {"file_name": _text("x.fmu")}),
        ("core.DataSource", {"file_name": _text("x.csv")}),
        ("core.Ros2Subscriber", {"topic": _text("/t"), "msg_type": _text("os/system")}),
        ("core.NoSuchBlock", {}),
    ],
)
def test_kinds_that_run_code_or_open_files_are_refused(kind, parameters):
    document = _document([_node("victim", kind, parameters)])
    with pytest.raises(StrictLoadError, match="block 'victim'") as info:
        load_model_strict(document)
    assert kind in str(info.value) or "carries" in str(info.value)


def test_exported_state_machine_loads_and_runs_no_source(tmp_path):
    """The exporter writes a state machine's guards and actions as text under
    `state_machines`; the strict loader parses them under a literal-only
    grammar (see test_strict_state_machine) instead of evaluating them."""
    diagram, _ = FACTORIES["core.StateMachine"](tmp_path)
    model, _ = convert(diagram)
    document = json.loads(json.dumps(model.to_dict()))
    assert document["state_machines"]
    assert load_model_strict(document).diagram["blk"] is not None


@pytest.mark.parametrize(
    "field", ["file_path", "class_name", "source_code", "init_script",
              "user_statements", "finalize_script"],
)
def test_code_fields_are_refused_on_any_kind(field):
    document = _document(
        [_node("victim", "core.Constant", {"value": "1.0", field: {"value": "x", "is_string": True}})]
    )
    with pytest.raises(StrictLoadError, match=rf"'victim' carries \['{field}'\]"):
        load_model_strict(document)


def test_reference_submodel_is_refused():
    document = _document(
        [_node("sub", "core.ReferenceSubmodel", {}, submodel_reference_uuid="abc")]
    )
    with pytest.raises(StrictLoadError, match="'sub' is a core.ReferenceSubmodel"):
        load_model_strict(document)


def test_error_names_the_node_inside_a_group():
    inner = _node("inner_c", "core.Constant", {"value": "import os"})
    group = _node("grp", "core.Group", {}, uuid="00000000-0000-4000-8000-000000000099")
    document = _document([group])
    document["submodels"] = {
        "diagrams": {
            "00000000-0000-4000-8000-000000000098": {
                "uuid": "00000000-0000-4000-8000-000000000098",
                "nodes": [inner],
                "links": [],
            }
        },
        "references": {
            "00000000-0000-4000-8000-000000000099": {
                "diagram_uuid": "00000000-0000-4000-8000-000000000098"
            }
        },
    }
    with pytest.raises(StrictLoadError, match="block 'grp.inner_c'") as info:
        load_model_strict(document)
    assert info.value.name_path == ["grp", "inner_c"]


def test_unknown_backend_is_refused():
    document = _constant("1.0")
    document["configuration"] = {"numerical_backend": "torch"}
    with pytest.raises(StrictLoadError, match="numerical_backend"):
        load_model_strict(document)


# ---------------------------------------------------------------------------
# The literal grammar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1", 1),
        ("-2.5", -2.5),
        ("+3", 3),
        ("1e-3", 1e-3),
        ("True", True),
        ("false", False),
        ("None", None),
        ("inf", float("inf")),
        ("'abc'", "abc"),
        ("[1, 2.0, -3]", [1, 2.0, -3]),
        ("[[1.0, 2.0], [3.0, 4.0]]", [[1.0, 2.0], [3.0, 4.0]]),
        ("()", ()),
        ("(1,)", (1,)),
        ("('CPUExecutionProvider',)", ("CPUExecutionProvider",)),
    ],
)
def test_parse_literal_accepts(text, expected):
    assert parse_literal(text) == expected


def test_parse_literal_typed_spellings():
    arr = parse_literal("np.array([1, 2], dtype=np.int32)")
    assert arr.dtype == np.int32 and arr.tolist() == [1, 2]
    arr = parse_literal("jnp.array([[1.0, 2.0]])")
    assert arr.shape == (1, 2)
    scalar = parse_literal("np.float32(2.5)")
    assert isinstance(scalar, np.float32) and scalar == 2.5


@pytest.mark.parametrize(
    "text",
    [
        "a", "np.eye(2)", "np.array(x)", "np.array([1], dtype=object)",
        "np.array([1], order='C')", "np.float64", "np.float64(a)", "-'a'",
        "1 + 1", "[1][0]", "f()", "import os", "", "np.object_(1)",
        "__import__('os')", "{'a': 1}",
    ],
)
def test_parse_literal_rejects(text):
    with pytest.raises(ValueError):
        parse_literal(text)


def test_json_scalars_and_lists_are_accepted():
    document = _document(
        [
            _node("a", "core.Constant", {"value": 2}),
            _node("b", "core.Constant", {"value": [1.0, 2.0]}),
            _node("c", "core.Constant", {"value": True}),
        ]
    )
    diagram = load_model_strict(document).diagram
    assert float(Parameter.unwrap(diagram["a"].parameters["value"])) == 2.0
    assert Parameter.unwrap(diagram["b"].parameters["value"]).tolist() == [1.0, 2.0]
    assert bool(Parameter.unwrap(diagram["c"].parameters["value"])) is True


@pytest.mark.parametrize(
    "kind, parameters",
    [
        ("core.Constant", {"value": "1.0"}),
        ("core.Ramp", {"slope": "2.0"}),
        ("core.SineWave", {"frequency": "1.0"}),
        ("core.Step", {"step_time": "0.5"}),
    ],
)
def test_source_unit_given_as_text_loads(kind, parameters):
    from jaxonomy.framework.units import newton

    document = _document(
        [_node("src", kind, {**parameters, "units": _text("N")})]
    )
    for load in (load_model, load_model_strict):
        diagram = load(copy.deepcopy(document)).diagram
        assert diagram["src"].output_ports[0].units == newton


# ---------------------------------------------------------------------------
# Literal documents load, and load the same as the permissive loader
# ---------------------------------------------------------------------------


def _parameters(diagram) -> dict[str, dict]:
    out = {}
    for block in diagram.nodes:
        # a filter built on a plant sub-diagram: the literals it was built from
        params = getattr(block, "plant_arguments", None)
        if params is None:
            params = {**block.dynamic_parameters, **block.static_parameters}
        out[block.name] = {k: Parameter.unwrap(p) for k, p in params.items()}
    return out


def _same(a, b) -> bool:
    try:
        return np.asarray(a).tolist() == np.asarray(b).tolist()
    except (TypeError, ValueError):
        return a == b


def _assert_same_parameters(strict_diagram, permissive_diagram):
    strict_params = _parameters(strict_diagram)
    permissive_params = _parameters(permissive_diagram)
    assert set(strict_params) == set(permissive_params)
    for name in strict_params:
        assert set(strict_params[name]) == set(permissive_params[name]), name
        for key, value in strict_params[name].items():
            assert _same(value, permissive_params[name][key]), f"{name}.{key}"


def _is_literal_document(document: dict) -> bool:
    """True when nothing in the document needs the permissive loader."""
    workspace = (document.get("configuration") or {}).get("workspace") or {}
    if workspace.get("init_scripts"):
        return False
    if not all(
        p.get("is_string") or _is_literal(p.get("value"))
        for p in (document.get("parameters") or {}).values()
    ):
        return False
    submodels = document.get("submodels") or document.get("subdiagrams") or {}
    diagrams = [document["diagram"], *(submodels.get("diagrams") or {}).values()]
    for diagram in diagrams:
        for node in diagram["nodes"]:
            kind = node["type"]
            if kind == "core.ReferenceSubmodel":
                return False
            if kind not in ("core.Group", "core.Submodel", "core.Goto", "core.From"):
                if kind not in block_interface.STRICT_KINDS:
                    return False
            for p in (node.get("parameters") or {}).values():
                if not (p.get("is_string") or _is_literal(p.get("value"))):
                    return False
            if _names_a_file(node):
                return False
    return True


def _names_a_file(node: dict) -> bool:
    """An MLP whose parameters come from a file named by the document (refused: give ``weights``)."""
    named = ((node.get("parameters") or {}).get("file_name") or {}).get("value")
    return named not in (None, "", "None")


def _is_literal(value) -> bool:
    if not isinstance(value, str):
        return True
    if value in ("", "None"):
        return True
    try:
        parse_literal(value)
    except ValueError:
        return False
    return True


_EXAMPLES = sorted(
    p
    for p in glob.glob(os.path.join(_APP_DIR, "**", "*.json"), recursive=True)
    if "workdir" not in p and "signal_types" not in p and "simset" not in p
)


def _example_documents():
    documents = []
    for path in _EXAMPLES:
        with open(path) as f:
            try:
                document = json.load(f)
            except json.JSONDecodeError:
                continue
        if isinstance(document, dict) and "diagram" in document:
            documents.append((os.path.relpath(path, _APP_DIR), document))
    return documents


_DOCUMENTS = _example_documents()
_LITERAL_DOCUMENTS = [(p, d) for p, d in _DOCUMENTS if _is_literal_document(d)]
_OTHER_DOCUMENTS = [(p, d) for p, d in _DOCUMENTS if not _is_literal_document(d)]


def test_example_corpus_is_split():
    """The corpus has literal examples to prove loading on, and others."""
    assert len(_LITERAL_DOCUMENTS) >= 8, [p for p, _ in _LITERAL_DOCUMENTS]
    assert len(_OTHER_DOCUMENTS) >= 8, [p for p, _ in _OTHER_DOCUMENTS]


@pytest.mark.parametrize(
    "path, document", _LITERAL_DOCUMENTS, ids=[p for p, _ in _LITERAL_DOCUMENTS]
)
def test_literal_example_loads_strictly(path, document):
    strict = load_model_strict(copy.deepcopy(document)).diagram
    permissive = load_model(copy.deepcopy(document)).diagram
    _assert_same_parameters(strict, permissive)


@pytest.mark.parametrize(
    "path, document", _OTHER_DOCUMENTS, ids=[p for p, _ in _OTHER_DOCUMENTS]
)
def test_other_example_is_refused_not_run(path, document):
    with pytest.raises(StrictLoadError):
        load_model_strict(copy.deepcopy(document))


_STRICT_FACTORY_KINDS = sorted(
    k for k in FACTORIES
    if k in block_interface.STRICT_KINDS and k not in CANNOT_ROUND_TRIP
)


@pytest.mark.parametrize("kind", _STRICT_FACTORY_KINDS)
def test_exported_document_loads_strictly(kind, tmp_path):
    diagram, _ = FACTORIES[kind](tmp_path)
    model, _ = convert(diagram)
    text = json.dumps(model.to_dict())
    strict = loads_model_strict(text).diagram
    permissive = load_model(json.loads(text)).diagram
    _assert_same_parameters(strict, permissive)


def test_kalman_filter_round_trips_through_the_strict_loader():
    """A KalmanFilter is all literal matrices: the strict loader reads it back
    to the same bytes and the same estimate."""
    dt = 0.1
    A = np.array([[0.0, 1.0], [-2.0, -0.5]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    D = np.zeros((1, 1))
    b = DiagramBuilder()
    u = b.add(library.Sine(amplitude=1.0, frequency=2.0, name="u"))
    plant = b.add(
        library.LTISystem(A, B, C, D, initialize_states=np.array([1.0, 0.0]), name="plant")
    )
    kf = b.add(
        library.KalmanFilter(
            dt=dt,
            A=np.eye(2) + dt * A,
            B=dt * B,
            C=C,
            D=D,
            G=np.eye(2),
            Q=0.01 * np.eye(2),
            R=np.array([[0.1]]),
            x_hat_0=np.zeros(2),
            P_hat_0=np.eye(2),
            name="kf",
        )
    )
    b.connect(u.output_ports[0], plant.input_ports[0])
    b.connect(u.output_ports[0], kf.input_ports[0])
    b.connect(plant.output_ports[0], kf.input_ports[1])
    diagram = b.build(name="root")

    def estimate(d):
        results = simulate(
            d, d.create_context(), (0.0, 2.0),
            recorded_signals={"x_hat": d["kf"].output_ports[0]},
        )
        return np.asarray(results.time), np.asarray(results.outputs["x_hat"])

    text = json.dumps(convert(diagram)[0].to_dict())
    strict = loads_model_strict(text).diagram
    assert type(strict["kf"]) is library.KalmanFilter
    assert json.dumps(convert(strict)[0].to_dict()) == text
    t0, x0 = estimate(diagram)
    t1, x1 = estimate(strict)
    np.testing.assert_array_equal(t1, t0)
    np.testing.assert_array_equal(x1, x0)


# ---------------------------------------------------------------------------
# eval/exec stay in the permissive loader
# ---------------------------------------------------------------------------

_PERMISSIVE_FILES = {"from_model_json.py", "block_interface.py"}
_EVAL_SITES = {
    ("from_model_json.py", "eval_parameter"),
    ("from_model_json.py", "eval_init_script"),
    ("block_interface.py", "_create_action"),
    ("block_interface.py", "_create_partial_transitions"),
    ("block_interface.py", "CustomLeafSystemBlock"),
}


def test_eval_and_exec_appear_only_in_the_permissive_loader():
    pattern = re.compile(r"\b(eval|exec)\(")
    hits = {}
    for path in sorted(glob.glob(os.path.join(_PACKAGE, "*.py"))):
        with open(path) as f:
            count = len(pattern.findall(f.read()))
        if count:
            hits[os.path.basename(path)] = count
    assert set(hits) <= _PERMISSIVE_FILES, hits


def test_eval_and_exec_calls_sit_in_known_functions():
    sites = set()
    for path in sorted(glob.glob(os.path.join(_PACKAGE, "*.py"))):
        with open(path) as f:
            tree = ast.parse(f.read())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in ("eval", "exec")
                ):
                    sites.add((os.path.basename(path), fn.name))
    assert sites == _EVAL_SITES


def test_strict_kinds_are_classified():
    """Every registered kind is either accepted by the strict loader or excused."""
    kinds = set(block_interface.registered_kinds())
    assert block_interface.STRICT_KINDS | set(block_interface.STRICT_EXCLUDED) == kinds
    assert not (block_interface.STRICT_KINDS & set(block_interface.STRICT_EXCLUDED))
    for kind in ("core.CustomLeafSystem", "core.PythonScript"):
        assert kind in block_interface.STRICT_EXCLUDED


def _guard(real):
    """Refuse eval/exec when the serialization package is the direct caller.

    Python's import machinery execs module bodies and sympy (the acausal
    compiler) evals its own generated code; neither touches the document, so
    only a call made from the package's own code counts.
    """

    def guarded(*args, **kwargs):
        caller = sys._getframe(1).f_code.co_filename
        if os.path.dirname(os.path.abspath(caller)) == os.path.abspath(_PACKAGE):
            raise AssertionError(f"{real.__name__} called from {caller} during a strict load")
        return real(*args, **kwargs)

    return guarded


def test_strict_loader_never_calls_eval_or_exec(monkeypatch, tmp_path):
    documents = [copy.deepcopy(d) for _, d in _LITERAL_DOCUMENTS]
    for kind in _STRICT_FACTORY_KINDS:
        diagram, _ = FACTORIES[kind](tmp_path)
        model, _ = convert(diagram)
        documents.append(json.loads(json.dumps(model.to_dict())))
    monkeypatch.setattr(builtins, "eval", _guard(builtins.eval))
    monkeypatch.setattr(builtins, "exec", _guard(builtins.exec))
    for document in documents:
        load_model_strict(copy.deepcopy(document))
    # the guard does fire on the permissive path (wrapped by its error handling)
    with pytest.raises(Exception, match="eval called from"):
        load_model(_constant("1.0"))
