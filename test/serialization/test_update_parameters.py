"""A built diagram's parameters updated to an edited document, as ``load_model_strict`` would build it.

``update_parameters_strict`` rebuilds each moved node's block the way the
strict loader does and sets the built diagram's dynamic parameters that
differ: the diagram then fingerprints, makes its context and simulates as a
fresh load of the edited document does, byte for byte. A node it cannot
update in place (a static parameter moved, a node with no single block, a
kind other than the block's) is refused and the diagram is left as it was.
"""

from __future__ import annotations

import copy
import json

import jax
import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.dashboard.serialization.from_model_json import (
    ParameterUpdateRefused,
    load_model_strict,
    update_parameters_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.canonical import canonical_dumps
from jaxonomy.simulation.provenance import compute_provenance, system_fingerprint_document

pytestmark = pytest.mark.minimal


def _document() -> dict:
    b = DiagramBuilder()
    src = b.add(library.Constant(1.0, name="src"))
    gain = b.add(library.Gain(2.0, name="gain"))
    plant = b.add(library.Integrator(0.5, name="plant"))
    b.connect(src.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], plant.input_ports[0])
    model, _ = convert(b.build(name="root"))
    return json.loads(json.dumps(model.to_dict()))


def _node(document: dict, name: str) -> dict:
    return next(n for n in document["diagram"]["nodes"] if n["name"] == name)


def _edited(document: dict, name: str, param: str, value: str) -> dict:
    out = copy.deepcopy(document)
    _node(out, name)["parameters"][param]["value"] = value
    return out


def _run(diagram) -> np.ndarray:
    plant = next(n for n in diagram.nodes if n.name == "plant")
    results = simulate(
        diagram, diagram.create_context(), (0.0, 2.0), options=SimulatorOptions(max_major_step_length=0.1),
        recorded_signals={"x": plant.output_ports[0]},
    )
    return np.asarray(results.outputs["x"])


def _leaves(diagram) -> list[np.ndarray]:
    return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(diagram.create_context())]


def _fingerprint(diagram) -> bytes:
    return canonical_dumps(system_fingerprint_document(diagram))


def _manifest(diagram) -> tuple[str, str]:
    """The provenance manifest's config hash, and its JSON without the per-process ``system_id`` counters (informational,
    outside every hash: two builds in one process number their systems differently)."""
    manifest = compute_provenance(diagram, include_git=False, timestamp="2026-11-26T00:00:00Z")

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k != "system_id"}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return manifest.config_hash, json.dumps(strip(json.loads(manifest.to_json())), sort_keys=True)


# The document's parameter (the node's) and the block's (the engine's) are named as each names it: Integrator's
# ``initial_states`` is its block's ``initial_state``.
@pytest.mark.parametrize(("name", "param", "value", "engine"), [("gain", "gain", "5.0", "gain"), ("plant", "initial_states", "-0.25", "initial_state")])
def test_an_updated_diagram_is_a_fresh_load_of_the_edited_document(name, param, value, engine):
    document = _document()
    diagram = load_model_strict(document).diagram
    edited = _edited(document, name, param, value)
    fresh = load_model_strict(edited).diagram

    assert update_parameters_strict(diagram, edited, [_node(edited, name)["uuid"]]) == [f"{_node(edited, name)['uuid']}/{engine}"]
    assert _fingerprint(diagram) == _fingerprint(fresh)
    assert _manifest(diagram) == _manifest(fresh)
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(diagram), _leaves(fresh), strict=True))
    np.testing.assert_array_equal(_run(diagram), _run(fresh))
    assert _fingerprint(diagram) != _fingerprint(load_model_strict(document).diagram)


def test_a_node_whose_parameters_did_not_move_changes_nothing():
    document = _document()
    diagram = load_model_strict(document).diagram
    before = _fingerprint(diagram)
    assert update_parameters_strict(diagram, document, [_node(document, "gain")["uuid"]]) == []
    assert _fingerprint(diagram) == before


@pytest.mark.parametrize("change", ["a static parameter", "a value of another shape", "no such node", "no such block"])
def test_what_cannot_update_in_place_is_refused_and_the_diagram_left_as_it_was(change):
    document = _document()
    diagram = load_model_strict(document).diagram
    before = _fingerprint(diagram)
    edited = copy.deepcopy(document)
    if change == "a static parameter":
        plant = _node(edited, "plant")
        plant["parameters"]["enable_limits"] = {"value": "True"}
        plant["parameters"]["upper_limit"] = {"value": "1.0"}
        uuid, why = plant["uuid"], "static parameter 'enable_limits'"
    elif change == "a value of another shape":
        source = _node(edited, "src")
        source["parameters"]["value"]["value"] = "np.array([1.0, 2.0])"
        uuid, why = source["uuid"], "changed from float"
    elif change == "no such node":
        uuid, why = "00000000-0000-0000-0000-000000000000", "names no node"
    else:
        node = _node(edited, "gain")
        uuid, why = node["uuid"], "no block of the diagram"
        diagram = load_model_strict(_edited(document, "gain", "gain", "2.0")).diagram  # same document,
        for leaf in diagram.leaf_systems:  # its block's id forgotten by the diagram
            if leaf.ui_id == uuid:
                leaf.ui_id = "elsewhere"
        before = _fingerprint(diagram)
    with pytest.raises(ParameterUpdateRefused, match=why):
        update_parameters_strict(diagram, edited, [uuid])
    assert _fingerprint(diagram) == before


def test_a_literal_the_strict_loader_refuses_is_refused_as_it_refuses_it():
    document = _document()
    diagram = load_model_strict(document).diagram
    before = _fingerprint(diagram)
    edited = _edited(document, "gain", "gain", "__import__('os').getpid()")
    with pytest.raises(ParameterUpdateRefused, match="not a literal"):
        update_parameters_strict(diagram, edited, [_node(edited, "gain")["uuid"]])
    assert _fingerprint(diagram) == before
