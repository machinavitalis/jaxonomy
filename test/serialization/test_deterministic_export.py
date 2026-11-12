# SPDX-License-Identifier: MIT
"""Exporting a diagram is a pure function of the diagram.

Node, subdiagram and root ids that the diagram does not carry (`ui_id`) are
derived from each node's name path, so two exports of the same diagram are
byte-identical, two builds of the same diagram export the same bytes, and a
document that went through `load_model` keeps its ids on re-export.
"""

import json

import jax.numpy as jnp
import pytest

from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _build(with_group=True):
    inner = DiagramBuilder()
    s = inner.add(library.Sine(amplitude=1.0, frequency=2.0, name="sine"))
    g = inner.add(library.Gain(gain=3.0, name="gain"))
    inner.connect(s.output_ports[0], g.input_ports[0])
    inner.export_output(g.output_ports[0], name="y")
    inner_diag = inner.build(name="inner")

    outer = DiagramBuilder()
    integ = outer.add(library.Integrator(initial_state=0.5, name="integ"))
    if with_group:
        sub = outer.add(inner_diag)
        outer.connect(sub.output_ports[0], integ.input_ports[0])
    else:
        src = outer.add(library.Constant(value=jnp.array(1.0), name="src"))
        outer.connect(src.output_ports[0], integ.input_ports[0])
    outer.export_output(integ.output_ports[0], name="x")
    return outer.build(name="root")


def _uuids(document: dict) -> set[str]:
    found = {document["uuid"], document["diagram"]["uuid"]}
    diagrams = [document["diagram"], *document["submodels"]["diagrams"].values()]
    for diagram in diagrams:
        found.update(node["uuid"] for node in diagram["nodes"])
        found.update(link["uuid"] for link in diagram["links"])
    return found


def test_two_exports_of_one_diagram_are_byte_identical():
    diagram = _build()
    assert _dumps(diagram) == _dumps(diagram)


def test_two_builds_of_the_same_diagram_export_the_same_bytes():
    assert _dumps(_build()) == _dumps(_build())


def test_different_diagrams_get_different_ids():
    a = json.loads(_dumps(_build(with_group=True)))
    b = json.loads(_dumps(_build(with_group=False)))
    # the shared nodes (root, integ, its outport) keep their ids; the rest differ
    assert a["uuid"] == b["uuid"]
    assert _uuids(a) != _uuids(b)


def test_load_save_load_is_stable():
    first = _dumps(_build())
    second = _dumps(load_model(json.loads(first)).diagram)
    third = _dumps(load_model(json.loads(second)).diagram)
    assert second == third
    assert _uuids(json.loads(first)) == _uuids(json.loads(second))


def test_round_trip_keeps_existing_ui_ids():
    document = json.loads(_dumps(_build()))
    # hand the document ids a human might have assigned
    renamed = {}
    diagrams = [document["diagram"], *document["submodels"]["diagrams"].values()]
    for i, node in enumerate(n for d in diagrams for n in d["nodes"]):
        renamed[node["uuid"]] = f"00000000-0000-4000-8000-{i:012d}"
        node["uuid"] = renamed[node["uuid"]]
    for diagram in diagrams:
        for link in diagram["links"]:
            link["src"]["node"] = renamed[link["src"]["node"]]
            link["dst"]["node"] = renamed[link["dst"]["node"]]
    document["submodels"]["references"] = {
        renamed[k]: v for k, v in document["submodels"]["references"].items()
    }

    reloaded = load_model(document).diagram
    again = json.loads(_dumps(reloaded))
    assert set(renamed.values()) <= _uuids(again)
    assert again["uuid"] == document["uuid"]


def test_duplicate_node_names_are_refused():
    """A name clash with a synthesized port node would break id derivation.

    DiagramBuilder already keeps block names unique; exporting the gain's input
    as a diagram input makes the exporter synthesize a node named
    ``g_inport_0``, which this diagram already has.
    """
    b = DiagramBuilder()
    gain = b.add(library.Gain(gain=1.0, name="g"))
    b.add(library.Constant(value=jnp.array(1.0), name="g_inport_0"))
    b.export_input(gain.input_ports[0])
    diagram = b.build(name="root")
    with pytest.raises(ValueError, match="more than one node named"):
        convert(diagram)


_EXPORT_IN_A_FRESH_INTERPRETER = """
import hashlib, json
from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.to_model_json import convert
b = DiagramBuilder()
src = b.add(library.Constant(value=1.0, name="src"))
pid = b.add(library.PIDController2DOF(dt=0.01, kp=1.0, ki=0.5, kd=0.1, b=0.8, c=0.2, name="pid"))
sat = b.add(library.Saturate(upper_limit=1.0, lower_limit=-1.0, name="sat"))
b.connect(src.output_ports[0], pid.input_ports[0])
b.connect(src.output_ports[0], pid.input_ports[1])
b.connect(pid.output_ports[0], sat.input_ports[0])
model, _ = convert(b.build(name="root"))
print(hashlib.sha256(json.dumps(model.to_dict()).encode()).hexdigest())
"""


def test_export_bytes_do_not_depend_on_the_interpreters_hash_seed():
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    digests = set()
    for seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
        out = subprocess.run(
            [sys.executable, "-c", _EXPORT_IN_A_FRESH_INTERPRETER],
            env=env, cwd=root, capture_output=True, text=True, check=True,
        )
        digests.add(out.stdout.strip().splitlines()[-1])
    assert len(digests) == 1, digests
