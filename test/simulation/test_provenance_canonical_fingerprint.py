# SPDX-License-Identifier: MIT

"""The system fingerprint as a handle over a canonical JSON document.

``ProvenanceManifest.system["hash"]`` is ``blake2b-256:<hex>`` over the
canonical bytes of :func:`system_fingerprint_document`: a document of block
types and parameter values (dtype, shape and values, or a digest of the
bytes for a large array), with no ``repr()`` anywhere in the hashed bytes.
The legacy ``sha256(repr(...))`` form stays readable and recomputable
through ``fingerprint_algorithm``.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.library import Constant, Integrator
from jaxonomy.simulation.canonical import canonical_dumps, canonical_handle
from jaxonomy.simulation.provenance import (
    FINGERPRINT_ALGORITHM,
    FINGERPRINT_ALGORITHM_LEGACY,
    ProvenanceManifest,
    _fingerprint_value,
    _system_fingerprint,
    compute_provenance,
    load_manifest,
    system_fingerprint_document,
)

pytestmark = pytest.mark.minimal

# ``_system_fingerprint(_build_minimal_diagram())["hash"]`` as computed by
# the ``sha256(repr(...))`` implementation this form replaced. The legacy
# path must keep reproducing it byte for byte.
LEGACY_MINIMAL_DIAGRAM_HASH = (
    "5b0a2e17cad1e097a42064e2570a382a151cf64ee5134edf5d6947fba7013daa"
)


def _build_minimal_diagram(value: float = 1.0):
    """``Constant(value) -> Integrator(0.0)``, exported as ``y``."""
    b = jaxonomy.DiagramBuilder()
    src = b.add(Constant(value, name="src"))
    integ = b.add(Integrator(0.0, name="integ"))
    b.connect(src.output_ports[0], integ.input_ports[0])
    b.export_output(integ.output_ports[0], name="y")
    return b.build(name="root")


def _walk(value, found):
    if isinstance(value, dict):
        found.update(k for k in value if k.startswith("$"))
        for item in value.values():
            _walk(item, found)
    elif isinstance(value, list):
        for item in value:
            _walk(item, found)
    return found


# ---------------------------------------------------------------------------
# The document and its hash
# ---------------------------------------------------------------------------


def test_hash_is_a_blake2b_handle_over_the_canonical_document():
    diag = _build_minimal_diagram()
    fp = _system_fingerprint(diag)
    document = system_fingerprint_document(diag)
    assert fp["hash"].startswith("blake2b-256:")
    assert fp["hash"] == canonical_handle(document)
    # Independent of the canonical module's own digest helper.
    expected = hashlib.blake2b(canonical_dumps(document), digest_size=32).hexdigest()
    assert fp["hash"] == "blake2b-256:" + expected


def test_document_is_json_with_values_and_without_repr():
    document = system_fingerprint_document(_build_minimal_diagram())
    json.dumps(document)  # plain JSON
    assert document["version"] == 2
    assert document["type"] == "Diagram"
    assert [child["type"] for child in document["children"]] == [
        "Constant",
        "Integrator",
    ]
    # A scalar parameter carries dtype, shape and the value itself.
    assert document["children"][0]["parameters"]["value"] == {
        "$nd": {"dtype": "<f8", "shape": [], "values": ["1.0"]}
    }
    assert "$opaque" not in _walk(document, set())
    assert b"object at 0x" not in canonical_dumps(document)


def test_parameter_value_moves_the_fingerprint_where_legacy_did_not():
    one, two = _build_minimal_diagram(1.0), _build_minimal_diagram(2.0)
    assert _system_fingerprint(one)["hash"] != _system_fingerprint(two)["hash"]
    legacy = FINGERPRINT_ALGORITHM_LEGACY
    assert (
        _system_fingerprint(one, algorithm=legacy)["hash"]
        == _system_fingerprint(two, algorithm=legacy)["hash"]
    )


def test_fingerprint_stable_across_rebuilds_and_sensitive_to_structure():
    a, b = _build_minimal_diagram(), _build_minimal_diagram()
    assert _system_fingerprint(a)["hash"] == _system_fingerprint(b)["hash"]
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    builder.export_output(src.output_ports[0], name="y")
    assert (
        _system_fingerprint(builder.build(name="root_alt"))["hash"]
        != _system_fingerprint(a)["hash"]
    )


def test_pinned_fingerprint_of_the_minimal_diagram():
    """Drift in the document layout or the byte form fails here, explicitly."""
    document = system_fingerprint_document(_build_minimal_diagram())
    assert document["children"][1]["parameters"] == {
        "enable_external_initial_state": False,
        "enable_external_reset": False,
        "enable_hold": False,
        "enable_limits": False,
        "enable_reset": False,
        "enable_wrap": False,
        "hold_during_reset": True,
        "initial_state": {"$nd": {"dtype": "<f8", "shape": [], "values": ["0.0"]}},
        "reset_edge": "rising",
        "reset_on_enter_zeno": False,
        "zeno_tolerance": {"$nd": {"dtype": "<f8", "shape": [], "values": ["1e-06"]}},
    }


# ---------------------------------------------------------------------------
# Legacy form: still readable, still recomputable
# ---------------------------------------------------------------------------


def test_legacy_algorithm_reproduces_the_old_hash():
    diag = _build_minimal_diagram()
    legacy = _system_fingerprint(diag, algorithm=FINGERPRINT_ALGORITHM_LEGACY)
    assert legacy["hash"] == LEGACY_MINIMAL_DIAGRAM_HASH
    manifest = compute_provenance(
        diag,
        jaxonomy.SimulatorOptions(),
        include_git=False,
        timestamp="FIXED",
        fingerprint_algorithm=FINGERPRINT_ALGORITHM_LEGACY,
    )
    assert manifest.fingerprint_algorithm == FINGERPRINT_ALGORITHM_LEGACY
    assert manifest.system["hash"] == LEGACY_MINIMAL_DIAGRAM_HASH


def test_unknown_algorithm_is_refused():
    with pytest.raises(ValueError, match="unknown fingerprint algorithm"):
        _system_fingerprint(_build_minimal_diagram(), algorithm="md5-repr")


def test_manifest_records_the_algorithm_and_reads_old_files(tmp_path):
    diag = _build_minimal_diagram()
    manifest = compute_provenance(
        diag, jaxonomy.SimulatorOptions(), include_git=False, timestamp="FIXED"
    )
    assert manifest.fingerprint_algorithm == FINGERPRINT_ALGORITHM
    assert manifest.to_dict()["fingerprint_algorithm"] == FINGERPRINT_ALGORITHM
    assert ProvenanceManifest.from_dict(manifest.to_dict()) == manifest
    # A file written before the field existed loads as the legacy form.
    old = manifest.to_dict()
    del old["fingerprint_algorithm"]
    old["system"]["hash"] = LEGACY_MINIMAL_DIAGRAM_HASH
    path = tmp_path / "old_manifest.json"
    path.write_text(json.dumps(old))
    loaded = load_manifest(path)
    assert loaded.fingerprint_algorithm == FINGERPRINT_ALGORITHM_LEGACY
    assert loaded.system["hash"] == LEGACY_MINIMAL_DIAGRAM_HASH
    assert _system_fingerprint(diag, algorithm=loaded.fingerprint_algorithm) == loaded.system


def test_none_system_keeps_its_shape():
    assert _system_fingerprint(None) == {
        "system_id": None,
        "type": None,
        "parameter_names": [],
        "hash": None,
    }


# ---------------------------------------------------------------------------
# Leaves the canonical form cannot carry directly
# ---------------------------------------------------------------------------


class _Mode(enum.Enum):
    FAST = 1


@dataclasses.dataclass
class _Gains:
    kp: float
    ki: float


class _Point(typing.NamedTuple):
    x: float
    y: float


def test_leaf_mapping_is_total_and_repr_free():
    assert _fingerprint_value(np.float64(np.inf)) == "inf"
    assert _fingerprint_value(float("-inf")) == "-inf"
    assert _fingerprint_value(float("nan")) == "nan"
    assert _fingerprint_value(np.int32(3)) == 3
    assert _fingerprint_value(np.dtype("float32")) == "float32"
    assert _fingerprint_value(_Mode.FAST) == {
        "$enum": {"type": f"{__name__}._Mode", "name": "FAST"}
    }
    assert _fingerprint_value(_Gains(1.0, 2.0)) == {
        "$dataclass": {"type": f"{__name__}._Gains", "fields": {"kp": 1.0, "ki": 2.0}}
    }
    assert _fingerprint_value(_Point(1.0, 2.0)) == {
        "$namedtuple": {"type": f"{__name__}._Point", "fields": {"x": 1.0, "y": 2.0}}
    }
    assert _fingerprint_value(frozenset({"b", "a"})) == {"$set": ["a", "b"]}
    assert _fingerprint_value({2: "b", 1: "a"}) == {"$items": [[1, "a"], [2, "b"]]}
    opaque = _fingerprint_value(lambda x: x)
    assert opaque == {"$opaque": {"type": "builtins.function"}}
    # Every one of these is canonical-encodable and free of memory addresses.
    for value in (_Mode.FAST, _Gains(1.0, 2.0), {2: "b"}, lambda x: x):
        encoded = canonical_dumps(_fingerprint_value(value))
        assert b"object at 0x" not in encoded


def test_array_leaves_inline_or_digest():
    small = _fingerprint_value(jnp.arange(3.0))
    assert json.loads(canonical_dumps(small))["$nd"]["values"] == ["0.0", "1.0", "2.0"]
    large = json.loads(canonical_dumps(_fingerprint_value(jnp.arange(1000.0))))
    assert large["$nd"]["shape"] == [1000]
    assert large["$nd"]["digest"].startswith("blake2b-256:")
    nonfinite = json.loads(canonical_dumps(_fingerprint_value(np.array([np.inf, 1.0]))))
    assert "digest" in nonfinite["$nd"]
    raw = _fingerprint_value(jnp.ones(2, dtype=jnp.bfloat16))
    assert raw["$raw"]["dtype"] == "bfloat16" and raw["$raw"]["shape"] == [2]
    objects = _fingerprint_value(np.array(["a", "b"], dtype=object))
    assert objects["$object_array"]["values"] == ["a", "b"]


def test_tracer_leaf_records_dtype_and_shape_only():
    seen = {}

    def f(x):
        seen["leaf"] = _fingerprint_value(x)
        return x

    jax.make_jaxpr(f)(jnp.ones(3))
    assert seen["leaf"] == {"$abstract": {"dtype": "float32", "shape": [3]}} or seen[
        "leaf"
    ] == {"$abstract": {"dtype": "float64", "shape": [3]}}


def test_leaf_system_with_nonfinite_and_large_parameters_fingerprints():
    class Limits(jaxonomy.LeafSystem):
        def __init__(self):
            super().__init__(name="limits")
            self.declare_static_parameters(
                upper=np.inf, table=np.arange(1000.0), label="x"
            )

    document = system_fingerprint_document(Limits())
    assert document["parameters"]["upper"] == "inf"
    assert document["parameters"]["label"] == "x"
    encoded = json.loads(canonical_dumps(document))
    assert "digest" in encoded["parameters"]["table"]["$nd"]
    assert _system_fingerprint(Limits())["hash"].startswith("blake2b-256:")
