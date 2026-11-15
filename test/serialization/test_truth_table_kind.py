# SPDX-License-Identifier: MIT
"""A ``TruthTable`` is written as a ``core.TruthTable`` node and read back.

The rows are the node's ``rows`` parameter, JSON text holding one
``{"pattern": [true, "X", false], "output": 1.0}`` object per row, and the
default output is a literal parameter. Exporting, loading (permissively or
strictly) and exporting again gives the same bytes, the input port names
survive, and the reloaded table simulates the same over every input
combination. A row or default given as a Python callable has no document
form and its export is refused naming it; a malformed row in a document is
refused naming the row.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import (
    TruthTableExportError,
    convert,
)
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

T, F, X = True, False, "X"

# Misses (F, T, T) and (T, F, T); rows 0, 1 and 2 all claim (T, T, F), where
# row 0 wins.
_FLAWED_ROWS = [
    ((T, T, X), 1.0),
    ((T, X, F), 2.0),
    ((X, T, F), 3.0),
    ((F, F, X), 4.0),
]


_SCALAR = (_FLAWED_ROWS, -1.0)
_VECTOR = (
    [(pattern, np.array([value, -value])) for pattern, value in _FLAWED_ROWS],
    np.array([0.5, 0.25]),
)


def _table(rows, default, **kwargs):
    return library.TruthTable(
        rows=rows, n_inputs=3, default_output=default, name="blk", **kwargs
    )


def _scalar_table():
    return _table(*_SCALAR, input_names=("a", "b", "c"))


def _vector_table():
    return _table(*_VECTOR)


def _expected(rows, default, combination):
    """The first row whose pattern matches, else the default."""
    for pattern, output in rows:
        if all(p == "X" or p == v for p, v in zip(pattern, combination)):
            return np.asarray(output)
    return np.asarray(default)


def _driven(table):
    """Three pulses on the inputs: over [0, 0.8) they take each of the 8
    combinations for 0.1 s."""
    b = DiagramBuilder()
    blk = b.add(table)
    for i, port in enumerate(blk.input_ports):
        pulse = b.add(
            library.Pulse(amplitude=1.0, pulse_width=0.5, period=0.2 * 2**i, name=f"p{i}")
        )
        b.connect(pulse.output_ports[0], port)
    return b.build(name="root")


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _run(diagram):
    signals = {f"p{i}": diagram[f"p{i}"].output_ports[0] for i in range(3)}
    signals["y"] = diagram["blk"].output_ports[0]
    results = simulate(
        diagram,
        diagram.create_context(),
        (0.0, 0.8),
        options=SimulatorOptions(max_major_step_length=0.025),
        recorded_signals=signals,
    )
    inputs = np.stack([np.asarray(results.outputs[f"p{i}"]) for i in range(3)], axis=1)
    return np.asarray(results.time), inputs, np.asarray(results.outputs["y"])


def test_truth_table_has_a_kind_the_strict_loader_accepts():
    kind = block_interface.kind_for_class(library.TruthTable)
    assert kind == "core.TruthTable"
    assert block_interface.class_for_kind(kind) is library.TruthTable
    assert kind in block_interface.STRICT_KINDS


def test_rows_are_written_as_json_pattern_and_output_objects():
    document = json.loads(_dumps(_driven(_scalar_table())))
    (node,) = [n for n in document["diagram"]["nodes"] if n["name"] == "blk"]
    assert node["type"] == "core.TruthTable"
    assert node["parameters"]["rows"]["is_string"] is True
    assert json.loads(node["parameters"]["rows"]["value"]) == [
        {"pattern": [True, True, "X"], "output": 1.0},
        {"pattern": [True, "X", False], "output": 2.0},
        {"pattern": ["X", True, False], "output": 3.0},
        {"pattern": [False, False, "X"], "output": 4.0},
    ]
    assert node["parameters"]["default_output"]["value"] == "-1.0"
    assert [p["name"] for p in node["inputs"]] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "make, table", [(_scalar_table, _SCALAR), (_vector_table, _VECTOR)], ids=["scalar", "vector"]
)
def test_export_load_export_is_byte_identical_and_simulates_the_same(make, table):
    diagram = _driven(make())
    first = _dumps(diagram)
    t0, u0, y0 = _run(diagram)

    # the pulses take every combination, and the table answers each as its
    # rows say: first matching row, else the default
    assert {tuple(row) for row in (u0 != 0)} == set(itertools.product((F, T), repeat=3))
    for u, y in zip(u0 != 0, y0):
        np.testing.assert_array_equal(y, _expected(*table, tuple(u)))

    for load in (load_model, load_model_strict):
        reloaded = load(json.loads(first)).diagram
        blk = reloaded["blk"]
        assert type(blk) is library.TruthTable
        assert [p.name for p in blk.input_ports] == [
            p.name for p in diagram["blk"].input_ports
        ]
        assert _dumps(reloaded) == first
        t1, u1, y1 = _run(reloaded)
        np.testing.assert_array_equal(t1, t0)
        np.testing.assert_array_equal(u1, u0)
        np.testing.assert_array_equal(y1, y0)


def test_callable_row_output_refuses_export_naming_the_row():
    table = library.TruthTable(
        rows=[((T,), 1.0), ((F,), lambda a: 2.0 * a)],
        n_inputs=1,
        default_output=0.0,
        name="blk",
    )
    b = DiagramBuilder()
    b.add(table)
    src = b.add(library.Constant(1.0, name="src"))
    b.connect(src.output_ports[0], table.input_ports[0])
    with pytest.raises(TruthTableExportError, match="'blk' row 1"):
        convert(b.build(name="root"))


def test_callable_default_output_refuses_export():
    table = library.TruthTable(
        rows=[((T,), 1.0)], n_inputs=1, default_output=lambda a: 2.0 * a, name="blk"
    )
    b = DiagramBuilder()
    b.add(table)
    src = b.add(library.Constant(1.0, name="src"))
    b.connect(src.output_ports[0], table.input_ports[0])
    with pytest.raises(TruthTableExportError, match="'blk' default_output"):
        convert(b.build(name="root"))


def _with_rows(rows) -> dict:
    document = json.loads(_dumps(_driven(_scalar_table())))
    (node,) = [n for n in document["diagram"]["nodes"] if n["name"] == "blk"]
    node["parameters"]["rows"]["value"] = rows if isinstance(rows, str) else json.dumps(rows)
    return document


_GOOD = {"pattern": [True, False, "X"], "output": 1.0}


@pytest.mark.parametrize(
    "rows, message",
    [
        ([_GOOD, {"pattern": [True, False], "output": 1.0}], "row 1 pattern"),
        ([_GOOD, {"pattern": [True, 1, "X"], "output": 1.0}], "row 1 pattern"),
        ([_GOOD, {"pattern": [True, False, "x"], "output": 1.0}], "row 1 pattern"),
        ([_GOOD, {"pattern": [True, False, "X"], "output": "high"}], "row 1 output"),
        ([_GOOD, {"pattern": [True, False, "X"], "output": [[1.0], [1.0, 2.0]]}], "row 1 output"),
        ([_GOOD, {"pattern": [True, False, "X"]}], "row 1 must be"),
        ([_GOOD, [[True, False, "X"], 1.0]], "row 1 must be"),
        ({"rows": [_GOOD]}, "a JSON list"),
        ("[{'pattern': [true]}", "not JSON"),
    ],
    ids=[
        "short-pattern", "number-in-pattern", "lowercase-wildcard", "text-output",
        "ragged-output", "missing-output", "row-not-an-object", "not-a-list", "not-json",
    ],
)
def test_malformed_rows_are_refused_naming_the_row(rows, message):
    for load in (load_model_strict, load_model):
        with pytest.raises(BlockParameterError, match=message) as info:
            load(_with_rows(rows))
        assert "'blk'" in str(info.value)
