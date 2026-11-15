# SPDX-License-Identifier: MIT
"""The ``truth_tables`` rule runs every ``TruthTable``'s check in a diagram,
nested ones included, and reports each input combination no row covers and
each combination two or more rows claim, at the block's path. A document
loaded from the model format gets the same report as the diagram it was
written from."""

from __future__ import annotations

import json

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.diagnostics import DEFAULT_RULES, TRUTH_TABLE_RULE, check_rules

pytestmark = pytest.mark.minimal

T, F, X = True, False, "X"

_FLAWED = [((T, T, X), 1.0), ((T, X, F), 2.0), ((X, T, F), 3.0), ((F, F, X), 4.0)]
_COMPLETE = [((T, X, X), 1.0), ((F, T, X), 2.0), ((F, F, T), 3.0), ((F, F, F), 4.0)]

_RULES = (*DEFAULT_RULES, TRUTH_TABLE_RULE)


def _model(rows):
    """The table sits in a group, ``ctl``; constants drive it and its output
    is exported, so no other rule finds anything."""
    inner = jaxonomy.DiagramBuilder()
    table = inner.add(
        lib.TruthTable(
            rows=rows, n_inputs=3, default_output=-1.0,
            input_names=("a", "b", "c"), name="gear",
        )
    )
    for i, name in enumerate("abc"):
        inner.export_input(table.input_ports[i], name=name)
    inner.export_output(table.output_ports[0], name="y")
    b = jaxonomy.DiagramBuilder()
    ctl = b.add(inner.build(name="ctl"))
    for i in range(3):
        c = b.add(lib.Constant(0.0, name=f"c{i}"))
        b.connect(c.output_ports[0], ctl.input_ports[i])
    b.export_output(ctl.output_ports[0], name="y")
    return b.build(name="root")


def _loaded(rows):
    model, _ = convert(_model(rows))
    return load_model_strict(json.loads(json.dumps(model.to_dict()))).diagram


def _found(diagram):
    report = check_rules(diagram, rules=_RULES)
    assert report.not_run == {}
    return [(f.rule, f.severity, f.path, f.message) for f in report.failures]


def test_truth_table_rule_is_opt_in():
    assert TRUTH_TABLE_RULE.id == "truth_tables"
    assert TRUTH_TABLE_RULE.severity == "warning"
    assert TRUTH_TABLE_RULE not in DEFAULT_RULES
    assert check_rules(_loaded(_FLAWED)).passed


def test_loaded_flawed_table_reports_gaps_and_shared_combinations_at_the_block():
    found = _found(_loaded(_FLAWED))
    assert found == [
        ("truth_tables", "warning", "ctl.gear",
         "no row matches (a=False, b=True, c=True); it falls through to default_output"),
        ("truth_tables", "warning", "ctl.gear",
         "no row matches (a=True, b=False, c=True); it falls through to default_output"),
        ("truth_tables", "warning", "ctl.gear",
         "rows 0, 1 and 2 all match (a=True, b=True, c=False); row 0 wins"),
    ]


def test_loaded_document_gets_the_report_of_the_diagram_it_was_written_from():
    assert _found(_loaded(_FLAWED)) == _found(_model(_FLAWED))


def test_two_rows_sharing_a_combination_are_both_named():
    rows = [((T, T, X), 1.0), ((T, X, T), 2.0), ((T, F, F), 3.0), ((F, X, X), 4.0)]
    assert _found(_loaded(rows)) == [
        ("truth_tables", "warning", "ctl.gear",
         "rows 0 and 1 both match (a=True, b=True, c=True); row 0 wins"),
    ]


def test_loaded_complete_table_reports_nothing():
    report = check_rules(_loaded(_COMPLETE), rules=_RULES)
    assert report.failures == [] and report.passed
