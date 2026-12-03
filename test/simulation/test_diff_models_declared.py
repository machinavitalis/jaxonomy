# SPDX-License-Identifier: MIT

"""``diff_models(..., declared_only=True)`` reports the parameters a model
declares, as its document writes them, with the units the loader was given.

A ``PID`` and a ``TransferFunction`` derive their state-space matrices from
the parameters they are given; a change of gain or coefficient moves those
matrices too. By default the diff reports them, as before; asked for the
declared parameters only, it reports the gain and the coefficients. A loaded
document's units reach the block's own parameters where the document's name
for a parameter is not the block's (a PID's ``Kp``, a transfer function's
``denominator_coefficients``).
"""

import json

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization import to_model_json
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.framework.parameter import Parameter, parameter_units
from jaxonomy.simulation import diff_models

pytestmark = pytest.mark.minimal


def model(kp, tau, units=False):
    def p(value, unit):
        return Parameter(value, units=unit) if units else value

    b = jaxonomy.DiagramBuilder()
    pid = b.add(lib.PID(kp=p(kp, "V/m"), ki=1.0, kd=0.0, n=100.0, name="pid"))
    gain = b.add(lib.Gain(p(2.0, "N/V"), name="g"))
    lag = b.add(lib.TransferFunction([1.0], p([tau, 1.0], "s"), name="lag"))
    b.connect(pid.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], lag.input_ports[0])
    b.connect(lag.output_ports[0], pid.input_ports[0])
    return b.build(name="loop")


def _rows(diff):
    return {(c.block, c.parameter): c for c in diff.changed}


def test_the_declared_parameters_leave_out_the_matrices_derived_from_them():
    before, after = model(1.0, 0.5), model(2.0, 0.25)
    assert set(_rows(diff_models(before, after, declared_only=True))) == {("pid", "kp"), ("lag", "den")}
    # The default keeps its output: the derived matrices are reported too.
    assert {("pid", "D"), ("lag", "A"), ("lag", "C")} <= set(_rows(diff_models(before, after)))


def _loaded(m):
    document = json.loads(to_model_json.convert(m)[0].to_json())
    return load_model_strict(document).diagram


def test_a_loaded_documents_units_reach_the_diff():
    pytest.importorskip("pint")  # units are spelled by name only with pint
    before, after = _loaded(model(1.0, 0.5, units=True)), _loaded(model(2.0, 0.25, units=True))
    assert parameter_units(before["pid"].parameters["kp"]) is not None
    rows = _rows(diff_models(before, after, declared_only=True))
    assert set(rows) == {("pid", "kp"), ("lag", "den")}
    assert rows["pid", "kp"].units == ("V/m", "V/m")
    assert rows["lag", "den"].units == ("s", "s")
    assert (rows["pid", "kp"].before, rows["pid", "kp"].after) == (1.0, 2.0)
    assert (rows["lag", "den"].before, rows["lag", "den"].after) == ([0.5, 1.0], [0.25, 1.0])


def test_a_discrete_transfer_functions_units_survive_its_document():
    pytest.importorskip("pint")
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="u"))
    tf = b.add(lib.TransferFunctionDiscrete(0.1, Parameter([1.0], units="m"), [1.0, -0.5], name="tf"))
    b.connect(src.output_ports[0], tf.input_ports[0])
    loaded = _loaded(b.build(name="m"))
    assert str(parameter_units(loaded["tf"].parameters["num"]).name) == "m"
    assert parameter_units(loaded["tf"].parameters["den"]) is None


def test_a_diagram_with_no_derived_parameters_diffs_the_same_either_way():
    before, after = model(1.0, 0.5), model(1.0, 0.5)
    after["g"].parameters["gain"].set(3.0)
    assert diff_models(before, after, declared_only=True) == diff_models(before, after)
