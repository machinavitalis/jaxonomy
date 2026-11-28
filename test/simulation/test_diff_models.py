# SPDX-License-Identifier: MIT

"""``diff_models`` names what changed between two models by block path and
parameter name, with old and new values and units."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.parameter import Parameter
from jaxonomy.simulation import diff_models

pytestmark = pytest.mark.minimal


def model(k=4.0, extra=False):
    p = jaxonomy.DiagramBuilder()
    spring = p.add(lib.Gain(Parameter(k, units="N/m"), name="spring"))
    x = p.add(lib.Integrator(np.zeros(1), name="x"))
    p.connect(spring.output_ports[0], x.input_ports[0])
    p.export_input(spring.input_ports[0], "u")
    p.export_output(x.output_ports[0], "y")
    plant = p.build(name="plant")
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(np.ones(1), name="force"))
    b.add(plant)
    b.connect(src.output_ports[0], plant.input_ports[0])
    if extra:
        b.add(lib.Constant(0.0, name="probe"))
    return b.build(name="root")


def test_a_changed_value_shows_in_the_diff_by_block_path():
    pytest.importorskip("pint")  # units are spelled by name only with pint
    diff = diff_models(model(4.0), model(2.5))
    assert not diff.added and not diff.removed and not diff.retyped
    (change,) = diff.changed
    assert (change.block, change.parameter, change.before, change.after) == ("plant.spring", "gain", 4.0, 2.5)
    assert change.units == ("N/m", "N/m")
    assert "plant.spring.gain: 4.0 -> 2.5 [N/m]" in str(diff)


def test_an_added_block_and_an_unchanged_model():
    diff = diff_models(model(), model(extra=True))
    assert diff.added == ("probe",) and not diff.changed
    assert not diff_models(model(), model())
    assert str(diff_models(model(), model())) == "no change"
