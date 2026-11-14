# SPDX-License-Identifier: MIT

"""``Gain(gain, gain_units=...)``: the gain's unit from its constructor, as
the units guide's table shows (``gain_units * input_unit``)."""

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.unit_propagation import propagate_diagram_units
from jaxonomy.framework.units import meter, newton

pytestmark = pytest.mark.minimal


@pytest.mark.parametrize("unit", [newton / meter, "N/m"])
def test_a_gain_carries_the_unit_it_is_built_with(unit):
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Constant(0.1, units=meter, name="x"))
    spring = b.add(lib.Gain(2.0, gain_units=unit, name="spring"))
    b.connect(x.output_ports[0], spring.input_ports[0])
    diagram = b.build()
    propagate_diagram_units(diagram)
    assert spring.output_ports[0].units == newton
    assert spring.gain_units == newton / meter


def test_a_gain_without_units_stays_a_pure_number():
    gain = lib.Gain(2.0)
    assert gain.gain_units is None
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Constant(0.1, units=meter, name="x"))
    b.add(gain)
    b.connect(x.output_ports[0], gain.input_ports[0])
    propagate_diagram_units(b.build())
    assert gain.output_ports[0].units == meter
