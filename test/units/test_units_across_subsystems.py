# SPDX-License-Identifier: MIT

"""Units cross a subsystem's exported ports, in both directions."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.unit_propagation import propagate_diagram_units
from jaxonomy.framework.units import UnitMismatchError, meter, watt

pytestmark = pytest.mark.minimal


def _gain_subsystem(name="sub"):
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(lib.Gain(2.0, name="gain"))
    inner.export_input(g.input_ports[0], "u")
    inner.export_output(g.output_ports[0], "y")
    return inner.build(name=name), g


def _mismatch_through_subsystem():
    sub, g = _gain_subsystem()
    b = jaxonomy.DiagramBuilder()
    a = b.add(lib.Constant(np.array(1.0), name="a", units=meter))
    c = b.add(lib.Constant(np.array(2.0), name="c", units=watt))
    s = b.add(sub)
    add = b.add(lib.Adder(2, operators="+-", name="add"))
    b.connect(a.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], add.input_ports[0])
    b.connect(c.output_ports[0], add.input_ports[1])
    return b.build(), add, g, s


def test_unit_mismatch_is_found_through_a_subsystem():
    d, *_ = _mismatch_through_subsystem()
    with pytest.raises(UnitMismatchError):
        propagate_diagram_units(d)


def test_unit_mismatch_names_both_ports_with_name_paths():
    d, add, g, _ = _mismatch_through_subsystem()
    with pytest.raises(UnitMismatchError) as e:
        propagate_diagram_units(d)
    err = e.value
    msg = str(err)
    assert "add.in_0" in msg and "add.in_1" in msg
    assert "sub.gain.out_0" in msg and "c.out_0" in msg
    assert "declared at a.out_0" in msg  # where the metre came from
    assert err.system_id == add.system_id
    assert err.name_path == ["add"]
    assert err.port_index == 1


def test_units_flow_into_and_out_of_a_subsystem():
    sub, g = _gain_subsystem()
    b = jaxonomy.DiagramBuilder()
    a = b.add(lib.Constant(np.array(1.0), name="a", units=meter))
    s = b.add(sub)
    k = b.add(lib.Gain(3.0, name="k"))
    b.connect(a.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], k.input_ports[0])
    d = b.build()
    propagate_diagram_units(d)
    assert g.output_ports[0].units == meter  # into the subsystem
    assert s.output_ports[0].units == meter  # its exported output
    assert k.output_ports[0].units == meter  # and out again


def test_units_flow_through_nested_subsystems():
    inner, g = _gain_subsystem("inner")
    mid = jaxonomy.DiagramBuilder()
    i = mid.add(inner)
    mid.export_input(i.input_ports[0], "u")
    mid.export_output(i.output_ports[0], "y")
    outer_sub = mid.build(name="mid")
    b = jaxonomy.DiagramBuilder()
    a = b.add(lib.Constant(np.array(1.0), name="a", units=watt))
    m = b.add(outer_sub)
    k = b.add(lib.Gain(3.0, name="k"))
    b.connect(a.output_ports[0], m.input_ports[0])
    b.connect(m.output_ports[0], k.input_ports[0])
    d = b.build()
    propagate_diagram_units(d)
    assert g.output_ports[0].units == watt
    assert k.output_ports[0].units == watt
