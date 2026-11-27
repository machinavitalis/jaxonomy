# SPDX-License-Identifier: MIT

"""The rate report reads its wires across the whole tree, through every
sub-diagram's ports, and judges a loop by its ports: an output that does not
depend on the input a loop comes back into closes no algebraic loop. Each
verdict agrees with the framework's own loop check."""

from __future__ import annotations

import json

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem
from jaxonomy.framework.diagram import AlgebraicLoopError
from jaxonomy.simulation.rate_groups import rate_summary


def _report(d) -> dict:
    return json.loads(rate_summary(d, format="json"))


def _sub(block, name="sub"):
    b = jaxonomy.DiagramBuilder()
    inner = b.add(block)
    b.export_input(inner.input_ports[0])
    b.export_output(inner.output_ports[0])
    return b.build(name=name)


def _around(sub):
    """g1 -> sub -> g1."""
    b = jaxonomy.DiagramBuilder()
    g1 = b.add(lib.Gain(0.5, name="g1"))
    s = b.add(sub)
    b.connect(g1.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], g1.input_ports[0])
    return b.build(name="top")


def test_an_algebraic_loop_through_a_sub_diagram_is_called_algebraic():
    d = _around(_sub(lib.Gain(0.5, name="g2")))
    with pytest.raises(AlgebraicLoopError):
        d.check_no_algebraic_loops()
    p = _report(d)
    assert p["cycle_kind"] == "algebraic" and p["execution_order"] is None


def test_a_loop_a_state_breaks_inside_a_sub_diagram_is_ordered_from_that_state():
    d = _around(_sub(lib.Integrator(0.0, name="x")))
    d.check_no_algebraic_loops()
    p = _report(d)
    assert p["cycle_kind"] == "feedback-through-state"
    assert p["cycle_state_blocks"] == ["x"] and p["execution_order"] == ["x", "g1"]


class _StateAndFeedthrough(LeafSystem):
    """Two outputs: its state ``x`` (x' = u), and ``ff = 2 u``, fed by its input directly."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.declare_input_port(name="u")
        self.declare_continuous_state(default_value=0.0, ode=lambda t, x, u, **p: u)
        self.declare_continuous_state_output(name="x")
        self.declare_output_port(lambda t, x, u, **p: 2 * u, requires_inputs=True, name="ff")


def test_a_loop_closed_through_an_output_its_input_does_not_feed_is_no_algebraic_loop():
    b = jaxonomy.DiagramBuilder()
    two = b.add(_StateAndFeedthrough(name="two"))
    g = b.add(lib.Gain(-1.0, name="g"))
    sink = b.add(lib.Gain(1.0, name="sink"))
    b.connect(two.output_ports[0], g.input_ports[0])  # the state output, read before u
    b.connect(g.output_ports[0], two.input_ports[0])
    b.connect(two.output_ports[1], sink.input_ports[0])
    d = b.build(name="two_out")
    d.check_no_algebraic_loops()
    p = _report(d)
    assert p["cycle_kind"] == "feedback-through-ports"
    assert p["execution_order"] is None and p["cycle_port_blocks"] == ["g", "two"]
    ports = p["execution_order_ports"]
    at = {name: k for k, name in enumerate(ports)}
    assert at["two.x"] < at["g.in_0"] < at["g.out_0"] < at["two.u"] < at["two.ff"] < at["sink.in_0"], ports
    text = rate_summary(d)
    assert "feedback through the ports of [g, two]" in text and "two.x -> " in text


def test_a_leaf_wired_back_into_its_own_input_is_an_algebraic_loop():
    b = jaxonomy.DiagramBuilder()
    adder = b.add(lib.Adder(2, name="add"))
    one = b.add(lib.Constant(1.0, name="one"))
    b.connect(one.output_ports[0], adder.input_ports[0])
    b.connect(adder.output_ports[0], adder.input_ports[1])
    d = b.build(name="self")
    with pytest.raises(AlgebraicLoopError):
        d.check_no_algebraic_loops()
    p = _report(d)
    assert p["cycle_kind"] == "algebraic" and p["execution_order"] is None


def test_an_acyclic_tree_is_ordered_through_its_sub_diagrams():
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="src"))
    s = b.add(_sub(lib.Gain(2.0, name="inner")))
    out = b.add(lib.Gain(1.0, name="out"))
    b.connect(src.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], out.input_ports[0])
    p = _report(b.build(name="chain"))
    order = p["execution_order"]
    assert p["cycle_kind"] is None and order.index("src") < order.index("inner") < order.index("out")
