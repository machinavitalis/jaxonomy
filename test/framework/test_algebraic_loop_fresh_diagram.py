# SPDX-License-Identifier: MIT

"""``Diagram.check_no_algebraic_loops`` on a diagram no context was created
for: it configures the blocks it reads feedthrough from, as create_context
does first."""

import pytest

import jaxonomy
from jaxonomy.framework.diagram import AlgebraicLoopError
from jaxonomy.library import Adder, Constant, Gain, Integrator

pytestmark = pytest.mark.minimal


def _loop(closed):
    b = jaxonomy.DiagramBuilder()
    c = b.add(Constant(1.0, name="c"))
    s = b.add(Adder(2, name="sum"))
    g = b.add(Gain(0.5, name="g"))
    b.connect(c.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], g.input_ports[0])
    if closed:
        b.connect(g.output_ports[0], s.input_ports[1])
    else:  # an integrator breaks the feedthrough
        i = b.add(Integrator(0.0, name="i"))
        b.connect(g.output_ports[0], i.input_ports[0])
        b.connect(i.output_ports[0], s.input_ports[1])
    return b.build()


def test_a_loop_is_found_before_any_context_exists():
    with pytest.raises(AlgebraicLoopError, match=r"g\.in\[0\].*sum"):
        _loop(closed=True).check_no_algebraic_loops()


def test_a_loop_free_fresh_diagram_passes_and_still_simulates():
    diagram = _loop(closed=False)
    diagram.check_no_algebraic_loops()
    results = jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0))
    assert results.context is not None


def test_a_loop_through_a_fresh_subsystem_is_found():
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(Gain(2.0, name="g"))
    inner.export_input(g.input_ports[0], name="u")
    inner.export_output(g.output_ports[0], name="y")
    sub = inner.build(name="sub")
    b = jaxonomy.DiagramBuilder()
    s = b.add(Adder(2, name="sum"))
    c = b.add(Constant(1.0, name="c"))
    b.add(sub)
    b.connect(c.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], sub.input_ports[0])
    b.connect(sub.output_ports[0], s.input_ports[1])
    with pytest.raises(AlgebraicLoopError):
        b.build().check_no_algebraic_loops()
