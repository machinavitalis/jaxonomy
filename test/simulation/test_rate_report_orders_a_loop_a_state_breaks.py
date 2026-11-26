# SPDX-License-Identifier: MIT

"""The rate report orders a feedback loop that a state breaks, as the simulator does.

A wire into an input with no direct feedthrough (an integrator's, a discrete
block's held output) does not make its block wait for the value: the block's
outputs come from its state. So a loop closed through such a block has an
evaluation order, which ``rate_summary`` gives, and only a loop of direct
feedthrough (the one ``AlgebraicLoopError`` names) is called algebraic.
"""

from __future__ import annotations

import json

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.diagram import AlgebraicLoopError
from jaxonomy.simulation.rate_groups import compute_execution_order, rate_summary

pytestmark = pytest.mark.minimal


def _mass_spring_damper():
    """F - k x - c v = m a, of blocks: two integrators close both loops."""
    b = jaxonomy.DiagramBuilder()
    f = b.add(lib.Constant(1.0, name="force"))
    net = b.add(lib.Adder(3, operators="+--", name="net"))
    inv_m = b.add(lib.Gain(1.0, name="inv_m"))
    v = b.add(lib.Integrator(0.0, name="v"))
    x = b.add(lib.Integrator(0.0, name="x"))
    k = b.add(lib.Gain(2.0, name="k"))
    c = b.add(lib.Gain(0.5, name="c"))
    for src, dst, i in [(f, net, 0), (k, net, 1), (c, net, 2), (net, inv_m, 0), (inv_m, v, 0),
                        (v, x, 0), (x, k, 0), (v, c, 0)]:
        b.connect(src.output_ports[0], dst.input_ports[i])
    return b.build(name="msd")


def _pid_loop():
    """A discrete PID closing a loop through a static plant."""
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PIDDiscrete(dt=0.05, kp=1.0, ki=0.5, kd=0.0, initial_state=0.0, name="pid"))
    plant = b.add(lib.Gain(0.5, name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="pid_loop")


def _algebraic_loop_beside_a_discrete_block():
    """Two gains in a loop, and a unit delay elsewhere that breaks nothing."""
    b = jaxonomy.DiagramBuilder()
    g1 = b.add(lib.Gain(0.5, name="g1"))
    g2 = b.add(lib.Gain(0.5, name="g2"))
    b.connect(g1.output_ports[0], g2.input_ports[0])
    b.connect(g2.output_ports[0], g1.input_ports[0])
    src = b.add(lib.Constant(1.0, name="src"))
    delay = b.add(lib.UnitDelay(dt=0.1, initial_state=0.0, name="delay"))
    b.connect(src.output_ports[0], delay.input_ports[0])
    return b.build(name="loop_and_delay")


def _before(order, first, then):
    return order.index(first) < order.index(then)


def test_a_loop_through_integrators_is_ordered_with_the_states_as_sources():
    msd = _mass_spring_damper()
    msd.check_no_algebraic_loops()  # the simulator's check: no algebraic loop
    payload = json.loads(rate_summary(msd, format="json"))
    order = payload["execution_order"]
    assert order is not None, payload
    assert sorted(order) == sorted(leaf.name for leaf in msd.leaf_systems)
    # Each wire into a direct feedthrough is respected; the integrators read nothing first.
    for src, dst in [("force", "net"), ("k", "net"), ("c", "net"), ("net", "inv_m"), ("x", "k"), ("v", "c")]:
        assert _before(order, src, dst), (src, dst, order)
    assert payload["cycle_kind"] == "feedback-through-state"
    assert payload["cycle_state_blocks"] == ["v", "x"]
    assert not payload["cycle_discrete_blocks"]


def test_the_text_report_gives_the_order_and_names_the_states_not_an_algebraic_loop():
    msd = _mass_spring_damper()
    out = rate_summary(msd, format="text")
    assert "AlgebraicLoopError" not in out and "algebraic cycle" not in out, out
    assert "feedback through the state of [v, x]" in out, out
    order = [leaf.name for leaf in compute_execution_order(msd)]
    assert "    " + " -> ".join(order) in out, out


def test_a_loop_through_discrete_state_is_ordered_and_keeps_its_word():
    payload = json.loads(rate_summary(_pid_loop(), format="json"))
    order = payload["execution_order"]
    assert order is not None, payload
    assert _before(order, "pid", "plant") and _before(order, "plant", "err"), order
    assert payload["cycle_kind"] == "feedback-through-discrete"
    assert payload["cycle_discrete_blocks"] == ["pid"]
    assert payload["cycle_state_blocks"] == ["pid"]


def test_an_algebraic_loop_is_algebraic_though_a_discrete_block_sits_elsewhere():
    diagram = _algebraic_loop_beside_a_discrete_block()
    with pytest.raises(AlgebraicLoopError):
        diagram.check_no_algebraic_loops()
    payload = json.loads(rate_summary(diagram, format="json"))
    assert payload["execution_order"] is None
    assert payload["cycle_kind"] == "algebraic"
    assert not payload["cycle_discrete_blocks"] and not payload["cycle_state_blocks"]


def test_an_acyclic_diagram_keeps_the_order_of_its_wires():
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="src"))
    integ = b.add(lib.Integrator(0.0, name="integ"))
    gain = b.add(lib.Gain(2.0, name="gain"))
    b.connect(src.output_ports[0], integ.input_ports[0])
    b.connect(integ.output_ports[0], gain.input_ports[0])
    payload = json.loads(rate_summary(b.build(), format="json"))
    assert payload["execution_order"] == ["src", "integ", "gain"]
    assert payload["cycle_kind"] is None and payload["cycle_state_blocks"] is None
