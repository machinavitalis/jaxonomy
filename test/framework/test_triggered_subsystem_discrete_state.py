# SPDX-License-Identifier: MIT

"""A ``TriggeredSubsystem`` whose submodel diagram holds discrete state.

The container holds the state and advances it once per trigger event, whatever
the periods of the blocks inside (hand-computed).
"""

from __future__ import annotations

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework import TriggeredSubsystem
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

pytestmark = pytest.mark.minimal


def _delay(dt):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(library.UnitDelay(dt, initial_state=0.0, name="blk"))
    b.export_input(blk.input_ports[0], name="u")
    b.export_output(blk.output_ports[0], name="y")
    return b.build(name="delay")


def _counter(dt):
    b = jaxonomy.DiagramBuilder()
    count = b.add(library.UnitDelay(dt, initial_state=0.0, name="count"))
    one = b.add(library.Constant(1.0, name="one"))
    add = b.add(library.Adder(2, name="add"))
    b.connect(count.output_ports[0], add.input_ports[0])
    b.connect(one.output_ports[0], add.input_ports[1])
    b.connect(add.output_ports[0], count.input_ports[0])
    b.export_output(count.output_ports[0], name="n")
    return b.build(name="counter")


def _run(submodel, n_inputs, edges, t_end=8.0, **kw):
    """Trigger high on [1.5, 3.5) and [4.5, 6.5); the sample grid is 1.0."""
    b = jaxonomy.DiagramBuilder()
    blk = b.add(TriggeredSubsystem(
        submodel, n_inputs=n_inputs, edge="rising", sample_period=1.0,
        initial_value=-1.0, **kw,
    ))
    trig = b.add(library.Adder(4))
    for i, (when, jump) in enumerate([(1.5, 1.0), (3.5, -1.0), (4.5, 1.0), (6.5, -1.0)]):
        step = b.add(library.Step(start_value=0.0, end_value=jump, step_time=when))
        b.connect(step.output_ports[0], trig.input_ports[i])
    b.connect(trig.output_ports[0], blk.input_ports[0])
    if n_inputs:
        clk = b.add(library.Clock())
        b.connect(clk.output_ports[0], blk.input_ports[1])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        options=SimulatorOptions(max_major_step_length=0.5),
        recorded_signals={"y": blk.output_ports[0]},
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    return lambda s: y[np.argmin(np.abs(t - s))]


def test_a_counter_advances_once_per_trigger_event():
    # The counter's own period (0.25) does not matter: it counts events, not
    # time.  The trigger rises at 1.5 and 4.5, which the block shows at once
    # and commits at the samples t=2 and t=5; the output at the k-th event is
    # k-1 (the counter's output at the tick, as a unit delay shows it).
    at = _run(_counter(0.25), 0, None)
    assert [at(1.0), at(1.5), at(2.0), at(3.0), at(4.5), at(5.0), at(7.5)] == [
        -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
    ]


def test_a_unit_delay_delays_by_one_trigger_event():
    # u(t) = t.  The first tick commits at t=2 (u=2) and shows the initial 0;
    # the second shows the 2 stored at the first, from its rise at 4.5 on.
    at = _run(_delay(0.1), 1, None)
    assert [at(1.0), at(1.5), at(2.0), at(4.5), at(5.0), at(7.5)] == [
        -1.0, 0.0, 0.0, 2.0, 2.0, 2.0,
    ]


def test_a_stateless_diagram_still_works_as_before():
    b = jaxonomy.DiagramBuilder()
    g = b.add(library.Gain(3.0, name="g"))
    b.export_input(g.input_ports[0], name="u")
    b.export_output(g.output_ports[0], name="y")
    at = _run(b.build(name="gain"), 1, None)
    assert [at(1.0), at(1.5), at(2.0), at(4.5), at(5.0)] == [
        -1.0, 4.5, 6.0, 13.5, 15.0,
    ]
