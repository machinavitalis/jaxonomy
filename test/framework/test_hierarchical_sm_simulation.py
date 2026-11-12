# SPDX-License-Identifier: MIT

"""A hierarchical state machine, built with ``add_state(parent=...)``,
simulates: a transition into a composite lands in its initial child, and a
transition out of it runs the composite's exit actions."""

import jax.numpy as jnp
import pytest

import jaxonomy
from jaxonomy.framework.state_machine_builder import StateMachineBuilder
from jaxonomy.library import Clock

pytestmark = pytest.mark.minimal


def test_hierarchical_state_machine_simulates_through_a_composite():
    smb = StateMachineBuilder()
    stopped = smb.add_state("stopped")
    running = smb.add_compound_state("running")
    slow = smb.add_state("slow", parent=running)  # first child: initial child
    fast = smb.add_state("fast", parent=running)
    running.on_entry = ["powered = 1.0"]
    running.on_exit = ["powered = 0.0"]
    smb.set_initial_state(stopped)
    # Into the composite.  Guards are tested again on entry, so `t > 1.0`
    # alone would hold when `stopped` is re-entered at 3 s and loop.
    smb.add_transition(stopped, running, guard="t > 1.0 and t < 3.0")
    smb.add_transition(slow, fast, guard="t > 2.0")
    smb.add_transition(fast, stopped, guard="t > 3.0")  # out of it
    sm = smb.build(name="drive")

    b = jaxonomy.DiagramBuilder()
    clock = b.add(Clock(name="clock"))
    machine = b.add(sm)
    b.connect(clock.output_ports[0], machine.input_ports[0])
    d = b.build(name="root")
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 4.0),
        options=jaxonomy.SimulatorOptions(max_major_step_length=0.01),
        recorded_signals={  # the active state is the last output port
            "state": machine.output_ports[-1],
            "powered": machine.get_output_port("powered"),
        },
    )
    t = res.time
    state = res.outputs["state"]
    powered = res.outputs["powered"]
    index = {s.name: i for i, s in enumerate(smb._states)}

    def at(lo, hi):
        sel = (t > lo) & (t < hi)
        return set(int(v) for v in state[sel]), set(float(v) for v in powered[sel])

    assert at(0.0, 0.9) == ({index["stopped"]}, {0.0})
    assert at(1.1, 1.9) == ({index["slow"]}, {1.0})  # descended to the initial child
    assert at(2.1, 2.9) == ({index["fast"]}, {1.0})
    assert at(3.1, 4.0) == ({index["stopped"]}, {0.0})  # the composite's exit ran
