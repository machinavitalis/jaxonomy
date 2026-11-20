# SPDX-License-Identifier: MIT

"""The rate report says what the simulator does: a plain ``ZeroOrderHold``
into a continuous plant is that plant's sampler and clears the crossing,
and the reported update order is the order the simulator runs.

The model is a sampled speed loop: a 100 Hz PI into a 1 kHz FIR filter into
a continuous motor (first order, ``tau = 0.05`` s).
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import event as event_module
from jaxonomy.simulation import rate_groups

pytestmark = pytest.mark.minimal

DT_SLOW, DT_FAST = 0.01, 0.001


def speed_loop(hold_into_plant):
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(50.0, name="speed_ref"))
    err = b.add(lib.Adder(2, operators="+-", name="speed_err"))
    pi = b.add(lib.PIDDiscrete(dt=DT_SLOW, kp=0.05, ki=0.5, kd=0.0, name="speed_pi"))
    hold = b.add(lib.RateTransition(DT_SLOW, DT_FAST, name="hold_speed_cmd"))
    fir = b.add(lib.FilterDiscrete(dt=DT_FAST, b_coefficients=[0.25] * 4, name="actuator_filter"))
    motor = b.add(lib.TransferFunction([8.0], [0.05, 1.0], name="motor"))
    speed = b.add(lib.ZeroOrderHold(DT_SLOW, name="speed_sampler"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(motor.output_ports[0], speed.input_ports[0])
    b.connect(speed.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pi.input_ports[0])
    b.connect(pi.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], fir.input_ports[0])
    if hold_into_plant:
        zoh = b.add(lib.ZeroOrderHold(DT_FAST, name="hold_voltage"))
        b.connect(fir.output_ports[0], zoh.input_ports[0])
        b.connect(zoh.output_ports[0], motor.input_ports[0])
    else:
        b.connect(fir.output_ports[0], motor.input_ports[0])
    return b.build(name="sampled_speed_loop")


def test_a_plain_hold_into_the_continuous_plant_clears_the_crossing():
    bare = rate_groups.detect_rate_mismatches(speed_loop(False), on_mismatch="collect")
    assert [(m.src_system_name, m.dst_system_name) for m in bare] == [("actuator_filter", "motor")]
    held = speed_loop(True)
    assert rate_groups.detect_rate_mismatches(held, on_mismatch="collect") == []
    held.create_context()
    assert rate_groups.detect_rate_mismatches(held, on_mismatch="collect") == []


def test_the_reported_update_order_is_the_order_the_simulator_runs(monkeypatch):
    diagram = speed_loop(True)
    reported = [leaf.name for leaf in rate_groups.executed_order(diagram)]
    names = {leaf.system_id: leaf.name for leaf in diagram.leaf_systems}
    handled = []
    original = event_module.Event.handle

    def logging_handle(self, context):
        handled.append(names.get(self.system_id))
        return original(self, context)

    monkeypatch.setattr(event_module.Event, "handle", logging_handle)
    jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 0.0005),
                      options=jaxonomy.SimulatorOptions(enable_tracing=False))
    ran = []
    for name in handled:      # the updates at t = 0, each leaf at its first
        if name is not None and name not in ran:
            ran.append(name)
    assert reported == ran
    assert set(reported) == {
        "speed_sampler", "speed_pi", "hold_speed_cmd", "actuator_filter", "hold_voltage"
    }
    text = rate_groups.rate_summary(diagram)
    assert "discrete updates, in the order the simulator runs them:\n    " + " -> ".join(reported) in text
