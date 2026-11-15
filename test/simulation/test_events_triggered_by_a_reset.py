# SPDX-License-Identifier: MIT

"""An event whose guard a reset map moves fires at that instant.

A reset changes a block's mode or state without time advancing, so a guard
downstream of it can jump across zero between two readings: a relay whose
input a fault drives from 0.2 to -10 at t = 6 (through its off threshold of
-0.5), or a relay fed by another relay that switches. Each must switch at
the jump, on every solver, as it does when a step source or a held signal
makes the same jump.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

METHODS = ["dopri5", "bdf", "rk4"]


def _options(method, **kwargs):
    return SimulatorOptions(ode_solver_method=method, max_major_step_length=0.1, **kwargs)


def _switch_time(res, name):
    t, y = np.asarray(res.time), np.asarray(res.outputs[name])
    assert y[-1] == 0.0, y[-5:]
    return t[np.argmax(y == 0.0)]


def _fault_into_relay():
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(0.2, name="c"))
    f = b.add(lib.Fault("stuck", value=-10.0, t_start=6.0, name="fault"))
    r = b.add(lib.Relay(0.5, -0.5, 1.0, 0.0, initial_state=1.0, name="relay"))
    x = b.add(lib.Integrator(0.0, name="x"))  # a continuous state, so the solver runs
    b.connect(c.output_ports[0], f.input_ports[0])
    b.connect(f.output_ports[0], r.input_ports[0])
    b.connect(r.output_ports[0], x.input_ports[0])
    return b.build(name="fault_relay"), r, x


@pytest.mark.parametrize("method", METHODS)
def test_a_relay_switches_when_a_fault_drives_its_input_past_its_threshold(method):
    d, relay, x = _fault_into_relay()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=_options(method),
                            recorded_signals={"y": relay.output_ports[0], "x": x.output_ports[0]})
    assert _switch_time(res, "y") == pytest.approx(6.0, abs=1e-9)
    # the relay held 1 until t = 6 and 0 after: its integral is 6
    assert float(np.asarray(res.outputs["x"])[-1]) == pytest.approx(6.0, abs=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_a_relay_switching_another_relay_switches_it_at_the_same_instant(method):
    b = jaxonomy.DiagramBuilder()
    s = b.add(lib.Step(1.0, -1.0, 6.0, name="step"))
    first = b.add(lib.Relay(0.5, -0.5, 0.2, -10.0, initial_state=0.2, name="first"))
    second = b.add(lib.Relay(0.5, -0.5, 1.0, 0.0, initial_state=1.0, name="second"))
    b.connect(s.output_ports[0], first.input_ports[0])
    b.connect(first.output_ports[0], second.input_ports[0])
    d = b.build(name="relay_chain")
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=_options(method),
                            recorded_signals={"y": second.output_ports[0]})
    assert _switch_time(res, "y") == pytest.approx(6.0, abs=1e-9)


def test_the_event_a_reset_triggers_is_recorded_with_its_time():
    d, relay, _ = _fault_into_relay()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0),
                            options=_options("dopri5", record_event_times=True),
                            recorded_signals={"y": relay.output_ports[0]})
    fired = sorted(float(t) for times in res.event_times.values() for t in np.asarray(times))
    assert fired == pytest.approx([6.0, 6.0], abs=1e-9)  # the fault strikes and the relay switches
