# SPDX-License-Identifier: MIT

"""``record_event_times`` calls the host only on a major step on which an
event fired, not on every major step, and records the same times.

``x' = cos(t)`` through ``Abs``: the guard ``sin``-like signal crosses zero
at ``t = k pi`` for ``k = 1, 2, 3`` on ``[0, 10]``, while a 10 ms major step
bound gives a thousand major steps.
"""

import importlib

import numpy as np

import jaxonomy
from jaxonomy import library as lib

simulator = importlib.import_module("jaxonomy.simulation.simulator")


def test_event_times_call_the_host_only_on_steps_with_an_event(monkeypatch):
    calls = []
    update = simulator._EventTimeRecorder.update

    def counted(self, t, mask):
        calls.append(np.asarray(mask).any())
        return update(self, t, mask)

    monkeypatch.setattr(simulator._EventTimeRecorder, "update", counted)
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(frequency=1.0, phase=np.pi / 2, name="src"))
    sine = b.add(lib.Integrator(0.0, name="sine"))          # sin(t)
    ab = b.add(lib.Abs(name="abs"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(src.output_ports[0], sine.input_ports[0])
    b.connect(sine.output_ports[0], ab.input_ports[0])
    b.connect(ab.output_ports[0], x.input_ports[0])
    d = b.build(name="crossings")
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 10.0),
        options=jaxonomy.SimulatorOptions(record_event_times=True, max_major_step_length=0.01, rtol=1e-10, atol=1e-12),
    )
    times = np.concatenate([np.asarray(v) for v in res.event_times.values()])
    np.testing.assert_allclose(np.sort(times), [np.pi, 2 * np.pi, 3 * np.pi], atol=1e-6)
    assert len(calls) == 3 and all(calls)
