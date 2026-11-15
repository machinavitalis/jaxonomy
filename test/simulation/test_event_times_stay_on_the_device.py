# SPDX-License-Identifier: MIT

"""``record_event_times`` keeps its record on the device.

A host callback in the compiled kernel is an effect, and a kernel with an
effect cannot take JAX's C++ dispatch path: every call then goes through
Python dispatch, a fixed cost per call that dominates a short run. The
firing times are carried through the major-step loop instead, one row per
event that fired, and read once after the run.

``x' = cos(t)`` through ``Abs``: the guard (``sin(t)``) crosses zero at
``t = k pi`` for ``k = 1, 2, 3`` on ``[0, 10]``, while a 10 ms major step
bound gives a thousand major steps.
"""

import importlib
import warnings

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

simulator = importlib.import_module("jaxonomy.simulation.simulator")

pytestmark = pytest.mark.minimal

_OPTIONS = dict(record_event_times=True, max_major_step_length=0.01, rtol=1e-10, atol=1e-12)


def _crossings(n_events=1):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(frequency=1.0, phase=np.pi / 2, name="src"))
    sine = b.add(lib.Integrator(0.0, name="sine"))  # sin(t)
    b.connect(src.output_ports[0], sine.input_ports[0])
    for i in range(n_events):
        ab = b.add(lib.Abs(name=f"abs{i}"))
        x = b.add(lib.Integrator(0.0, name=f"x{i}"))
        b.connect(sine.output_ports[0], ab.input_ports[0])
        b.connect(ab.output_ports[0], x.input_ports[0])
    return b.build(name="crossings")


def _times(res):
    return np.sort(np.concatenate([np.asarray(v) for v in res.event_times.values()]))


def test_recording_event_times_puts_no_host_callback_in_the_kernel():
    d = _crossings()
    ctx = d.create_context()
    sim = simulator.Simulator(d, options=SimulatorOptions(**_OPTIONS))
    jaxpr = jax.make_jaxpr(lambda c: sim.advance_to(10.0, c))(ctx)
    assert not jaxpr.effects, jaxpr.effects


def test_event_times_on_the_device_are_the_crossings_and_call_no_host(monkeypatch):
    calls = []
    monkeypatch.setattr(
        simulator._EventTimeRecorder, "update", lambda self, t, mask: calls.append(t)
    )
    d = _crossings()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=SimulatorOptions(**_OPTIONS))
    np.testing.assert_allclose(_times(res), [np.pi, 2 * np.pi, 3 * np.pi], atol=1e-6)
    assert sorted(res.event_times) == list(range(len(res.event_times)))
    assert calls == []


def test_an_event_record_past_its_capacity_warns_and_keeps_the_first_firings(monkeypatch):
    # The record has a row per major step of the budget, which one firing
    # per step cannot outgrow: two events firing together at each of three
    # instants (six rows) do, against a budget of five steps.
    monkeypatch.setattr(simulator, "_EVENT_LOG_MIN_ROWS", 2)
    d = _crossings(n_events=2)
    opts = SimulatorOptions(record_event_times=True, max_major_steps=5, rtol=1e-10, atol=1e-12)
    with pytest.warns(UserWarning, match=r"kept the first 5 of 6 event firings"):
        res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=opts)
    np.testing.assert_allclose(_times(res), [np.pi, np.pi, 2 * np.pi, 2 * np.pi, 3 * np.pi], atol=1e-6)


def test_event_times_under_autodiff_are_still_recorded():
    d = _crossings()
    opts = SimulatorOptions(enable_autodiff=True, max_major_steps=1200, **_OPTIONS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=opts)
    np.testing.assert_allclose(_times(res), [np.pi, 2 * np.pi, 3 * np.pi], atol=1e-6)
