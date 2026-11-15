# SPDX-License-Identifier: MIT

"""``SimulationResults.timings`` books a cold call's compile work as compile.

JAX reports spans for tracing, lowering and the XLA compile, but not for
the host work between them (closing the trace, preparing the lowering). On
a call that compiles, that work sits in the kernel window before the kernel
can run, and belongs to compile; a warm call's split is unchanged.
"""

import importlib

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

timing = importlib.import_module("jaxonomy.simulation.timing")


class _Clock:
    def __init__(self, *times):
        self._times = iter(times)

    def time(self):
        return next(self._times)


@pytest.fixture
def ready():
    return jnp.zeros(1)  # built before the clock is replaced


def _clock_with(monkeypatch, spans, *times):
    timing._listen()
    timing._spans().clear()
    monkeypatch.setattr(timing, "time", _Clock(*times))
    clock = timing.CallClock()
    timing._spans().extend(spans)
    return clock


def test_the_gap_between_compile_spans_on_a_cold_call_is_compile(monkeypatch, ready):
    # t0 100.0; kernel from 100.1; trace span to 100.5, a 0.1 s gap JAX
    # reports nothing for, lowering and compile 100.6 to 101.0; the call
    # returns at 101.01, its outputs are ready at 101.05; done at 101.06.
    clock = _clock_with(monkeypatch, [(100.2, 100.5), (100.6, 101.0)], 100.0, 100.1, 101.01, 101.05, 101.06)
    clock.kernel_started()
    clock.kernel_done(ready)
    t = clock.finish()
    assert t.compile == pytest.approx(0.9)       # from the kernel's start to the end of its compile
    assert t.run == pytest.approx(0.05)          # what the executable took
    assert t.record == pytest.approx(0.01)
    assert t.total == pytest.approx(1.06)


def test_a_warm_call_is_all_run(monkeypatch, ready):
    clock = _clock_with(monkeypatch, [], 200.0, 200.1, 200.15, 200.4, 200.5)
    clock.kernel_started()
    clock.kernel_done(ready)
    t = clock.finish()
    assert t.compile == pytest.approx(0.0) and t.run == pytest.approx(0.3)


def _small_loop():
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(frequency=3.0, name="src"))
    sat = b.add(lib.Saturate(upper_limit=0.5, lower_limit=-0.5, name="sat"))
    x = b.add(lib.Integrator(0.0, name="x"))
    k = b.add(lib.Gain(-2.0, name="k"))
    s = b.add(lib.Adder(2, name="s"))
    b.connect(src.output_ports[0], sat.input_ports[0])
    b.connect(sat.output_ports[0], s.input_ports[0])
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[1])
    b.connect(s.output_ports[0], x.input_ports[0])
    return b.build(name="timed")


@pytest.mark.parametrize("method", ["dopri5", "bdf", "rk4"])
def test_a_cold_calls_compile_work_is_absent_from_the_warm_call(method, monkeypatch):
    """The same model cold, then warm, on each solver: the cold call has host
    work between JAX's spans before its kernel runs, booked as compile; the
    warm call reports no span and books nothing as compile, its kernel window
    all run."""
    seen = []
    finish = timing.CallClock.finish

    def spy(self):
        out = finish(self)
        seen.append((self._kernel, [s for s in timing._spans() if s[1] > self._t0], out))
        return out

    monkeypatch.setattr(timing.CallClock, "finish", spy)
    d = _small_loop()
    options = jaxonomy.SimulatorOptions(ode_solver_method=method, max_minor_step_size=1e-3 if method == "rk4" else None)
    jaxonomy.clear_simulate_cache()
    for _ in range(2):
        jaxonomy.simulate(d, d.create_context(), (0.0, 2.0), options=options,
                          recorded_signals={"x": d["x"].output_ports[0]})
    ((k0, returned, k1), spans, cold), ((w0, _, w1), warm_spans, warm) = seen

    ready = max(end for _, end in spans if k0 <= end <= returned)
    unreported = (ready - k0) - timing._covered(spans, k0, ready)
    assert unreported > 0.0                                  # JAX's work between its spans
    assert cold.run == pytest.approx((k1 - ready) - timing._covered(spans, ready, k1), abs=1e-12)
    assert cold.compile >= unreported
    assert warm_spans == [] and warm.compile == 0.0           # nothing to compile, nothing booked
    assert warm.run == pytest.approx(w1 - w0, abs=1e-12)
    for t in (cold, warm):
        assert t.run >= 0.0 and t.record >= 0.0
        assert t.compile + t.run + t.record <= t.total + 1e-9
    assert np.isfinite(cold.run)
