# SPDX-License-Identifier: MIT

"""``SimulationResults.timings`` splits one ``simulate`` call into compile,
run and record seconds."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulateTimings, clear_simulate_cache

pytestmark = pytest.mark.minimal


def _model():
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    g = b.add(lib.Gain(2.0, name="g"))
    i = b.add(lib.Integrator(0.0, name="i"))
    b.connect(c.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], i.input_ports[0])
    return b.build(), i


def test_cold_call_compile_exceeds_run_and_record_and_warm_call_compiles_nothing():
    d, i = _model()
    ctx = d.create_context()
    signals = {"y": i.output_ports[0]}

    clear_simulate_cache()
    cold = jaxonomy.simulate(d, ctx, (0.0, 1.0), recorded_signals=signals).timings
    warm = jaxonomy.simulate(d, ctx, (0.0, 1.0), recorded_signals=signals).timings

    assert isinstance(cold, SimulateTimings) and isinstance(warm, SimulateTimings)
    for t in (cold, warm):
        assert min(t) >= 0.0
        assert t.compile + t.run + t.record <= t.total + 1e-6
    # a small model: building the kernel dominates a cold call
    assert cold.compile > cold.run + cold.record
    # the warm call reuses the compiled kernel
    assert warm.compile < 1e-3 < cold.compile
    assert warm.total < cold.total


def test_clear_simulate_cache_makes_the_next_call_compile_again():
    d, i = _model()
    ctx = d.create_context()
    jaxonomy.simulate(d, ctx, (0.0, 1.0))
    warm = jaxonomy.simulate(d, ctx, (0.0, 1.0)).timings
    jaxonomy.clear_simulate_cache()
    recold = jaxonomy.simulate(d, ctx, (0.0, 1.0)).timings
    assert warm.compile < 1e-3
    assert recold.compile > recold.run + recold.record


def test_timings_are_none_when_simulate_itself_is_traced():
    d, _ = _model()
    seen = []

    def final_state(k):
        dk = d.with_parameters({"g.gain": k})
        r = jaxonomy.simulate(dk, dk.create_context(), (0.0, 1.0), postprocess=False)
        seen.append(r.timings)
        return r.context.continuous_state

    jax.jit(final_state)(2.0)
    jax.vmap(final_state)(jnp.array([1.0, 2.0]))
    assert seen == [None, None]
