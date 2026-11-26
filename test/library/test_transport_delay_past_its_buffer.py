# SPDX-License-Identifier: MIT

"""A transport delay longer than its buffer is refused or sized, never repeated.

``TransportDelay`` keeps ``history_length`` samples at its period ``dt``, so
it reaches back ``(history_length - 1) * dt``. A longer delay read from that
buffer would return its oldest sample, a wrong answer without a word: a delay
of 0.5 s on a ramp reads 0.93 at t = 1 where 0.5 is right.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _delayed_ramp(delay, history_length=None):
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(lib.Ramp(start_time=0.0, name="ramp"))
    d = b.add(lib.TransportDelay(
        dt=0.01, delay_seconds=delay, history_length=history_length, name="delay"))
    b.connect(ramp.output_ports[0], d.input_ports[0])
    return b.build(), d


def _end_value(diagram):
    d = diagram["delay"]
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 1.0),
        recorded_signals={"y": d.output_ports[0]},
    )
    return float(np.asarray(res.outputs["y"])[-1])


def test_a_delay_past_an_explicit_buffer_is_refused_naming_what_holds_it():
    diagram, _ = _delayed_ramp(0.5, history_length=8)
    with pytest.raises(BlockParameterError) as info:
        diagram.create_context()
    msg = str(info.value)
    assert "'delay'" in msg
    assert "delay_seconds=0.5" in msg
    assert "0.07 s" in msg  # what history_length=8 at dt=0.01 holds
    assert "history_length=51" in msg  # the length that holds 0.5 s


def test_a_delay_that_fills_its_buffer_exactly_runs():
    diagram, _ = _delayed_ramp(0.07, history_length=8)
    assert abs(_end_value(diagram) - 0.93) < 1e-9


def test_an_auto_sized_buffer_grows_with_an_edited_delay():
    diagram, _ = _delayed_ramp(0.05)
    edited = diagram.with_parameters({"delay.delay_seconds": 0.5})
    assert abs(_end_value(edited) - 0.5) < 1e-9


# A delay that reaches the run without passing through the block's own
# initialize: set in a context after it is made, traced by a transformation
# over it, or swept by a batch. The buffer's shape is fixed by then, so a
# delay past it is refused where the run reads it.


def _with_context_delay(diagram, delay):
    d = diagram["delay"]
    ctx = diagram.create_context()
    return ctx.with_subcontext(
        d.system_id, ctx[d.system_id].with_parameter("delay_seconds", delay)
    )


def _run(diagram, ctx):
    d = diagram["delay"]
    res = jaxonomy.simulate(
        diagram, ctx, (0.0, 1.0), recorded_signals={"y": d.output_ports[0]}
    )
    return res.outputs["y"][-1]


def test_a_delay_set_in_a_context_past_the_buffer_is_refused_naming_what_holds_it():
    diagram, _ = _delayed_ramp(0.05)  # sized for 0.05 s: 9 samples
    with pytest.raises(BlockParameterError) as info:
        _run(diagram, _with_context_delay(diagram, 0.5))
    msg = str(info.value)
    assert "'delay'" in msg
    assert "delay_seconds=0.5" in msg
    assert "history_length=51" in msg


def test_a_delay_set_in_a_context_within_the_buffer_runs():
    diagram, _ = _delayed_ramp(0.5)
    assert abs(float(_run(diagram, _with_context_delay(diagram, 0.2))) - 0.8) < 1e-9


def _integrated_delay(delay):
    # x(1) = (1 - delay)^2 / 2: the delayed ramp integrated, read from the
    # final state, so that a transformation over the delay can return it.
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(lib.Ramp(start_time=0.0, name="ramp"))
    d = b.add(lib.TransportDelay(dt=0.01, delay_seconds=delay, name="delay"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(ramp.output_ports[0], d.input_ports[0])
    b.connect(d.output_ports[0], x.input_ports[0])
    diagram = b.build()

    def end(value):
        ctx = _with_context_delay(diagram, value)
        res = jaxonomy.simulate(diagram, ctx, (0.0, 1.0))
        return res.context[x.system_id].continuous_state

    return diagram, end


def test_a_traced_delay_past_the_buffer_is_refused_naming_what_holds_it():
    import jax

    _, end = _integrated_delay(0.05)  # sized for 0.05 s
    run = jax.jit(end)
    assert abs(float(run(0.03)) - 0.97**2 / 2) < 1e-3
    with pytest.raises(Exception, match=r"delay_seconds=0\.5.*history_length=51"):
        jax.block_until_ready(run(0.5))


@pytest.mark.parametrize("use_vmap", [False, True])
def test_a_batch_over_the_delay_past_the_buffer_is_refused(use_vmap):
    diagram, _ = _delayed_ramp(0.05)
    d = diagram["delay"]
    with pytest.raises(Exception, match=r"delay_seconds=0\.5.*history_length=51"):
        jaxonomy.simulate_batch(
            diagram, (0.0, 1.0), {"delay.delay_seconds": np.array([0.03, 0.5])},
            options=jaxonomy.SimulatorOptions(max_major_steps=400),
            recorded_signals={"y": d.output_ports[0]},
            use_vmap=use_vmap,
        )


def test_a_gradient_in_a_delay_within_the_buffer_is_unchanged():
    import jax

    _, end = _integrated_delay(0.5)
    # dx(1)/d(delay) = -(1 - delay) = -0.8.
    assert abs(float(jax.jacfwd(end)(0.2)) + 0.8) < 1e-3


def test_a_traced_delay_its_caller_checked_traces_no_host_callback():
    # A traced delay is checked by the run through a host callback, and JAX never keeps a program with one in its
    # persistent compilation cache. A caller that checked the delay on the host names it in the options: the run
    # carries no callback and is the same run, and a run without the option still checks the delay itself.
    import jax

    def end(checked):
        # Its own diagram for each transformation, as the tests above build one each.
        diagram, _ = _integrated_delay(0.05)
        d, x = diagram["delay"], diagram["x"]
        ids = (d.system_id,) if checked else ()

        def run(value):
            ctx = _with_context_delay(diagram, value)
            res = jaxonomy.simulate(diagram, ctx, (0.0, 1.0), options=jaxonomy.SimulatorOptions(checked_delays=ids))
            return res.context[x.system_id].continuous_state

        return run

    assert "debug_callback" in str(jax.make_jaxpr(end(False))(0.03))
    assert "debug_callback" not in str(jax.make_jaxpr(end(True))(0.03))
    assert float(jax.jit(end(True))(0.03)) == float(jax.jit(end(False))(0.03))
    with pytest.raises(Exception, match=r"delay_seconds=0\.5.*history_length=51"):
        jax.block_until_ready(jax.jit(end(False))(0.5))


def test_a_search_over_a_delay_past_its_buffer_is_refused_before_it_runs():
    from jaxonomy.optimization import worst_case_search

    diagram, d = _delayed_ramp(0.05, history_length=6)  # reaches back 0.05 s
    with pytest.raises(BlockParameterError, match=r"delay_seconds=0\.08"):
        worst_case_search(
            lambda run: run.outputs["y"][-1], {"delay.delay_seconds": (0.01, 0.08)},
            diagram=diagram, t_span=(0.0, 1.0), recorded_signals={"y": d.output_ports[0]},
            record_interval=0.01, n_starts=4, n_refine=1, steps=2,
        )
