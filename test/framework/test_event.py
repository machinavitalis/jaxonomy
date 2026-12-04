# SPDX-License-Identifier: MIT

import pytest

from jaxonomy.framework.event import (
    LeafEventCollection,
    DiagramEventCollection,
)

pytestmark = pytest.mark.minimal


@pytest.fixture
def empty_collection():
    return LeafEventCollection()


@pytest.fixture
def sample_leaf_collection():
    dummy_events = ("event1", "event2")
    return LeafEventCollection(dummy_events)


def test_leaf_collection(empty_collection, sample_leaf_collection):
    assert empty_collection.num_events == 0
    assert len(empty_collection.events) == 0
    assert not empty_collection.has_events

    assert sample_leaf_collection.num_events == 2
    assert len(sample_leaf_collection.events) == 2
    assert sample_leaf_collection.has_events

    # Check that the iterator works
    for i, event in enumerate(sample_leaf_collection):
        assert event == sample_leaf_collection.events[i]


def test_diagram_collection(sample_leaf_collection):
    empty_collection = DiagramEventCollection(subevent_collection={})
    assert empty_collection.num_events == 0
    assert len(empty_collection.events) == 0
    assert not empty_collection.has_events
    assert empty_collection.num_subevents == 0

    collection = DiagramEventCollection(subevent_collection={0: sample_leaf_collection})
    assert collection.num_events == sample_leaf_collection.num_events
    assert collection.events == sample_leaf_collection.events
    assert collection.has_events
    assert collection.num_subevents == 1

    # Check that the iterator works
    for i, event in enumerate(collection):
        assert event == collection.events[i]


def test_a_blocks_events_keep_their_structure_when_it_is_configured_again():
    """Each ``create_context`` configures a block again and makes its event
    callbacks anew: new closures of the same code over the same objects. The
    events' pytree structure stays equal, so a program traced before is traced
    the same way after; a callback of other code, or bound to another
    block, gives another structure."""
    import jax

    from jaxonomy import library as lib

    def events(step):
        step.create_context()
        return step.state_update_events

    step = lib.Step(start_value=0.0, end_value=5.0, step_time=1.0)
    first, again = events(step), events(step)
    assert first.events[0].callback is not again.events[0].callback
    assert jax.tree_util.tree_structure(first) == jax.tree_util.tree_structure(again)

    other = lib.Step(start_value=0.0, end_value=5.0, step_time=1.0)
    assert jax.tree_util.tree_structure(events(other)) != jax.tree_util.tree_structure(first)

    pulse = lib.Pulse(amplitude=1.0, pulse_width=0.5, period=1.0)
    assert jax.tree_util.tree_structure(events(pulse)) != jax.tree_util.tree_structure(first)


def test_events_whose_callbacks_capture_other_objects_or_values_trace_their_own_programs():
    """Two callbacks compare equal only when calling one is calling the other,
    so no compiled program is shared that should not be. Events whose
    callbacks are one code over different values (``2.0`` and ``3.0``, ``1``
    and ``1.0``, ``0.0`` and ``-0.0``), over different objects, bound to
    different objects, or partials of different arguments each get their own
    structure and their own trace, and give their own result; callbacks over
    the same values or the same object share one."""
    import functools

    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxonomy.framework.event import DiscreteUpdateEvent, PeriodicEventData

    def times(k):
        def callback(x):
            return x * k

        return callback

    def over(k):
        def callback(x):
            return x / k

        return callback

    class Holder:
        def __init__(self, k):
            self.k = k

        def scale(self, x):
            return x * self.k

    def reads(holder):
        def callback(x):
            return x * holder.k

        return callback

    def scale(x, k):
        return x * k

    def event(callback):
        return DiscreteUpdateEvent(
            system_id=0,
            event_data=PeriodicEventData(active=True, period=1.0, offset=0.0),
            callback=callback,
        )

    def fired(first, second, x):
        """Each callback run through one jitted function taking its event:
        the results and how many times it was traced."""
        traces = []

        @jax.jit
        def fire(ev, x):
            traces.append(None)
            return ev.callback(x)

        return fire(event(first), x), fire(event(second), x), len(traces)

    def assert_same_result(got, callback, x):
        want = callback(x)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert np.signbit(got) == np.signbit(want)

    holder = Holder(2.0)
    apart = [
        (times(2.0), times(3.0), jnp.asarray(1.5)),
        (times(1), times(1.0), jnp.asarray(3, dtype=jnp.int32)),
        (over(0.0), over(-0.0), jnp.asarray(1.0)),
        (times(0.0), times(-0.0), jnp.asarray(1.0)),
        (reads(Holder(2.0)), reads(Holder(3.0)), jnp.asarray(1.5)),
        (Holder(2.0).scale, Holder(3.0).scale, jnp.asarray(1.5)),
        (functools.partial(scale, k=2.0), functools.partial(scale, k=3.0), jnp.asarray(1.5)),
    ]
    for first, second, x in apart:
        structure = jax.tree_util.tree_structure
        assert structure(event(first)) != structure(event(second))
        got_first, got_second, traced = fired(first, second, x)
        assert traced == 2
        assert_same_result(got_first, first, x)
        assert_same_result(got_second, second, x)

    shared = [
        (times(2.0), times(2.0), jnp.asarray(1.5)),
        (reads(holder), reads(holder), jnp.asarray(1.5)),
        (holder.scale, holder.scale, jnp.asarray(1.5)),
        (functools.partial(scale, k=2.0), functools.partial(scale, k=2.0), jnp.asarray(1.5)),
    ]
    for first, second, x in shared:
        assert first is not second
        assert jax.tree_util.tree_structure(event(first)) == jax.tree_util.tree_structure(event(second))
        got_first, got_second, traced = fired(first, second, x)
        assert traced == 1
        assert_same_result(got_second, second, x)


def test_a_model_with_a_zero_crossing_differentiates_after_its_context_is_made_again():
    """A step of 2 at 0.1 s into an integrator, whose output trips a relay (on
    at 0.5) into a second integrator: run forward, its context created again,
    then ``jax.grad`` of the second integrator's final value by the relay's
    ``on_value`` is the time the relay is on, 0.65 s, as central differences
    give too."""
    import jax
    import jax.numpy as jnp

    import jaxonomy
    from jaxonomy import library as lib
    from jaxonomy.framework import DiagramBuilder

    builder = DiagramBuilder()
    step = builder.add(lib.Step(start_value=0.0, end_value=2.0, step_time=0.1))
    first = builder.add(lib.Integrator(0.0))
    relay = builder.add(
        lib.Relay(on_threshold=0.5, off_threshold=0.2, on_value=2.0, off_value=0.0, initial_state=0.0)
    )
    second = builder.add(lib.Integrator(0.0))
    builder.connect(step.output_ports[0], first.input_ports[0])
    builder.connect(first.output_ports[0], relay.input_ports[0])
    builder.connect(relay.output_ports[0], second.input_ports[0])
    model = builder.build()
    assert model.zero_crossing_events.num_events > 0
    opts = jaxonomy.SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12)

    def cost(on_value, base):
        ctx = base.with_subcontext(relay.system_id, base[relay.system_id].with_parameter("on_value", on_value))
        final = jaxonomy.simulate(model, ctx, (0.0, 1.0), options=opts).context
        return jnp.sum(final[second.system_id].continuous_state)

    assert float(cost(2.0, model.create_context())) == pytest.approx(1.3, rel=1e-8)
    base = model.create_context()
    grad = float(jax.grad(cost)(2.0, base))
    fd = float((cost(2.0 + 1e-5, base) - cost(2.0 - 1e-5, base)) / 2e-5)
    assert grad == pytest.approx(0.65, rel=1e-6)
    assert grad == pytest.approx(fd, rel=1e-6)
