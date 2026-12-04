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
    the same way after (G-2334); a callback of other code, or bound to another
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
