# SPDX-License-Identifier: MIT

"""A model nobody holds is collected, with its parameters.

The parameter cache holds parameters weakly: a block's parameters belong to
the block, so a model built, configured and dropped leaves nothing behind.
A process that loads many models (an editor loading a model again for each
value it tries) keeps only the ones it holds, and a full garbage collection
walks only those.
"""

import gc
import sys
import threading
import traceback
import types
import weakref

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import Parameter
from jaxonomy.framework.parameter import ParameterCache

pytestmark = pytest.mark.minimal


def _model(k):
    """A PID loop whose gain block reads the model parameter ``k``."""
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PID(1.0, 2.0, 0.0, 100.0, name="pid"))
    gain = b.add(lib.Gain(k * 2.0, name="gain"))
    plant = b.add(lib.Integrator(0.0, name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], plant.input_ports[0])
    return b.build(name="loop"), gain


def _entries():
    gc.collect()
    return len(ParameterCache.__dependents__), len(ParameterCache.__cache__)


def test_a_dropped_model_and_its_parameters_are_collected():
    k = Parameter(name="k", value=1.5)
    _model(k)[0].create_context()
    gc.collect()
    before = _entries()
    models = []
    for _ in range(20):
        diagram, gain = _model(k)
        diagram.create_context()
        models.append(weakref.ref(diagram))
        del diagram, gain
    assert _entries() == before
    assert [m() for m in models] == [None] * 20
    assert ParameterCache.get_dependents(k) == set()


def test_a_model_that_is_held_still_follows_its_model_parameter():
    k = Parameter(name="k", value=1.5)
    diagram, gain = _model(k)
    gc.collect()
    assert float(diagram.create_context()[gain.system_id].parameters["gain"]) == 3.0
    k.set(4.0)
    assert float(diagram.create_context()[gain.system_id].parameters["gain"]) == 8.0


def _dropped_dependents(k, n):
    """``n`` parameters computed from ``k``, each in a cycle with its owner
    and dropped: garbage only a collection frees, running their finalizers."""
    for _ in range(n):
        owner = types.SimpleNamespace()
        owner.p = k * 2.0
        owner.p.system = owner


def test_a_collection_inside_a_parameters_compute_leaves_the_cache_whole():
    """A collection that runs inside ``ParameterCache.get`` (its lock held,
    the value being computed) finalizes dropped parameters and their
    dependents' references; the value and the cache come out right."""
    k = Parameter(name="k", value=1.5)
    held = k * 2.0
    assert float(held.get()) == 3.0  # k and held computed and cached
    before = _entries()
    was = gc.isenabled()
    gc.disable()
    try:
        _dropped_dependents(k, 200)
        assert len(ParameterCache.__dependents__) == before[0] + 200  # pending, the collector off
        collecting = Parameter(value="collect() + k", is_python_expr=True,
                               py_namespace={"collect": lambda: gc.collect() * 0.0, "k": k})
        assert float(collecting.get()) == 1.5
        # Finalized inside the compute: only ``collecting`` is new.
        assert len(ParameterCache.__dependents__) == before[0] + 1
        assert len(ParameterCache._dependents(k)) == 2  # held, collecting
    finally:
        if was:
            gc.enable()
    del collecting
    assert _entries() == before
    assert ParameterCache.get_dependents(k) == {held}
    k.set(4.0)
    assert float(held.get()) == 8.0


def test_parameters_collected_on_other_threads_while_one_is_set_and_read():
    """Two threads drop cyclic parameters computed from ``k`` and collect them
    while the main thread sets and reads ``k``'s dependent: no error, no
    thread waits on another, every value read is right.

    What earlier code left in the process is collected and frozen first, so
    the threads' collections walk and finalize this test's objects only."""
    gc.collect()
    gc.freeze()
    try:
        k = Parameter(name="k", value=0.0)
        held = k * 2.0
        errors = []

        def drop():
            try:
                for _ in range(20):
                    _dropped_dependents(k, 50)
                    gc.collect()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=drop) for _ in range(2)]
        for t in threads:
            t.start()
        for i in range(300):
            k.set(float(i))
            assert float(held.get()) == 2.0 * i
        for t in threads:
            t.join(timeout=120)
        frames = sys._current_frames()
        stuck = {
            t.name: "".join(traceback.format_stack(frames[t.ident]))
            for t in threads
            if t.is_alive() and t.ident in frames
        }
        assert not stuck, f"threads still running after 120 s:\n{stuck}"
        assert errors == []
        gc.collect()
        assert ParameterCache.get_dependents(k) == {held}
    finally:
        gc.unfreeze()
