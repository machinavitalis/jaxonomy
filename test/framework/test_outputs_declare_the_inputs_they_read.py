# SPDX-License-Identifier: MIT

"""Every library block's outputs declare the inputs they read.

A fixed output grid (``ResultsMode.fixed_interval``) refreshes the port cache
at each row, computing the outputs in the order of their dependency graph, so
an output whose callback reads an input its ``prerequisites_of_calc`` leave
out can be computed before its source and hold the source's value from the
row before. Each registered kind is built by the registry conformance test's
factory, every input driven by a source that moves with time, and each output
held to two oracles: refreshed at one instant and then at another, it is the
output evaluated from scratch at the second; and where its dependency graph
leaves an input out, moving that input leaves the output where it was.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.framework import LeafSystem
from jaxonomy.framework.dependency_graph import DependencyTicket
from test.framework.test_with_parameters_copies import BLOCKS, INPUTS
from test.serialization.test_registry_conformance import FACTORIES

# Kinds this sweep does not run, and why each output declares what it reads.
NOT_SWEPT = {
    "core.TensorFlow": "each output is declared with every input (requires_inputs=True)",
    "core.PyTorch": "each output is declared with every input (requires_inputs=True)",
    "core.Ros2Publisher": "it has no outputs",
    "core.Ros2Subscriber": "it has no inputs",
    "core.VideoSink": "its one output is declared with its one input",
    "core.InfiniteHorizonKalmanFilter": (
        "its estimate reads u only when D is nonzero, and then declares it "
        "(the factory's model has no stabilising solution to run)"
    ),
}
# Kinds whose factory feeds inputs the block cannot take, beyond those the
# copy test lists.
MORE_INPUTS = {
    "core.LinearQuadraticRegulator": [np.ones(2)],
    "core.LinearDiscreteTimeMPC": [np.ones(2)],
}
KINDS = sorted(k for k in FACTORIES if k not in NOT_SWEPT)
T0, T1 = 0.0, 0.77


class _Wave(LeafSystem):
    """``value`` moved by a sine in time (and by ``shift``), its shape and dtype kept."""

    def __init__(self, value, shift=0.0, name=None):
        super().__init__(name=name)
        self.value = jnp.asarray(value)
        self.shift = shift
        self.declare_output_port(
            self._out, prerequisites_of_calc=[DependencyTicket.time], requires_inputs=False
        )

    def _out(self, time, state, *inputs, **params):
        v, s = self.value, jnp.sin(3.0 * time + 0.4) + self.shift
        if v.dtype == jnp.bool_:
            return jnp.logical_xor(v, s > 0)
        if jnp.issubdtype(v.dtype, jnp.integer):
            return (v + jnp.floor(2.0 * time + 1.0)).astype(v.dtype)
        return v * (1.0 + 0.3 * s) + 0.2 * jnp.sin(5.0 * time) + 0.05 * self.shift


def _driven(block, values, shifted=None):
    """``block`` with a wave on each input; the ``shifted`` one moved."""
    builder = jaxonomy.DiagramBuilder()
    builder.add(block)
    for i, (port, value) in enumerate(zip(block.input_ports, values)):
        wave = builder.add(_Wave(value, 0.37 if i == shifted else 0.0, name=f"wave_{i}"))
        builder.connect(wave.output_ports[0], port)
    return builder.build(name="driven")


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
    return np.array_equal(a, b)


def _stale_and_undeclared(make, values):
    """The outputs a refreshed cache holds stale, and the inputs an output
    reads without declaring them, for the block ``make()`` builds."""
    block = make()
    diagram = _driven(block, values)
    ctx = diagram.create_context()
    diagram.cache_enabled = True  # as a run has it
    try:
        refreshed = ctx.with_time(T0).refresh_port_cache().with_time(T1).refresh_port_cache()
        slots = diagram._port_cache_slots()
        fresh = ctx.with_time(T1).with_port_cache({})
        stale = [
            port.name
            for port in block.output_ports
            if id(port) in slots
            and not _same(refreshed.port_cache[slots[id(port)]], port.eval(fresh))
        ]
    finally:
        diagram.cache_enabled = False
    undeclared = []
    for j, port in enumerate(block.output_ports):
        tracker = block.dependency_graph[port.ticket]
        for i, inp in enumerate(block.input_ports):
            if tracker.depends_on([inp.ticket, DependencyTicket.u, DependencyTicket.all_sources]):
                continue
            outs = []
            for shifted in (None, i):
                b = make()
                ctx_i = _driven(b, values, shifted).create_context()
                outs.append(b.output_ports[j].eval(ctx_i.with_time(T1).with_port_cache({})))
            if not _same(*outs):
                undeclared.append(f"{port.name} reads {inp.name}")
    return stale, undeclared


def _fed_blocks(kind, tmp_path):
    """(name, the values its inputs take) for each block the factory feeds."""
    diagram, _ = FACTORIES[kind](tmp_path)
    try:
        ctx = diagram.create_context()
    except Exception:  # noqa: BLE001  inputs the block cannot take: given below
        ctx = None
    fed = []
    for block in diagram.nodes:
        if block.name.startswith("src_") or not isinstance(block, LeafSystem):
            continue
        if not block.input_ports:
            continue
        given = INPUTS.get(kind) or MORE_INPUTS.get(kind)
        if given is not None:
            values = [np.asarray(v) for v in given]
        else:
            values = []
            for port in block.input_ports:
                try:
                    values.append(np.asarray(port.eval(ctx)))
                except Exception:  # noqa: BLE001  an input the factory leaves open
                    values.append(np.asarray(0.5))
        fed.append((block.name, values))
    return fed


def test_a_block_that_reads_an_input_it_does_not_declare_is_found():
    class Reads(LeafSystem):
        def __init__(self, name=None):
            super().__init__(name=name)
            self.declare_input_port()
            self.declare_continuous_state(default_value=jnp.array(0.0), ode=lambda *a, **k: 0.0)
            self.declare_output_port(
                lambda t, s, u: 2.0 * u + s.continuous_state,
                prerequisites_of_calc=[DependencyTicket.xc],
                requires_inputs=True,
            )

    stale, undeclared = _stale_and_undeclared(lambda: Reads(name="reads"), [np.asarray(1.0)])
    assert stale == ["out_0"]
    assert undeclared == ["out_0 reads in_0"]


@pytest.mark.parametrize("kind", KINDS)
def test_each_output_declares_the_inputs_it_reads(kind, tmp_path):
    (tmp_path / "factory").mkdir()
    fed = _fed_blocks(kind, tmp_path / "factory")
    n = iter(range(1_000_000))

    def make(name):
        if kind in BLOCKS:
            return BLOCKS[kind]()
        sub = tmp_path / f"b{next(n)}"
        sub.mkdir()
        diagram, _ = FACTORIES[kind](sub)
        return next(b for b in diagram.nodes if b.name == name)

    for name, values in fed:
        stale, undeclared = _stale_and_undeclared(lambda: make(name), values)
        assert not stale, f"{kind} {name}: stale on a refreshed cache: {stale}"
        assert not undeclared, f"{kind} {name}: {undeclared}"


def test_the_kinds_not_swept_are_registered():
    assert set(NOT_SWEPT) <= set(FACTORIES)
