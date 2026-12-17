# SPDX-License-Identifier: MIT

"""A ``Diagram.with_parameters`` copy works for every block kind.

The copy is made before any context of the original exists, which is when a
block that sets attributes in ``initialize`` (``Step``) or whose callbacks
close over the block (a sample-and-hold output, a periodic update declared in
``__init__``) would leave the copy reading the original.  Each kind is built
by the registry conformance test's factory: a diagram holding the block with
a ``Constant`` on every input.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from test.serialization.test_registry_conformance import FACTORIES

NOT_COVERED = {
    "core.Ros2Publisher": "needs the conformance test's stand-in rclpy",
    "core.Ros2Subscriber": "needs the conformance test's stand-in rclpy",
    "core.VideoSource": "holds an OpenCV capture, which cannot be copied",
    "core.LinearDiscreteTimeMPC": "holds an OSQP solver, which cannot be copied",
}
KINDS = sorted(
    k for k in FACTORIES if not k.startswith("acausal.") and k not in NOT_COVERED
)

# Kinds whose factory feeds scalar inputs the block cannot take: the inputs
# to give it instead, and for one a block the factory does not build.
INPUTS = {
    "core.CoordinateRotation": [jnp.ones(3)],
    "core.CoordinateRotationConversion": [jnp.array([0.0, 0.0, 0.0, 1.0])],
    "core.CrossProduct": [jnp.ones(3), jnp.array([0.0, 1.0, 2.0])],
    "core.Demux": [jnp.ones(2)],
    "core.IndexAssignment": [jnp.ones(3), jnp.ones(2)],
    "core.Selector": [jnp.ones((2, 3)), 1.0],
    "core.MLP": [jnp.ones(2)],
    "core.MatrixConcatenation": [jnp.eye(2), jnp.eye(2)],
    "core.MatrixInversion": [2.0 * jnp.eye(2)],
    "core.MatrixMultiplication": [jnp.eye(2), jnp.ones(2)],
    "core.ONNX": [jnp.ones(1)],
    "core.PyTorch": [jnp.ones(2)],
    "core.RigidBody": [jnp.ones(3), jnp.ones(3)],
    "core.Slice": [jnp.ones(3)],
    "core.StackDemux": [jnp.ones(3)],
}
BLOCKS = {
    "core.CoordinateRotationConversion": lambda: lib.CoordinateRotationConversion(
        conversion_type="quaternion_to_RPY", name="blk"
    ),
}


def _build(kind, tmp_path):
    diagram, _ = FACTORIES[kind](tmp_path)
    if kind not in INPUTS:
        return diagram
    if kind in BLOCKS:
        block = BLOCKS[kind]()
    else:
        block = next(n for n in diagram.nodes if not n.name.startswith("src_"))
    b = jaxonomy.DiagramBuilder()
    b.add(block)
    for i, (port, value) in enumerate(zip(block.input_ports, INPUTS[kind])):
        src = b.add(lib.Constant(value, name=f"src_{i}"))
        b.connect(src.output_ports[0], port)
    return b.build(name="d")


def test_step_diagram_copies_before_any_context():
    b = jaxonomy.DiagramBuilder()
    s = b.add(lib.Step(start_value=0.0, end_value=1.0, step_time=0.0, name="s"))
    g = b.add(lib.Gain(2.0, name="g"))
    b.connect(s.output_ports[0], g.input_ports[0])
    d = b.build(name="d")
    copy = d.with_parameters({"g.gain": 3.0})
    ctx = copy.create_context()
    assert float(copy["g"].output_ports[0].eval(ctx)) == 3.0


def test_a_block_holding_a_module_copies_after_its_context_exists():
    # Sources such as UniformRandomNumber keep a handle on ``jax.random`` from
    # ``initialize``; a copy shares the module instead of failing to copy it.
    b = jaxonomy.DiagramBuilder()
    noise = b.add(lib.UniformRandomNumber(0.1, seed=3, name="noise"))
    lfsr = b.add(lib.PRBSLFSR(0.1, seed=5, name="lfsr"))
    d = b.build(name="d")
    d.create_context()
    copy = d.with_parameters({"noise.high": 2.0})
    assert copy["noise"]._jrandom is noise._jrandom
    ctx = copy.create_context()
    assert float(copy["noise"].output_ports[0].eval(ctx)) <= 2.0
    assert copy["lfsr"].system_id != lfsr.system_id


def _copy_before_context(kind, tmp_path):
    original = _build(kind, tmp_path)
    (tmp_path / "probe").mkdir()
    try:
        _build(kind, tmp_path / "probe").create_context()
    except Exception as exc:
        pytest.skip(f"the factory's diagram has no context: {type(exc).__name__}")
    src = next((n for n in original.nodes if n.name == "src_0"), None)
    update = {} if src is None else {"src_0.value": src.dynamic_parameters["value"].get()}
    return original, original.with_parameters(update)


def _assert_same(a, b):
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), equal_nan=True)


@pytest.mark.parametrize("kind", KINDS)
def test_copy_outputs_match_the_original(kind, tmp_path):
    original, copy = _copy_before_context(kind, tmp_path)
    copy_ctx = copy.create_context()
    ctx = original.create_context()
    for blk, blk_copy in zip(original.nodes, copy.nodes):
        for port, port_copy in zip(blk.output_ports, blk_copy.output_ports):
            try:
                expected = port.eval(ctx)
            except Exception:
                continue
            _assert_same(expected, port_copy.eval(copy_ctx))


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_copy_simulates_like_the_original(kind, tmp_path):
    original, copy = _copy_before_context(kind, tmp_path)
    opts = SimulatorOptions(max_major_steps=50)
    try:
        expected = jaxonomy.simulate(original, original.create_context(), (0.0, 0.2), options=opts)
    except Exception as exc:
        pytest.skip(f"the original does not simulate: {type(exc).__name__}")
    got = jaxonomy.simulate(copy, copy.create_context(), (0.0, 0.2), options=opts)
    for blk, blk_copy in zip(original.leaf_systems, copy.leaf_systems):
        _assert_same(
            expected.context[blk.system_id].state,
            got.context[blk_copy.system_id].state,
        )
