# SPDX-License-Identifier: MIT

"""A subsystem of a built or loaded model linearises and simulates on its
own, through ``Diagram.subsystem``, without a private rebuild."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

K, TAU = 2.0, 0.5


def model():
    """A step into ``plant`` (a first-order lag ``K / (tau s + 1)`` built
    from blocks, nested one level), its output recorded."""
    p = jaxonomy.DiagramBuilder()
    gain = p.add(lib.Gain(K / TAU, name="gain"))
    sub = p.add(lib.Adder(2, operators="+-", name="sum"))
    x = p.add(lib.Integrator(0.0, name="x"))
    leak = p.add(lib.Gain(1.0 / TAU, name="leak"))
    p.connect(gain.output_ports[0], sub.input_ports[0])
    p.connect(leak.output_ports[0], sub.input_ports[1])
    p.connect(sub.output_ports[0], x.input_ports[0])
    p.connect(x.output_ports[0], leak.input_ports[0])
    p.export_input(gain.input_ports[0], "u")
    p.export_output(x.output_ports[0], "y")
    plant = p.build(name="plant")
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Step(0.0, 1.0, 0.0, name="u"))
    b.add(plant)
    b.connect(src.output_ports[0], plant.input_ports[0])
    return b.build(name="root")


def check(root):
    plant = root.subsystem("plant")
    assert plant.parent is None and plant.leaf_systems
    plant.input_ports[0].fix_value(jnp.array(1.0))
    ctx = plant.create_context()
    lin = jaxonomy.linearize(plant, ctx)
    np.testing.assert_allclose(np.asarray(lin.A), [[-1.0 / TAU]])
    np.testing.assert_allclose(np.asarray(lin.C) @ np.asarray(lin.B), [[K / TAU]])
    res = jaxonomy.simulate(plant, ctx, (0.0, 3.0), recorded_signals={"y": plant.output_ports[0]})
    y = float(np.asarray(res.outputs["y"])[-1])
    assert y == pytest.approx(K * (1.0 - np.exp(-3.0 / TAU)), rel=1e-4)
    # the model it came from is unchanged and still runs
    whole = jaxonomy.simulate(root, root.create_context(), (0.0, 3.0))
    assert whole.context is not None


def test_a_subsystem_of_a_built_model_runs_on_its_own():
    check(model())


def test_a_subsystem_of_a_loaded_model_runs_on_its_own():
    from jaxonomy.dashboard.serialization.from_model_json import load_model
    from jaxonomy.dashboard.serialization.to_model_json import convert

    loaded = load_model(json.loads(json.dumps(convert(model())[0].to_dict()))).diagram
    check(loaded)


def test_a_path_that_is_not_a_subsystem_is_refused():
    root = model()
    with pytest.raises(KeyError, match="'nope' is not one of"):
        root.subsystem("nope")
    with pytest.raises(TypeError, match="is a block, not a subsystem"):
        root.subsystem("plant.gain")
