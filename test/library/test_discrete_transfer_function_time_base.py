# SPDX-License-Identifier: MIT
"""A discrete transfer function whose sample time arrives as an array runs.

The model loader passes a block's ``dt`` as a 0-d array. The simulator
describes the timed events before the first step, which builds the block's
python-control ``ss``, and python-control refuses an array time base; every run
of such a model failed before its first step.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal

pytest.importorskip("control")

NUM, DEN = [0.0, 0.0048, -0.0047], [1.0, -1.9048, 0.9048]


def _filter_run(dt):
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Constant(1.0, name="u"))
    tf = b.add(library.TransferFunctionDiscrete(dt=dt, num=NUM, den=DEN, name="tf"))
    b.connect(u.output_ports[0], tf.input_ports[0])
    diagram = b.build(name="root")
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.1),
        recorded_signals={"y": tf.output_ports[0]},
    )
    return diagram, np.asarray(res.outputs["y"])


def test_discrete_transfer_function_runs_with_an_array_sample_time():
    _, from_array = _filter_run(jnp.array(0.002))
    _, from_float = _filter_run(0.002)
    np.testing.assert_array_equal(from_array, from_float)
    assert np.isfinite(from_array).all() and np.any(from_array != 0.0)


def test_discrete_transfer_function_loaded_from_a_document_runs():
    diagram, expected = _filter_run(0.002)
    model, _ = convert(diagram)
    loaded = load_model_strict(json.loads(json.dumps(model.to_dict()))).diagram
    res = jaxonomy.simulate(
        loaded, loaded.create_context(), (0.0, 0.1),
        recorded_signals={"y": loaded["tf"].output_ports[0]},
    )
    np.testing.assert_array_equal(np.asarray(res.outputs["y"]), expected)
    assert isinstance(loaded["tf"].dt, float)
