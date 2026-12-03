# SPDX-License-Identifier: MIT

"""A batch names a parameter as the model's document does, or as its block does.

A ``PID``'s document writes its gains ``Kp``, ``Ki``, ``Kd`` and ``N``; the
block holds them as ``kp``, ``ki``, ``kd`` and ``n``. A study of a loaded
model names the document's, so ``simulate_batch`` takes either spelling of
one parameter and runs the same members.
"""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import UnknownParameterError
from jaxonomy.simulation import simulate_batch

pytestmark = pytest.mark.minimal


def loaded_loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PID(kp=0.5, ki=1.0, kd=0.0, n=100.0, name="Speed controller"))
    plant = b.add(lib.TransferFunction([1.0], [0.1, 1.0], name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    document = json.loads(json.dumps(convert(b.build(name="loop"))[0].to_dict()))
    return load_model_strict(document).diagram


def sweep(diagram, batches):
    return simulate_batch(
        diagram, (0.0, 1.0), batches,
        options=jaxonomy.SimulatorOptions(math_backend="jax", max_major_steps=500),
        recorded_signals={"y": diagram["plant"].output_ports[0]},
    )


def test_the_documents_names_and_the_blocks_run_the_same_members():
    loop = loaded_loop()
    kp, ki = np.array([0.5, 1.0, 2.0]), np.array([1.0, 2.0, 4.0])
    by_document = sweep(loop, {"Speed controller.Kp": kp, "Speed controller.Ki": ki})
    by_block = sweep(loop, {"Speed controller.kp": kp, "Speed controller.ki": ki})
    y_document, y_block = np.asarray(by_document.outputs["y"]), np.asarray(by_block.outputs["y"])
    assert y_document.shape[0] == 3
    np.testing.assert_array_equal(y_document, y_block)
    assert not np.allclose(y_document[0], y_document[2])     # the members differ


def test_a_name_neither_spells_is_refused():
    with pytest.raises(UnknownParameterError, match="Speed controller"):
        sweep(loaded_loop(), {"Speed controller.Kq": np.array([1.0, 2.0])})
