# SPDX-License-Identifier: MIT

"""A runtime assurance switch on a box is a model-format kind.

``core.RuntimeAssurance`` places the box form of the block from a document:
its bounds, margin and hysteresis are literals, and it loads through the
strict loader. A barrier function ``h`` is code, so a document that names
one is refused and a block built with one does not export. Loaded, the
block switches to its fallback where the block built in Python does: at the
box's edge less its margin, and back after its hysteresis.
"""

import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library, simulate
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import (
    RuntimeAssuranceExportError,
    convert,
)

pytestmark = pytest.mark.minimal

UPPER, MARGIN, HYSTERESIS = 1.0, 0.1, 0.2


def _guarded_ramp(**ra):
    """x' = command: the primary drives x up at 1/s, the fallback down at 1/s.
    The fallback takes over at x = UPPER - MARGIN and hands back at
    x = UPPER - MARGIN - HYSTERESIS, so x saws between 0.7 and 0.9."""
    b = DiagramBuilder()
    up = b.add(library.Constant(1.0, name="up"))
    down = b.add(library.Constant(-1.0, name="down"))
    guard = b.add(library.RuntimeAssurance(**ra, name="guard"))
    x = b.add(library.Integrator(0.0, name="x"))
    b.connect(up.output_ports[0], guard.input_ports[0])
    b.connect(down.output_ports[0], guard.input_ports[1])
    b.connect(x.output_ports[0], guard.input_ports[2])
    b.connect(guard.output_ports[0], x.input_ports[0])
    return b.build(name="root")


def _box():
    return _guarded_ramp(lower=-10.0, upper=UPPER, margin=MARGIN, hysteresis=HYSTERESIS)


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _run(diagram):
    res = simulate(
        diagram, diagram.create_context(), (0.0, 2.0),
        recorded_signals={
            "x": diagram["x"].output_ports[0],
            "fallback": diagram["guard"].output_ports[1],
        },
    )
    return np.asarray(res.time), np.asarray(res.outputs["x"]), np.asarray(res.outputs["fallback"])


def test_the_box_form_is_a_strict_kind():
    assert "core.RuntimeAssurance" in block_interface.STRICT_KINDS
    document = json.loads(_dumps(_box()))
    kinds = {node["name"]: node["type"] for node in document["diagram"]["nodes"]}
    assert kinds["guard"] == "core.RuntimeAssurance"


@pytest.mark.parametrize("load", [load_model, load_model_strict])
def test_a_loaded_box_switches_where_the_built_one_does(load):
    built = _box()
    text = _dumps(built)
    loaded = load(json.loads(text)).diagram
    t_b, x_b, fb_b = _run(built)
    t_l, x_l, fb_l = _run(loaded)
    np.testing.assert_array_equal(t_l, t_b)
    np.testing.assert_array_equal(x_l, x_b)
    np.testing.assert_array_equal(fb_l, fb_b)
    # The switches: to the fallback where x reaches the box's edge less the
    # margin (0.9), back to the primary where it has fallen by the
    # hysteresis (0.7), and so on.
    on = np.flatnonzero(np.diff(fb_l) != 0) + 1
    assert len(on) >= 4
    np.testing.assert_allclose(x_l[on[:4]], [0.9, 0.7, 0.9, 0.7], atol=1e-9)
    assert np.all(x_l <= UPPER - MARGIN + 1e-9)
    # load -> save is a fixed point
    assert _dumps(loaded) == text


def test_a_document_naming_a_barrier_function_is_refused():
    document = json.loads(_dumps(_box()))
    for node in document["diagram"]["nodes"]:
        if node["name"] == "guard":
            node["parameters"]["h"] = {"value": "lambda x: 1.0 - x", "is_string": True}
    with pytest.raises(StrictLoadError, match=r"\['h'\]"):
        load_model_strict(document)


def test_a_block_with_a_barrier_function_does_not_export():
    with pytest.raises(RuntimeAssuranceExportError, match="barrier function"):
        _dumps(_guarded_ramp(h=lambda x: UPPER - x, margin=MARGIN, hysteresis=HYSTERESIS))
