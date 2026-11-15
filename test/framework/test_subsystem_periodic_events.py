# SPDX-License-Identifier: MIT

"""A subsystem of a loaded model, taken with ``Diagram.subsystem``, has its
periodic events read as a top-level diagram's are.

A lowering step (code generation for a sampled controller) reads the
controller's periodic events; a diagram nested in another refuses them, so
the controller must be taken out of the loaded model first.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert

DT_PID, DT_HOLD = 0.01, 0.005


def _controller(name="controller"):
    c = jaxonomy.DiagramBuilder()
    err = c.add(lib.Adder(2, operators="+-", name="err"))
    pid = c.add(lib.PIDDiscrete(DT_PID, kp=2.0, ki=0.5, kd=0.0, name="pid"))
    hold = c.add(lib.ZeroOrderHold(DT_HOLD, name="hold"))
    c.connect(err.output_ports[0], pid.input_ports[0])
    c.connect(pid.output_ports[0], hold.input_ports[0])
    c.export_input(err.input_ports[0], "r")
    c.export_input(err.input_ports[1], "y")
    c.export_output(hold.output_ports[0], "u")
    return c.build(name=name)


def _model():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Step(0.0, 1.0, 0.0, name="ref"))
    ctrl = b.add(_controller())
    plant = b.add(lib.Integrator(0.0, name="plant"))
    b.connect(ref.output_ports[0], ctrl.input_ports[0])
    b.connect(plant.output_ports[0], ctrl.input_ports[1])
    b.connect(ctrl.output_ports[0], plant.input_ports[0])
    return b.build(name="loop")


def _timing(system):
    for port in system.input_ports:
        port.fix_value(jnp.array(0.0))
    system.create_context()
    return sorted((e.name, float(e.event_data.period), float(e.event_data.offset)) for e in system.periodic_events.events)


@pytest.mark.parametrize("loader", [load_model, load_model_strict], ids=["load_model", "load_model_strict"])
def test_a_subsystem_of_a_loaded_model_has_its_periodic_events(loader):
    loaded = loader(json.loads(json.dumps(convert(_model())[0].to_dict()))).diagram
    nested = next(n for n in loaded.nodes if n.name == "controller")
    loaded.create_context()
    with pytest.raises(AssertionError, match="top-level Diagram"):
        nested.periodic_events  # noqa: B018 - nested in the loaded model

    controller = loaded.subsystem("controller")

    assert controller.parent is None
    events = _timing(controller)
    assert events == _timing(_controller())
    assert {period for _, period, _ in events} == {DT_HOLD, DT_PID}
    # The detached controller runs alone on its own sample times.
    ctx = controller.create_context()
    res = jaxonomy.simulate(controller, ctx, (0.0, 0.05), recorded_signals={"u": controller.output_ports[0]})
    assert np.all(np.isfinite(np.asarray(res.outputs["u"])))
