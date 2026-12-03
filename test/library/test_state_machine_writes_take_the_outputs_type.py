# SPDX-License-Identifier: MIT

"""A chart's action writes a value in its output's type.

An output's type is the one its entry action gives it (``0.0`` by default, a
float). A later action that writes an integer or a boolean there, such as
``heater = 1``, is widened to that type, as Modelica widens an Integer
assigned to a Real; one that would narrow it (a float written to an output
that starts as an integer) is refused, naming the output. A thermostat whose
"on" action writes ``1`` runs as the one that writes ``1.0``, whether it is
built in Python or strictly loaded from its document.
"""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.state_machine_builder import StateMachineBuilder

pytestmark = pytest.mark.minimal

MODES = [("agnostic", None, False), ("discrete", 0.01, False), ("discrete", 0.01, True)]
MODE_IDS = ["agnostic", "discrete", "discrete-jax"]


def thermostat(on, time_mode, dt, accelerate, entry=None):
    """A room heated while the machine says so: T' = -0.2 (T - 10) + 4 h."""
    smb = StateMachineBuilder()
    off, heat = smb.add_state("off"), smb.add_state("heat")
    if entry is not None:
        off.on_entry.append(entry)
    smb.set_initial_state(off)
    smb.add_transition(off, heat, guard="T < 19.0", actions=[f"heater = {on}"])
    smb.add_transition(heat, off, guard="T > 21.0", actions=["heater = 0.0"])
    machine = smb.build(name="thermostat", time_mode=time_mode, dt=dt)

    b = jaxonomy.DiagramBuilder()
    machine = b.add(machine)
    room = b.add(library.Integrator(20.0, name="room"))
    loss = b.add(library.Gain(-0.2, name="loss"))
    ambient = b.add(library.Constant(2.0, name="ambient"))
    heating = b.add(library.Gain(4.0, name="heating"))
    rate = b.add(library.Adder(3, name="rate"))
    b.connect(room.output_ports[0], loss.input_ports[0])
    b.connect(machine.output_ports[0], heating.input_ports[0])
    b.connect(loss.output_ports[0], rate.input_ports[0])
    b.connect(ambient.output_ports[0], rate.input_ports[1])
    b.connect(heating.output_ports[0], rate.input_ports[2])
    b.connect(rate.output_ports[0], room.input_ports[0])
    b.connect(room.output_ports[0], machine.input_ports[0])
    diagram = b.build(name="plant")
    if accelerate:  # the builder makes the Python chart; the document asks for the traced one
        document = _document(diagram)
        node = next(n for n in document["diagram"]["nodes"] if n["name"] == "thermostat")
        node["parameters"]["accelerate_with_jax"] = {"value": "True"}
        diagram = load_model_strict(document).diagram
    return diagram


def _document(diagram):
    return json.loads(json.dumps(convert(diagram)[0].to_dict()))


def run(diagram):
    r = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 20.0),
        options=jaxonomy.SimulatorOptions(max_major_steps=5000),
        recorded_signals={"T": diagram["room"].output_ports[0], "heater": diagram["thermostat"].output_ports[0]},
    )
    return np.asarray(r.time), np.asarray(r.outputs["T"]), np.asarray(r.outputs["heater"])


@pytest.mark.parametrize("time_mode, dt, accelerate", MODES, ids=MODE_IDS)
def test_an_integer_written_to_a_float_output_runs_as_the_float(time_mode, dt, accelerate):
    t1, T1, h1 = run(thermostat("1.0", time_mode, dt, accelerate))
    t2, T2, h2 = run(thermostat("1", time_mode, dt, accelerate))
    assert h2.dtype == h1.dtype == np.float64
    assert np.sum(np.diff(h1) != 0) >= 4          # it switches
    np.testing.assert_array_equal(t2, t1)
    np.testing.assert_array_equal(T2, T1)
    np.testing.assert_array_equal(h2, h1)


def test_a_strictly_loaded_chart_that_writes_an_integer_runs():
    expected = run(thermostat("1.0", "discrete", 0.01, False))
    document = _document(thermostat("1", "discrete", 0.01, False))
    loaded = run(load_model_strict(document).diagram)
    for a, b in zip(loaded, expected):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("time_mode, dt, accelerate", MODES, ids=MODE_IDS)
def test_a_float_written_to_an_integer_output_is_refused_by_name(time_mode, dt, accelerate):
    diagram = thermostat("0.5", time_mode, dt, accelerate, entry="heater = 0")
    with pytest.raises(Exception, match="heater") as info:
        run(diagram)
    assert "int" in str(info.value) and "float" in str(info.value)
