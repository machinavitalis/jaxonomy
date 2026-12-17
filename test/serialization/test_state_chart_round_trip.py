# SPDX-License-Identifier: MIT
"""A chart-form StateMachine in the model document.

The chart document is written under ``state_machines[id]["chart"]``; both
loaders read it through the chart grammar (no source is run), the document
exports to itself, and the loaded machine runs as the built one. A flat
machine's document has no ``chart`` key and is the bytes it was.
"""

import hashlib
import json

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, SimulatorOptions, StateMachineBuilder, library, simulate
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.error import BlockInitializationError
from jaxonomy.library import StateMachine
from jaxonomy.library.state_chart import ChartError

pytestmark = pytest.mark.minimal

# Every option of the chart form in one document: regions, a nested state with
# history, a junction with a loop, events, typed and internal data, numbered
# active states, several transitions per update.
CHART = {
    "version": 1,
    "inputs": ["u"],
    "decomposition": "parallel",
    "at_start": "enter_and_test",
    "transitions_per_update": 2,
    "junction_visits": 4,
    "data": [
        {"name": "y"},
        {"name": "v", "initial": [0.0, 0.0]},
        {"name": "n", "dtype": "uint8", "overflow": "wrap", "initial": 254},
        {"name": "k", "dtype": "int16", "scope": "local"},
    ],
    "events": [{"name": "go"}, {"name": "done", "scope": "output", "form": "edge"}],
    "states": [
        {"name": "Count"},
        {"name": "Run"},
        {"name": "Up", "parent": "Count", "during": ["n += 1; k = min(k + 1, 3)"]},
        {"name": "Hold", "parent": "Count", "entry": ["send(go)"]},
        {"name": "Idle", "parent": "Run", "exit": ["v[0] = u"]},
        {"name": "Busy", "parent": "Run", "history": True, "entry": ["send(done)"]},
        {"name": "B1", "parent": "Busy"},
        {"name": "B2", "parent": "Busy", "entry": ["y = abs(u) + v[0]"]},
        {"name": "J", "kind": "junction", "parent": "Busy"},
    ],
    "transitions": [
        {"default": True, "parent": "Count", "dest": "Up"},
        {"default": True, "parent": "Run", "dest": "Idle"},
        {"default": True, "parent": "Busy", "dest": "B1"},
        {"source": "Up", "dest": "Hold", "guard": "k >= 3"},
        {"source": "Hold", "dest": "Up", "guard": "u < 0", "actions": ["k = 0"]},
        {"source": "Idle", "dest": "Busy", "trigger": "go"},
        {"source": "Busy", "dest": "Idle", "guard": "u < 0"},
        {"source": "B1", "dest": "J", "guard": "u > 0.5", "condition_actions": ["v[1] = 0"]},
        {"source": "J", "dest": "J", "guard": "v[1] < 2", "condition_actions": ["v[1] += 1"]},
        {"source": "J", "dest": "B2"},
    ],
    "active_state_outputs": [
        {"name": "run", "of": "Run", "numbers": {"Idle": 0, "Busy": 5}, "inactive": -1}
    ],
}


def _diagram(chart=CHART, dt=0.1):
    builder = DiagramBuilder()
    src = builder.add(library.Sine(amplitude=1.0, frequency=3.0, name="src"))
    blk = builder.add(StateMachine.from_chart(chart, dt=dt, name="sm"))
    builder.connect(src.output_ports[0], blk.input_ports[0])
    return builder.build(name="d_chart")


def _document(diagram) -> dict:
    model, _ = convert(diagram)
    return json.loads(json.dumps(model.to_dict()))


def _outputs(diagram):
    blk = diagram["sm"]
    r = simulate(
        diagram, diagram.create_context(), (0.0, 3.0),
        options=SimulatorOptions(max_major_step_length=0.1),
        recorded_signals={p.name: p for p in blk.output_ports},
    )
    return {k: np.asarray(v) for k, v in r.outputs.items()}


def test_a_chart_round_trips_through_both_loaders():
    diagram = _diagram()
    document = _document(diagram)
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "sm")
    assert node["type"] == "core.StateMachine"
    assert node["time_mode"] == "discrete"
    assert [p["name"] for p in node["inputs"]] == ["u"]
    assert [p["name"] for p in node["outputs"]] == ["y", "v", "n", "done", "run"]
    machine = document["state_machines"][node["state_machine_diagram_id"]]
    assert machine["chart"] == CHART
    assert machine["nodes"] == [] and machine["links"] == []

    expected = _outputs(diagram)
    assert len(np.unique(expected["y"])) > 2 and expected["done"].any()
    assert set(expected["run"].tolist()) == {0, 5}
    for loader in (load_model, load_model_strict):
        loaded = loader(json.loads(json.dumps(document))).diagram
        assert json.dumps(_document(loaded)) == json.dumps(document)
        got = _outputs(loaded)
        assert got.keys() == expected.keys()
        for name in expected:
            assert np.array_equal(got[name], expected[name]), name


# The later options in one document: a broadcast event and an action on it,
# two loops at one junction with a flag for their bound, time in a state, an
# inner transition to the holder, engine-chosen numbers.
LATER = {
    "version": 1,
    "inputs": ["u"],
    "decomposition": "parallel",
    "junction_visits": 12,
    "broadcast_depth": 3,
    "bound_output": "held",
    "data": [
        {"name": "y"},
        {"name": "i", "dtype": "int32", "scope": "local"},
        {"name": "k", "dtype": "int32", "scope": "local"},
        {"name": "s", "dtype": "int32"},
        {"name": "c", "dtype": "int32"},
        {"name": "t", "dtype": "int32", "scope": "local"},
    ],
    "events": [{"name": "tock", "broadcast": True}],
    "states": [
        {"name": "Clock"},
        {"name": "Work", "on": [{"event": "tock", "actions": ["c = c + 1"]}]},
        {"name": "Tick", "parent": "Clock", "during": ["t += 1"]},
        {"name": "Rest", "parent": "Work"},
        {"name": "Sum", "parent": "Work", "entry": ["y = s + seconds_in(Work)"]},
        {"name": "J", "kind": "junction", "parent": "Work"},
    ],
    "transitions": [
        {"default": True, "parent": "Clock", "dest": "Tick"},
        {"default": True, "parent": "Work", "dest": "Rest"},
        {"source": "Tick", "dest": "Tick", "inner": True, "guard": "t >= 4",
         "condition_actions": ["t = 0; send(tock)"]},
        {"source": "Rest", "dest": "J", "trigger": "tock",
         "condition_actions": ["i = 0; k = 0; s = 0"]},
        {"source": "J", "dest": "J", "guard": "i < 3", "condition_actions": ["s += 1; i += 1"]},
        {"source": "J", "dest": "J", "guard": "k < 2 and u > 0",
         "condition_actions": ["s += 10; k += 1"]},
        {"source": "J", "dest": "Sum"},
        {"source": "Sum", "dest": "Work", "inner": True, "guard": "updates_in(Sum) >= 2"},
    ],
    "active_state_outputs": [{"name": "phase", "of": "Work"}],
}


def test_a_chart_with_the_later_options_round_trips_through_both_loaders():
    diagram = _diagram(LATER)
    document = _document(diagram)
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "sm")
    assert [p["name"] for p in node["outputs"]] == ["y", "s", "c", "phase", "held"]
    (machine,) = document["state_machines"].values()
    assert machine["chart"] == LATER

    expected = _outputs(diagram)
    assert set(expected["s"].tolist()) == {0, 3, 23}
    assert set(expected["phase"].tolist()) == {1, 2}
    # the clock sends tock every fourth update (seven times in 3 s); the
    # first, at t = 0.4 with u > 0, sums 3 + 20 and enters Sum 0.4 s into Work
    assert expected["c"][-1] == 7 and not expected["held"].any()
    assert expected["y"][4] == pytest.approx(23.4)
    for loader in (load_model, load_model_strict):
        loaded = loader(json.loads(json.dumps(document))).diagram
        assert json.dumps(_document(loaded)) == json.dumps(document)
        got = _outputs(loaded)
        for name in expected:
            assert np.array_equal(got[name], expected[name]), name


@pytest.mark.parametrize("wake", ["guard", "step"])
def test_a_chart_without_a_period_round_trips(wake):
    chart = {
        "version": 1,
        "inputs": ["u"],
        "wake": wake,
        "data": [{"name": "y"}],
        "states": [{"name": "a"}, {"name": "b"}],
        "transitions": [
            {"default": True, "dest": "a"},
            {"source": "a", "dest": "b", "guard": "u > 0.5", "actions": ["y = 1"]},
            {"source": "b", "dest": "a", "guard": "u < -0.5", "actions": ["y = 0"]},
        ],
    }
    diagram = _diagram(chart, dt=None)
    document = _document(diagram)
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "sm")
    assert node["time_mode"] == "agnostic" and "dt" not in node["parameters"]
    loaded = load_model_strict(json.loads(json.dumps(document))).diagram
    assert json.dumps(_document(loaded)) == json.dumps(document)
    expected, got = _outputs(diagram), _outputs(loaded)
    assert set(expected["y"].tolist()) == {0.0, 1.0}
    assert np.array_equal(got["y"], expected["y"])


def test_the_strict_loader_names_what_a_chart_cannot_hold():
    document = _document(_diagram())
    (machine,) = document["state_machines"].values()
    machine["chart"]["states"][2]["during"] = ["n = __import__('os').getpid()"]
    with pytest.raises(StrictLoadError) as info:
        load_model_strict(document)
    assert "state 'Up', during action" in str(info.value)
    assert "(core.StateMachine)" in str(info.value)
    with pytest.raises(BlockInitializationError) as info:
        load_model(document)
    assert isinstance(info.value.__cause__, ChartError)
    assert "state 'Up', during action" in str(info.value.__cause__)


def test_a_node_whose_ports_are_not_the_charts_is_refused():
    document = _document(_diagram())
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "sm")
    node["outputs"] = node["outputs"][:2]
    with pytest.raises(BlockInitializationError) as info:
        load_model(document)
    assert "the node's ports" in str(info.value.__cause__)
    with pytest.raises(StrictLoadError, match="the node's ports"):
        load_model_strict(document)


def _flat(time_mode, dt):
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard="x > 0.5", actions=["y = 1.0"])
    smb.add_transition(b, a, guard="x < -0.5", actions=["y = 0.0"])
    builder = DiagramBuilder()
    src = builder.add(library.Sine(amplitude=1.0, frequency=4.0, name="src"))
    blk = builder.add(smb.build(name="sm", time_mode=time_mode, dt=dt))
    builder.connect(src.output_ports[0], blk.input_ports[0])
    return builder.build(name="d_sm")


@pytest.mark.parametrize(
    "time_mode, dt, digest",
    [
        ("agnostic", None, "fe1263f741302ed1474980e65ea0d5a60fe23abc72df841f1e5396889b8b553c"),
        ("discrete", 0.05, "460482f5769416151214bdd4ad51becc3bd6a16e231aef8942176033ec0c1001"),
    ],
)
def test_a_flat_machines_document_is_the_bytes_it_was(time_mode, dt, digest):
    """The digests were taken before the chart form existed."""
    model, _ = convert(_flat(time_mode, dt))
    document = json.loads(model.to_json())
    (machine,) = document["state_machines"].values()
    assert "chart" not in machine
    text = json.dumps(document, sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == digest
