# SPDX-License-Identifier: MIT

import json

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.framework.state_machine_builder import StateMachineBuilder
from jaxonomy.library import Clock, Gain

pytestmark = pytest.mark.minimal


def test_basic_two_state_machine():
    smb = StateMachineBuilder()
    off = smb.add_state("off")
    on = smb.add_state("on")
    smb.set_initial_state(off)
    smb.add_transition(off, on, guard="u > 0.5")
    smb.add_transition(on, off, guard="u < 0.5")
    sm = smb.build(name="switch")
    assert len(sm.input_ports) >= 1
    assert len(sm.output_ports) >= 1


def test_state_machine_in_diagram():
    smb = StateMachineBuilder()
    idle = smb.add_state("idle")
    active = smb.add_state("active")
    smb.set_initial_state(idle)
    smb.add_transition(idle, active, guard="t > 1.0")
    sm = smb.build(name="timer_sm")

    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(Clock(name="clock"))
    state_machine = builder.add(sm)
    builder.connect(clock.output_ports[0], state_machine.input_ports[0])
    diagram = builder.build(name="sm_root")

    ctx = diagram.create_context()
    results = jaxonomy.simulate(
        diagram,
        ctx,
        (0.0, 3.0),
        options=jaxonomy.SimulatorOptions(
            math_backend="jax",
            max_major_steps=300,
        ),
        recorded_signals={"state": state_machine.output_ports[0]},
    )

    t = results.time
    state = results.outputs["state"]
    assert int(jnp.max(state[t < 1.0])) == 0
    assert int(jnp.min(state[t > 1.5])) == 1


def test_no_initial_state_raises():
    smb = StateMachineBuilder()
    smb.add_state("only")
    with pytest.raises(ValueError, match="initial_state"):
        smb.build()


def test_guard_variable_extraction():
    smb = StateMachineBuilder()
    s1 = smb.add_state("s1")
    s2 = smb.add_state("s2")
    smb.set_initial_state(s1)
    smb.add_transition(s1, s2, guard="temperature > T_max and velocity < 0")
    names = smb._extract_guard_variables()
    assert "temperature" in names
    assert "T_max" in names
    assert "velocity" in names


def test_non_string_guard_raises_type_error():
    """Passing a callable/lambda as guard raises TypeError with helpful message."""
    smb = StateMachineBuilder()
    s1 = smb.add_state("s1")
    s2 = smb.add_state("s2")
    smb.set_initial_state(s1)
    with pytest.raises(TypeError, match="expression string"):
        smb.add_transition(s1, s2, guard=lambda u: u > 0.5)


def test_state_not_in_builder_raises():
    """add_transition with a foreign state raises ValueError."""
    smb = StateMachineBuilder()
    s1 = smb.add_state("s1")
    smb.set_initial_state(s1)
    from jaxonomy.framework.state_machine_builder import State
    foreign = State(name="foreign")
    with pytest.raises(ValueError, match="source and dest"):
        smb.add_transition(s1, foreign, guard="u > 0")


def test_on_entry_on_exit_actions_fire():
    """on_exit(source) fires before on_entry(dest) when transition fires."""
    smb = StateMachineBuilder()
    idle = smb.add_state("idle")
    idle.on_entry = ["mode = 0.0"]
    active = smb.add_state("active")
    active.on_entry = ["mode = 1.0"]
    active.on_exit = ["mode = -1.0"]
    smb.set_initial_state(idle)
    smb.add_transition(idle, active, guard="u > 0.5")
    smb.add_transition(active, idle, guard="u < 0.5")
    sm = smb.build(name="entry_exit_sm")

    # mode is assigned in entry/exit actions → must be an output
    assert any(p.name == "mode" for p in sm.output_ports)


def test_on_entry_initial_state_in_entry_actions():
    """The initial state's on_entry list is included in the compiled entry_point actions."""
    smb = StateMachineBuilder()
    idle = smb.add_state("idle")
    idle.on_entry = ["mode = 0.0", "counter = 10.0"]
    active = smb.add_state("active")
    active.on_entry = ["mode = 1.0", "counter = 0.0"]
    smb.set_initial_state(idle)
    smb.add_transition(idle, active, guard="u > 100.0")
    smb.add_transition(active, idle, guard="u < 0.0")

    # _entry_actions() must include the initial state's on_entry statements
    _, output_names = smb._collect_io_names()
    entry = smb._entry_actions(output_names)
    assert "mode = 0.0" in entry
    assert "counter = 10.0" in entry

    # Verify the machine builds without error
    sm = smb.build(name="init_entry_sm")
    assert any(p.name == "mode" for p in sm.output_ports)
    assert any(p.name == "counter" for p in sm.output_ports)


# --- names a guard or action uses besides the chart's own ports -----------

# (time_mode, dt, accelerate_with_jax); the builder has no accelerate_with_jax
# flag, so the accelerated runs go through an exported document
_RUN_MODES = [
    ("agnostic", None, False),
    ("discrete", 0.1, False),
    ("agnostic", None, True),
    ("discrete", 0.1, True),
]
_RUN_MODE_IDS = ["agnostic", "discrete", "agnostic-jax", "discrete-jax"]


def _run_with_falling_input(chart, accelerate):
    """Simulate ``chart`` (named "chart") with its input x = -t over [0, 1]."""
    builder = jaxonomy.DiagramBuilder()
    builder.add(chart)
    clock = builder.add(Clock(name="clock"))
    negate = builder.add(Gain(-1.0, name="negate"))
    builder.connect(clock.output_ports[0], negate.input_ports[0])
    builder.connect(negate.output_ports[0], chart.input_ports[0])
    diagram = builder.build(name="root")
    if accelerate:
        model, _ = convert(diagram)
        document = json.loads(json.dumps(model.to_dict()))
        node = next(n for n in document["diagram"]["nodes"] if n["name"] == "chart")
        node["parameters"]["accelerate_with_jax"] = {"value": "True"}
        diagram = load_model(document).diagram
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1.0),
        options=jaxonomy.SimulatorOptions(max_major_steps=300),
        recorded_signals={"y": diagram["chart"].output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["y"])


_GUARDS_TRUE_PAST_HALF = {
    "modules": "jnp.abs(x) + np.abs(x) + npa.abs(x) > 1.5",
    # 3|x| - round(x): crosses 2.5 where x crosses -0.5
    "builtins": "max(x, -x) + min(-x, 2.0) + abs(x) - round(x) + pow(x, 2) - x * x > 2.5",
}


@pytest.mark.parametrize("guard", list(_GUARDS_TRUE_PAST_HALF.values()),
                         ids=list(_GUARDS_TRUE_PAST_HALF))
@pytest.mark.parametrize("time_mode, dt, accelerate", _RUN_MODES, ids=_RUN_MODE_IDS)
def test_guard_may_use_jnp_np_npa_and_math_builtins_at_run(
    guard, time_mode, dt, accelerate
):
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    a.on_entry = ["y = 0.0"]
    b.on_entry = ["y = 1.0"]
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard=guard)
    chart = smb.build(name="chart", time_mode=time_mode, dt=dt)
    assert [p.name for p in chart.input_ports] == ["x"]

    t, y = _run_with_falling_input(chart, accelerate)
    assert np.all(y[t < 0.45] == 0.0)
    assert np.all(y[t > 0.65] == 1.0)


@pytest.mark.parametrize("time_mode, dt, accelerate", _RUN_MODES, ids=_RUN_MODE_IDS)
def test_actions_and_entry_actions_may_use_the_same_names_at_run(
    time_mode, dt, accelerate
):
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    # the initial entry action runs before the input has a value
    a.on_entry = [
        "y = jnp.abs(-0.0) + np.abs(0.0) + npa.abs(0.0) + max(0.0, -1.0)"
        " + min(0.0, 1.0) + abs(0.0) + pow(0.0, 2) + round(0.4)"
    ]
    smb.set_initial_state(a)
    # |x| + |x| - 2|x| + |x| - |x| + 1 == 1 exactly
    smb.add_transition(
        a,
        b,
        guard="x < -0.5",
        actions=[
            "y = max(x, -x) + min(np.abs(x), 10.0) - 2.0 * npa.abs(x)"
            " + jnp.abs(x) - abs(x) + pow(round(1.4), 2)"
        ],
    )
    chart = smb.build(name="chart", time_mode=time_mode, dt=dt)
    assert [p.name for p in chart.input_ports] == ["x"]
    assert chart.output_ports[0].name == "y"

    t, y = _run_with_falling_input(chart, accelerate)
    assert np.all(y[t < 0.45] == 0.0)
    assert np.all(y[t > 0.65] == 1.0)


def test_builtin_in_guard_is_not_an_input():
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    a.on_entry = ["mode = 0.0"]
    b.on_entry = ["mode = 1.0"]
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard="abs(x) > 0.5")
    smb.add_transition(
        b, a, guard="max(x, 0.0) + min(x, 0.0) + round(x) + pow(x, 2) < jnp.abs(u)",
        actions=["mode = np.abs(npa.abs(x))"],
    )
    chart = smb.build(name="chart", time_mode="discrete", dt=0.1)
    assert [p.name for p in chart.input_ports] == ["u", "x"]
    # the named output, then the active state's index
    assert [p.name for p in chart.output_ports] == ["mode", "out_1"]


def test_a_signal_named_like_a_builtin_stays_an_input():
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard="level > max", actions=["round = 1.0"])
    chart = smb.build(name="chart", time_mode="discrete", dt=0.1)
    assert [p.name for p in chart.input_ports] == ["level", "max"]
    # the named output, then the active state's index
    assert [p.name for p in chart.output_ports] == ["round", "out_1"]
    transition = chart._sm.states[0].transitions[0]
    guard = chart._sm.registry.guards[transition.guard_id]
    assert guard(level=2.0, max=1.0, round=0.0)
    assert not guard(level=0.5, max=1.0, round=0.0)


@pytest.mark.parametrize(
    "guard, actions, entry, where, name",
    [
        ("len(x) > 0.5", [], [], "transition 'a' -> 'b', guard", "len"),
        ("jnp.absolute_value(x) > 0.5", [], [], "transition 'a' -> 'b', guard",
         "jnp.absolute_value"),
        ("x > 0.5", ["y = sqrt(x)"], [], "transition 'a' -> 'b', action", "sqrt"),
        ("x > 0.5", [], ["y = int(1.0)"], "state 'b', entry action", "int"),
        # a port is a value, not a function
        ("x(1.0) > 0.5", [], [], "transition 'a' -> 'b', guard", "x"),
        ("max(x, 1.0) > max", [], [], "transition 'a' -> 'b', guard", "max"),
    ],
    ids=["unknown-function", "unknown-attribute", "action", "entry-action",
         "called-input", "function-and-input"],
)
def test_a_name_a_guard_cannot_resolve_fails_at_build(
    guard, actions, entry, where, name
):
    smb = StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    a.on_entry = ["y = 0.0"]
    b.on_entry = list(entry)
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard=guard, actions=actions)
    with pytest.raises(ValueError) as info:
        smb.build(name="chart")
    message = str(info.value)
    assert where in message, message
    assert repr(name) in message, message
