# SPDX-License-Identifier: MIT
"""`load_model_strict` loads a state machine whose guards and actions fit the
literal-only grammar, and refuses the rest naming the state, the transition
and the text.

- a thermostat machine loads strictly, simulates to the same trajectory as
  the permissive load (bit for bit) and switches as often as its closed form
  says, in both time modes;
- each form the grammar accepts evaluates the way Python does, positionally
  and by name, with the plain and the trace-safe boolean operators;
- calls, attributes, names the machine does not declare, assignment to an
  input, augmented assignment, chains, ``**`` and the like are refused, and
  a refused document runs nothing;
- the exported document survives load -> save byte for byte, and the strict
  load never calls ``eval`` or ``exec``.
"""

from __future__ import annotations

import builtins
import copy
import json
import math
import os
import sys

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, StateMachineBuilder, library
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization import strict_state_machine as strict
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.strict_state_machine import (
    MAX_DEPTH,
    MAX_SOURCE_LENGTH,
    StateMachineGrammarError,
    compile_action,
    compile_guard,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation.canonical import canonical_dumps

pytestmark = pytest.mark.minimal

_PACKAGE = os.path.dirname(os.path.abspath(strict.__file__))

# --- the thermostat -------------------------------------------------------

_T_AMB, _K, _Q, _T0 = 10.0, 0.2, 4.0, 20.0
_LOW, _HIGH = 19.0, 21.0
_T_FINAL = 30.0


def _thermostat(time_mode="agnostic", dt=None, low=None, high=None):
    """A room heated by ``_Q`` while the machine says so: T' = -k (T - T_amb) + q h."""
    low = f"T < {_LOW}" if low is None else low
    high = f"T > {_HIGH}" if high is None else high
    smb = StateMachineBuilder()
    off = smb.add_state("off")
    heat = smb.add_state("heat")
    smb.set_initial_state(off)
    smb.add_transition(off, heat, guard=low, actions=["heater = 1.0"])
    smb.add_transition(heat, off, guard=high, actions=["heater = 0.0"])
    machine = smb.build(name="thermostat", time_mode=time_mode, dt=dt)

    builder = DiagramBuilder()
    machine = builder.add(machine)
    ambient = builder.add(library.Constant(_T_AMB, name="ambient"))
    error = builder.add(library.Adder(2, operators="+-", name="error"))
    gain = builder.add(library.Gain(_K, name="gain"))
    heating = builder.add(library.Gain(_Q, name="heating"))
    rate = builder.add(library.Adder(2, operators="++", name="rate"))
    room = builder.add(library.Integrator(_T0, name="room"))
    builder.connect(ambient.output_ports[0], error.input_ports[0])
    builder.connect(room.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], gain.input_ports[0])
    builder.connect(gain.output_ports[0], rate.input_ports[0])
    builder.connect(machine.output_ports[0], heating.input_ports[0])
    builder.connect(heating.output_ports[0], rate.input_ports[1])
    builder.connect(rate.output_ports[0], room.input_ports[0])
    builder.connect(room.output_ports[0], machine.input_ports[0])
    return builder.build(name="plant")


def _document(diagram):
    model, _ = convert(diagram)
    return json.loads(json.dumps(model.to_dict()))


_MODES = [
    ("agnostic", None, False),
    ("discrete", 0.01, False),
    ("discrete", 0.01, True),
]
_MODE_IDS = ["agnostic", "discrete", "discrete-jax"]


def _machine_document(time_mode, dt, accelerate, **guards):
    document = _document(_thermostat(time_mode, dt, **guards))
    if accelerate:
        node = next(n for n in document["diagram"]["nodes"] if n["name"] == "thermostat")
        node["parameters"]["accelerate_with_jax"] = {"value": "True"}
    return document


def _simulate(diagram):
    options = jaxonomy.SimulatorOptions(max_major_steps=5000)
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, _T_FINAL),
        options=options,
        recorded_signals={
            "T": diagram["room"].output_ports[0],
            "heater": diagram["thermostat"].output_ports[0],
        },
    )
    return (
        np.asarray(results.time),
        np.asarray(results.outputs["T"]),
        np.asarray(results.outputs["heater"]),
    )


def _closed_form_switches():
    """Switch times of the thermostat, from the two exponentials it follows."""
    first = math.log((_T0 - _T_AMB) / (_LOW - _T_AMB)) / _K
    heat = math.log((_T_AMB + _Q / _K - _LOW) / (_T_AMB + _Q / _K - _HIGH)) / _K
    cool = math.log((_HIGH - _T_AMB) / (_LOW - _T_AMB)) / _K
    times, now = [first], first
    while True:
        now += heat if len(times) % 2 else cool
        # an odd number of switches so far means the heater is on
        if now > _T_FINAL:
            return times
        times.append(now)


def _switch_times(time, heater):
    changed = np.nonzero(np.diff(heater) != 0)[0] + 1
    return time[changed]


@pytest.mark.parametrize("time_mode, dt, accelerate", _MODES, ids=_MODE_IDS)
def test_thermostat_loads_strictly_and_matches_the_permissive_load(
    time_mode, dt, accelerate
):
    document = _machine_document(time_mode, dt, accelerate)
    assert document["state_machines"]
    strict_diagram = load_model_strict(copy.deepcopy(document)).diagram
    permissive_diagram = load_model(copy.deepcopy(document)).diagram

    t_s, T_s, h_s = _simulate(strict_diagram)
    t_p, T_p, h_p = _simulate(permissive_diagram)
    assert np.array_equal(t_s, t_p)
    assert np.array_equal(T_s, T_p)
    assert np.array_equal(h_s, h_p)

    expected = _closed_form_switches()
    switches = _switch_times(t_s, h_s)
    if time_mode == "agnostic":
        # each switch happens where the guard crosses, within event location
        assert len(switches) == len(expected)
        assert np.allclose(switches, expected, atol=1e-3)
    else:
        # a sampled machine acts up to one period late, and the delays add up
        assert abs(len(switches) - len(expected)) <= 2
        assert np.allclose(switches[:3], expected[:3], atol=4 * dt)


@pytest.mark.parametrize("time_mode, dt, accelerate", _MODES, ids=_MODE_IDS)
def test_compound_guards_match_the_permissive_load(time_mode, dt, accelerate):
    # `and`, `or` and `not` take the trace-safe path when the machine runs
    # traced (agnostic, or accelerated with JAX) and the short-circuit one in
    # plain discrete mode
    low = f"T < {_LOW} and not T > {_HIGH + 40.0}"
    high = f"T > {_HIGH} or (T < 0.0 and not T < -1.0)"
    document = _machine_document(time_mode, dt, accelerate, low=low, high=high)
    strict_diagram = load_model_strict(copy.deepcopy(document)).diagram
    permissive_diagram = load_model(copy.deepcopy(document)).diagram
    strict_run = _simulate(strict_diagram)
    permissive_run = _simulate(permissive_diagram)
    for a, b in zip(strict_run, permissive_run):
        assert np.array_equal(a, b)
    assert len(_switch_times(strict_run[0], strict_run[2])) > 10


@pytest.mark.parametrize("time_mode, dt", [("agnostic", None), ("discrete", 0.01)])
def test_the_exported_document_survives_a_strict_load_byte_for_byte(time_mode, dt):
    document = _document(_thermostat(time_mode, dt))
    loaded = load_model_strict(copy.deepcopy(document)).diagram
    again = _document(loaded)
    assert canonical_dumps(again) == canonical_dumps(document)
    assert json.dumps(again, sort_keys=True) == json.dumps(document, sort_keys=True)
    # and a second pass is stable too
    twice = _document(load_model_strict(copy.deepcopy(again)).diagram)
    assert canonical_dumps(twice) == canonical_dumps(document)


def _guard_eval_and_exec(monkeypatch):
    """Refuse eval and exec called from this package while a document loads."""

    def guarded(real):
        def call(*args, **kwargs):
            caller = os.path.dirname(os.path.abspath(sys._getframe(1).f_code.co_filename))
            if caller == _PACKAGE:
                raise AssertionError(f"{real.__name__} called from {caller}")
            return real(*args, **kwargs)

        return call

    monkeypatch.setattr(builtins, "eval", guarded(builtins.eval))
    monkeypatch.setattr(builtins, "exec", guarded(builtins.exec))


def test_a_strict_load_never_calls_eval_or_exec(monkeypatch):
    documents = [_document(_thermostat()), _document(_thermostat("discrete", 0.05))]
    _guard_eval_and_exec(monkeypatch)
    for document in documents:
        load_model_strict(copy.deepcopy(document))
    # the guard does fire on the permissive path
    with pytest.raises(Exception, match="eval called from|exec called from"):
        load_model(copy.deepcopy(documents[0]))


def test_state_machine_is_a_strict_kind():
    assert "core.StateMachine" in block_interface.STRICT_KINDS
    assert "core.StateMachine" not in block_interface.STRICT_EXCLUDED


# --- the grammar: accepted forms agree with Python ------------------------

_NAMES = ["x", "y", "flag"]
_INPUTS, _OUTPUTS = ["x", "y"], ["flag"]  # flag is an output, so it can be assigned
_GUARDS = [
    ("x > 0.5", {"x": 0.7, "y": 0.0, "flag": True}),
    ("x > 0.5", {"x": 0.3, "y": 0.0, "flag": True}),
    ("x <= y", {"x": 1.0, "y": 1.0, "flag": False}),
    ("x >= y", {"x": 0.0, "y": 1.0, "flag": False}),
    ("x == 1", {"x": 1.0, "y": 0.0, "flag": False}),
    ("x != y", {"x": 1.0, "y": 1.0, "flag": False}),
    ("not x > 1", {"x": 0.0, "y": 0.0, "flag": False}),
    ("x > 1 and y < 2", {"x": 2.0, "y": 1.0, "flag": False}),
    ("x > 1 and y < 2", {"x": 2.0, "y": 3.0, "flag": False}),
    ("x > 1 or y < 2 and x < 0", {"x": 0.0, "y": 1.0, "flag": False}),
    ("x > 1 or y < 2 and x < 0", {"x": 0.0, "y": 3.0, "flag": False}),
    ("(x + 1) * 2 > y / 4", {"x": -0.9, "y": 8.0, "flag": False}),
    ("-x < +y", {"x": 1.0, "y": 2.0, "flag": False}),
    ("x - y - 1 < 0.0", {"x": 1.0, "y": 0.5, "flag": False}),
    ("1e-3 < x", {"x": 0.5, "y": 0.0, "flag": False}),
    ("True", {"x": 0.0, "y": 0.0, "flag": False}),
    ("not False", {"x": 0.0, "y": 0.0, "flag": False}),
    ("flag", {"x": 0.0, "y": 0.0, "flag": True}),
    ("not flag and x > 0", {"x": 1.0, "y": 0.0, "flag": False}),
    ("  x > 0.5  ", {"x": 1.0, "y": 0.0, "flag": False}),
]


@pytest.mark.parametrize("trace_safe", [False, True], ids=["plain", "trace-safe"])
@pytest.mark.parametrize("source, env", _GUARDS)
def test_guard_matches_python(source, env, trace_safe):
    guard, _ = compile_guard(source, _INPUTS, _OUTPUTS, trace_safe)
    expected = bool(eval(source.strip(), {"__builtins__": {}}, dict(env)))
    by_name = guard(**env)
    by_position = guard(*[env[n] for n in _NAMES])
    assert bool(by_name) == expected
    assert bool(by_position) == expected


_ACTIONS = [
    ("flag = 1.0", {"x": 0.0, "y": 0.0, "flag": 0.0}),
    ("flag = x + 1", {"x": 2.0, "y": 0.0, "flag": 0.0}),
    ("flag = -x / 4", {"x": 2.0, "y": 0.0, "flag": 0.0}),
    ("flag = (x - y) * (x + y)", {"x": 3.0, "y": 1.0, "flag": 0.0}),
    ("flag = x > 1", {"x": 3.0, "y": 1.0, "flag": False}),
    ("flag = x > 1 and y < 2", {"x": 3.0, "y": 1.0, "flag": False}),
    ("flag = not x > 1", {"x": 3.0, "y": 1.0, "flag": False}),
    ("flag = True", {"x": 3.0, "y": 1.0, "flag": False}),
    ("flag = 3;", {"x": 0.0, "y": 0.0, "flag": 0.0}),
    ("  flag = 3  ", {"x": 0.0, "y": 0.0, "flag": 0.0}),
    ("flag = 1; flag = flag + x", {"x": 4.0, "y": 0.0, "flag": 0.0}),
]


@pytest.mark.parametrize("source, env", _ACTIONS)
def test_action_matches_python(source, env):
    action = compile_action(source, _INPUTS, _OUTPUTS)
    namespace = dict(env)
    exec(source.strip().rstrip(";"), {"__builtins__": {}}, namespace)
    expected = {"flag": namespace["flag"]}
    got = action(**env)
    assert got == expected
    assert type(got["flag"]) is type(expected["flag"])
    assert action(*[env[n] for n in _NAMES]) == expected


def test_an_action_returns_only_the_outputs_it_assigns_in_port_order():
    action = compile_action("b = 1.0; a = 2.0", ["u"], ["a", "b", "c"])
    assert list(action(u=0.0, a=0.0, b=0.0, c=9.0)) == ["a", "b"]
    assert action(0.0, 0.0, 0.0, 9.0) == {"a": 2.0, "b": 1.0}


def test_the_guard_residual_is_the_difference_of_a_single_ordering_comparison():
    _, residual = compile_guard("x * 2 > y + 1", _INPUTS, _OUTPUTS)
    assert residual(x=3.0, y=1.0, flag=False) == 6.0 - 2.0
    for source in ("x == 1", "x != 1", "x > 1 and y > 1", "not x > 1", "flag", "True"):
        assert compile_guard(source, _INPUTS, _OUTPUTS)[1] is None


def test_a_true_guard_keeps_its_place_in_the_priority_order():
    # the permissive loader registers a literal `True` as an ordinary guard
    # (it cannot read the source of a lambda it evals); so does this one
    from jaxonomy.library.state_machine import _is_lambda_body_true

    guard, _ = compile_guard("True", _INPUTS, _OUTPUTS)
    assert _is_lambda_body_true(guard) is False


# --- the grammar: what is refused -----------------------------------------

_GUARD_REFUSALS = [
    ("abs(T) > 1", "a function call"),
    ("T.real > 1", "an attribute access"),
    ("T[0] > 1", "an index or slice"),
    ("z > 1", "the name 'z' is not an input or output"),
    ("T > limit", "the name 'limit' is not an input or output"),
    ("T ** 2 > 1", "the operator '**'"),
    ("T % 2 > 1", "the operator '%'"),
    ("T // 2 > 1", "the operator '//'"),
    ("19 < T < 21", "a comparison chain"),
    ("T in [1, 2]", "the operator 'in'"),
    ("T is None", "the operator 'is'"),
    ("T > 1 if True else False", "a conditional expression"),
    ("T + 1", "a number where a true/false value is needed"),
    ("1.5", "a number where a true/false value is needed"),
    ("'a' == 'a'", "a str literal is not allowed"),
    ("T > None", "None"),
    ("T > 1j", "a complex literal is not allowed"),
    ("T > 1e999", "not finite"),
    ("T > 99999999999999999999", "does not fit in 63 bits"),
    ("T > True", "a true/false literal where a number is needed"),
    ("(lambda: 1)() > 1", "a function call"),
    ("T > 1 and (x := 2)", "an assignment expression"),
    ("T >", "not valid syntax"),
    ("", "the guard is empty"),
    ("T > 1\nor T < 0", "a single line"),
    ("T > 1" + " " * MAX_SOURCE_LENGTH, "characters; the limit is"),
    ("not " * (MAX_DEPTH + 2) + "T > 1", "nested more than"),
]


def _refused_document(where, text, entry=None, tmp_path=None):
    """The thermostat document with one guard, action or entry action replaced."""
    document = _document(_thermostat())
    (definition,) = document["state_machines"].values()
    first = definition["links"][0]
    if where == "guard":
        first["guard"] = text
    elif where == "action":
        first["actions"] = [text]
    elif where == "entry":
        definition["entry_point"]["actions"] = [text]
    else:  # pragma: no cover
        raise AssertionError(where)
    return document


@pytest.mark.parametrize("text, reason", _GUARD_REFUSALS)
def test_a_guard_outside_the_grammar_is_refused_naming_the_transition(text, reason):
    document = _refused_document("guard", text)
    with pytest.raises(StrictLoadError) as info:
        load_model_strict(document)
    message = str(info.value)
    assert reason in message
    assert "block 'thermostat'" in message
    assert "transition 'off' -> 'heat'" in message
    assert "guard" in message


_ACTION_REFUSALS = [
    ("heater += 1.0", "augmented assignment is not allowed"),
    ("T = 1.0", "'T' is an input and cannot be assigned"),
    ("scratch = 1.0", "the name 'scratch' is not an output"),
    ("heater = abs(T)", "a function call"),
    ("heater = T.real", "an attribute access"),
    ("heater = other", "the name 'other' is not an input or output"),
    ("heater = T ** 2", "the operator '**'"),
    ("heater = 1.0; print(1)", "Expr statements are not allowed"),
    ("import os", "Import statements are not allowed"),
    ("heater = 1.0\nheater = 2.0", "a single line"),
    ("heater, other = 1.0, 2.0", "cannot assign to a tuple"),
    ("heater = other = 1.0", "chained assignment is not allowed"),
    ("heater.real = 1.0", "cannot assign to an attribute access"),
    ("heater = 1e999", "not finite"),
    ("heater = 99999999999999999999", "does not fit in 63 bits"),
    ("heater = 'on'", "a str literal is not allowed"),
    ("heater = [1.0]", "a list is not allowed"),
    ("heater = 1.0 if T > 1 else 0.0", "a conditional expression"),
    ("", "the action is empty"),
    (";", "the action is empty"),
    ("heater =", "not valid syntax"),
    ("if T > 1: heater = 1.0", "If statements are not allowed"),
    ("heater = 1.0;; heater = 2.0", "not valid syntax"),
]


@pytest.mark.parametrize("text, reason", _ACTION_REFUSALS)
def test_an_action_outside_the_grammar_is_refused_naming_the_transition(text, reason):
    document = _refused_document("action", text)
    with pytest.raises(StrictLoadError) as info:
        load_model_strict(document)
    message = str(info.value)
    assert reason in message
    assert "block 'thermostat'" in message
    assert "transition 'off' -> 'heat'" in message
    assert "action" in message


@pytest.mark.parametrize(
    "text, reason",
    [
        ("heater = open('x')", "a function call"),
        ("heater = limit", "the name 'limit' is not an input or output"),
        ("T = 1.0", "an input and cannot be assigned"),
    ],
)
def test_an_entry_action_follows_the_same_grammar(text, reason):
    document = _refused_document("entry", text)
    with pytest.raises(StrictLoadError) as info:
        load_model_strict(document)
    assert reason in str(info.value)
    assert "entry action" in str(info.value)


def test_an_entry_action_reads_only_what_it_has_assigned():
    names = (["u"], ["a", "b"])
    action = compile_action("a = 1.0; b = a + 2", *names, entry=True)
    assert action(None, None, None) == {"a": 1.0, "b": 3.0}
    with pytest.raises(StateMachineGrammarError, match="'u' has no value yet"):
        compile_action("a = u + 1", *names, entry=True)
    with pytest.raises(StateMachineGrammarError, match="'b' has no value yet"):
        compile_action("a = b", *names, entry=True)
    # an ordinary action reads every declared name
    assert compile_action("a = u + b", *names)(1.0, 0.0, 2.0) == {"a": 3.0}


def test_an_entry_action_that_reads_an_input_is_refused_not_a_type_error():
    document = _refused_document("entry", "heater = T + 1.0")
    with pytest.raises(StrictLoadError, match="'T' has no value yet") as info:
        load_model_strict(document)
    assert "entry action" in str(info.value)


def test_a_refused_document_runs_nothing(tmp_path):
    marker = tmp_path / "ran"
    payload = f"__import__('pathlib').Path({str(marker)!r}).touch() or True"
    for where in ("guard", "action", "entry"):
        text = payload if where == "guard" else f"heater = {payload}"
        document = _refused_document(where, text)
        with pytest.raises(StrictLoadError, match="a function call"):
            load_model_strict(document)
    assert not marker.exists(), "the strict loader executed the document"


def test_the_thermostat_document_itself_is_unchanged_by_the_refusal_helper():
    document = _document(_thermostat())
    load_model_strict(copy.deepcopy(document))  # loads
    (definition,) = document["state_machines"].values()
    assert definition["links"][0]["guard"] == f"T < {_LOW}"


def test_a_port_name_declared_twice_is_refused():
    document = _document(_thermostat())
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "thermostat")
    node["outputs"].append({"name": "T"})
    with pytest.raises(StrictLoadError, match="declared more than once"):
        load_model_strict(document)


def test_a_missing_state_machine_definition_is_refused_not_a_key_error():
    document = _document(_thermostat())
    document["state_machines"] = {}
    with pytest.raises(StrictLoadError, match="does not hold"):
        load_model_strict(document)


def test_the_grammar_errors_are_value_errors():
    assert issubclass(StateMachineGrammarError, ValueError)
    with pytest.raises(StateMachineGrammarError, match="a function call"):
        compile_guard("abs(x) > 1", _INPUTS, _OUTPUTS)
    with pytest.raises(StateMachineGrammarError, match="not an output"):
        compile_action("scratch = 1", _INPUTS, _OUTPUTS)
