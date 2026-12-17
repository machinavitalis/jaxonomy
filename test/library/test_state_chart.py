# SPDX-License-Identifier: MIT
"""A StateMachine in chart form, each behaviour on a small chart traced by hand.

The rows the tests compare with were worked out on paper from the semantics
in ``docs/state_charts.md``; the comment beside each chart gives the trace.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.library import StateMachine
from jaxonomy.library.state_chart import ChartError, compile_chart
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _rows(chart, steps, columns, time_mode="discrete", woke=None):
    """The named fields after each update, the chart stepped by hand."""
    program = compile_chart(chart, time_mode)
    fields = program.initial_fields()
    rows = []
    for k, inputs in enumerate(steps):
        fields, _ = program.update(fields, inputs, None if woke is None else woke[k])
        rows.append(tuple(np.asarray(fields[c]).tolist() for c in columns))
    return rows, program, fields


def _simulate(chart, sources, t_end, dt=None, step=None, columns=None):
    """Run the chart on source blocks (one per input, in order)."""
    block = StateMachine.from_chart(chart, dt=dt, name="chart")
    b = jaxonomy.DiagramBuilder()
    b.add(block)
    for k, source in enumerate(sources):
        b.add(source)
        b.connect(source.output_ports[0], block.input_ports[k])
    diagram = b.build()
    ports = {p.name: p for p in block.output_ports}
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=SimulatorOptions(max_major_step_length=step or dt),
        recorded_signals={c: ports[c] for c in columns},
    )
    return np.asarray(results.time), {c: np.asarray(results.outputs[c]) for c in columns}


# ---------------------------------------------------------------------------
# actions and guards in execution order
# ---------------------------------------------------------------------------

COUNT_TO_TWO = {
    "version": 1,
    "inputs": ["u"],
    "data": [
        {"name": "n", "dtype": "int32"},
        {"name": "y"},
    ],
    "states": [{"name": "A"}, {"name": "B"}, {"name": "J", "kind": "junction"}],
    "transitions": [
        {"default": True, "dest": "A"},
        {"source": "A", "dest": "J", "guard": "u > 0", "condition_actions": ["n = n + 1"]},
        {"source": "J", "dest": "B", "guard": "n >= 2", "actions": ["y = 10"]},
        {"source": "B", "dest": "A", "guard": "u < 0", "actions": ["y = 0"]},
    ],
    "active_state_outputs": [{"name": "mode", "numbers": {"A": 1, "B": 2}}],
}


def test_a_guard_sees_the_condition_action_before_it_in_the_same_update():
    # 1: the chart is entered (A).  2: u > 0, n = 1; n >= 2 fails, the path is
    # dropped and its condition action stays.  3: n = 2, then n >= 2 holds on
    # the value written an instant before: B, y = 10.  4: nothing.  5: back.
    rows, _, _ = _rows(
        COUNT_TO_TWO, [{"u": u} for u in (1, 1, 1, 0, -1)], ("n", "y", "mode")
    )
    assert rows == [(0, 0.0, 1), (1, 0.0, 1), (2, 10.0, 2), (2, 10.0, 2), (2, 0.0, 1)]


def _summing_loop(visits):
    chart = {
        "version": 1,
        "inputs": ["go"],
        "data": [{"name": "i", "dtype": "int32"}, {"name": "s", "dtype": "int32"}],
        "states": [{"name": "A"}, {"name": "B"}, {"name": "J", "kind": "junction"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "J", "guard": "go > 0", "condition_actions": ["i = 0; s = 0"]},
            {"source": "J", "dest": "J", "guard": "i < 4", "condition_actions": ["s += i; i += 1"]},
            {"source": "J", "dest": "B"},
        ],
    }
    if visits is not None:
        chart["junction_visits"] = visits
    return chart


def test_a_loop_through_a_junction_runs_to_its_stated_bound():
    # J is reached with i = 0, 1, 2, 3, 4: five visits, s = 0 + 1 + 2 + 3.
    rows, program, fields = _rows(_summing_loop(5), [{"go": 0}, {"go": 1}], ("i", "s"))
    assert rows == [(0, 0), (4, 6)]
    assert program.active_names(fields["chart_active"]) == ["B"]
    # Three visits: i = 0, 1, 2; the looping segment is not tried a third time.
    rows, _, _ = _rows(_summing_loop(3), [{"go": 0}, {"go": 1}], ("i", "s"))
    assert rows == [(0, 0), (2, 1)]
    with pytest.raises(ChartError, match="junction_visits"):
        compile_chart(_summing_loop(None))


def test_a_junction_with_no_exit_ends_the_search_and_the_state_stays():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [{"name": "n", "dtype": "int32"}, {"name": "m", "dtype": "int32"}],
        "states": [{"name": "A", "during": ["m = m + 1"]}, {"name": "B"},
                   {"name": "End", "kind": "junction"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "End", "guard": "u > 0", "condition_actions": ["n = n + 1"]},
            {"source": "A", "dest": "B", "guard": "u > 0"},
        ],
    }
    # each update: the first segment passes and ends at End, so A -> B is
    # never tried; no transition was taken, so A's during action runs
    rows, program, fields = _rows(chart, [{"u": 1}] * 3, ("n", "m"))
    assert rows == [(0, 0), (1, 1), (2, 2)]
    assert program.active_names(fields["chart_active"]) == ["A"]


def _log(digit):
    return f"trail = trail * 10 + {digit}"


ORDER = {
    "version": 1,
    "inputs": ["u"],
    "data": [{"name": "trail", "dtype": "int64"}],
    "states": [
        {"name": "P", "entry": [_log(1)], "exit": [_log(2)]},
        {"name": "C1", "parent": "P", "entry": [_log(3)], "exit": [_log(4)]},
        {"name": "C2", "parent": "P", "entry": [_log(5)], "exit": [_log(6)]},
    ],
    "transitions": [
        {"default": True, "dest": "P"},
        {"default": True, "parent": "P", "dest": "C1"},
        {"source": "C1", "dest": "C2", "guard": "u == 1", "actions": [_log(7)]},
        {"source": "P", "dest": "P", "guard": "u == 2", "actions": [_log(8)]},
        {"source": "P", "dest": "C2", "inner": True, "guard": "u == 3", "actions": [_log(9)]},
    ],
}


def test_exit_transition_and_entry_actions_run_in_that_order():
    # enter: P(1) C1(3).  u=1: exit C1(4), action(7), enter C2(5).
    # u=2, P to itself: exit C2(6) and P(2), action(8), enter P(1) and C1(3).
    # u=3, inner: exit the child C1(4), action(9), enter C2(5); P stays.
    rows, _, _ = _rows(ORDER, [{"u": u} for u in (0, 1, 2, 3)], ("trail",))
    assert [r[0] for r in rows] == [13, 13475, 1347562813, 1347562813495]


# ---------------------------------------------------------------------------
# regions active together
# ---------------------------------------------------------------------------


def _regions(first, second):
    return {
        "version": 1,
        "inputs": ["start"],
        "data": [{"name": "x", "dtype": "int32"}, {"name": "z", "dtype": "int32"}],
        "states": [
            {"name": "Off"},
            {"name": "On", "decomposition": "parallel"},
            {"name": first, "parent": "On"},
            {"name": second, "parent": "On"},
            {"name": "P", "parent": "R1", "during": ["x = x + 1"]},
            {"name": "Q", "parent": "R1"},
            {"name": "X", "parent": "R2"},
            {"name": "Y", "parent": "R2"},
        ],
        "transitions": [
            {"default": True, "dest": "Off"},
            {"source": "Off", "dest": "On", "guard": "start > 0"},
            {"default": True, "parent": "R1", "dest": "P"},
            {"default": True, "parent": "R2", "dest": "X"},
            {"source": "P", "dest": "Q", "guard": "x >= 3"},
            {"source": "X", "dest": "Y", "guard": "x >= 2", "actions": ["z = x * 10"]},
        ],
    }


def test_a_region_sees_the_writes_of_the_regions_before_it():
    steps = [{"start": s} for s in (0, 1, 1, 1, 1, 1)]
    # R1 then R2.  3: P's during makes x = 1.  4: x = 2, and X, tested after,
    # leaves on it: z = 20.  5: x = 3.  6: P leaves, so its during does not run.
    rows, program, fields = _rows(_regions("R1", "R2"), steps, ("x", "z"))
    assert rows == [(0, 0), (0, 0), (1, 0), (2, 20), (3, 20), (3, 20)]
    assert program.active_names(fields["chart_active"]) == ["On", "R1", "R2", "Q", "Y"]
    # R2 then R1: at 4, X is tested on x = 1; it leaves at 5, on x = 2.
    rows, _, _ = _rows(_regions("R2", "R1"), steps, ("x", "z"))
    assert rows == [(0, 0), (0, 0), (1, 0), (2, 0), (3, 20), (3, 20)]


def test_a_transition_from_one_region_into_another_is_refused():
    chart = _regions("R1", "R2")
    chart["transitions"].append({"source": "P", "dest": "Y", "guard": "x > 9"})
    with pytest.raises(ChartError, match="leaves one region of On for another"):
        compile_chart(chart)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

EVENTS = {
    "version": 1,
    "inputs": ["u"],
    "decomposition": "parallel",
    "events": [
        {"name": "go"},
        {"name": "done", "scope": "output"},
        {"name": "tog", "scope": "output", "form": "edge"},
    ],
    "states": [
        {"name": "Ra"}, {"name": "Rb"}, {"name": "Rc"},
        {"name": "A1", "parent": "Ra"}, {"name": "A2", "parent": "Ra"},
        {"name": "B1", "parent": "Rb"}, {"name": "B2", "parent": "Rb"},
        {"name": "C1", "parent": "Rc"}, {"name": "C2", "parent": "Rc"},
    ],
    "transitions": [
        {"default": True, "parent": "Ra", "dest": "A1"},
        {"default": True, "parent": "Rb", "dest": "B1"},
        {"default": True, "parent": "Rc", "dest": "C1"},
        {"source": "A1", "dest": "A2", "trigger": "go"},
        {"source": "B1", "dest": "B2", "guard": "u > 0", "actions": ["send(go); send(tog)"]},
        {"source": "B2", "dest": "B1", "guard": "u <= 0", "actions": ["send(tog)"]},
        {"source": "C1", "dest": "C2", "trigger": "go", "actions": ["send(done)"]},
    ],
}


def test_an_event_reaches_the_regions_after_its_sender_in_the_same_update():
    # 2: Rb sends go; Rc, after it, takes C1 -> C2 on it and sends done; Ra,
    # before it, had been tested already and the event is gone by update 3.
    rows, program, fields = _rows(EVENTS, [{"u": u} for u in (0, 1, 0, 0)], ("done", "tog"))
    assert rows == [(False, False), (True, True), (False, False), (False, False)]
    assert program.active_names(fields["chart_active"]) == ["Ra", "Rb", "Rc", "A1", "B1", "C2"]


def test_an_output_event_is_a_port_of_the_block():
    block = StateMachine.from_chart(EVENTS, dt=0.1, name="chart")
    assert [p.name for p in block.output_ports] == ["done", "tog"]


# ---------------------------------------------------------------------------
# data: vectors, integer types, internal data
# ---------------------------------------------------------------------------

DATA = {
    "version": 1,
    "inputs": ["i", "u"],
    "data": [
        {"name": "v", "initial": [0.0, 0.0, 0.0]},
        {"name": "k", "dtype": "int8"},
        {"name": "w", "dtype": "uint8", "overflow": "wrap", "initial": 250},
        {"name": "r", "dtype": "int16", "scope": "local"},
        {"name": "y"},
    ],
    "states": [
        {"name": "A", "during": ["v[i] = u", "k = k + 100; w = w + 4", "r = u", "y = v[i] + r"]}
    ],
    "transitions": [{"default": True, "dest": "A"}],
}


def test_element_assignment_and_integer_types():
    steps = [{"i": 0, "u": 0.0}, {"i": 1, "u": 2.5}, {"i": 2, "u": -1.5}, {"i": 5, "u": 7.0}]
    rows, program, _ = _rows(DATA, steps, ("v", "k", "w", "r", "y"))
    assert rows == [
        ([0.0, 0.0, 0.0], 0, 250, 0, 0.0),
        # 2.5 rounds away from zero to 3; y reads v[1] and r as just written
        ([0.0, 2.5, 0.0], 100, 254, 3, 5.5),
        # int8 saturates at 127, uint8 wraps 258 to 2
        ([0.0, 2.5, -1.5], 127, 2, -2, -3.5),
        # index 5 is outside v: nothing is written, the read takes the last element
        ([0.0, 2.5, -1.5], 127, 6, 7, 5.5),
    ]
    # internal data is state, not a port
    assert program.outputs == ["v", "k", "w", "y"]
    block = StateMachine.from_chart(DATA, dt=0.1)
    assert [p.name for p in block.output_ports] == ["v", "k", "w", "y"]
    assert block.create_context().discrete_state.r.dtype == np.int16


def test_a_matrix_element_a_nan_and_a_value_of_the_wrong_shape():
    chart = {
        "version": 1,
        "inputs": ["i", "u"],
        "data": [
            {"name": "m", "initial": [[0, 0, 0], [0, 0, 0]], "dtype": "int32"},
            {"name": "y"},
        ],
        "states": [{"name": "A", "during": ["m[1, i] = u; m[0, 0] += 1; y = m[1, i]"]}],
        "transitions": [{"default": True, "dest": "A"}],
    }
    steps = [{"i": 0, "u": 0.0}, {"i": 2, "u": 4.4}, {"i": 1, "u": float("nan")}]
    rows, _, _ = _rows(chart, steps, ("m", "y"))
    # 4.4 rounds to 4; a NaN written to a whole-number datum is 0
    assert rows[1:] == [([[1, 0, 0], [0, 0, 4]], 4.0), ([[2, 0, 0], [0, 0, 4]], 0.0)]
    chart["states"][0]["during"] = ["y = m"]
    with pytest.raises(ChartError, match=r"shape \(2, 3\) is written to 'y'"):
        _rows(chart, steps, ("y",))


@pytest.mark.parametrize(
    "text, reason",
    [
        ("k = open(u)", "'open' is not a function"),
        ("q = 1", "'q' is not a datum"),
        ("u = 1", "'u' is an input"),
        ("v = v[0:2]", "a slice is not allowed"),
        ("k = __import__", "'__import__' is not an input or a datum"),
        ("k = u.real", "Attribute syntax is not allowed"),
        ("v[0, 1] = 2", "1 dimensions and is assigned with 2 indices"),
        ("import os", "Import statements are not allowed"),
    ],
)
def test_an_action_outside_the_grammar_is_refused_with_its_text(text, reason):
    chart = {**DATA, "states": [{"name": "A", "during": [text]}]}
    with pytest.raises(ChartError) as info:
        compile_chart(chart)
    assert reason in str(info.value) and repr(text) in str(info.value)


FUNCTIONS = [
    ("abs(a)", 7.0),
    ("min(a, b)", -7.0),
    ("max(a, b, 5)", 5.0),
    ("mod(a, b)", 2.0),
    ("a % b", 2.0),
    ("rem(a, b)", -1.0),
    ("a // b", -3.0),
    ("round(a / 2)", -4.0),
    ("fix(a / 2)", -3.0),
    ("floor(a / 2)", -4.0),
    ("ceil(a / 2)", -3.0),
    ("sign(a)", -1.0),
    ("pow(b, 2)", 9.0),
    ("b ** 2", 9.0),
    ("sqrt(b)", math.sqrt(3.0)),
    ("exp(b)", math.exp(3.0)),
    ("log(b)", math.log(3.0)),
    ("log10(b)", math.log10(3.0)),
    ("sin(b)", math.sin(3.0)),
    ("cos(b)", math.cos(3.0)),
    ("tan(b)", math.tan(3.0)),
    ("asin(b / 4)", math.asin(0.75)),
    ("acos(b / 4)", math.acos(0.75)),
    ("atan(a)", math.atan(-7.0)),
    ("atan2(a, b)", math.atan2(-7.0, 3.0)),
    ("sinh(b)", math.sinh(3.0)),
    ("cosh(b)", math.cosh(3.0)),
    ("tanh(b)", math.tanh(3.0)),
    ("hypot(a, b)", math.hypot(-7.0, 3.0)),
    ("b if a > 0 else -b", -3.0),
    ("1 if -8 < a < b else 0", 1.0),
]


@pytest.mark.parametrize("text, expected", FUNCTIONS)
def test_math_functions_in_actions_and_guards(text, expected):
    chart = {
        "version": 1,
        "inputs": ["a", "b"],
        "data": [{"name": "y"}, {"name": "hit", "dtype": "bool"}],
        "states": [{"name": "A", "entry": [f"y = {text}"]}, {"name": "B"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "B", "guard": f"{text} == y", "actions": ["hit = True"]},
        ],
    }
    rows, _, _ = _rows(chart, [{"a": -7.0, "b": 3.0}] * 2, ("y", "hit"))
    assert rows[0][0] == pytest.approx(expected, rel=1e-15)
    assert rows[1][1] is True


# ---------------------------------------------------------------------------
# the active state as a number, memory of the last child
# ---------------------------------------------------------------------------


def _work(history):
    return {
        "version": 1,
        "inputs": ["go", "nxt"],
        "states": [
            {"name": "Idle"},
            {"name": "Work", "history": history},
            {"name": "W1", "parent": "Work"},
            {"name": "W2", "parent": "Work"},
        ],
        "transitions": [
            {"default": True, "dest": "Idle"},
            {"default": True, "parent": "Work", "dest": "W1"},
            {"source": "Idle", "dest": "Work", "guard": "go > 0"},
            {"source": "Work", "dest": "Idle", "guard": "go < 0"},
            {"source": "W1", "dest": "W2", "guard": "nxt > 0"},
        ],
        "active_state_outputs": [
            {"name": "top", "numbers": {"Idle": 7, "Work": 3}},
            {"name": "sub", "of": "Work", "numbers": {"W1": 1, "W2": 2}, "inactive": -1},
        ],
    }


STEPS = [{"go": g, "nxt": n} for g, n in ((0, 0), (1, 0), (0, 1), (-1, 0), (1, 0))]


def test_the_active_state_as_a_number_the_user_chose():
    rows, _, _ = _rows(_work(False), STEPS, ("top", "sub"))
    assert rows == [(7, -1), (3, 1), (3, 2), (7, -1), (3, 1)]
    block = StateMachine.from_chart(_work(False), dt=0.1)
    start = block.create_context().discrete_state
    assert (int(start.top), int(start.sub)) == (0, -1)  # before the chart is entered
    assert start.top.dtype == np.int32


def test_a_state_with_history_is_entered_at_its_last_child():
    rows, _, _ = _rows(_work(True), STEPS, ("top", "sub"))
    assert rows == [(7, -1), (3, 1), (3, 2), (7, -1), (3, 2)]


# ---------------------------------------------------------------------------
# several transitions in one update
# ---------------------------------------------------------------------------


def _chain(passes):
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [{"name": "n", "dtype": "int32"}, {"name": "m", "dtype": "int32"}],
        "states": [{"name": s} for s in "ABC"] + [{"name": "D", "during": ["m = m + 1"]}],
        "transitions": [{"default": True, "dest": "A"}]
        + [
            {"source": a, "dest": b, "guard": "u > 0", "actions": ["n = n + 1"]}
            for a, b in ("AB", "BC", "CD")
        ],
    }
    if passes is not None:
        chart["transitions_per_update"] = passes
    return chart


@pytest.mark.parametrize(
    "passes, expected",
    [
        (None, [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)]),
        (2, [(0, 0), (2, 0), (3, 0), (3, 1), (3, 2)]),
        (3, [(0, 0), (3, 0), (3, 1), (3, 2), (3, 3)]),
        # a bound above the chain: it stops when no transition is taken, and
        # D's during action waits for the next update
        (20, [(0, 0), (3, 0), (3, 1), (3, 2), (3, 3)]),
    ],
)
def test_transitions_in_one_update_up_to_the_stated_bound(passes, expected):
    rows, _, _ = _rows(_chain(passes), [{"u": 1}] * 5, ("n", "m"))
    assert rows == expected


# ---------------------------------------------------------------------------
# when the chart wakes
# ---------------------------------------------------------------------------


def _at_start(at_start):
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [{"name": "y", "initial": -1.0}],
        "states": [{"name": "A", "entry": ["y = u"]}, {"name": "B"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "B", "guard": "u > 1", "actions": ["y = 100"]},
        ],
    }
    if at_start:
        chart["at_start"] = at_start
    return chart


def test_the_first_update_is_at_the_start_and_its_entry_action_reads_the_input():
    t, out = _simulate(_at_start(None), [library.Constant(2.0)], 0.2, dt=0.1, columns=["y"])
    assert np.allclose(t, [0.0, 0.1, 0.2])
    # entered at t = 0 on the input of t = 0; the exit is first tested at 0.1
    assert out["y"].tolist() == [2.0, 100.0, 100.0]


def test_the_first_update_can_test_the_exits_of_the_state_it_enters():
    t, out = _simulate(
        _at_start("enter_and_test"), [library.Constant(2.0)], 0.2, dt=0.1, columns=["y"]
    )
    assert out["y"].tolist() == [100.0, 100.0, 100.0]


def _triggered():
    return {
        "version": 1,
        "inputs": ["clk", "rst"],
        "triggers": [
            {"name": "tick", "input": "clk", "edge": "rising"},
            {"name": "clear", "input": "rst", "edge": "falling"},
        ],
        "data": [{"name": "n", "dtype": "int32"}, {"name": "wakes", "dtype": "int32"}],
        "states": [{"name": "A", "during": ["wakes = wakes + 1"]}, {"name": "Z"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "A", "trigger": "tick", "actions": ["n = n + 1"]},
            {"source": "A", "dest": "Z", "trigger": "clear", "actions": ["n = -n"]},
        ],
    }


def test_a_chart_woken_by_edges_sampled_at_its_period():
    # clk: 1 for t % 0.4 < 0.2, so sampled high at 0, 0.1, low at 0.2, 0.3, ...
    # rst falls at 0.75.  Wakes: tick at 0 (enters), 0.4 (n = 1), 0.8 with
    # clear at the same sample: tick is tested first (n = 2); 1.2 (n = 3) ...
    clk = library.Pulse(1.0, 0.5, 0.4, name="clk")
    rst = library.Step(1.0, 0.0, 0.75, name="rst")
    t, out = _simulate(_triggered(), [clk, rst], 1.0, dt=0.1, columns=["n", "wakes"])
    n = dict(zip(np.round(t, 6).tolist(), out["n"].tolist()))
    assert [n[x] for x in (0.0, 0.3, 0.4, 0.7, 0.8, 1.0)] == [0, 0, 1, 1, 2, 2]
    # between edges nothing runs: no during action, no test
    assert out["wakes"].tolist() == [0] * len(t)


def test_a_transition_is_guarded_by_the_trigger_that_woke_the_chart():
    chart = _triggered()
    chart["transitions"][1], chart["transitions"][2] = (
        chart["transitions"][2], chart["transitions"][1],
    )
    woke = [{"tick": True}, {"tick": True}, {"clear": True}, {"tick": True}]
    rows, program, fields = _rows(
        chart, [{"clk": 0, "rst": 0}] * 4, ("n",), woke=woke
    )
    # entered; tick: n = 1; clear: A -> Z, n = -1; tick: Z has no exit
    assert [r[0] for r in rows] == [0, 1, -1, -1]
    assert program.active_names(fields["chart_active"]) == ["Z"]


def test_a_chart_woken_by_an_edge_located_in_time():
    # sin(2 t - 1) rises through zero at t = 0.5, where the chart is entered,
    # then at 0.5 + pi (n = 1) and 0.5 + 2 pi (n = 2); the run ends at 7.
    chart = _triggered()
    chart["data"].append({"name": "seen"})
    chart["transitions"][1]["actions"] = ["n = n + 1; seen = rst"]
    clk = library.Sine(1.0, 2.0, phase=-1.0, name="clk")
    rst = library.Clock(name="rst")
    assert StateMachine.from_chart(chart, name="chart").time_mode == "agnostic"
    t, out = _simulate(chart, [clk, rst], 7.0, step=0.5, columns=["n", "seen"])
    assert out["n"][-1] == 2
    # `seen` latched the clock at the last rising edge
    assert out["seen"][-1] == pytest.approx(0.5 + 2 * math.pi, abs=1e-9)


def test_sampled_and_located_charts_differ_only_in_their_first_wake():
    chart = _triggered()
    chart["states"][0]["entry"] = ["wakes = 100"]
    high = [library.Constant(1.0), library.Constant(1.0)]
    # sampled, the last sample before the first counts as not positive: an edge
    _, sampled = _simulate(chart, high, 0.3, dt=0.1, columns=["wakes"])
    assert sampled["wakes"].tolist() == [100] * 4  # entered at t = 0
    # located in time, a level is no edge: the chart never wakes
    _, located = _simulate(chart, high, 0.3, step=0.1, columns=["wakes"])
    assert set(located["wakes"].tolist()) == {0}


def test_one_charts_output_event_calls_another():
    caller = {
        "version": 1,
        "inputs": [],
        "events": [{"name": "call", "scope": "output", "form": "edge"}],
        "data": [{"name": "k", "dtype": "int32", "scope": "local"}],
        "states": [{"name": "A", "during": ["k = k + 1"]}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "A", "guard": "k == 2", "actions": ["k = 0; send(call)"]},
        ],
    }
    callee = {
        "version": 1,
        "inputs": ["f"],
        "triggers": [{"name": "called", "input": "f", "edge": "either"}],
        "data": [{"name": "calls", "dtype": "int32"}],
        "states": [{"name": "A"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "A", "trigger": "called", "actions": ["calls = calls + 1"]},
        ],
    }
    a = StateMachine.from_chart(caller, dt=0.1, name="caller")
    c = StateMachine.from_chart(callee, dt=0.1, name="callee")
    b = jaxonomy.DiagramBuilder()
    b.add(a), b.add(c)
    b.connect(a.output_ports[0], c.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0),
        options=SimulatorOptions(max_major_step_length=0.1),
        recorded_signals={"call": a.output_ports[0], "calls": c.output_ports[0]},
    )
    # the caller sends at every third update from 0.3; each send toggles the
    # line, and each toggle wakes the callee once: the first call enters it
    assert np.asarray(r.outputs["call"]).tolist()[3:10] == [True] * 3 + [False] * 3 + [True]
    assert int(r.outputs["calls"][-1]) == 2


def test_a_chart_updated_at_every_major_step():
    chart = {
        "version": 1,
        "inputs": ["t"],
        "wake": "step",
        "data": [{"name": "n", "dtype": "int32"}, {"name": "seen", "initial": -1.0}],
        "states": [{"name": "A", "entry": ["seen = t"], "during": ["n = n + 1; seen = t"]}],
        "transitions": [{"default": True, "dest": "A"}],
    }
    # no fixed step: the run's major steps start at 0, 0.25, 0.5 and 0.75.
    # Entered at 0; the during action runs at the three steps after it.
    t, out = _simulate(chart, [library.Clock()], 1.0, step=0.25, columns=["n", "seen"])
    assert out["n"][-1] == 3
    assert out["seen"][-1] == 0.75
    with pytest.raises(ChartError, match="'step' is not one of 'period', 'trigger'"):
        StateMachine.from_chart(chart, dt=0.1)


# ---------------------------------------------------------------------------
# a chart woken by its guards
# ---------------------------------------------------------------------------

LEVELS = {
    "version": 1,
    "inputs": ["t"],
    "data": [{"name": "y"}, {"name": "at"}],
    "states": [{"name": "Low"}, {"name": "Mid"}, {"name": "High"}],
    "transitions": [
        {"default": True, "dest": "Low"},
        {"source": "Low", "dest": "Mid", "guard": "t >= 2", "actions": ["y = 1; at = t"]},
        {"source": "Mid", "dest": "High", "guard": "y >= 1 and t >= 1", "actions": ["y = 2"]},
    ],
}


def test_a_guard_is_located_as_a_zero_crossing_and_the_chart_settles_there():
    t, out = _simulate(LEVELS, [library.Clock()], 5.0, step=1.5, columns=["y", "at"])
    # Low -> Mid at t = 2 and, in the same instant, Mid -> High
    assert out["y"][-1] == 2.0
    assert out["at"][-1] == pytest.approx(2.0, abs=1e-9)
    assert not np.any(out["y"] == 1.0)


def test_a_chart_woken_by_its_guards_is_entered_at_the_start():
    chart = {**LEVELS, "states": [{"name": "Low", "entry": ["y = -5"]}, {"name": "Mid"}, {"name": "High"}]}
    t, out = _simulate(chart, [library.Clock()], 1.0, step=0.5, columns=["y"])
    assert out["y"][1:].tolist() == [-5.0] * (len(t) - 1)


def test_a_chart_that_never_settles_is_an_error_naming_it():
    chart = {
        "version": 1,
        "inputs": ["t"],
        "transitions_per_update": 6,
        "states": [{"name": "A"}, {"name": "B"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "B", "guard": "t >= 1"},
            {"source": "B", "dest": "A", "guard": "t >= 1"},
        ],
    }
    with pytest.raises(Exception, match="'chart' made 6 passes at t=1"):
        _simulate(chart, [library.Clock()], 2.0, step=0.5, columns=[])


def test_a_during_action_is_refused_where_nothing_runs_between_transitions():
    chart = {**LEVELS, "states": [{"name": "Low", "during": ["y = 0"]}, {"name": "Mid"}, {"name": "High"}]}
    with pytest.raises(ChartError, match="no during action can run"):
        StateMachine.from_chart(chart)


# ---------------------------------------------------------------------------
# traced: jit, vmap, grad, and the NumPy backend
# ---------------------------------------------------------------------------


def test_an_update_is_jitted_batched_and_differentiated():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [{"name": "y"}],
        "states": [{"name": "A"}, {"name": "B"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "B", "guard": "u > 1", "actions": ["y = 3 * u * u"]},
        ],
    }
    program = compile_chart(chart)
    start = {k: jnp.asarray(v) for k, v in program.initial_fields().items()}

    def y_after_two(u):
        fields, _ = program.update(start, {"u": u})
        fields, _ = program.update(fields, {"u": u})
        return fields["y"]

    assert float(jax.jit(y_after_two)(2.0)) == 12.0
    assert jax.vmap(y_after_two)(jnp.array([0.5, 2.0, 3.0])).tolist() == [0.0, 12.0, 27.0]
    # d(3 u^2)/du where the transition is taken, zero where it is not
    assert float(jax.grad(y_after_two)(2.0)) == 12.0
    assert float(jax.grad(y_after_two)(0.5)) == 0.0


def test_the_same_rows_on_the_numpy_backend():
    jaxonomy.set_backend("numpy")
    rows, _, _ = _rows(
        COUNT_TO_TWO, [{"u": u} for u in (1, 1, 1, 0, -1)], ("n", "y", "mode")
    )
    assert rows == [(0, 0.0, 1), (1, 0.0, 1), (2, 10.0, 2), (2, 10.0, 2), (2, 0.0, 1)]
    rows, _, _ = _rows(_chain(20), [{"u": 1}] * 3, ("n", "m"))
    assert rows == [(0, 0), (3, 0), (3, 1)]


# ---------------------------------------------------------------------------
# a document that does not hold together
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"version": 2}, "version 2 is not read"),
        ({"colour": "red"}, "unknown key 'colour'"),
        ({"inputs": ["u", "n"]}, "'n' is used for input and for datum"),
        ({"inputs": ["u", "chart_x"]}, "'chart_x' is reserved"),
        ({"wake": "guard"}, "'guard' is not one of 'period', 'trigger'"),
        ({"transitions_per_update": 0}, "1 or more"),
        ({"transitions": COUNT_TO_TWO["transitions"][1:]}, "the chart has no default transition"),
        (
            {"active_state_outputs": [{"name": "mode", "numbers": {"A": 1}}]},
            "one number to each of A, B",
        ),
        (
            {"triggers": [{"name": "tick", "input": "u"}], "wake": "period"},
            "woken by triggers",
        ),
    ],
)
def test_a_document_that_does_not_hold_together_is_refused(change, reason):
    with pytest.raises(ChartError) as info:
        compile_chart({**COUNT_TO_TWO, **change})
    assert reason in str(info.value)


def test_coverage_and_the_transition_table_are_for_flat_machines():
    block = StateMachine.from_chart(COUNT_TO_TWO, dt=0.1, name="chart")
    assert block.state_names == ["A", "B"]
    with pytest.raises(ValueError, match="is in chart form"):
        block.check_structure()
    with pytest.raises(Exception, match="flat machine only"):
        StateMachine.from_chart(COUNT_TO_TWO, dt=0.1, record_coverage=True)


# ---------------------------------------------------------------------------
# an event that runs the chart again at once
# ---------------------------------------------------------------------------

N_OUT = {"name": "n", "scope": "output", "dtype": "float64", "initial": 0.0}


def _timed_rows(chart, steps, columns, time_mode="discrete"):
    """The named fields after each update, update ``k`` made at time ``k``."""
    program = compile_chart(chart, time_mode)
    fields = program.initial_fields()
    rows = []
    for k, inputs in enumerate(steps):
        fields, _ = program.update(fields, inputs, time=float(k))
        rows.append(tuple(np.asarray(fields[c]).tolist() for c in columns))
    return rows, program, fields


def _sender_after_listener(broadcast):
    event = {"name": "e", "broadcast": True} if broadcast else {"name": "e"}
    return {
        "version": 1,
        "inputs": ["u"],
        "data": [N_OUT],
        "events": [event],
        "decomposition": "parallel",
        "states": [
            {"name": "R1"},
            {"name": "X", "parent": "R1"},
            {"name": "Y", "parent": "R1", "entry": ["n = 1"]},
            {"name": "R2", "during": ["send(e)"]},
        ],
        "transitions": [
            {"default": True, "parent": "R1", "dest": "X"},
            {"source": "X", "dest": "Y", "trigger": "e"},
        ],
    }


def test_a_broadcast_event_reaches_a_region_tested_before_its_sender():
    # R1 is tested before R2 sends. As a flag the event is over when the
    # update ends, so X never sees it.
    rows, _, _ = _rows(_sender_after_listener(False), [{"u": 0}] * 3, ("n",))
    assert rows == [(0.0,), (0.0,), (0.0,)]
    # Broadcast: update 0 enters the chart; in update 1 R2's during action
    # sends e and the chart is run for it at once, so X -> Y is taken there.
    rows, program, fields = _rows(_sender_after_listener(True), [{"u": 0}] * 3, ("n",))
    assert rows == [(0.0,), (1.0,), (1.0,)]
    assert program.active_names(fields["chart_active"]) == ["R1", "Y", "R2"]


def test_an_event_sent_while_a_state_is_entered_can_take_the_chart_out_of_it():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [N_OUT],
        "events": [{"name": "e", "broadcast": True}],
        "states": [
            {"name": "A"},
            {"name": "P", "entry": ["send(e)"]},
            {"name": "C", "parent": "P", "entry": ["n = n + 100"]},
        ],
        "transitions": [
            {"default": True, "dest": "A"},
            {"default": True, "parent": "P", "dest": "C"},
            {"source": "A", "dest": "P", "guard": "u > 0"},
            {"source": "P", "dest": "A", "trigger": "e", "actions": ["n = n + 1"]},
        ],
    }
    # u > 0: A is left and P entered; P's entry action sends e, the chart is
    # run for it and P -> A is taken (n = 1). Back in the entry of P, P is no
    # longer active, so its child C is not entered.
    rows, program, fields = _rows(chart, [{"u": 0}, {"u": 1}], ("n",))
    assert rows == [(0.0,), (1.0,)]
    assert program.active_names(fields["chart_active"]) == ["A"]


PING_PONG = {
    "version": 1,
    "inputs": ["u"],
    "data": [N_OUT],
    "events": [{"name": "a", "broadcast": True}, {"name": "b", "broadcast": True}],
    "decomposition": "parallel",
    "states": [
        {
            "name": "P",
            "during": ["send(a)"],
            "on": [{"event": "a", "actions": ["n = n + 1; send(b)"]}],
        },
        {"name": "Q", "on": [{"event": "b", "actions": ["n = n + 10; send(a)"]}]},
    ],
}


def test_events_sent_deeper_than_the_bound_are_an_error_naming_it():
    # P sends a (depth 1): P's on action adds 1 and sends b (depth 2): Q's on
    # action adds 10 and sends a, a third event nested in two: beyond the
    # default broadcast_depth of 2, so it is not handled and the chart faults.
    rows, _, _ = _rows(PING_PONG, [{"u": 0}] * 2, ("n", "chart_fault"))
    assert rows == [(0.0, 0), (11.0, 1)]
    with pytest.raises(Exception, match="broadcast_depth is 2"):
        _simulate(PING_PONG, [library.Constant(0.0)], 0.3, dt=0.1, columns=["n"])
    # One more level: the third event is handled (P adds 1, sends b) and the
    # fourth is the one beyond the bound.
    rows, _, _ = _rows({**PING_PONG, "broadcast_depth": 3}, [{"u": 0}] * 2, ("n",))
    assert rows == [(0.0,), (12.0,)]


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"states": [{"name": "A", "exit": ["send(e)"]}]}, "between two configurations"),
        (
            {"transitions": [{"default": True, "dest": "A"},
                             {"source": "A", "dest": "A", "actions": ["send(e)"]}]},
            "between two configurations",
        ),
        ({"events": [{"name": "e", "scope": "output", "broadcast": True}]}, "local event"),
        ({"events": [{"name": "e"}], "broadcast_depth": 3}, "no broadcast event"),
    ],
)
def test_where_a_broadcast_event_cannot_be_sent(change, reason):
    chart = {
        "version": 1,
        "events": [{"name": "e", "broadcast": True}],
        "states": [{"name": "A"}],
        "transitions": [{"default": True, "dest": "A"}],
        **change,
    }
    with pytest.raises(ChartError, match=reason):
        compile_chart(chart)


# ---------------------------------------------------------------------------
# loops through junctions whose paths are many
# ---------------------------------------------------------------------------


def _two_loops(visits):
    return {
        "version": 1,
        "inputs": ["u"],
        "junction_visits": visits,
        "bound_output": "held",
        "data": [
            {"name": "i", "scope": "local", "dtype": "int32"},
            {"name": "k", "scope": "local", "dtype": "int32"},
            {"name": "s", "dtype": "int32"},
        ],
        "states": [
            {"name": "J", "kind": "junction"},
            {"name": "K", "kind": "junction"},
            {"name": "A"},
        ],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "J", "condition_actions": ["i = 0; k = 0; s = 0"]},
            {"source": "J", "dest": "J", "guard": "i < 2",
             "condition_actions": ["s = s + 1; i = i + 1"]},
            {"source": "J", "dest": "J", "guard": "k < 2",
             "condition_actions": ["s = s + 10; k = k + 1"]},
            {"source": "J", "dest": "K"},
        ],
    }


def _equations(jaxpr) -> int:
    """The equations of a traced function, those of its loops' bodies too."""
    total = 0
    for equation in jaxpr.eqns:
        total += 1
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else [value]:
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    total += _equations(inner)
    return total


def test_two_loops_at_one_junction_and_the_bound_that_holds_them():
    # J is come to five times: from A, after each of two first-loop turns
    # (s = 1, 2) and after each of two second-loop turns (s = 12, 22); then
    # J -> K ends the search and A stays.
    for visits in (5, 26, 1000):
        rows, program, fields = _rows(_two_loops(visits), [{"u": 0}] * 2, ("s", "held"))
        assert rows == [(0, False), (22, False)], visits
        assert program.active_names(fields["chart_active"]) == ["A"]
    # Three visits: the first loop turns twice (J come to three times), the
    # second loop's segment passes its guard and is not taken: the bound
    # holds the path there and the chart says so.
    rows, _, _ = _rows(_two_loops(3), [{"u": 0}] * 2, ("s", "held"))
    assert rows == [(0, False), (2, True)]


def test_the_cost_of_a_junction_loop_does_not_follow_its_paths():
    sizes = {}
    for visits in (8, 64, 512):
        program = compile_chart(_two_loops(visits))
        start = {k: jnp.asarray(v) for k, v in program.initial_fields().items()}
        traced = jax.make_jaxpr(lambda f, u: program.update(f, {"u": u})[0])(start, 0.0)
        sizes[visits] = _equations(traced.jaxpr)
    # 2**visits paths; the search is one loop whose body tests each segment
    # once, so the traced update is the same size whatever the bound.
    assert sizes[8] == sizes[64] == sizes[512]
    assert sizes[8] < 2000


def _loop_with_actions(extra_loop):
    transitions = [
        {"default": True, "dest": "A"},
        {"source": "A", "dest": "J", "guard": "u > 0", "condition_actions": ["i = 0; s = 1"]},
        {"source": "J", "dest": "J", "guard": "i < 3", "condition_actions": ["i = i + 1"],
         "actions": ["s = s * 2 + i"]},
        {"source": "J", "dest": "B", "actions": ["s = s + 100"]},
    ]
    if extra_loop:
        # never taken; with it the paths are too many to walk one by one
        transitions.insert(
            3, {"source": "J", "dest": "J", "guard": "i > 99", "actions": ["s = -1"]}
        )
    return {
        "version": 1,
        "inputs": ["u"],
        "junction_visits": 4,
        "data": [
            {"name": "i", "dtype": "int32"},
            {"name": "s", "dtype": "int32"},
            {"name": "m", "dtype": "int32"},
        ],
        "states": [
            {"name": "A", "exit": ["m = s"]},
            {"name": "B", "entry": ["m = m * 1000 + s"]},
            {"name": "J", "kind": "junction"},
        ],
        "transitions": transitions,
    }


@pytest.mark.parametrize("extra_loop", [False, True])
def test_the_actions_of_a_looping_path_run_in_its_order(extra_loop):
    # The condition actions run as the path is found: i = 0, s = 1, then
    # i = 1, 2, 3. A is left (m = s = 1); the transition actions of the path
    # run in its order with i = 3: s = 5, 13, 29, then 129; B is entered
    # (m = 1 * 1000 + 129).
    rows, program, fields = _rows(
        _loop_with_actions(extra_loop), [{"u": 0}, {"u": 1}], ("i", "s", "m")
    )
    assert rows == [(0, 0, 0), (3, 129, 1129)]
    assert program.active_names(fields["chart_active"]) == ["B"]
    assert program._many_paths(program.outer[program.index["A"]]) is extra_loop


def _backing_up(visits, loops=("i", "k"), enough=300):
    return {
        "version": 1,
        "inputs": ["u"],
        "junction_visits": visits,
        "bound_output": "held",
        "data": [{"name": name, "scope": "local", "dtype": "int32"} for name in loops]
        + [{"name": "s", "dtype": "int32"}],
        "states": [{"name": "A"}, {"name": "B"}, {"name": "J", "kind": "junction"},
                   {"name": "D", "kind": "junction"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "J",
             "condition_actions": ["s = 0; " + "; ".join(f"{name} = 0" for name in loops)]},
            *[
                {"source": "J", "dest": "J", "guard": f"{name} < 1",
                 "condition_actions": [f"{name} += 1; s += {10 ** n}"]}
                for n, name in enumerate(loops)
            ],
            {"source": "J", "dest": "D", "condition_actions": ["s += 100"]},
            {"source": "D", "dest": "B", "guard": f"s >= {enough}"},
        ],
    }


def test_a_looping_search_backs_up_from_a_junction_whose_exits_fail():
    # J (i = 1, s = 1), J again (k = 1, s = 11), D (s = 111): D's exit fails.
    # Back at the second J nothing is left; at the first J the next segment
    # goes to D (s = 211), which fails; back at the J come to from A, the
    # second loop fails (k is 1 already) and the last segment goes to D with
    # s = 311, which passes: B.
    rows, program, fields = _rows(_backing_up(4), [{"u": 0}] * 2, ("s", "held"))
    assert rows == [(0, False), (311, False)]
    assert program.active_names(fields["chart_active"]) == ["B"]
    # Two visits: at the second J the second loop passes and is held by the
    # bound, so D is tried at once (s = 101) and fails. Back at the first J
    # the second loop now runs (k = 1, s = 111), then D (s = 211), which
    # fails; back at the first J, D again with s = 311.
    rows, program, fields = _rows(_backing_up(2), [{"u": 0}] * 2, ("s", "held"))
    assert rows == [(0, False), (311, True)]
    assert program.active_names(fields["chart_active"]) == ["B"]


def test_a_search_that_backs_up_too_often_is_held_and_says_so():
    # Both loops always pass and D never does, so the search would try all
    # 2**6 ways through six visits of J, counting each turn of a loop in s.
    # It is given 4 * 6 * 2 + 4 = 52 moves, not all of them turns; it is held
    # there with no transition taken, and says so.
    chart = {
        "version": 1,
        "inputs": ["u"],
        "junction_visits": 6,
        "bound_output": "held",
        "data": [{"name": "s", "dtype": "int32"}],
        "states": [{"name": "A"}, {"name": "B"}, {"name": "J", "kind": "junction"},
                   {"name": "D", "kind": "junction"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "J", "condition_actions": ["s = 0"]},
            {"source": "J", "dest": "J", "condition_actions": ["s += 1"]},
            {"source": "J", "dest": "J", "condition_actions": ["s += 1"]},
            {"source": "J", "dest": "D"},
            {"source": "D", "dest": "B", "guard": "u > 0"},
        ],
    }
    rows, program, fields = _rows(chart, [{"u": 0}] * 2, ("s", "held"))
    turns, held = rows[1]
    assert held and 5 < turns < 52
    assert program.active_names(fields["chart_active"]) == ["A"]


def test_a_looping_search_is_jitted_batched_and_differentiated():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "junction_visits": 40,
        "data": [{"name": "i", "scope": "local", "dtype": "int32"}, {"name": "y"}],
        "states": [{"name": "A"}, {"name": "J", "kind": "junction"},
                   {"name": "K", "kind": "junction"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "J", "condition_actions": ["i = 0; y = 1.0"]},
            {"source": "J", "dest": "J", "guard": "i < 3",
             "condition_actions": ["y = y * u; i = i + 1"]},
            {"source": "J", "dest": "J", "guard": "i > 99"},
            {"source": "J", "dest": "K"},
        ],
    }
    program = compile_chart(chart)
    start = {k: jnp.asarray(v) for k, v in program.initial_fields().items()}

    def y_after_two(u):
        fields, _ = program.update(start, {"u": u})
        fields, _ = program.update(fields, {"u": u})
        return fields["y"]

    # y = u ** 3
    assert float(jax.jit(y_after_two)(2.0)) == 8.0
    assert np.allclose(jax.vmap(y_after_two)(jnp.array([1.0, 2.0, 3.0])), [1.0, 8.0, 27.0])
    assert float(jax.grad(y_after_two)(2.0)) == pytest.approx(12.0)


def test_the_later_forms_on_the_numpy_backend():
    jaxonomy.set_backend("numpy")
    rows, _, _ = _rows(_two_loops(26), [{"u": 0}] * 2, ("s", "held"))
    assert rows == [(0, False), (22, False)]
    rows, _, _ = _rows(_sender_after_listener(True), [{"u": 0}] * 2, ("n",))
    assert rows == [(0.0,), (1.0,)]
    rows, _, _ = _timed_rows(DWELL, [{"u": 0}] * 6, ("n",))
    assert rows[-1] == (3.0,)



# ---------------------------------------------------------------------------
# inner transitions, and a transition to the state that holds its source
# ---------------------------------------------------------------------------


def test_an_inner_transition_to_its_own_source_does_not_leave_it():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [N_OUT, {"name": "m", "dtype": "int32"}],
        "states": [{"name": "A", "entry": ["m = m + 1"], "exit": ["m = m + 100"]}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "A", "inner": True, "guard": "u > 0",
             "condition_actions": ["n = n + 1"]},
        ],
    }
    # the action runs in each update with u > 0; A is entered once, never left
    rows, _, _ = _rows(chart, [{"u": 1}, {"u": 1}, {"u": 0}, {"u": 1}], ("n", "m"))
    assert rows == [(0.0, 1), (1.0, 1), (1.0, 1), (2.0, 1)]


HOLDER = {
    "version": 1,
    "inputs": ["u"],
    "data": [{"name": "h", "dtype": "int32"}, {"name": "c", "dtype": "int32"}],
    "states": [
        {"name": "H", "entry": ["h = h + 1"], "exit": ["h = h + 100"]},
        {"name": "C1", "parent": "H", "entry": ["c = c + 1"]},
        {"name": "C2", "parent": "H"},
    ],
    "transitions": [
        {"default": True, "dest": "H"},
        {"default": True, "parent": "H", "dest": "C1"},
        {"source": "C1", "dest": "C2", "guard": "u == 1"},
        {"source": "C2", "dest": "H", "guard": "u == 2"},
        {"source": "C2", "dest": "H", "guard": "u == 3", "inner": True},
        {"source": "H", "dest": "H", "guard": "u == 4", "inner": True},
    ],
}


def test_a_transition_to_the_holder_leaves_it_unless_it_is_inner():
    steps = [{"u": u} for u in (0, 1, 2, 1, 3, 1, 4)]
    rows, program, fields = _rows(HOLDER, steps, ("h", "c"))
    assert rows == [
        (1, 1),    # the chart is entered: H, then its default child C1
        (1, 1),    # C1 -> C2
        (102, 2),  # C2 -> H, outer: C2 and H are left, H and C1 entered
        (102, 2),  # C1 -> C2
        (102, 3),  # C2 -> H, inner: C2 is left and C1 entered; H stays
        (102, 3),  # C1 -> C2
        (102, 4),  # H -> H, inner: the active child is left, the default entered
    ]
    assert program.active_names(fields["chart_active"]) == ["H", "C1"]


def test_an_inner_transition_that_ends_elsewhere_is_refused():
    chart = {**HOLDER, "states": HOLDER["states"] + [{"name": "Z"}]}
    chart["transitions"] = HOLDER["transitions"] + [
        {"source": "C1", "dest": "Z", "inner": True}
    ]
    with pytest.raises(ChartError, match="'Z' is none of these"):
        compile_chart(chart)


# ---------------------------------------------------------------------------
# how long a state has been active, and actions on an event
# ---------------------------------------------------------------------------

DWELL = {
    "version": 1,
    "inputs": ["u"],
    "data": [N_OUT, {"name": "m", "dtype": "int32"}],
    "states": [{"name": "A", "entry": ["m = updates_in(A)"]}, {"name": "B"}],
    "transitions": [
        {"default": True, "dest": "A"},
        {"source": "A", "dest": "B", "guard": "updates_in(A) >= 3"},
        {"source": "B", "dest": "A", "guard": "seconds_in(B) >= 2",
         "condition_actions": ["n = seconds_in(B) + 0.5 * updates_in(B) + updates_in(A)"]},
    ],
}


def test_the_updates_and_the_seconds_a_state_has_been_active():
    rows, program, fields = _timed_rows(DWELL, [{"u": 0}] * 7, ("n", "m"))
    # Update k is made at time k. A is entered in update 0 and has been
    # active for 1, 2, 3 updates in updates 1, 2, 3, where it is left for B.
    # B has been active for 2 seconds (and 2 updates) in update 5; A, not
    # active there, reads 0. A is entered again with its count at 0.
    assert rows == [(0.0, 0)] * 5 + [(3.0, 0), (3.0, 0)]
    assert program.active_names(fields["chart_active"]) == ["A"]
    assert fields["chart_updates_in"].tolist() == [1, 2]
    assert fields["chart_entered_at"].tolist() == [5.0, 3.0]
    with pytest.raises(ChartError, match="needs the time"):
        _rows(DWELL, [{"u": 0}] * 6, ("n",))


def test_time_in_a_state_at_the_blocks_period_and_as_a_located_guard():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "data": [N_OUT],
        "states": [{"name": "A"}, {"name": "B"}],
        "transitions": [
            {"default": True, "dest": "A"},
            {"source": "A", "dest": "B", "guard": "seconds_in(A) >= 0.35",
             "condition_actions": ["n = seconds_in(A)"]},
        ],
    }
    # sampled every 0.25: the first update with 0.35 s in A is at t = 0.5
    time, out = _simulate(chart, [library.Constant(0.0)], 1.0, dt=0.25, columns=["n"])
    assert out["n"][time > 0.6].tolist() == pytest.approx([0.5, 0.5])
    # woken by its guard: the moment is located
    _, out = _simulate(
        {**chart, "wake": "guard"}, [library.Constant(0.0)], 1.0, step=0.25, columns=["n"]
    )
    assert out["n"][-1] == pytest.approx(0.35, abs=1e-6)


def test_an_action_on_an_event_while_the_state_stays_active():
    chart = {
        "version": 1,
        "inputs": ["a", "b"],
        "data": [N_OUT, {"name": "m", "dtype": "int32"}],
        "triggers": [{"name": "ta", "input": "a"}, {"name": "tb", "input": "b"}],
        "states": [
            {
                "name": "S",
                "entry": ["m = m + 1"],
                "on": [
                    {"event": "ta", "actions": ["n = n + 1"]},
                    {"event": "tb", "actions": ["n = n + 10"]},
                ],
            }
        ],
        "transitions": [{"default": True, "dest": "S"}],
    }
    woke = [{"ta": True}, {"tb": True}, {"ta": True, "tb": True}, {"ta": True}]
    # the first wake enters the chart; then tb, then both, then ta
    rows, _, _ = _rows(chart, [{"a": 0, "b": 0}] * 4, ("n", "m"), woke=woke)
    assert rows == [(0.0, 1), (10.0, 1), (21.0, 1), (22.0, 1)]
    with pytest.raises(ChartError, match="'go' is not a trigger or a local event"):
        compile_chart(
            {**chart, "states": [{"name": "S", "on": [{"event": "go", "actions": ["n = 1"]}]}]}
        )


# ---------------------------------------------------------------------------
# what the compiler sets aside, and the numbers it chooses
# ---------------------------------------------------------------------------


def test_a_default_transition_of_a_parallel_state_is_noted_and_never_taken():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "decomposition": "parallel",
        "data": [N_OUT],
        "states": [{"name": "R1", "entry": ["n = n + 1"]}, {"name": "R2", "entry": ["n = n + 10"]}],
        "transitions": [{"default": True, "dest": "R2", "actions": ["n = n + 100"]}],
    }
    program = compile_chart(chart)
    assert program.notes == [
        "the chart is parallel, so all its children are entered and its default "
        "transition is never taken"
    ]
    rows, _, fields = _rows(chart, [{"u": 0}], ("n",))
    assert rows == [(11.0,)]
    assert program.active_names(fields["chart_active"]) == ["R1", "R2"]
    assert compile_chart(COUNT_TO_TWO).notes == []


def test_the_active_state_as_a_number_the_engine_chose():
    chart = {
        "version": 1,
        "inputs": ["u"],
        "states": [{"name": "Off"}, {"name": "On"}, {"name": "Fast", "parent": "On"},
                   {"name": "Slow", "parent": "On"}],
        "transitions": [
            {"default": True, "dest": "Off"},
            {"default": True, "parent": "On", "dest": "Slow"},
            {"source": "Off", "dest": "On", "guard": "u > 0"},
            {"source": "Slow", "dest": "Fast", "guard": "u > 1"},
        ],
        "active_state_outputs": [{"name": "mode"}, {"name": "gear", "of": "On"}],
    }
    # the children in document order, from 1; 0 while none is active
    rows, _, _ = _rows(chart, [{"u": 0}, {"u": 1}, {"u": 2}], ("mode", "gear"))
    assert rows == [(1, 0), (2, 2), (2, 1)]


def test_a_single_loop_held_by_its_bound_says_so_too():
    # the loop of _summing_loop, walked path by path: with three visits the
    # looping segment passes i < 4 a third time and is held
    rows, _, _ = _rows(
        {**_summing_loop(3), "bound_output": "held"}, [{"go": 0}, {"go": 1}], ("s", "held")
    )
    assert rows == [(0, False), (1, True)]
    rows, _, _ = _rows(
        {**_summing_loop(5), "bound_output": "held"}, [{"go": 0}, {"go": 1}], ("s", "held")
    )
    assert rows == [(0, False), (6, False)]
