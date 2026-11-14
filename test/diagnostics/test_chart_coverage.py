# SPDX-License-Identifier: MIT

"""Coverage of a state chart over a set of runs, read from the chart itself.

The chart's guards stay inside it as source strings: the chart is built with
``record_coverage=True``, which makes it count the transitions it takes and
report each guard's outcome, and ``chart_coverage`` reads states, transitions
and decisions from those two recorded signals.
"""

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.diagnostics import ChartCoverageReport, Waiver, chart_coverage
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.uq import Uniform, latin_hypercube_sample, scenario_coverage

pytestmark = pytest.mark.minimal

END = 6.0
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.05)

# What the inputs do and when: (time, level) steps of each input.
SUITE = {
    "ramp_up_and_down": {"cmd": [(1.0, 1.0), (2.0, 2.0), (3.0, 1.0), (4.0, 0.0)]},
    "standby_then_off": {"cmd": [(1.0, 1.0), (2.0, 0.0)]},
}
ADDED = {
    "trip_from_active_then_ack": {
        "cmd": [(1.0, 1.0), (2.0, 2.0)],
        "trip": [(3.0, 1.0), (4.0, 0.0)],
        "ack": [(5.0, 1.0)],
    },
    "trip_from_standby_then_ack": {
        "cmd": [(1.0, 1.0)],
        "trip": [(2.0, 1.0), (2.5, 0.0)],
        "ack": [(3.0, 1.0), (3.5, 0.0)],
    },
}
DEAD = "standby -> off (2)"
WAIVERS = [
    Waiver("transition", DEAD, "defensive: its guard is contradictory by construction"),
    Waiver("decision", DEAD, "same guard: never true by construction"),
]


def _mode_manager(**build_kwargs):
    smb = jaxonomy.StateMachineBuilder()
    off, standby, active, fault = (
        smb.add_state(n) for n in ("off", "standby", "active", "fault")
    )
    smb.set_initial_state(off)
    smb.add_transition(off, standby, "cmd >= 1", ["level = 1.0"])
    smb.add_transition(standby, active, "cmd >= 2", ["level = 2.0"])
    smb.add_transition(standby, fault, "trip > 0.5", ["level = -1.0"])
    smb.add_transition(standby, off, "cmd < 1", ["level = 0.0"])
    smb.add_transition(standby, off, "cmd < 1 and cmd >= 2", ["level = 0.0"])
    smb.add_transition(active, fault, "trip > 0.5", ["level = -1.0"])
    smb.add_transition(active, standby, "cmd < 2", ["level = 1.0"])
    smb.add_transition(fault, off, "ack > 0.5", ["level = 0.0"])
    return smb.build(name="modes", record_coverage=True, **build_kwargs)


def _staircase(builder, name, steps):
    """A piecewise-constant signal from 0 through the (time, level) steps."""
    if not steps:
        return builder.add(lib.Constant(0.0, name=name))
    adder = builder.add(lib.Adder(len(steps), name=name))
    level = 0.0
    for k, (t, value) in enumerate(steps):
        step = builder.add(
            lib.Step(0.0, value - level, step_time=t, name=f"{name}_{k}")
        )
        builder.connect(step.output_ports[0], adder.input_ports[k])
        level = value
    return adder


def _run(script, **build_kwargs):
    builder = jaxonomy.DiagramBuilder()
    chart = builder.add(_mode_manager(**build_kwargs))
    for port in chart.input_ports:
        source = _staircase(builder, port.name, script.get(port.name, []))
        builder.connect(source.output_ports[0], port)
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, END),
        options=SimulatorOptions(max_major_steps=2000),
        recorded_signals=chart.coverage_signals(),
        results_options=GRID,
    )
    return chart, results


def _gaps(report):
    return {(item.kind, item.name) for item in report.gaps}


def test_coverage_reads_states_transitions_decisions_and_scenarios():
    chart, first = _run(SUITE["ramp_up_and_down"])
    runs = [first] + [_run(s)[1] for s in list(SUITE.values())[1:]]

    before = chart_coverage(chart, runs)
    assert isinstance(before, ChartCoverageReport)
    assert _gaps(before) == {
        ("state", "fault"),
        ("transition", "standby -> fault"),
        ("transition", DEAD),
        ("transition", "active -> fault"),
        ("transition", "fault -> off"),
        ("decision", "standby -> fault"),
        ("decision", DEAD),
        ("decision", "active -> fault"),
        ("decision", "fault -> off"),
    }
    assert before.fraction("state") == pytest.approx(3 / 4)
    assert before.fraction("transition") == pytest.approx(4 / 8)
    assert before.fraction("decision") == pytest.approx(4 / 8)

    runs += [_run(s)[1] for s in ADDED.values()]
    after = chart_coverage(chart, runs, waivers=WAIVERS)
    assert not after.gaps
    for kind in ("state", "transition", "decision"):
        assert after.fraction(kind) == 1.0
    # The waived items count as covered by their waiver, and the report lists
    # each with its reason.
    waived = {(item.kind, item.name): item.waiver for item in after.waived}
    assert waived == {(w.kind, w.item): w.reason for w in WAIVERS}
    text = after.summary()
    for w in WAIVERS:
        assert w.reason in text
    # The chain at t=5 (fault -> off -> standby -> active in one instant) is
    # counted transition by transition.
    taken = {item.name: item.count for item in after.transitions}
    assert taken["fault -> off"] == 2
    assert taken["off -> standby"] == 6

    # Scenario coverage of a sampled campaign over its parameter box.
    box = {"gust.amplitude": (0.0, 4.0), "gust.length": (10.0, 100.0)}
    samples = latin_hypercube_sample(
        {k: Uniform(*b) for k, b in box.items()}, 16, jax.random.PRNGKey(0)
    )
    space = scenario_coverage(samples, box, cells=4)
    a = np.floor((np.asarray(samples["gust.amplitude"]) - 0.0) / 1.0).astype(int)
    b = np.floor((np.asarray(samples["gust.length"]) - 10.0) / 22.5).astype(int)
    assert space.n_cells == 16
    assert space.filled == len(set(zip(a, b)))
    assert space.fraction == pytest.approx(space.filled / 16)
    assert len(space.empty) == 16 - space.filled


def test_decision_outcomes_come_from_the_chart_guards():
    """The guards are source strings in the chart: no block outside it
    evaluates them, and each outcome is read from the chart's own signal."""
    chart, results = _run(SUITE["standby_then_off"])
    report = chart_coverage(chart, [results])
    decisions = {item.name: item for item in report.decisions}
    assert decisions["off -> standby"].guard == "cmd >= 1"
    assert decisions["off -> standby"].covered
    # standby was active with cmd = 1: 'cmd >= 2' seen false, never true
    assert not decisions["standby -> active"].covered
    assert "false" in decisions["standby -> active"].detail
    # fault never active: its guard was never evaluated
    assert decisions["fault -> off"].detail == "never evaluated"


def test_discrete_time_chart_has_the_same_coverage():
    script = ADDED["trip_from_active_then_ack"]
    chart, results = _run(script)
    agnostic = chart_coverage(chart, [results])
    chart, results = _run(script, time_mode="discrete", dt=0.1)
    discrete = chart_coverage(chart, [results])

    def covered(report):
        return {(i.kind, i.name) for i in report.items if i.covered}

    assert covered(discrete) == covered(agnostic)
    assert ("decision", "active -> fault") in covered(discrete)


def test_waiver_needs_a_reason_and_must_name_an_item():
    with pytest.raises(ValueError, match="reason"):
        Waiver("transition", DEAD, "  ")
    chart, results = _run(SUITE["standby_then_off"])
    with pytest.raises(ValueError, match="no transition"):
        chart_coverage(chart, [results], waivers=[Waiver("transition", "a -> b", "x")])


def test_a_chart_built_without_the_option_says_so():
    smb = jaxonomy.StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    smb.set_initial_state(a)
    smb.add_transition(a, b, "u > 0")
    chart = smb.build()
    with pytest.raises(ValueError, match="record_coverage=True"):
        chart.coverage_signals()
