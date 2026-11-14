# SPDX-License-Identifier: MIT

"""``StateMachine(record_coverage=True)``: the chart counts the transitions it
takes and reports each guard's outcome, on every execution path."""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.diagnostics import chart_coverage
from jaxonomy.framework.error import StaticError
from jaxonomy.library.state_machine import (
    ChartTransition,
    StateMachine,
    StateMachineData,
    StateMachineRegistry,
    StateMachineState,
)
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal


def _registry_chart(**kwargs):
    """s0 -(u > 1)-> s1 -(u > 2)-> s2 -(always)-> s0, outputs y = state."""
    registry = StateMachineRegistry()

    def to(dst):
        return [lambda u, y, dst=dst: {"y": float(dst)}]

    # one lambda per statement: the registry reads an unguarded exit's
    # `lambda ...: True` from its source line
    unguarded = lambda u, y: True  # noqa: E731
    exits = {
        0: [registry.make_transition(lambda u, y: u > 1.0, dst=1, actions=to(1))],
        1: [registry.make_transition(lambda u, y: u > 2.0, dst=2, actions=to(2))],
        2: [registry.make_transition(unguarded, dst=0, actions=to(0))],
    }
    init = registry.register_action(lambda u, y: {"y": 0.0})
    sm_data = StateMachineData(
        registry=registry,
        states={i: StateMachineState(name=f"s{i}", transitions=exits[i]) for i in exits},
        initial_state=0,
        initial_actions=[init],
    )
    return StateMachine(
        sm_data=sm_data, inputs=["u"], outputs=["y"], name="chart",
        record_coverage=True, **kwargs,
    )


def _ramp_run(chart, t_end=4.0, grid=0.05):
    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(library.Clock(name="clock"))
    builder.add(chart)
    builder.connect(clock.output_ports[0], chart.input_ports[0])
    diagram = builder.build()
    return jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=SimulatorOptions(max_major_steps=1000),
        recorded_signals=chart.coverage_signals(),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=grid
        ),
    )


def test_exit_transitions_of_a_chart_built_from_callables():
    chart = _registry_chart(time_mode="discrete", dt=0.1)
    assert chart.exit_transitions == [
        ChartTransition("s0 -> s1", "s0", "s1", "guard 2"),
        ChartTransition("s1 -> s2", "s1", "s2", "guard 3"),
        ChartTransition("s2 -> s0", "s2", "s0", None),
    ]
    assert chart.state_names == ["s0", "s1", "s2"]
    assert chart.initial_state_name == "s0"


@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_discrete_chart_counts_each_update_that_takes_an_exit(accelerate_with_jax):
    # u = t, one transition per update: s0 -> s1 at 1.1, s1 -> s2 at 2.1,
    # then round the loop at every update (s2's exit is unguarded):
    # s2 -> s0 at 2.2, 2.5, 2.8; s0 -> s1 at 2.3, 2.6, 2.9; s1 -> s2 at 2.4, 2.7.
    chart = _registry_chart(
        time_mode="discrete", dt=0.1, accelerate_with_jax=accelerate_with_jax
    )
    results = _ramp_run(chart, t_end=2.95)
    counts = np.asarray(results.outputs["chart.transition_counts"])
    np.testing.assert_array_equal(counts[-1], [4, 3, 3])
    np.testing.assert_array_equal(counts[0], [0, 0, 0])
    report = chart_coverage(chart, [results])
    assert not report.gaps
    # the unguarded exit is a transition, not a decision
    assert [d.name for d in report.decisions] == ["s0 -> s1", "s1 -> s2"]


def test_discrete_chart_counts_on_the_numpy_backend():
    jaxonomy.set_backend("numpy")
    chart = _registry_chart(time_mode="discrete", dt=0.1)
    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(library.Clock(name="clock"))
    builder.add(chart)
    builder.connect(clock.output_ports[0], chart.input_ports[0])
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 2.95),
        options=SimulatorOptions(max_major_steps=1000, math_backend="numpy"),
        recorded_signals=chart.coverage_signals(),
    )
    counts = np.asarray(results.outputs["chart.transition_counts"])
    np.testing.assert_array_equal(counts[-1], [4, 3, 3])


def test_guard_outcomes_mark_the_inactive_states():
    chart = _registry_chart(time_mode="discrete", dt=0.1)
    results = _ramp_run(chart, t_end=0.5)
    outcomes = np.asarray(results.outputs["chart.guard_outcomes"])
    # s0 active and u < 1: its guard false, the others not evaluated
    np.testing.assert_array_equal(outcomes, np.tile([0, -1, -1], (len(outcomes), 1)))


def test_a_batch_counts_one_run_per_member():
    smb = jaxonomy.StateMachineBuilder()
    off, on = smb.add_state("off"), smb.add_state("on")
    smb.set_initial_state(off)
    smb.add_transition(off, on, "cmd >= 1", ["y = 1.0"])
    chart = smb.build(name="chart", record_coverage=True)
    builder = jaxonomy.DiagramBuilder()
    cmd = builder.add(library.Step(0.0, 0.0, step_time=1.0, name="cmd"))
    builder.add(chart)
    builder.connect(cmd.output_ports[0], chart.input_ports[0])
    diagram = builder.build()
    batch = jaxonomy.simulate_batch(
        diagram,
        (0.0, 2.0),
        {"cmd.end_value": jnp.array([0.5, 2.0, 3.0])},
        options=SimulatorOptions(math_backend="jax", max_major_steps=50),
        recorded_signals=chart.coverage_signals(),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.1
        ),
    )
    report = chart_coverage(chart, [batch])
    assert report.runs == 3
    assert report.transitions[0].count == 2
    assert report.states[0].count == 3  # each member starts in off


def test_a_port_named_like_a_coverage_output_is_refused():
    smb = jaxonomy.StateMachineBuilder()
    a, b = smb.add_state("a"), smb.add_state("b")
    smb.set_initial_state(a)
    smb.add_transition(a, b, "u > 0", ["transition_counts = 1.0"])
    with pytest.raises(StaticError, match="coverage output"):
        smb.build(record_coverage=True)
    smb.build()  # the name is free without the option
