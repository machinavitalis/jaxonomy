# SPDX-License-Identifier: MIT
"""A traced chart whose actions write different outputs: each branch of the
action switch returns every output, the ones its action does not write
unchanged (Stateflow's data semantics), so the traced chart runs as the
untraced one does, bit for bit."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.strict_state_machine import compile_action, compile_guard
from jaxonomy.library.state_machine import StateMachineData, StateMachineRegistry, StateMachineState

DT, T_END = 1e-3, 1.2


def _chart(traced):
    """A tank's level controller, four states, each action assigning only what it changes."""
    inputs, outputs = ["level"], ["pump", "valve", "count"]
    states = [
        ("idle", [("level < 0.3", 1, ["pump = 1.0; count = count + 1"]),
                  ("level > 0.8", 2, ["valve = 2.0 * level - 0.6", "count = count + 1"])]),
        ("filling", [("level > 0.9 and count < 4", 3, ["pump = 0.0; valve = 1.0; count = count + 10"]),
                     ("level > 0.9", 0, ["pump = 0.0"])]),
        ("draining", [("level < 0.5", 0, ["valve = 0.0"])]),
        ("alarm", [("level < 0.7", 0, ["pump = 0.0; valve = 0.0"])]),
    ]
    registry = StateMachineRegistry()

    def action(text, entry=False):
        return compile_action(text, inputs, outputs, trace_safe_bool_ops=True, entry=entry)

    machine = {}
    for index, (name, exits) in enumerate(states):
        transitions = []
        for guard, dst, actions in exits:
            fn, _ = compile_guard(guard, inputs, outputs, trace_safe_bool_ops=True)
            transitions.append(registry.make_transition(fn, dst=dst, actions=[action(a) for a in actions]))
        machine[index] = StateMachineState(name=name, transitions=transitions)
    data = StateMachineData(registry=registry, states=machine, initial_state=0,
                            initial_actions=[registry.register_action(action("pump = 0.0; valve = 0.0; count = 0.0", True))])
    b = jaxonomy.DiagramBuilder()
    sm = b.add(lib.StateMachine(sm_data=data, dt=DT, inputs=inputs, outputs=outputs, time_mode="discrete",
                                accelerate_with_jax=traced, name="tank"))
    level = b.add(lib.Sine(amplitude=0.45, frequency=2 * np.pi * 1.5, bias=0.55, name="level"))
    b.connect(level.output_ports[0], sm.input_ports[0])
    return b.build(name="tank_chart"), sm


def _run(traced):
    d, sm = _chart(traced)
    res = jaxonomy.simulate(d, d.create_context(), (0.0, T_END),
                            recorded_signals={k: p for k, p in zip(("pump", "valve", "count"), sm.output_ports)})
    return {k: np.asarray(v) for k, v in res.outputs.items()}, np.asarray(res.time)


def test_a_traced_chart_whose_actions_write_different_outputs_runs_as_the_untraced_one():
    traced, t_traced = _run(True)
    plain, t_plain = _run(False)
    np.testing.assert_array_equal(t_traced, t_plain)
    for k in plain:
        np.testing.assert_array_equal(traced[k], plain[k], err_msg=k)
    # The chart went through its states: the pump ran, the valve opened, and the count rose.
    assert traced["pump"].max() == 1.0 and traced["valve"].max() > 0.5 and traced["count"][-1] >= 2
