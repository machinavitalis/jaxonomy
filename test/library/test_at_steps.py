# SPDX-License-Identifier: MIT

"""A discrete block with no period of its own updates at each major step
(`at_steps=True`); a block with neither a period nor the option is refused."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

H = 0.25


def _run(block, tf=1.0, h=H, n_inputs=1, extra=()):
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    blk = b.add(block)
    b.connect(clk.output_ports[0], blk.input_ports[0])
    for src in extra:
        s = b.add(src)
        b.connect(s.output_ports[0], blk.input_ports[1])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=SimulatorOptions(max_major_step_length=h),
        recorded_signals={"y": blk.output_ports[0]},
    )
    return np.asarray(r.time), np.asarray(r.outputs["y"])


def test_zero_order_hold_holds_the_input_of_each_major_step():
    t, y = _run(library.ZeroOrderHold(at_steps=True, initial_value=-1.0))
    np.testing.assert_allclose(t, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-9)
    # y(t_k) = u(t_k) = t_k; the sample at the end of the run, which starts
    # no step, shows the last step's output
    np.testing.assert_allclose(y, [0.0, 0.25, 0.5, 0.75, 0.75], atol=1e-9)


def test_unit_delay_at_steps_is_the_input_one_step_back():
    t, y = _run(library.UnitDelay(initial_state=-1.0, at_steps=True))
    np.testing.assert_allclose(y, [-1.0, 0.0, 0.25, 0.5, 0.5], atol=1e-9)


def test_enabled_subsystem_hold_at_steps():
    # Enabled for t < 0.6 through a Step; the output holds u at the last step
    # it was enabled: 0.5.
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(library.Gain(1.0))
    inner.export_input(g.input_ports[0])
    inner.export_output(g.output_ports[0])
    en = library.EnabledSubsystem(
        inner.build(), n_inputs=1, mode="hold", at_steps=True, initial_value=-1.0
    )
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    gate = b.add(library.Step(start_value=1.0, end_value=0.0, step_time=0.6))
    blk = b.add(en)
    b.connect(gate.output_ports[0], blk.input_ports[0])
    b.connect(clk.output_ports[0], blk.input_ports[1])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.5),
        options=SimulatorOptions(max_major_step_length=H),
        recorded_signals={"y": blk.output_ports[0]},
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    # enabled: tracks the clock; disabled from 0.6: holds the last snapshot
    np.testing.assert_allclose(y[t < 0.6], t[t < 0.6], atol=1e-9)
    np.testing.assert_allclose(y[t > 0.7], 0.5, atol=1e-9)


def test_enabled_subsystem_hold_still_needs_a_period_by_default():
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(library.Gain(1.0))
    inner.export_input(g.input_ports[0])
    inner.export_output(g.output_ports[0])
    sub = inner.build()
    with pytest.raises(ValueError, match="hold_period.*at_steps"):
        library.EnabledSubsystem(sub, n_inputs=1, mode="hold")
    with pytest.raises(ValueError, match="no hold_period"):
        library.EnabledSubsystem(
            sub, n_inputs=1, mode="hold", hold_period=0.1, at_steps=True
        )


def _flat_machine(**kw):
    from jaxonomy.library.state_machine import (
        StateMachine, StateMachineData, StateMachineRegistry, StateMachineState,
    )

    registry = StateMachineRegistry()
    off_t0 = registry.make_transition(
        lambda in_0, out_0: in_0 > 0.4,
        dst=1,
        actions=[lambda in_0, out_0: {"out_0": 1}],
    )
    off = StateMachineState(name="off", transitions=[off_t0])
    on = StateMachineState(name="on", transitions=[])
    action_id = registry.register_action(lambda in_0, out_0: {"out_0": 0})
    data = StateMachineData(
        registry=registry, states={0: off, 1: on}, initial_state=0,
        initial_actions=[action_id],
    )
    return StateMachine(
        sm_data=data, inputs=["in_0"], outputs=["out_0"], time_mode="discrete", **kw
    )


def test_flat_state_machine_with_no_period_updates_at_each_major_step():
    t, y = _run(_flat_machine(at_steps=True))
    # the clock passes 0.4 between the 0.25 and 0.5 steps: taken at 0.5
    np.testing.assert_allclose(y, [0.0, 0.0, 1.0, 1.0, 1.0], atol=1e-9)


def test_flat_state_machine_with_no_period_is_refused_by_default():
    from jaxonomy.framework.error import BlockInitializationError

    with pytest.raises(BlockInitializationError, match="at_steps=True"):
        _flat_machine()


CHART = {
    "version": 1,
    "inputs": ["t"],
    "wake": "period",
    "data": [{"name": "n", "dtype": "int32"}],
    "states": [{"name": "A", "during": ["n = n + 1"]}],
    "transitions": [{"default": True, "dest": "A"}],
}


def test_chart_woken_on_a_period_it_does_not_have_wakes_at_each_step():
    sm = library.StateMachine.from_chart(CHART, at_steps=True)
    b = jaxonomy.DiagramBuilder()
    clk, sm = b.add(library.Clock()), b.add(sm)
    b.connect(clk.output_ports[0], sm.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0),
        options=SimulatorOptions(max_major_step_length=H),
        recorded_signals={"n": sm.output_ports[0]},
    )
    # entered at 0; the during action runs at the 3 steps after it (0.25..0.75)
    assert int(np.asarray(r.outputs["n"])[-1]) == 3


def test_chart_with_a_period_wake_and_no_period_is_refused_by_default():
    from jaxonomy.library.state_chart import ChartError

    with pytest.raises(ChartError, match="'period'"):
        library.StateMachine.from_chart(CHART)


def test_at_steps_and_dt_are_exclusive():
    with pytest.raises(BlockParameterError, match="exclusive"):
        library.ZeroOrderHold(0.1, at_steps=True)
    with pytest.raises(BlockParameterError, match="exclusive"):
        library.UnitDelay(0.1, 0.0, at_steps=True)


def test_a_block_with_no_period_and_no_option_is_refused_by_name():
    with pytest.raises(BlockParameterError, match="ZeroOrderHold has no sample time"):
        library.ZeroOrderHold()
    with pytest.raises(BlockParameterError, match="UnitDelay has no sample time"):
        library.UnitDelay(initial_state=0.0)


def test_periodic_blocks_unchanged():
    t, y = _run(library.ZeroOrderHold(0.5), h=None) if False else _run(
        library.ZeroOrderHold(0.5), h=0.5, tf=1.0
    )
    np.testing.assert_allclose(y, [0.0, 0.5, 1.0], atol=1e-9)
