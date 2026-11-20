# SPDX-License-Identifier: MIT

"""A continuous signal a discrete block reads through a feed-through block.

A 1 kHz ``PIDDiscrete`` reading a continuous plant through an ``Adder``
samples the plant at its own period, as if wired to it directly; the rate
check reports it where the plant's signal enters the adder, naming the
block that samples it. A ``ZeroOrderHold`` is a declared sampler: a
continuous signal into it, directly or through a feed-through block, is
the hold a crossing asks for.
"""

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.rate_groups import (
    RateMismatchError,
    detect_rate_mismatches,
    rate_summary_dot,
)

pytestmark = pytest.mark.minimal

TS, TS_OUTER = 1e-3, 1e-2


def _loop(sampler=True, hold=True):
    """A 100 Hz reference brought to 1 kHz, a 1 kHz PI around a continuous
    plant, with the plant's output sampled and the controller's held."""
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Step(start_value=0.0, end_value=1.0, step_time=0.0123, name="ref"))
    outer = b.add(lib.ZeroOrderHold(TS_OUTER, name="outer_zoh"))
    to_fast = b.add(lib.RateTransition(input_dt=TS_OUTER, output_dt=TS, name="rt"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    ctrl = b.add(lib.PIDDiscrete(dt=TS, kp=0.5, ki=5.0, kd=0.0, name="ctrl"))
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    b.connect(ref.output_ports[0], outer.input_ports[0])
    b.connect(outer.output_ports[0], to_fast.input_ports[0])
    b.connect(to_fast.output_ports[0], err.input_ports[0])
    if sampler:
        s = b.add(lib.ZeroOrderHold(TS, name="sampler"))
        b.connect(plant.output_ports[0], s.input_ports[0])
        b.connect(s.output_ports[0], err.input_ports[1])
    else:
        b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], ctrl.input_ports[0])
    if hold:
        h = b.add(lib.ZeroOrderHold(TS, name="hold"))
        b.connect(ctrl.output_ports[0], h.input_ports[0])
        b.connect(h.output_ports[0], plant.input_ports[0])
    else:
        b.connect(ctrl.output_ports[0], plant.input_ports[0])
    return b.build()


def _strict(diagram):
    jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.01),
        options=SimulatorOptions(check_rate_transitions="error"),
    )


def test_a_sampled_loop_with_its_sampler_and_hold_passes_the_strict_check():
    _strict(_loop())


def test_a_plant_read_through_an_adder_is_a_crossing_named_with_its_reader():
    diagram = _loop(sampler=False)
    diagram.create_context()
    mismatches = detect_rate_mismatches(diagram, on_mismatch="collect")
    # Only the plant's entry into the adder: the 1 kHz reference into the
    # same adder is at the reader's rate.
    assert [(m.src_system_name, m.dst_system_name) for m in mismatches] == [
        ("plant", "err")
    ]
    (m,) = mismatches
    assert m.sampled_by == "ctrl"
    assert "'ctrl'" in m.describe()
    with pytest.raises(RateMismatchError, match="plant.*err.*ctrl"):
        _strict(diagram)
    assert "rate mismatch" in [
        line for line in rate_summary_dot(diagram).splitlines()
        if '"plant" -> "err"' in line
    ][0]


def test_a_controller_wired_straight_into_the_plant_still_fails():
    with pytest.raises(RateMismatchError, match="ctrl.*plant"):
        _strict(_loop(hold=False))


@pytest.mark.parametrize("through_a_gain", [False, True])
def test_a_hold_that_samples_a_continuous_plant_is_accepted(through_a_gain):
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    hold = b.add(lib.ZeroOrderHold(TS, name="hold"))
    if through_a_gain:
        ctl = b.add(lib.Gain(1.0, name="ctl"))
        b.connect(plant.output_ports[0], ctl.input_ports[0])
        b.connect(ctl.output_ports[0], hold.input_ports[0])
    else:
        b.connect(plant.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], plant.input_ports[0])
    _strict(b.build())


def test_a_hold_read_at_another_rate_is_still_a_crossing():
    # The plant sampled at 10 ms for a 50 ms controller: the hold declares a
    # sampling, but not at the rate that reads it.
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    hold = b.add(lib.ZeroOrderHold(1e-2, name="hold"))
    ctrl = b.add(lib.PIDDiscrete(dt=5e-2, kp=1.0, ki=0.0, kd=0.0, name="ctrl"))
    out = b.add(lib.ZeroOrderHold(5e-2, name="out"))
    b.connect(plant.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], ctrl.input_ports[0])
    b.connect(ctrl.output_ports[0], out.input_ports[0])
    b.connect(out.output_ports[0], plant.input_ports[0])
    d = b.build()
    d.create_context()
    pairs = {(m.src_system_name, m.dst_system_name)
             for m in detect_rate_mismatches(d, on_mismatch="collect")}
    assert ("plant", "hold") in pairs


def _slow_sensor_loop(bridge):
    # The plant sampled at 1 s by a hold (a slow sensor), its value carried
    # to a 10 ms controller by an explicit rate transition, or read directly.
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    hold = b.add(lib.ZeroOrderHold(1.0, name="hold"))
    ctrl = b.add(lib.PIDDiscrete(dt=1e-2, kp=1.0, ki=0.0, kd=0.0, name="ctrl"))
    out = b.add(lib.ZeroOrderHold(1e-2, name="out"))
    b.connect(plant.output_ports[0], hold.input_ports[0])
    if bridge:
        rt = b.add(lib.RateTransition(input_dt=1.0, output_dt=1e-2, name="rt"))
        b.connect(hold.output_ports[0], rt.input_ports[0])
        b.connect(rt.output_ports[0], ctrl.input_ports[0])
    else:
        b.connect(hold.output_ports[0], ctrl.input_ports[0])
    b.connect(ctrl.output_ports[0], out.input_ports[0])
    b.connect(out.output_ports[0], plant.input_ports[0])
    d = b.build()
    d.create_context()
    return d


def test_a_hold_read_through_an_explicit_rate_transition_is_its_sampler():
    from jaxonomy.simulation.rate_groups import _find_rate_crossings

    d = _slow_sensor_loop(bridge=True)
    assert detect_rate_mismatches(d, on_mismatch="collect") == []
    bridged = []
    _find_rate_crossings(d.connection_map, bridged=bridged)
    assert ("hold", "plant") in {(dst[0].name, src[0].name) for dst, src in bridged}
    _strict(d)


def test_the_same_hold_read_directly_by_another_rate_is_still_a_crossing():
    pairs = {(m.src_system_name, m.dst_system_name)
             for m in detect_rate_mismatches(_slow_sensor_loop(bridge=False), on_mismatch="collect")}
    assert ("plant", "hold") in pairs
