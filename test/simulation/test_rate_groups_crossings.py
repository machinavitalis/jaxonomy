# SPDX-License-Identifier: MIT

"""``detect_rate_mismatches`` (the ``check_rate_transitions`` check):
periods set in ``initialize()``, crossings through memoryless blocks,
and an explicit ``ZeroOrderHold`` that bridges two rates.
"""

from __future__ import annotations

import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework import LeafSystem
from jaxonomy.framework.error import StaticError
from jaxonomy.library import Adder, Constant, PIDDiscrete, UnitDelay, ZeroOrderHold
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.rate_groups import RateMismatchError, detect_rate_mismatches


pytestmark = pytest.mark.minimal

SLOW, FAST = 0.01, 0.001


def _pid(dt, name):
    return PIDDiscrete(dt=dt, kp=1.0, ki=0.0, kd=0.0, name=name)


def _pid_chain():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    slow = builder.add(_pid(SLOW, "slow"))
    fast = builder.add(_pid(FAST, "fast"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], fast.input_ports[0])
    return builder.build()


def _pairs(mismatches):
    return [(m.src_system_name, m.dst_system_name) for m in mismatches]


def test_detect_before_create_context_sees_periods_set_in_initialize():
    diagram = _pid_chain()
    before = detect_rate_mismatches(diagram, on_mismatch="collect")
    diagram.create_context()
    after = detect_rate_mismatches(diagram, on_mismatch="collect")
    assert _pairs(before) == _pairs(after) == [("slow", "fast")]


class _CountingDelay(UnitDelay):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initialize_calls = 0

    def initialize(self, **params):
        self.initialize_calls += 1
        super().initialize(**params)


def test_detect_after_create_context_does_not_initialize_again():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    delay = builder.add(_CountingDelay(dt=SLOW, initial_state=0.0, name="delay"))
    builder.connect(src.output_ports[0], delay.input_ports[0])
    diagram = builder.build()
    diagram.create_context()
    calls = delay.initialize_calls
    detect_rate_mismatches(diagram, on_mismatch="collect")
    assert delay.initialize_calls == calls


class _BrokenInitialize(LeafSystem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        self._update_idx = self.declare_periodic_update()

    def initialize(self, **params):
        raise RuntimeError("bad table")


def test_detect_names_the_block_whose_initialize_fails():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    broken = builder.add(_BrokenInitialize(name="broken"))
    builder.connect(src.output_ports[0], broken.input_ports[0])
    diagram = builder.build()
    with pytest.raises(StaticError, match="'broken'.*bad table"):
        detect_rate_mismatches(diagram, on_mismatch="collect")


def test_detect_reports_crossing_through_memoryless_block():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    one = builder.add(Constant(1.0, name="one"))
    slow = builder.add(_pid(SLOW, "slow"))
    add = builder.add(Adder(2, name="add"))
    fast = builder.add(_pid(FAST, "fast"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], add.input_ports[0])
    builder.connect(one.output_ports[0], add.input_ports[1])
    builder.connect(add.output_ports[0], fast.input_ports[0])
    diagram = builder.build()

    (mismatch,) = detect_rate_mismatches(diagram, on_mismatch="collect")
    assert (mismatch.src_system_name, mismatch.dst_system_name) == ("add", "fast")
    assert mismatch.src_sample_time.period == SLOW
    assert "inherited" in mismatch.describe()


def test_detect_reports_slow_input_into_fast_junction():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    ref = builder.add(_pid(SLOW, "ref"))
    err = builder.add(Adder(2, operators="+-", name="err"))
    ctrl = builder.add(_pid(FAST, "ctrl"))
    meas = builder.add(UnitDelay(dt=FAST, initial_state=0.0, name="meas"))
    builder.connect(src.output_ports[0], ref.input_ports[0])
    builder.connect(ref.output_ports[0], err.input_ports[0])
    builder.connect(meas.output_ports[0], err.input_ports[1])
    builder.connect(err.output_ports[0], ctrl.input_ports[0])
    builder.connect(ctrl.output_ports[0], meas.input_ports[0])
    diagram = builder.build()

    assert _pairs(detect_rate_mismatches(diagram, on_mismatch="collect")) == [
        ("ref", "err")
    ]


def test_memoryless_block_reading_continuous_signal_stays_universal():
    """``err = ref - plant`` with a continuous plant: no discrete crossing."""
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    ref = builder.add(_pid(SLOW, "ref"))
    err = builder.add(Adder(2, operators="+-", name="err"))
    ctrl = builder.add(_pid(FAST, "ctrl"))
    plant = builder.add(library.Integrator(0.0, name="plant"))
    builder.connect(src.output_ports[0], ref.input_ports[0])
    builder.connect(ref.output_ports[0], err.input_ports[0])
    builder.connect(plant.output_ports[0], err.input_ports[1])
    builder.connect(err.output_ports[0], ctrl.input_ports[0])
    builder.connect(ctrl.output_ports[0], plant.input_ports[0])
    diagram = builder.build()

    pairs = _pairs(detect_rate_mismatches(diagram, on_mismatch="collect"))
    assert ("ref", "err") not in pairs
    assert ("err", "ctrl") not in pairs


def _slow_hold_fast(through_gain):
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(1.0, name="src"))
    slow = builder.add(_pid(SLOW, "slow"))
    hold = builder.add(ZeroOrderHold(dt=FAST, name="hold"))
    fast = builder.add(_pid(FAST, "fast"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], hold.input_ports[0])
    if through_gain:
        gain = builder.add(library.Gain(2.0, name="gain"))
        builder.connect(hold.output_ports[0], gain.input_ports[0])
        builder.connect(gain.output_ports[0], fast.input_ports[0])
    else:
        builder.connect(hold.output_ports[0], fast.input_ports[0])
    return builder.build()


@pytest.mark.parametrize("through_gain", [False, True], ids=["direct", "via_gain"])
def test_explicit_zero_order_hold_bridge_passes_strict_check(through_gain):
    diagram = _slow_hold_fast(through_gain)
    assert detect_rate_mismatches(diagram, on_mismatch="collect") == []
    jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 0.02),
        options=SimulatorOptions(check_rate_transitions="error"),
    )


def test_strict_check_still_rejects_the_unbridged_chain():
    diagram = _pid_chain()
    with pytest.raises(RateMismatchError, match="'slow.out\\[0\\]'.*'fast.in\\[0\\]'"):
        jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, 0.02),
            options=SimulatorOptions(check_rate_transitions="error"),
        )


def test_rate_view_draws_an_explicit_hold_that_bridges_two_rates_as_a_bridge():
    from jaxonomy.simulation.rate_groups import rate_summary_dot

    b = jaxonomy.DiagramBuilder()
    plant = b.add(library.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    sampler = b.add(library.ZeroOrderHold(1e-3, name="sampler"))
    ctl = b.add(library.PIDDiscrete(dt=1e-3, kp=1.0, ki=0.0, kd=0.0, name="ctl"))
    hold = b.add(library.ZeroOrderHold(1e-3, name="hold"))
    b.connect(plant.output_ports[0], sampler.input_ports[0])
    b.connect(sampler.output_ports[0], ctl.input_ports[0])
    b.connect(ctl.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], plant.input_ports[0])
    d = b.build()
    d.create_context()
    edges = {
        line.split("[")[0].strip(): line
        for line in rate_summary_dot(d).splitlines()
        if "->" in line
    }
    # The continuous plant sampled at 1 kHz is a crossing the hold bridges.
    assert 'label="rate transition"' in edges['"plant" -> "sampler"']
    # Same-rate wiring stays a plain edge.
    assert "label=" not in edges['"sampler" -> "ctl"']
