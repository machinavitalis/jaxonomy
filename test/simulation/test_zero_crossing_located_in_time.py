# SPDX-License-Identifier: MIT

"""A zero crossing on a time-driven signal is located at its time, whatever
the horizon and major step length, with or without continuous state in the
diagram.  Without continuous state no ODE step bounds the interval, so the
crossing is bisected on time alone."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

HORIZONS = [6.0, 60.0, 600.0]
MAX_MAJOR_STEP_LENGTHS = [None, 0.7, 7.0]


def _tolerance(tf, options):
    # Bisection narrows the bracket, at most the whole span, by a factor of two
    # per iteration; integer time adds one tick.
    return tf / 2**options.zc_bisection_loop_count + 1e-12


def _add_unrelated_state(builder):
    one = builder.add(library.Constant(1.0, name="one"))
    x = builder.add(library.Integrator(0.0, name="x"))
    builder.connect(one.output_ports[0], x.input_ports[0])


def _switch_time(builder, port, tf, options, with_state):
    d = builder.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf), options=options, recorded_signals={"y": port}
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    assert y[-1] > 0.5, "the switch never happened"
    k = int(np.argmax(y > 0.5))
    if not with_state:
        # The step ends at the crossing and records the value just before it.
        assert t[k] - t[k - 1] <= _tolerance(tf, options)
    return t[k]


@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("max_major_step_length", MAX_MAJOR_STEP_LENGTHS)
@pytest.mark.parametrize("tf", HORIZONS)
def test_time_guard_fires_at_its_time(tf, max_major_step_length, with_state):
    smb = jaxonomy.StateMachineBuilder()
    standby, off = smb.add_state("standby"), smb.add_state("off")
    standby.on_entry = ["mode = 0.0"]
    off.on_entry = ["mode = 1.0"]
    smb.set_initial_state(standby)
    smb.add_transition(standby, off, guard="t >= 2.0")
    chart = smb.build(name="chart")
    b = jaxonomy.DiagramBuilder()
    clock = b.add(library.Clock(name="clock"))
    b.add(chart)
    b.connect(clock.output_ports[0], chart.input_ports[0])
    if with_state:
        _add_unrelated_state(b)
    options = SimulatorOptions(max_major_step_length=max_major_step_length)
    mode = [p for p in chart.output_ports if p.name == "mode"][0]
    t_switch = _switch_time(b, mode, tf, options, with_state)
    assert abs(t_switch - 2.0) <= _tolerance(tf, options)


@pytest.mark.parametrize("tf", HORIZONS)
def test_relay_on_clock_switches_at_its_threshold_without_continuous_state(tf):
    b = jaxonomy.DiagramBuilder()
    clock = b.add(library.Clock(name="clock"))
    relay = b.add(library.Relay(2.0, 2.0, 1.0, 0.0, 0.0, name="relay"))
    b.connect(clock.output_ports[0], relay.input_ports[0])
    options = SimulatorOptions()
    t_switch = _switch_time(b, relay.output_ports[0], tf, options, with_state=False)
    assert abs(t_switch - 2.0) <= _tolerance(tf, options)


class _Threshold(jaxonomy.LeafSystem):
    """A bare zero crossing of its input through a level, with no reset map;
    a mode records that it fired."""

    def __init__(self, level, name=None):
        super().__init__(name=name)
        self.declare_input_port()
        self.declare_default_mode(0)
        self.declare_mode_output()
        self.declare_zero_crossing(
            lambda _t, _s, u, **_p: u - level,
            direction="negative_then_non_negative",
            start_mode=0,
            end_mode=1,
        )


@pytest.mark.parametrize("tf", HORIZONS)
def test_zero_crossing_on_clock_signal_located_without_continuous_state(tf):
    b = jaxonomy.DiagramBuilder()
    clock = b.add(library.Clock(name="clock"))
    gain = b.add(library.Gain(0.5, name="half"))  # crosses 1.0 at t = 2.0
    level = b.add(_Threshold(1.0, name="level"))
    b.connect(clock.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], level.input_ports[0])
    options = SimulatorOptions()
    t_switch = _switch_time(b, level.output_ports[0], tf, options, with_state=False)
    assert abs(t_switch - 2.0) <= _tolerance(tf, options)
