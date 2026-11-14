# SPDX-License-Identifier: MIT

"""``SimulatorOptions(sliding_mode=True)``: a chattering relay-type switch is
held on its switching surface with Filippov's sliding motion.

The thermostat below heats with 5 W when below its 20 °C set point and loses
``0.1 (T - 10)``: at the set point the heater-off field cools at 1 °C/s and the
heater-on field warms at 4 °C/s, so a zero-hysteresis relay chatters there
and the sliding motion holds ``T = 20`` with the heater on a fraction
``1 / (1 + 4) = 0.2`` of the time.
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import EarlyStopWarning, SimulatorOptions

pytestmark = pytest.mark.minimal


def _thermostat(set_point=None, hysteresis=0.0):
    b = jaxonomy.DiagramBuilder()
    T = b.add(lib.Integrator(25.0, name="T"))
    loss = b.add(lib.Gain(-0.1, name="loss"))
    amb = b.add(lib.Constant(1.0, name="ambient"))
    sp = b.add(set_point if set_point is not None else lib.Constant(20.0, name="T_set"))
    err = b.add(lib.Adder(2, operators="+-", name="error"))
    bal = b.add(lib.Adder(3, operators="+++", name="bal"))
    rl = b.add(lib.Relay(hysteresis, -hysteresis, 5.0, 0.0, 0.0, name="thermostat"))
    b.connect(T.output_ports[0], loss.input_ports[0])
    b.connect(sp.output_ports[0], err.input_ports[0])
    b.connect(T.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], rl.input_ports[0])
    b.connect(loss.output_ports[0], bal.input_ports[0])
    b.connect(amb.output_ports[0], bal.input_ports[1])
    b.connect(rl.output_ports[0], bal.input_ports[2])
    b.connect(bal.output_ports[0], T.input_ports[0])
    return b.build(), T


def _run(diagram, T, tf=60.0, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, tf),
            options=SimulatorOptions(**options) if options else None,
            recorded_signals={"T": T.output_ports[0]},
        )
    stops = [w for w in caught if issubclass(w.category, EarlyStopWarning)]
    return res, stops


# BDF localizes the switching from its interpolating polynomial, to within
# its tolerance (rtol 1e-6 of 20 °C), where Dopri5's dense output is exact.
@pytest.mark.parametrize("method, band", [("dopri5", 1e-6), ("bdf", 1e-4)])
def test_relay_thermostat_slides_at_its_set_point_to_the_horizon(method, band):
    d, T = _thermostat()
    res, stops = _run(d, T, sliding_mode=True, ode_solver_method=method)
    t, temp = np.asarray(res.time), np.asarray(res.outputs["T"])
    assert t[-1] == 60.0
    assert not stops and res.early_stop is None
    # T reaches 20 °C at t = 10 ln((25 - 10) / (20 - 10)) = 4.0546 s and slides.
    sliding = t >= 4.06
    assert sliding.sum() >= 2
    assert np.max(np.abs(temp[sliding] - 20.0)) < band
    (rec,) = res.sliding
    assert rec.block == "thermostat"
    assert rec.modes == ("OFF", "ON")
    assert rec.start == pytest.approx(4.0546, abs=1e-3)
    assert rec.end is None  # still sliding at the horizon
    assert rec.duration == pytest.approx(60.0 - rec.start, abs=1e-6)
    assert rec.entries == 1
    assert rec.duty == pytest.approx(0.2, abs=band)


@pytest.mark.parametrize("method, band", [("dopri5", 1e-6), ("bdf", 1e-4)])
def test_default_holds_a_chattering_switch_and_reports_it(method, band):
    """By default a switch found chattering slides from then on: the run
    reaches its horizon at the set point, with a bounded number of events,
    and one warning names the block, the time and the switchings before."""
    from jaxonomy.simulation import SlidingModeWarning
    from jaxonomy.simulation.sliding_mode import CHATTER_SWITCHES

    d, T = _thermostat()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 60.0),
            options=SimulatorOptions(ode_solver_method=method, record_event_times=True),
            recorded_signals={"T": T.output_ports[0]},
        )
    t, temp = np.asarray(res.time), np.asarray(res.outputs["T"])
    assert t[-1] == 60.0 and res.early_stop is None
    assert np.max(np.abs(temp[t >= 4.06] - 20.0)) < band
    (rec,) = res.sliding
    assert rec.chattering and rec.block == "thermostat"
    assert rec.switchings == CHATTER_SWITCHES
    assert rec.start == pytest.approx(4.0546, abs=1e-3)
    assert rec.duty == pytest.approx(0.2, abs=band)
    # Every switching that fired is a counted one: no event was dropped.
    fired = sum(len(v) for v in res.event_times.values())
    assert fired <= CHATTER_SWITCHES + 1
    (warning,) = [w for w in caught if issubclass(w.category, SlidingModeWarning)]
    msg = str(warning.message)
    assert "thermostat" in msg and "4.0546" in msg and f"{CHATTER_SWITCHES} switchings" in msg
    assert "sliding solution" in msg and "sliding_mode=False" in msg
    assert not [w for w in caught if issubclass(w.category, EarlyStopWarning)]


def test_without_sliding_the_chattering_run_stops_and_names_the_default():
    d, T = _thermostat()
    res, stops = _run(d, T, sliding_mode=False)
    assert res.time[-1] < 5.0
    assert res.sliding is None
    assert len(stops) == 1
    assert "sliding_mode=...) at its default" in str(stops[0].message)
    assert res.early_stop.reason == "max_major_steps"


def test_frozen_switch_report_names_the_sliding_option():
    d, T = _thermostat()
    res, stops = _run(d, T, zeno_protection_enabled=True, sliding_mode=False)
    assert res.early_stop.reason == "switching"
    assert "sliding_mode=...) at its default" in res.early_stop.message


def test_sliding_switch_is_released_when_its_set_point_steps():
    # At t = 20 the set point steps to 30 °C: the relay leaves the surface
    # with the heater on, heats to 30 °C and slides there (duty 2 / 5).
    step = lib.Step(start_value=20.0, end_value=30.0, step_time=20.0, name="T_set")
    d, T = _thermostat(set_point=step)
    res, stops = _run(d, T, sliding_mode=True)
    t, temp = np.asarray(res.time), np.asarray(res.outputs["T"])
    assert t[-1] == 60.0 and not stops
    at_20 = (t >= 4.06) & (t < 20.0)
    assert np.max(np.abs(temp[at_20] - 20.0)) < 1e-6
    # Heater on from 20 °C: T = 60 - 40 exp(-0.1 (t - 20)) reaches 30 °C at
    # t = 20 + 10 ln(4/3).
    t_30 = 20.0 + 10.0 * np.log(4.0 / 3.0)
    heating = (t > 20.0) & (t < t_30 - 1e-3)
    np.testing.assert_allclose(
        temp[heating], 60.0 - 40.0 * np.exp(-0.1 * (t[heating] - 20.0)), atol=1e-5
    )
    at_30 = t >= t_30 + 1e-3
    assert np.max(np.abs(temp[at_30] - 30.0)) < 1e-6
    (rec,) = res.sliding
    assert rec.entries == 2
    assert rec.start == pytest.approx(4.0546, abs=1e-3)
    assert rec.duration == pytest.approx(60.0 - 4.0546 - (t_30 - 20.0), abs=1e-3)
    assert rec.duty == pytest.approx(0.4, abs=1e-6)


def test_sliding_switch_is_released_when_its_heater_cannot_keep_up():
    # From t = 10 the set point rises at 1 °C/s. The heater keeps T on it
    # until T = 50 °C (at t = 40), where the heater-on rate -0.1 T + 6 falls
    # to 1 °C/s; from there the relay stays on and T lags behind.
    ramp = lib.Ramp(start_value=20.0, slope=1.0, start_time=10.0, name="T_set")
    d, T = _thermostat(set_point=ramp)
    res, stops = _run(d, T, sliding_mode=True)
    t, temp = np.asarray(res.time), np.asarray(res.outputs["T"])
    assert t[-1] == 60.0 and not stops
    # The ramp's own kink at t = 10 s has no event, so the step across it
    # leaves T a few solver tolerances (rtol 1e-6 of 30 °C) off the set point.
    tracking = (t > 10.5) & (t < 39.5)
    np.testing.assert_allclose(temp[tracking], 10.0 + t[tracking], atol=1e-4)
    np.testing.assert_allclose(temp[-1], 60.0 - 10.0 * np.exp(-0.1 * 20.0), atol=1e-4)
    (rec,) = res.sliding
    assert rec.end == pytest.approx(40.0, abs=1e-3)  # the release is localized
    assert rec.duty == pytest.approx(1.0, abs=1e-6)


def test_sliding_mode_leaves_a_relay_with_hysteresis_alone():
    d, T = _thermostat(hysteresis=0.5)
    plain, _ = _run(d, T, tf=30.0, max_major_steps=4000)
    slid, _ = _run(d, T, tf=30.0, max_major_steps=4000, sliding_mode=True)
    assert slid.sliding == ()
    np.testing.assert_allclose(
        np.asarray(slid.outputs["T"]), np.asarray(plain.outputs["T"]), rtol=0, atol=1e-12
    )


def test_sliding_mode_refuses_reverse_mode_autodiff():
    d, T = _thermostat()
    with pytest.raises(ValueError, match="sliding_mode=True"):
        jaxonomy.simulate(
            d, d.create_context(), (0.0, 1.0),
            options=SimulatorOptions(sliding_mode=True, enable_autodiff=True,
                                     max_major_steps=100),
        )


def test_default_runs_a_switch_that_does_not_chatter_without_the_sliding_motion():
    """A relay with hysteresis never chatters: the default run is the plain
    one, with no sliding record and no warning."""
    from jaxonomy.simulation import SlidingModeWarning

    d, T = _thermostat(hysteresis=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 60.0),
            options=SimulatorOptions(max_major_steps=2000),
            recorded_signals={"T": T.output_ports[0]},
        )
    plain = jaxonomy.simulate(
        d, d.create_context(), (0.0, 60.0),
        options=SimulatorOptions(max_major_steps=2000, sliding_mode=False),
        recorded_signals={"T": T.output_ports[0]},
    )
    assert res.sliding is None and res.early_stop is None
    assert not [w for w in caught if issubclass(w.category, SlidingModeWarning)]
    np.testing.assert_array_equal(np.asarray(res.outputs["T"]), np.asarray(plain.outputs["T"]))


def test_sliding_mode_refuses_an_unknown_value():
    d, T = _thermostat()
    with pytest.raises(ValueError, match="sliding_mode"):
        jaxonomy.simulate(d, d.create_context(), (0.0, 1.0),
                          options=SimulatorOptions(sliding_mode="always"))
