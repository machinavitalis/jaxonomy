# SPDX-License-Identifier: MIT

import math

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.library import Fault, FaultSpec, check_safe_state, simulate_faults
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal

GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01)


def _on_a_clock(fault, t_end=1.0, trigger_at=None, seed=None):
    """``fault`` on the signal ``t``; its output and ``active`` flag."""
    b = jaxonomy.DiagramBuilder()
    clock = b.add(library.Clock(name="clock"))
    f = b.add(fault)
    b.connect(clock.output_ports[0], f.input_ports[0])
    if trigger_at is not None:
        trig = b.add(
            library.Step(start_value=0.0, end_value=1.0, step_time=trigger_at, name="trig")
        )
        b.connect(trig.output_ports[0], f.input_ports[1])
    d = b.build()
    r = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, t_end),
        recorded_signals={"y": f.output_ports[0], "active": f.output_ports[1]},
        seed=seed,
    )
    return np.asarray(r.time), np.asarray(r.outputs["y"]), np.asarray(r.outputs["active"])


def _first_active(t, active):
    on = np.flatnonzero(active > 0.5)
    return t[on[0]] if on.size else None


class TestFaultKinds:
    @pytest.mark.parametrize(
        "kind, value, expected",
        [
            ("stuck", 7.0, lambda t: 7.0 + 0 * t),
            ("freeze", 0.0, lambda t: 0.5 + 0 * t),
            ("offset", 1.0, lambda t: t + 1.0),
            ("scale", -2.0, lambda t: -2.0 * t),
            ("dropout", 0.0, lambda t: 0 * t),
        ],
    )
    def test_output_is_the_input_until_the_fault_strikes_then_the_faulted_signal(
        self, kind, value, expected
    ):
        t, y, active = _on_a_clock(Fault(kind, value=value, t_start=0.5, name="f"))
        assert _first_active(t, active) == pytest.approx(0.5, abs=1e-9)
        before, after = active < 0.5, active > 0.5
        np.testing.assert_allclose(y[before], t[before])
        np.testing.assert_allclose(y[after], expected(t[after]), atol=1e-9)

    def test_a_fault_never_strikes_by_default(self):
        t, y, active = _on_a_clock(Fault("stuck", value=7.0, name="f"))
        assert not active.any()
        np.testing.assert_allclose(y, t)

    def test_a_fault_from_the_start_strikes_at_the_start(self):
        t, y, active = _on_a_clock(Fault("stuck", value=7.0, t_start=0.0, name="f"))
        assert active.all()
        np.testing.assert_allclose(y, 7.0)

    def test_a_fault_with_a_duration_clears_after_it(self):
        fault = Fault("stuck", value=7.0, t_start=0.3, duration=0.2, name="f")
        t, y, active = _on_a_clock(fault)
        on = t[active > 0.5]
        assert on[0] == pytest.approx(0.3, abs=1e-9)
        assert on[-1] == pytest.approx(0.5, abs=1e-6)
        np.testing.assert_allclose(y[t > 0.5 + 1e-6], t[t > 0.5 + 1e-6])

    @pytest.mark.parametrize("t_start, strikes_at", [(None, 0.7), (0.8, 0.8), (0.2, 0.7)])
    def test_a_triggered_fault_strikes_when_the_trigger_is_set_once_armed(
        self, t_start, strikes_at
    ):
        fault = Fault("stuck", value=7.0, t_start=t_start, trigger=True, name="f")
        t, _, active = _on_a_clock(fault, trigger_at=0.7)
        assert _first_active(t, active) == pytest.approx(strikes_at, abs=1e-9)

    def test_a_noise_burst_is_seeded_like_the_other_random_blocks(self):
        def burst(seed=None, job_seed=None):
            fault = Fault(
                "noise", value=0.1, t_start=0.2, duration=0.5, dt=0.05, seed=seed, name="f"
            )
            return _on_a_clock(fault, seed=job_seed)

        t, y, active = burst(seed=1)
        noise = (y - t)[active > 0.5]
        assert noise.std() > 0.02 and np.abs(noise).max() < 1.0
        np.testing.assert_allclose(y[active < 0.5], t[active < 0.5])
        np.testing.assert_array_equal(burst(seed=1)[1], y)
        assert not np.array_equal(burst(seed=2)[1], y)
        # Unseeded: the job seed decides the stream.
        np.testing.assert_array_equal(burst(job_seed=5)[1], burst(job_seed=5)[1])
        assert not np.array_equal(burst(job_seed=5)[1], burst(job_seed=6)[1])

    @pytest.mark.parametrize("kind", ["freeze", "noise"])
    def test_a_vector_signal_keeps_its_shape(self, kind):
        b = jaxonomy.DiagramBuilder()
        clock = b.add(library.Clock(name="clock"))
        two = b.add(library.Gain(jnp.array([1.0, -1.0]), name="two"))
        f = b.add(Fault(kind, value=0.1, t_start=0.5, dt=0.1, seed=0, name="f"))
        b.connect(clock.output_ports[0], two.input_ports[0])
        b.connect(two.output_ports[0], f.input_ports[0])
        d = b.build()
        r = jaxonomy.simulate(
            d, d.create_context(), (0.0, 1.0), recorded_signals={"y": f.output_ports[0]}
        )
        y = np.asarray(r.outputs["y"])
        assert y.shape[1:] == (2,)
        if kind == "freeze":
            np.testing.assert_allclose(y[-1], [0.5, -0.5])
        else:
            assert y[-1, 0] != pytest.approx(1.0) and y[-1, 1] != pytest.approx(-1.0)

    def test_only_a_noise_fault_is_a_random_block(self):
        from jaxonomy.simulation import unseeded_random_blocks

        b = jaxonomy.DiagramBuilder()
        u = b.add(library.Constant(1.0, name="u"))
        for kind in ("stuck", "noise"):
            f = b.add(Fault(kind, dt=0.1, name=kind))
            b.connect(u.output_ports[0], f.input_ports[0])
        d = b.build(name="d")
        d.create_context()
        assert unseeded_random_blocks(d) == ["noise"]

    def test_an_unknown_kind_is_refused(self):
        with pytest.raises(ValueError, match="kind must be one of"):
            Fault("jammed")


# The closed loop: a speed loop whose sensor (a) can stick or be noisy and
# whose command can drop out. A watchdog sampled at 100 Hz compares sensor a
# with a healthy sensor b and, past 0.5 of disagreement, latches a trip that
# cuts the drive; the safe state is the plant stopped.
TAU = 0.2
STOPPED = 0.05


def _speed_loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(library.Constant(1.5, name="ref"))
    err = b.add(library.Adder(2, operators="+-", name="err"))
    kp = b.add(library.Gain(2.0, name="kp"))
    drop = b.add(Fault("dropout", name="actuator_dropout"))
    cut = b.add(library.Constant(0.0, name="cut"))
    drive = b.add(library.Switch(threshold=0.5, criteria=">=", name="drive"))
    plant_in = b.add(library.Adder(2, operators="+-", name="plant_in"))
    inv_tau = b.add(library.Gain(1.0 / TAU, name="inv_tau"))
    speed = b.add(library.Integrator(1.0, name="speed"))
    stuck = b.add(Fault("stuck", value=0.0, name="sensor_stuck"))
    noisy = b.add(Fault("noise", value=1.0, dt=0.01, seed=0, name="sensor_noise"))
    gap = b.add(library.Adder(2, operators="+-", name="gap"))
    abs_gap = b.add(library.Abs(name="abs_gap"))
    sampled = b.add(library.ZeroOrderHold(0.01, name="sampled"))
    trip = b.add(
        library.Relay(
            on_threshold=0.5, off_threshold=-1.0, on_value=1.0, off_value=0.0,
            initial_state=0.0, name="trip",
        )
    )
    b.connect(speed.output_ports[0], stuck.input_ports[0])
    b.connect(stuck.output_ports[0], noisy.input_ports[0])
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(noisy.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], kp.input_ports[0])
    b.connect(kp.output_ports[0], drop.input_ports[0])
    b.connect(cut.output_ports[0], drive.input_ports[0])
    b.connect(trip.output_ports[0], drive.input_ports[1])
    b.connect(drop.output_ports[0], drive.input_ports[2])
    b.connect(drive.output_ports[0], plant_in.input_ports[0])
    b.connect(speed.output_ports[0], plant_in.input_ports[1])
    b.connect(plant_in.output_ports[0], inv_tau.input_ports[0])
    b.connect(inv_tau.output_ports[0], speed.input_ports[0])
    b.connect(noisy.output_ports[0], gap.input_ports[0])
    b.connect(speed.output_ports[0], gap.input_ports[1])
    b.connect(gap.output_ports[0], abs_gap.input_ports[0])
    b.connect(abs_gap.output_ports[0], sampled.input_ports[0])
    b.connect(sampled.output_ports[0], trip.input_ports[0])
    d = b.build(name="loop")
    return d, {"speed": speed.output_ports[0], "trip": trip.output_ports[0]}


class TestFaultScenarios:
    @pytest.mark.parametrize("use_vmap", [False, True])
    def test_three_faults_each_reach_the_safe_state_within_their_deadline(self, use_vmap):
        diagram, recorded = _speed_loop()
        specs = [
            FaultSpec("sensor_stuck", t_start=1.0, deadline=1.0),
            FaultSpec("actuator_dropout", t_start=1.5, deadline=1.0),
            FaultSpec("sensor_noise", t_start=2.0, deadline=1.0, duration=0.5),
            # The same dropout held to a deadline it cannot meet.
            FaultSpec("actuator_dropout", t_start=1.5, deadline=0.1, name="too_tight"),
        ]
        results = simulate_faults(
            diagram, specs, (0.0, 4.0), recorded,
            options=SimulatorOptions(max_major_steps=2000),
            results_options=GRID,
            use_vmap=use_vmap,
        )
        assert results.used_vmap == use_vmap
        speed = np.asarray(results.outputs["speed"])
        t = np.asarray(results.time)
        # Before any fault every member holds the nominal speed (1.0).
        np.testing.assert_allclose(speed[:, t < 0.99], 1.0, atol=1e-6)
        trip = np.asarray(results.outputs["trip"])
        assert trip[0].max() == 1.0 and trip[2].max() == 1.0  # the watchdog saw a and b disagree
        assert trip[1].max() == 0.0  # a dropout coasts down without a trip

        outcomes = check_safe_state(results, specs, lambda s: s["speed"] < STOPPED)
        assert [o.name for o in outcomes] == [
            "sensor_stuck", "actuator_dropout", "sensor_noise", "too_tight"
        ]
        assert [o.passed for o in outcomes] == [True, True, True, False]
        # The plant coasts from 1.0 (or, with the trip, from about the same
        # speed) to the safe speed in TAU * ln(1 / STOPPED).
        coast = TAU * math.log(1.0 / STOPPED)
        stuck, dropout, noise, tight = outcomes
        assert dropout.latency == pytest.approx(coast, abs=0.011)
        assert stuck.latency == pytest.approx(coast, abs=0.05)
        assert 0.0 < noise.latency < 1.0
        assert tight.t_safe == dropout.t_safe and tight.latency > tight.deadline

    def test_a_safe_state_never_reached_fails(self):
        diagram, recorded = _speed_loop()
        specs = [FaultSpec("sensor_stuck", t_start=1.0, deadline=1.0)]
        results = simulate_faults(
            diagram, specs, (0.0, 2.0), recorded,
            options=SimulatorOptions(max_major_steps=2000), results_options=GRID,
        )
        (outcome,) = check_safe_state(results, specs, lambda s: s["speed"] < -1.0)
        assert outcome.t_safe is None and outcome.latency is None and not outcome.passed

    def test_a_spec_naming_no_fault_block_is_refused(self):
        diagram, recorded = _speed_loop()
        with pytest.raises(ValueError, match="no single Fault block 'motor'"):
            simulate_faults(
                diagram, [FaultSpec("motor", t_start=1.0)], (0.0, 1.0), recorded,
                options=SimulatorOptions(max_major_steps=100),
            )
