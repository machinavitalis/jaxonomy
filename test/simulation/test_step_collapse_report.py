# SPDX-License-Identifier: MIT

"""A run whose ODE steps collapse says where and why.

``simulate`` reports, through an ``EarlyStopWarning`` and
``SimulationResults.early_stop``, a run of at least 1000 accepted steps, in
windows of 50 that average under 1e-6 of their major step, or under 1e-3 of it
with as many rejected steps as accepted, when the model there is stiff or has
a discontinuous right-hand side: the time window (to one window), the state
whose error estimate limited the steps, its block and the likely cause. A step forced at
``min_minor_step_size`` with its error above tolerance is reported too.
``step_size_profile`` returns every step.
"""

import re
import warnings
from typing import NamedTuple

import numpy as np
import pytest

import jaxonomy
from jaxonomy import LeafSystem, SimulatorOptions
from jaxonomy import backend as npa
from jaxonomy.simulation import EarlyStopWarning, step_size_profile

pytestmark = pytest.mark.minimal


class Slider(NamedTuple):
    x: float
    v: float


class CoulombFriction(LeafSystem):
    """A unit mass sliding to rest under hard ``sign()`` Coulomb friction
    (stopping at t = 1 s), then pushed by a force that ramps up from
    t = 1 s and breaks it free at t = 1.05 s. While it sticks, v chatters
    across 0 and every Dopri5 step straddles the discontinuity."""

    def __init__(self, name="coulomb_friction"):
        super().__init__(name=name)
        self.declare_continuous_state(
            default_value=Slider(x=np.array(0.0), v=np.array(1.0)),
            ode=self._ode, as_array=False,
        )

    def _ode(self, time, state, *inputs, **params):
        s = state.continuous_state
        push = 20.0 * npa.maximum(time - 1.0, 0.0)
        return Slider(x=s.v, v=push - npa.sign(s.v))


class Robertson(LeafSystem):
    def __init__(self):
        super().__init__(name="robertson")
        self.declare_continuous_state(
            default_value=np.array([1.0, 0.0, 0.0]), ode=self._ode
        )
        self.declare_continuous_state_output()

    def _ode(self, time, state, *inputs, **params):
        y = state.continuous_state
        return npa.array([
            -0.04 * y[0] + 1e4 * y[1] * y[2],
            0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
            3e7 * y[1] * y[1],
        ])


class Oscillator(LeafSystem):
    """A smooth 50 Hz oscillation: many steps, all needed for accuracy."""

    def __init__(self):
        super().__init__(name="oscillator")
        self.declare_continuous_state(default_value=np.array([1.0, 0.0]), ode=self._ode)

    def _ode(self, time, state, *inputs, **params):
        x, v = state.continuous_state
        w = 2 * np.pi * 50.0
        return npa.array([v, -w * w * x])


def _simulate(system, t_span, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            system, system.create_context(), t_span,
            options=SimulatorOptions(**options),
        )
    stops = [str(w.message) for w in caught if issubclass(w.category, EarlyStopWarning)]
    return res, stops


def _window(message):
    m = re.search(r"from t = ([-+.\deE]+) s to t = ([-+.\deE]+) s", message)
    assert m, message
    return float(m.group(1)), float(m.group(2))


def test_min_step_floor_is_named_when_it_stops_a_run():
    sys = Robertson()
    with pytest.warns(UserWarning, match="minimum step"):
        res = jaxonomy.simulate(
            sys, sys.create_context(), (0.0, 10.0),
            options=SimulatorOptions(
                ode_solver_method="dopri5", rtol=1e-6, atol=1e-10,
                min_minor_step_size=1e-2,
            ),
            recorded_signals={"y": sys.output_ports[0]},
        )
    report = res.early_stop
    # The non-finite report keeps its text and adds the cause after it.
    assert report.message.startswith(
        "Simulation ended with a non-finite continuous state of robertson: it "
        "went non-finite after t=0.01 of the horizon 10."
    )
    assert "min_minor_step_size=0.01" in report.message
    assert report.min_step is not None
    assert report.min_step.step == pytest.approx(1e-2)
    assert report.min_step.first == pytest.approx(0.0)
    assert report.min_step.count >= 1


def test_min_step_floor_on_a_run_that_stays_finite_is_reported():
    class Decay(LeafSystem):
        def __init__(self):
            super().__init__(name="decay")
            self.declare_continuous_state(
                default_value=np.array(1.0), ode=lambda t, s, *u: -1e3 * s.continuous_state
            )

    res, stops = _simulate(
        Decay(), (0.0, 0.01), ode_solver_method="dopri5", min_minor_step_size=1e-2
    )
    assert float(res.context.time) == pytest.approx(0.01)
    assert len(stops) == 1 and "minimum step" in stops[0]
    assert res.early_stop.reason == "min_step"
    assert "decay" in stops[0]


def test_sign_friction_step_collapse_names_window_state_block_and_cause():
    plant = CoulombFriction()
    res, stops = _simulate(plant, (0.0, 2.0))
    assert float(res.context.time) == 2.0  # the run itself finishes
    assert len(stops) == 1
    msg = stops[0]
    # The mass sticks over [1, 1.05] s; the window also holds the steps that
    # shrink on the way into the stop.
    t0, t1 = _window(msg)
    assert t0 == pytest.approx(1.0, abs=5e-3)
    assert t1 == pytest.approx(1.05, abs=5e-3)
    assert "coulomb_friction" in msg and "state v" in msg
    assert "chattering" in msg
    report = res.early_stop
    assert report.reason == "step_collapse"
    c = report.collapse
    assert c.blocks == ("coulomb_friction",)
    assert c.states == ("coulomb_friction.v",)
    assert c.cause == "chattering"
    assert c.n_steps > 10_000
    assert c.mean_step < 1e-5
    assert c.rejected > c.n_steps  # the solver straddles the switch
    assert (c.start, c.end) == pytest.approx((t0, t1), abs=1e-6)


class StiffTail(LeafSystem):
    """Relaxes to 1 at rate 1 1/s, and from t = 1 s at 1e7 1/s."""

    def __init__(self):
        super().__init__(name="tail")
        self.declare_continuous_state(default_value=np.array(0.0), ode=self._ode)

    def _ode(self, time, state, *inputs, **params):
        rate = npa.where(time >= 1.0, 1e7, 1.0)
        return -rate * (state.continuous_state - 1.0)


def test_stiff_window_on_dopri5_reports_stiffness():
    # From t = 1 s Dopri5 is held at its stability limit, ~3.3e-7 s: some
    # 9000 steps to the end of the run.
    res, stops = _simulate(StiffTail(), (0.0, 1.003), ode_solver_method="dopri5")
    assert float(res.context.time) == pytest.approx(1.003)
    assert len(stops) == 1
    msg = stops[0]
    t0, t1 = _window(msg)
    assert t0 == pytest.approx(1.0, abs=1e-4)
    assert t1 == pytest.approx(1.003, abs=5e-4)
    assert "stiff" in msg and "the state of block tail" in msg
    assert "ode_solver_method='bdf'" in msg
    assert res.early_stop.collapse.cause == "stiff"


def test_stiff_model_needing_its_steps_is_not_reported():
    # Robertson on Dopri5 takes some 7000 stability-limited steps of 1e-4 of
    # the horizon: slow, not collapsed (and "auto" picks BDF for it).
    res, stops = _simulate(Robertson(), (0.0, 10.0), ode_solver_method="dopri5")
    assert float(res.context.time) == 10.0
    assert not stops and res.early_stop is None


def test_fast_smooth_dynamics_are_not_reported():
    # Thousands of steps of a few hundredths of a millisecond, each needed for
    # accuracy: no collapse.
    res, stops = _simulate(Oscillator(), (0.0, 2.0), ode_solver_method="dopri5")
    assert float(res.context.time) == 2.0
    assert not stops and res.early_stop is None


def test_step_size_profile_shows_the_collapse_window():
    plant = CoulombFriction()
    with pytest.warns(EarlyStopWarning, match="steps collapsed"):
        profile = step_size_profile(plant, plant.create_context(), (0.0, 2.0))
    assert profile.time.shape == profile.step.shape == profile.limiting.shape
    assert np.all(np.diff(profile.time) > 0)
    np.testing.assert_allclose(np.sum(profile.step), 2.0, rtol=1e-9)
    small = profile.step < 1e-5
    assert small.sum() > 10_000
    assert profile.time[small].min() == pytest.approx(1.0, abs=1e-3)
    assert profile.time[small].max() == pytest.approx(1.05, abs=1e-3)
    names = np.asarray(profile.state_names)[profile.limiting[small]]
    values, counts = np.unique(names, return_counts=True)
    assert values[np.argmax(counts)] == "coulomb_friction.v"
    assert profile.state_names == ("coulomb_friction.x", "coulomb_friction.v")
