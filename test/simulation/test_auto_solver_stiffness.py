# SPDX-License-Identifier: MIT

"""``ode_solver_method="auto"`` looks at the model: BDF when it is stiff."""

import logging
from typing import NamedTuple

import numpy as np
import pytest

import jaxonomy
from jaxonomy import LeafSystem, SimulatorOptions, backend as npa
from jaxonomy import library as lib
from jaxonomy.simulation import stiffness
from jaxonomy.simulation.early_stop import EarlyStopWarning

pytestmark = pytest.mark.minimal


class Robertson(LeafSystem):
    def __init__(self):
        super().__init__(name="robertson")
        self.declare_continuous_state(default_value=np.array([1.0, 0.0, 0.0]), ode=self._ode)
        self.declare_continuous_state_output()

    def _ode(self, time, state, *inputs, **p):
        y = state.continuous_state
        return npa.array([
            -0.04 * y[0] + 1e4 * y[1] * y[2],
            0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1],
            3e7 * y[1] * y[1],
        ])


def test_auto_picks_bdf_for_a_stiff_model_and_says_why(caplog):
    sys_ = Robertson()
    with caplog.at_level(logging.INFO, logger="jaxonomy"):
        res = jaxonomy.simulate(
            sys_, sys_.create_context(), (0.0, 100.0),
            options=SimulatorOptions(buffer_length=300_000, record_provenance=True),
            recorded_signals={"y": sys_.output_ports[0]},
        )
    assert len(res.time) < 1000  # Dopri5 takes about 104,000 steps here
    assert res.provenance.options["ode_solver_method"] == "bdf"
    choice = res.provenance.solver_choice
    assert choice["method"] == "bdf" and choice["rule"] == "stiffness_ratio"
    assert choice["ratio"] >= 1e3
    assert choice["fast_state"] == "robertson[1]"  # the intermediate species
    assert choice["slow_time_scale_s"] / choice["fast_time_scale_s"] == pytest.approx(choice["ratio"])
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "'auto' chose bdf: stiffness ratio" in logged and "robertson[1]" in logged
    # Mass is conserved, as the reference solution does.
    y = np.asarray(res.outputs["y"])
    np.testing.assert_allclose(y.sum(axis=1), 1.0, atol=1e-6)


def _damped_oscillator():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    v = b.add(lib.Integrator(0.0, name="v"))
    k = b.add(lib.Gain(-4.0, name="k"))
    c = b.add(lib.Gain(-0.2, name="c"))
    s = b.add(lib.Adder(2, operators="++", name="s"))
    b.connect(v.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(v.output_ports[0], c.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[0])
    b.connect(c.output_ports[0], s.input_ports[1])
    b.connect(s.output_ports[0], v.input_ports[0])
    return b.build(), x


def test_auto_keeps_dopri5_for_a_model_that_is_not_stiff():
    d, x = _damped_oscillator()
    opts = dict(record_provenance=True)
    auto = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0),
                             options=SimulatorOptions(**opts),
                             recorded_signals={"x": x.output_ports[0]})
    dopri = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0),
                              options=SimulatorOptions(ode_solver_method="dopri5", **opts),
                              recorded_signals={"x": x.output_ports[0]})
    assert auto.provenance.options["ode_solver_method"] == "dopri5"
    assert auto.provenance.solver_choice["ratio"] < 1e3
    # Exactly today's solver, so the results do not move.
    np.testing.assert_array_equal(np.asarray(auto.time), np.asarray(dopri.time))
    np.testing.assert_array_equal(np.asarray(auto.outputs["x"]), np.asarray(dopri.outputs["x"]))


def test_auto_skips_the_estimate_above_the_state_bound(monkeypatch, caplog):
    monkeypatch.setattr(stiffness, "MAX_STATES", 2)
    sys_ = Robertson()
    with caplog.at_level(logging.INFO, logger="jaxonomy"):
        res = jaxonomy.simulate(
            sys_, sys_.create_context(), (0.0, 1e-3),
            options=SimulatorOptions(record_provenance=True),
        )
    assert res.provenance.options["ode_solver_method"] == "dopri5"
    assert res.provenance.solver_choice["rule"] == "too_many_states_to_estimate"
    assert any("above the 2" in r.getMessage() for r in caplog.records)


class _MixedState(LeafSystem):
    """A named-tuple state whose fields have different shapes."""

    class State(NamedTuple):
        a: np.ndarray
        b: np.ndarray

    def __init__(self):
        super().__init__(name="mixed")
        self.declare_continuous_state(
            default_value=self.State(a=np.ones((2, 3)), b=np.ones(4)),
            as_array=False,
            ode=self._ode,
        )

    def _ode(self, time, state, *inputs, **p):
        x = state.continuous_state
        return self.State(a=-x.a, b=-2.0 * x.b)


def test_auto_counts_every_component_of_a_structured_state():
    sys_ = _MixedState()
    ctx = sys_.create_context()
    assert stiffness._state_names(sys_, ctx) == [f"mixed[{i}]" for i in range(10)]
    res = jaxonomy.simulate(
        sys_, ctx, (0.0, 1.0), options=SimulatorOptions(record_provenance=True)
    )
    assert res.provenance.options["ode_solver_method"] == "dopri5"
    np.testing.assert_allclose(res.context.continuous_state.b, np.exp(-2.0), rtol=1e-4)


def test_an_explicit_method_is_left_alone():
    sys_ = Robertson()
    res = jaxonomy.simulate(
        sys_, sys_.create_context(), (0.0, 1e-3),
        options=SimulatorOptions(ode_solver_method="dopri5", record_provenance=True),
    )
    assert res.provenance.options["ode_solver_method"] == "dopri5"
    assert res.provenance.solver_choice is None


def test_auto_under_an_outer_jit_keeps_the_mass_matrix_rule():
    """There are no values to estimate from inside a trace: Dopri5, as before."""
    import jax
    import jax.numpy as jnp

    sys_ = Robertson()
    ctx = sys_.create_context()

    @jax.jit
    def final(y0):
        res = jaxonomy.simulate(sys_, ctx.with_continuous_state(y0), (0.0, 1e-3))
        return res.context.continuous_state

    y = final(jnp.array([1.0, 0.0, 0.0]))
    assert np.isfinite(np.asarray(y)).all()


class _BrakedWheel(LeafSystem):
    """A car's speed ``v`` and its wheel's ``w``: grip ``20 tanh(v - w)``, drag on
    the car, and a brake torque ``50 sign(w)`` that flips with the wheel's speed
    once it locks. The wheel's 5 ms mode against the car's 100 s one is a
    stiffness ratio of about 2e4. With ``period``, a discrete update every
    ``period`` seconds caps each step of the run."""

    def __init__(self, period=None):
        super().__init__(name="wheel")
        self.declare_continuous_state(default_value=np.array([30.0, 30.0]), ode=self._ode)
        self.declare_continuous_state_output()
        if period is not None:
            self.declare_discrete_state(default_value=np.array(0.0))
            self.declare_periodic_update(
                lambda t, s, *i, **p: s.discrete_state + 1.0, period=period, offset=0.0
            )

    def _ode(self, time, state, *inputs, **p):
        v, w = state.continuous_state
        grip = 20.0 * npa.tanh(v - w)
        return npa.array([(-grip - 1.0 * v) / 100.0, (grip - 50.0 * npa.sign(w + 1e-9)) / 0.1])


def test_auto_keeps_dopri5_where_the_update_period_holds_an_explicit_step_stable():
    """A stiff model whose own updates cap every step at a size where an explicit
    step is stable for its fastest mode gains nothing from BDF; and BDF's Newton
    iteration cannot settle where the wheel locks and its brake torque flips."""
    sys_ = _BrakedWheel(period=0.01)
    ctx = sys_.create_context()
    method, reason = stiffness.resolve_auto_method(sys_, ctx, (0.0, 15.0), 1e-2, 1e-4)
    assert method == "dopri5"
    assert reason["rule"] == "explicit_stable_at_update_period"
    assert reason["ratio"] >= reason["threshold"]  # stiff by its spread alone
    assert reason["update_period_s"] == pytest.approx(0.01)
    assert reason["fast_state"] == "wheel[1]"
    # The explicit step chatters through the locked wheel, and the run says so.
    with pytest.warns(EarlyStopWarning, match="chattering"):
        res = jaxonomy.simulate(
            sys_, ctx, (0.0, 15.0),
            options=SimulatorOptions(rtol=1e-2, atol=1e-4, record_provenance=True),
        )
    assert res.provenance.options["ode_solver_method"] == "dopri5"
    v, w = np.asarray(res.context.continuous_state)
    assert abs(w) < 0.05 and 20.0 < v < 30.0  # the wheel locked; the car slows


def test_auto_keeps_bdf_where_an_explicit_step_at_the_update_period_is_unstable():
    """The same 10 ms update on the stiff chemistry leaves BDF its choice: an
    explicit step of 10 ms amplifies its fast mode."""

    class _SampledRobertson(Robertson):
        def __init__(self):
            super().__init__()
            self.declare_discrete_state(default_value=np.array(0.0))
            self.declare_periodic_update(
                lambda t, s, *i, **p: s.discrete_state + 1.0, period=0.01, offset=0.0
            )

    sys_ = _SampledRobertson()
    method, reason = stiffness.resolve_auto_method(
        sys_, sys_.create_context(), (0.0, 100.0), 1e-6, 1e-8
    )
    assert method == "bdf" and reason["rule"] == "stiffness_ratio"


def test_auto_keeps_bdf_for_the_stiff_wheel_with_no_update_to_cap_its_steps():
    """Without an update period nothing caps the step, and the spread alone
    decides, as before."""
    sys_ = _BrakedWheel()
    method, reason = stiffness.resolve_auto_method(
        sys_, sys_.create_context(), (0.0, 15.0), 1e-2, 1e-4
    )
    assert method == "bdf" and reason["rule"] == "stiffness_ratio"
