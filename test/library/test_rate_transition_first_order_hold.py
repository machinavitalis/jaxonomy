# SPDX-License-Identifier: MIT

"""``RateTransition(..., hold="foh")``: a slow-to-fast transition that
interpolates between the last two slow samples, one slow period late.
"""

from __future__ import annotations

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.library import FirstOrderHold, RateTransition, ZeroOrderHold
from jaxonomy.simulation.rate_groups import detect_rate_mismatches


pytestmark = pytest.mark.minimal

TS, TF = 0.1, 0.025  # slow and fast periods


def _run_foh(source, initial_state, t_final):
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(source)
    foh = builder.add(
        RateTransition(
            input_dt=TS, output_dt=TF, initial_state=initial_state, hold="foh",
            name="foh",
        )
    )
    builder.connect(src.output_ports[0], foh.input_ports[0])
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_final),
        recorded_signals={"y": foh.output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["y"])


def _hand_foh(times, sample, initial_state):
    """y(t) = u[k-1] + (u[k] - u[k-1]) (t - t_k) / Ts, u[-1] = initial_state."""
    out = []
    for t in times:
        k = int(np.floor(t / TS + 1e-9))
        t_k = k * TS
        u_k = sample(t_k)
        u_prev = sample(t_k - TS) if k >= 1 else initial_state
        out.append(u_prev + (u_k - u_prev) * (t - t_k) / TS)
    return np.asarray(out)


def test_rate_transition_foh_interpolates_ramp_one_slow_period_late():
    slope, y0 = 2.0, -0.5
    ramp = library.Ramp(start_value=0.0, slope=slope, start_time=0.0, name="ramp")
    t, y = _run_foh(ramp, y0, 0.5)

    np.testing.assert_allclose(t, np.arange(0.0, 0.5 + 1e-9, TF), atol=1e-12)
    np.testing.assert_allclose(y, _hand_foh(t, lambda s: slope * s, y0), atol=1e-12)
    # After the first slow period the ramp is exact, one period late.
    late = t >= TS
    np.testing.assert_allclose(y[late], slope * (t[late] - TS), atol=1e-12)
    # During the first slow period it ramps from initial_state to u[0] = 0.
    np.testing.assert_allclose(y[~late], y0 * (1.0 - t[~late] / TS), atol=1e-12)


def test_rate_transition_foh_interpolates_discrete_ramp():
    clock = library.DiscreteClock(dt=TS, name="clock")  # u[k] = k * TS
    t, y = _run_foh(clock, 0.0, 0.3)
    np.testing.assert_allclose(y, _hand_foh(t, lambda s: s, 0.0), atol=1e-12)


def test_rate_transition_foh_does_not_overshoot_a_step():
    step = library.Step(start_value=0.0, end_value=1.0, step_time=0.15, name="step")
    t, y = _run_foh(step, 0.0, 0.5)
    assert y.min() >= 0.0 and y.max() <= 1.0
    # The step sampled at t = 0.2 is ramped in over [0.2, 0.3].
    np.testing.assert_allclose(y[(t >= 0.3)], 1.0)
    np.testing.assert_allclose(y[np.isclose(t, 0.25)], 0.5)


def test_rate_transition_default_hold_is_unchanged():
    assert type(RateTransition(input_dt=TS, output_dt=TF)) is ZeroOrderHold
    assert isinstance(RateTransition(input_dt=TS, output_dt=TF, hold="foh"), FirstOrderHold)


@pytest.mark.parametrize("input_dt, output_dt", [(TF, TS), (TS, TS)])
def test_rate_transition_foh_needs_slow_to_fast(input_dt, output_dt):
    with pytest.raises(ValueError, match="hold='foh'.*input_dt > output_dt"):
        RateTransition(input_dt=input_dt, output_dt=output_dt, hold="foh")


def test_rate_transition_rejects_unknown_hold():
    with pytest.raises(ValueError, match="hold='linear' is not one of"):
        RateTransition(input_dt=TS, output_dt=TF, hold="linear")


def test_first_order_hold_bridge_silences_rate_check():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(library.Constant(1.0, name="src"))
    slow = builder.add(library.PIDDiscrete(dt=TS, kp=1.0, ki=0.0, kd=0.0, name="slow"))
    foh = builder.add(RateTransition(input_dt=TS, output_dt=TF, hold="foh"))
    fast = builder.add(library.PIDDiscrete(dt=TF, kp=1.0, ki=0.0, kd=0.0, name="fast"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], foh.input_ports[0])
    builder.connect(foh.output_ports[0], fast.input_ports[0])
    diagram = builder.build()
    assert detect_rate_mismatches(diagram, on_mismatch="collect") == []


def test_first_order_hold_gradient_flows_through_input():
    """d/da of the interpolated output for slow samples u[k] = a * k."""
    State = namedtuple("State", ["discrete_state"])
    block = FirstOrderHold(input_dt=TS, output_dt=TF)
    _, xd0 = block._default_state(0.0)

    def loss(a):
        state, total = State(xd0), 0.0
        for k in range(5):
            t_k = jnp.asarray(k * TS)
            state = State(block._update(t_k, state, a * k))
            total = total + block._output(t_k + TS / 2, state)
        return total

    # Mid-period outputs: 0, a(0.5), a(1.5), a(2.5), a(3.5) -> d/da = 8.
    assert float(jax.grad(loss)(jnp.asarray(2.0))) == pytest.approx(8.0, abs=1e-12)
