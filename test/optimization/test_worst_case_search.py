# SPDX-License-Identifier: MIT

"""A worst-case search over a box of parameters: it finds a known worst
corner and a known worst disturbance, the worst case replays to the same
value, and the result states the budget it spent."""

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import trajectory_metrics as tm
from jaxonomy.optimization import worst_case_search
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax
from jaxonomy.uq import Requirement

skip_if_not_jax()

KP, KD = 4.0, 2.0
MASS, LAG = 1.0, 0.05  # nominal; the box is mass +-20 % and the lag up to twice
ISE_MAX = 0.55
OPTIONS = SimulatorOptions(enable_autodiff=True, rtol=1e-8, atol=1e-10)


def _pd_loop():
    """x'' = ua / m, ua' = (u - ua) / lag, u = KP (1 - x) - KD x', with the
    mass and the lag as diagram parameters."""
    params = {"m": jaxonomy.Parameter(MASS), "lag": jaxonomy.Parameter(LAG)}
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    p = b.add(lib.Gain(KP, name="p"))
    dgain = b.add(lib.Gain(KD, name="d"))
    u = b.add(lib.Adder(2, operators="+-", name="u"))
    lag_err = b.add(lib.Adder(2, operators="+-", name="lag_err"))
    lag_rate = b.add(lib.Gain(1.0 / params["lag"], name="lag_rate"))
    ua = b.add(lib.Integrator(0.0, name="ua"))
    inv_m = b.add(lib.Gain(1.0 / params["m"], name="inv_m"))
    v = b.add(lib.Integrator(0.0, name="v"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], p.input_ports[0])
    b.connect(p.output_ports[0], u.input_ports[0])
    b.connect(v.output_ports[0], dgain.input_ports[0])
    b.connect(dgain.output_ports[0], u.input_ports[1])
    b.connect(u.output_ports[0], lag_err.input_ports[0])
    b.connect(ua.output_ports[0], lag_err.input_ports[1])
    b.connect(lag_err.output_ports[0], lag_rate.input_ports[0])
    b.connect(lag_rate.output_ports[0], ua.input_ports[0])
    b.connect(ua.output_ports[0], inv_m.input_ports[0])
    b.connect(inv_m.output_ports[0], v.input_ports[0])
    b.connect(v.output_ports[0], x.input_ports[0])
    return b.build(name="loop", parameters=params), x


def _analytic_ise(m, lag):
    A = np.array([[0, 1, 0], [0, 0, 1 / m], [-KP / lag, -KD / lag, -1 / lag]])
    C = np.array([[1.0, 0, 0]])
    P = scipy.linalg.solve_continuous_lyapunov(A.T, -C.T @ C)
    z0 = np.array([-1.0, 0, 0])
    return float(z0 @ P @ z0)


def test_the_search_finds_the_worst_corner_of_mass_and_lag():
    d, x = _pd_loop()
    req = Requirement(
        "tracking", lambda run: tm.ise(run.time, run.outputs["x"], reference=1.0), ISE_MAX
    )
    worst = worst_case_search(
        req, {"m": (0.8 * MASS, 1.2 * MASS), "lag": (LAG, 2 * LAG)},
        diagram=d, t_span=(0.0, 12.0), recorded_signals={"x": x.output_ports[0]},
        record_interval=0.01, options=OPTIONS, n_starts=16, n_refine=3, steps=25,
    )
    analytic_margin = (ISE_MAX - _analytic_ise(1.2 * MASS, 2 * LAG)) / ISE_MAX
    assert analytic_margin < 0 < (ISE_MAX - _analytic_ise(MASS, LAG)) / ISE_MAX
    assert worst.params["m"] == pytest.approx(1.2 * MASS, rel=1e-6)
    assert worst.params["lag"] == pytest.approx(2 * LAG, rel=1e-6)
    assert abs(worst.margin - analytic_margin) <= 0.01 * abs(analytic_margin)
    assert worst.violated
    # The worst case replays to the same value, and the result states its budget.
    alone = worst.replay()
    assert float(req.value(alone)) == worst.value
    b = worst.budget
    assert b["starts"] == 16 and b["refined"] == 3 and b["gradient_calls"] >= 1
    assert b["simulations"] >= b["starts"] + b["gradient_calls"]
    assert f"{b['simulations']} simulations" in worst.statement()
    assert worst.statement().startswith("violated")


ZETA, W0 = 0.05, 2 * np.pi  # a lightly damped mode at 1 Hz
AMP_CAP = 1.0


def _oscillator():
    """x'' + 2 zeta w0 x' + w0^2 x = a sin(w t)."""
    b = jaxonomy.DiagramBuilder()
    gust = b.add(lib.Sine(amplitude=0.5, frequency=W0, name="gust"))
    total = b.add(lib.Adder(3, operators="+--", name="total"))
    c = b.add(lib.Gain(2 * ZETA * W0, name="c"))
    k = b.add(lib.Gain(W0**2, name="k"))
    v = b.add(lib.Integrator(0.0, name="v"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(gust.output_ports[0], total.input_ports[0])
    b.connect(c.output_ports[0], total.input_ports[1])
    b.connect(k.output_ports[0], total.input_ports[2])
    b.connect(total.output_ports[0], v.input_ports[0])
    b.connect(v.output_ports[0], x.input_ports[0])
    b.connect(v.output_ports[0], c.input_ports[0])
    b.connect(x.output_ports[0], k.input_ports[0])
    return b.build(name="oscillator"), x


def test_the_search_finds_the_worst_amplitude_and_period_of_a_disturbance():
    d, x = _oscillator()
    w_res = W0 * np.sqrt(1 - 2 * ZETA**2)  # where |H(jw)| peaks
    steady_peak = AMP_CAP / (W0**2 * 2 * ZETA * np.sqrt(1 - ZETA**2))
    req = Requirement("fence", "peak", 0.5 * steady_peak, signal="x")
    worst = worst_case_search(
        req, {"gust.amplitude": (0.2, AMP_CAP), "gust.frequency": (0.5 * W0, 2.0 * W0)},
        diagram=d, t_span=(0.0, 40.0), recorded_signals={"x": x.output_ports[0]},
        record_interval=0.01, options=SimulatorOptions(enable_autodiff=True, rtol=1e-8, atol=1e-10),
        log_scale=("gust.frequency",), n_starts=16, n_refine=3, steps=40,
    )
    assert worst.params["gust.amplitude"] == pytest.approx(AMP_CAP, rel=1e-9)
    period = 2 * np.pi / worst.params["gust.frequency"]
    assert period == pytest.approx(2 * np.pi / w_res, rel=0.01)
    assert worst.value == pytest.approx(steady_peak, rel=0.01)
    assert worst.violated and "power mean" in worst.stand_in
    alone = worst.replay()
    assert float(req.value(alone)) == worst.value


def test_without_a_diagram_the_search_maximizes_a_function_of_the_parameters():
    # A margin through any function: the peak of 1 - (p - 0.3)^2 - (q - 0.9)^2 on [0, 1]^2.
    f = lambda p: -((p["p"] - 0.3) ** 2) - (p["q"] - 0.9) ** 2
    worst = worst_case_search(f, {"p": (0.0, 1.0), "q": (0.0, 1.0)}, n_starts=8, n_refine=2, steps=60)
    assert worst.params["p"] == pytest.approx(0.3, abs=1e-3)
    assert worst.params["q"] == pytest.approx(0.9, abs=1e-3)
    assert worst.margin is None and worst.member is None
    assert worst.statement().startswith("largest metric")
