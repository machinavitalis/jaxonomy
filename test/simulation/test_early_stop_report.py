# SPDX-License-Identifier: MIT

"""A simulation that cannot give a trustworthy answer up to its horizon says so.

Every case ends in one ``EarlyStopWarning`` (a ``UserWarning``) and in the same
facts on ``SimulationResults.early_stop``: the reason, the time up to which the
solution is valid against the horizon, and the blocks involved.
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.models.bouncing_ball import BouncingBall
from jaxonomy.simulation import EarlyStop, EarlyStopWarning, SimulatorOptions

pytestmark = pytest.mark.minimal

REPO_ROOT = Path(__file__).resolve().parents[2]


def _simulate(system, context, t_span, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = jaxonomy.simulate(system, context, t_span, **kwargs)
    reports = [w for w in caught if issubclass(w.category, EarlyStopWarning)]
    return results, reports


# --- 1.1: a singular right-hand side ---------------------------------------

_SINGULAR = r"""
import json, warnings
import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import EarlyStopWarning
b = jaxonomy.DiagramBuilder()
x = b.add(lib.Integrator(1.0, name="x")); inv = b.add(lib.Reciprocal(name="inverse"))
neg = b.add(lib.Gain(-1.0, name="neg"))
b.connect(x.output_ports[0], inv.input_ports[0]); b.connect(inv.output_ports[0], neg.input_ports[0])
b.connect(neg.output_ports[0], x.input_ports[0]); d = b.build()
out = {}
for method in ("auto", "bdf"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = jaxonomy.simulate(
            d, d.create_context(), (0.0, 2.0),
            options=jaxonomy.SimulatorOptions(ode_solver_method=method),
            recorded_signals={"x": x.output_ports[0]},
        )
    out[method] = {
        "context_time": float(r.context.time),
        "reason": r.early_stop.reason if r.early_stop else None,
        "time": r.early_stop.time if r.early_stop else None,
        "horizon": r.early_stop.horizon if r.early_stop else None,
        "blocks": list(r.early_stop.blocks) if r.early_stop else None,
        "warnings": [str(m.message) for m in w if issubclass(m.category, EarlyStopWarning)],
    }
print("RESULT " + json.dumps(out))
"""


def test_singular_rhs_stops_within_bounded_minor_steps():
    """x' = -1/x is singular at t = 0.5. The default solver used to accept
    steps of ~1e-13 s around x = 0 forever, in a JAX while loop that ignores
    SIGINT, so the repro runs in a subprocess with a timeout."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SINGULAR],
            capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("simulate() hung on a singular right-hand side")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-2000:]
    out = json.loads(lines[-1][len("RESULT "):])

    dopri = out["auto"]
    assert dopri["reason"] == "step_size"
    assert dopri["blocks"] == ["x"]
    assert dopri["horizon"] == 2.0
    # Stops at the singularity, with the state it reached there.
    assert 0.49 < dopri["time"] < 0.51
    assert dopri["context_time"] == pytest.approx(dopri["time"])
    assert len(dopri["warnings"]) == 1
    assert "of the horizon 2" in dopri["warnings"][0]
    assert "x" in dopri["warnings"][0]

    # BDF already gave up there; it now says why, in the same report.
    bdf = out["bdf"]
    assert bdf["reason"] == "step_size"
    assert bdf["blocks"] == ["x"]
    assert 0.49 < bdf["time"] < 0.51
    assert len(bdf["warnings"]) == 1


# --- 1.2: a state that goes non-finite --------------------------------------


def _runaway_current():
    b = jaxonomy.DiagramBuilder()
    cur = b.add(lib.Integrator(1e-3, name="current"))
    kp = b.add(lib.Gain(2.0, name="controller"))
    net = b.add(lib.Adder(2, operators="+-", name="net"))
    k = b.add(lib.Gain(2000.0, name="inv_tau"))
    b.connect(cur.output_ports[0], kp.input_ports[0])
    b.connect(kp.output_ports[0], net.input_ports[0])
    b.connect(cur.output_ports[0], net.input_ports[1])
    b.connect(net.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], cur.input_ports[0])
    return b.build()


_SOLVERS = [
    dict(ode_solver_method="auto"),
    dict(ode_solver_method="bdf"),
    dict(ode_solver_method="rk4", max_minor_step_size=1e-4),
]


@pytest.mark.parametrize("opts", _SOLVERS, ids=lambda o: o["ode_solver_method"])
def test_nonfinite_state_report_names_the_block_and_time(opts):
    """x' = 2000 x overflows near t = 0.354 s (x = 1e-3 exp(2000 t))."""
    d = _runaway_current()
    with pytest.warns(UserWarning, match="current"):
        results = jaxonomy.simulate(
            d, d.create_context(), (0.0, 2.0), options=SimulatorOptions(**opts)
        )
    report = results.early_stop
    assert isinstance(report, EarlyStop)
    assert report.reason == "non_finite"
    assert report.blocks == ("current",)
    assert report.horizon == 2.0
    assert 0.34 < report.time < 0.36
    assert f"t={report.time:.8g}" in report.message
    # Nothing is non-finite yet at the last finite state; the derivative
    # 2000 i, the largest signal upstream, is what overflows first.
    assert report.signal == "inv_tau.out_0"
    assert "growing without bound" in report.message


@pytest.mark.parametrize("max_major_step_length", [None, 0.1])
@pytest.mark.parametrize("opts", _SOLVERS, ids=lambda o: o["ode_solver_method"])
def test_first_nonfinite_row_is_recorded_at_the_reported_time(opts, max_major_step_length):
    """The recording is finite up to ``early_stop.time`` and turns non-finite
    there, or at the solver step that went non-finite, not at the next
    major-step boundary (a buffer large enough to keep every step)."""
    d = _runaway_current()
    options = SimulatorOptions(
        max_major_step_length=max_major_step_length, buffer_length=100_000, **opts
    )
    results, _ = _simulate(
        d, d.create_context(), (0.0, 2.0), options=options,
        recorded_signals={"i": d["current"].output_ports[0]},
    )
    t, y = np.asarray(results.time), np.asarray(results.outputs["i"])
    bad = int(np.flatnonzero(~np.isfinite(y))[0])
    assert np.all(np.isfinite(y[:bad]))
    assert t[bad - 1] == results.early_stop.time
    step = t[bad - 1] - t[bad - 2]
    assert t[bad] - results.early_stop.time <= step, t[bad - 2 : bad + 2]


def _nan_from_a_clocked_signal():
    """log(1 - k*0.5): -inf once the clock reaches 1, at t = 1."""
    b = jaxonomy.DiagramBuilder()
    clk = b.add(lib.DiscreteClock(0.5, name="clock"))
    one = b.add(lib.Constant(1.0, name="one"))
    margin = b.add(lib.Adder(2, operators="+-", name="margin"))
    log = b.add(lib.Logarithm(name="log"))
    gain = b.add(lib.Gain(3.0, name="gain"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(one.output_ports[0], margin.input_ports[0])
    b.connect(clk.output_ports[0], margin.input_ports[1])
    b.connect(margin.output_ports[0], log.input_ports[0])
    b.connect(log.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], x.input_ports[0])
    return b.build()


@pytest.mark.parametrize("opts", _SOLVERS, ids=lambda o: o["ode_solver_method"])
def test_nonfinite_report_names_the_first_nonfinite_signal_upstream(opts):
    d = _nan_from_a_clocked_signal()
    results, reports = _simulate(
        d, d.create_context(), (0.0, 3.0), options=SimulatorOptions(**opts)
    )
    assert len(reports) == 1
    report = results.early_stop
    assert report.reason == "non_finite"
    assert report.blocks == ("x",)
    assert report.time == pytest.approx(1.0)
    # gain.out_0 is non-finite too, but log.out_0 is where it starts.
    assert report.signal == "log.out_0"
    assert "log.out_0" in report.message


def test_nonfinite_report_never_suggests_a_flag_already_set():
    d = _runaway_current()
    _, reports = _simulate(
        d, d.create_context(), (0.0, 2.0),
        options=SimulatorOptions(ode_solver_method="bdf"),
    )
    assert "bdf_nonfinite_diagnostics=True" in str(reports[0].message)

    _, reports = _simulate(
        d, d.create_context(), (0.0, 2.0),
        options=SimulatorOptions(ode_solver_method="bdf", bdf_nonfinite_diagnostics=True),
    )
    assert "bdf_nonfinite_diagnostics" not in str(reports[0].message)

    # The flag exists for BDF only, so a Dopri5 run never hears of it.
    _, reports = _simulate(d, d.create_context(), (0.0, 2.0))
    assert "bdf_nonfinite_diagnostics" not in str(reports[0].message)


# --- 1.3: the major-step budget runs out ------------------------------------


def test_simulate_warns_when_major_steps_run_out():
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    z = b.add(lib.ZeroOrderHold(1e-3, name="z"))
    b.connect(c.output_ports[0], z.input_ports[0])
    d = b.build()
    results, reports = _simulate(
        d, d.create_context(), (0.0, 8.0),
        options=SimulatorOptions(max_major_steps=1000),
        recorded_signals={"y": z.output_ports[0]},
    )
    assert float(results.context.time) == pytest.approx(1.0)
    assert len(reports) == 1
    report = results.early_stop
    assert report.reason == "max_major_steps"
    assert report.time == pytest.approx(1.0)
    assert report.horizon == 8.0
    msg = str(reports[0].message)
    assert "max_major_steps=1000" in msg
    assert "t=1 of the horizon 8" in msg
    assert "8000" in msg  # the budget the horizon needs at this rate


# --- 1.4: chattering and Zeno -----------------------------------------------


def _thermostat():
    b = jaxonomy.DiagramBuilder()
    T = b.add(lib.Integrator(25.0, name="T"))
    loss = b.add(lib.Gain(-0.1, name="loss"))
    amb = b.add(lib.Constant(1.0, name="ambient"))
    sp = b.add(lib.Constant(20.0, name="T_set"))
    err = b.add(lib.Adder(2, operators="+-", name="error"))
    bal = b.add(lib.Adder(3, operators="+++", name="bal"))
    rl = b.add(lib.Relay(0.0, 0.0, 5.0, 0.0, 0.0, name="thermostat"))
    b.connect(T.output_ports[0], loss.input_ports[0])
    b.connect(sp.output_ports[0], err.input_ports[0])
    b.connect(T.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], rl.input_ports[0])
    b.connect(loss.output_ports[0], bal.input_ports[0])
    b.connect(amb.output_ports[0], bal.input_ports[1])
    b.connect(rl.output_ports[0], bal.input_ports[2])
    b.connect(bal.output_ports[0], T.input_ports[0])
    return b.build(), T


def test_chattering_relay_is_reported_with_count_and_window():
    """With its switching kept (``sliding_mode=False``)."""
    d, T = _thermostat()
    results, reports = _simulate(
        d, d.create_context(), (0.0, 60.0),
        options=SimulatorOptions(sliding_mode=False),
        recorded_signals={"T": T.output_ports[0]},
    )
    assert len(reports) == 1
    report = results.early_stop
    assert report.reason == "max_major_steps"
    assert report.blocks == ("thermostat",)
    assert report.time == pytest.approx(4.0546, abs=1e-3)
    fired = sum(e.count for e in report.events if e.block == "thermostat")
    assert fired >= 190  # nearly all of the 200 default major steps
    msg = str(reports[0].message)
    assert f"thermostat: {fired} zero-crossings in" in msg
    assert "hysteresis" in msg and "zeno_protection_enabled=True" in msg


def test_relay_switching_dropped_is_reported():
    """With budget to spare the run reaches 60 s with the heater latched on
    (T = 59.85, the sliding-mode answer is 20)."""
    d, T = _thermostat()
    results, reports = _simulate(
        d, d.create_context(), (0.0, 60.0),
        options=SimulatorOptions(max_major_steps=1000, sliding_mode=False),
        recorded_signals={"T": T.output_ports[0]},
    )
    assert float(results.context.time) == pytest.approx(60.0)
    assert len(reports) == 1
    report = results.early_stop
    assert report.reason == "switching"
    assert report.blocks == ("thermostat",)
    assert report.time == pytest.approx(4.0546, abs=1e-3)
    assert "dropped" in str(reports[0].message)


def test_relay_switching_frozen_by_zeno_protection_is_reported():
    """Zeno protection latches the heater off (T = 10.04 at 60 s)."""
    d, T = _thermostat()
    results, reports = _simulate(
        d, d.create_context(), (0.0, 60.0),
        options=SimulatorOptions(zeno_protection_enabled=True, sliding_mode=False),
        recorded_signals={"T": T.output_ports[0]},
    )
    assert len(reports) == 1
    assert results.early_stop.reason == "switching"
    assert results.early_stop.blocks == ("thermostat",)
    assert "frozen by zeno_protection_enabled" in str(reports[0].message)


def _ball():
    ball = BouncingBall(e=0.5, name="ball")
    return ball, ball.create_context().with_continuous_state(np.array([10.0, 0.0]))


def test_zeno_ball_is_reported_with_count_and_window():
    """Impacts accumulate at t1 (1 + e) / (1 - e) = 4.2835 s."""
    ball, ctx = _ball()
    results, reports = _simulate(ball, ctx, (0.0, 6.2835))
    assert len(reports) == 1
    report = results.early_stop
    assert report.reason == "max_major_steps"
    assert report.blocks == ("ball",)
    assert report.time == pytest.approx(4.2835, abs=1e-3)
    (burst,) = report.events
    assert burst.count >= 190
    assert burst.first == pytest.approx(np.sqrt(2 * 10.0 / 9.81), rel=1e-6)
    msg = str(reports[0].message)
    assert f"ball: {burst.count} zero-crossings in" in msg
    assert "zeno_protection_enabled=True" in msg
    assert "hysteresis" not in msg  # not a relay


def test_zeno_protection_finishes_the_ball_silently():
    ball, ctx = _ball()
    results, reports = _simulate(
        ball, ctx, (0.0, 6.2835),
        options=SimulatorOptions(zeno_protection_enabled=True),
    )
    assert float(results.context.time) == pytest.approx(6.2835)
    assert reports == [] and results.early_stop is None


# --- 1.0: one report, filterable like any UserWarning -----------------------


def test_early_stop_warning_is_a_userwarning_that_filters_can_raise():
    assert issubclass(EarlyStopWarning, UserWarning)
    d = _runaway_current()
    with warnings.catch_warnings():
        warnings.simplefilter("error", EarlyStopWarning)
        with pytest.raises(EarlyStopWarning, match="current"):
            jaxonomy.simulate(d, d.create_context(), (0.0, 2.0))


def test_healthy_and_terminated_runs_have_no_early_stop():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    k = b.add(lib.Gain(-1.0, name="k"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    d = b.build()
    results, reports = _simulate(d, d.create_context(), (0.0, 2.0))
    assert reports == [] and results.early_stop is None

    # A terminal event ends a run early on purpose: not an early stop.
    class Falling(jaxonomy.LeafSystem):
        def __init__(self):
            super().__init__(name="falling")
            self.declare_continuous_state(default_value=np.array(1.0), ode=lambda t, s: -1.0)
            self.declare_zero_crossing(
                guard=lambda t, s: s.continuous_state - 0.5,
                direction="positive_then_non_positive",
                terminal=True,
            )

    sys_ = Falling()
    results, reports = _simulate(sys_, sys_.create_context(), (0.0, 2.0))
    assert float(results.context.time) == pytest.approx(0.5)
    assert reports == [] and results.early_stop is None
