# SPDX-License-Identifier: MIT

"""Dopri5's bookkeeping stays off its per-step hot path.

The early-stop report and the step-collapse record need a few facts about a
run's steps. Collecting them must not make every step pay: a select over the
whole solver state on every attempt, or a value read from before the step
loop after it (which makes XLA copy the loop's operands), cost large models a
fifth of their run time. These tests pin the structure that keeps them cheap,
and that moving the checks from every step to every window of steps changes
no answer.
"""

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.backend import ODESolver
from jaxonomy.backend._jax.dopri5 import Dopri5Solver
from jaxonomy.backend._jax.ode_solver_impl import track_last_finite, track_steps
from jaxonomy.simulation import EarlyStopWarning, SimulatorOptions

pytestmark = pytest.mark.minimal

N = 7


def _decay(n=N):
    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Constant(0.0, name="u"))
    plant = b.add(
        lib.LTISystem(-np.eye(n), np.zeros((n, 1)), np.ones((1, n)), np.zeros((1, 1)),
                      np.ones(n), name="plant")
    )
    b.connect(u.output_ports[0], plant.input_ports[0])
    return b.build()


def _solver_and_state(options):
    d = _decay()
    ctx = d.create_context()
    solver = ODESolver(d, options=options.ode_options)
    return solver, solver.initialize(ctx), ctx


def _selects_of_shape(jaxpr, shape):
    """``select_n`` equations producing ``shape``, through nested calls but
    not into loops (an attempt's Runge-Kutta stages)."""
    count = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "select_n" and eqn.outvars[0].aval.shape == shape:
            count += 1
        inner = eqn.params.get("jaxpr") if eqn.primitive.name in ("pjit", "closed_call", "jit") else None
        if inner is not None:
            count += _selects_of_shape(getattr(inner, "jaxpr", inner), shape)
    return count


def test_a_dopri5_attempt_selects_the_dense_interpolant_once():
    """An attempt keeps or rejects its step with one select per solver array;
    stopping a collapsed step selects only a few scalars on top of that."""
    solver, state, ctx = _solver_and_state(SimulatorOptions(ode_solver_method="dopri5"))
    assert isinstance(solver, Dopri5Solver)

    def attempt(s):
        return solver.attempt_rk_step(
            lambda y, t: solver.flat_ode_rhs(y, t, ctx), 1.0, s
        )

    jaxpr = jax.make_jaxpr(attempt)(state).jaxpr
    assert _selects_of_shape(jaxpr, (5, N)) == 1
    assert _selects_of_shape(jaxpr, (N,)) <= 2  # the state and its derivative


def test_step_tracking_reads_the_record_and_last_finite_state_from_the_new_state():
    """A solver step carries the step record and the last finite state through
    unchanged, so the trackers read them from the step's result: reading the
    state from before the step keeps the step loop's input alive."""
    solver, prev, _ = _solver_and_state(SimulatorOptions(ode_solver_method="dopri5"))
    assert prev.steps is not None and prev.y_finite is not None
    marker = dataclasses.replace(
        prev,
        y_finite=jnp.full_like(prev.y_finite, 7.0),
        t_finite=jnp.asarray(3.0, dtype=jnp.result_type(prev.t_finite)),
        steps=prev.steps._replace(k=prev.steps.k + 5),
    )
    bad = dataclasses.replace(marker, y=jnp.full_like(marker.y, jnp.nan))
    kept = track_last_finite(prev, bad)
    np.testing.assert_array_equal(kept.y_finite, marker.y_finite)
    assert float(kept.t_finite) == 3.0
    assert int(track_steps(prev, marker).steps.k) == int(prev.steps.k) + 6


def _runaway():
    """x' = 2000 x from 1e-3: overflows near t = 0.354 s."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1e-3, name="x"))
    k = b.add(lib.Gain(2000.0, name="k"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    return b.build(), x


def _singular():
    """x' = -1/x from 1: singular at t = 0.5, where the steps stop making
    progress."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    inv = b.add(lib.Reciprocal(name="inverse"))
    neg = b.add(lib.Gain(-1.0, name="neg"))
    b.connect(x.output_ports[0], inv.input_ports[0])
    b.connect(inv.output_ports[0], neg.input_ports[0])
    b.connect(neg.output_ports[0], x.input_ports[0])
    return b.build(), x


def _run(build, monkeypatch, per_step, horizon, **opts):
    jaxonomy.simulation.clear_simulate_cache()
    if per_step:
        # The per-step path, as runs with zero crossings or batched take it.
        monkeypatch.setattr(Dopri5Solver, "defers_last_finite", False)
    d, x = build()
    options = SimulatorOptions(ode_solver_method="dopri5", buffer_length=100_000, **opts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EarlyStopWarning)
        r = jaxonomy.simulate(
            d, d.create_context(), (0.0, horizon), options=options,
            recorded_signals={"x": x.output_ports[0]},
        )
    monkeypatch.undo()
    return r


@pytest.mark.parametrize("max_major_step_length", [None, 0.05])
def test_last_finite_state_found_per_window_is_the_one_found_per_step(
    monkeypatch, max_major_step_length
):
    """Without zero crossings the windowed step loop stops right after a step
    that goes non-finite and recovers the last finite state from that step's
    interpolant; the report and the recording equal those of tracking it on
    every step."""
    windowed = _run(_runaway, monkeypatch, False, 1.0,
                    max_major_step_length=max_major_step_length)
    per_step = _run(_runaway, monkeypatch, True, 1.0,
                    max_major_step_length=max_major_step_length)
    assert windowed.early_stop is not None
    assert windowed.early_stop.reason == per_step.early_stop.reason == "non_finite"
    assert windowed.early_stop.time == per_step.early_stop.time
    assert windowed.early_stop.message == per_step.early_stop.message
    np.testing.assert_array_equal(np.asarray(windowed.time), np.asarray(per_step.time))
    np.testing.assert_array_equal(
        np.asarray(windowed.outputs["x"]), np.asarray(per_step.outputs["x"])
    )


def test_a_singular_run_stops_where_it_did_with_its_checks_per_window(monkeypatch):
    """The progress check and the last finite state, run once per window of
    steps, stop a singular run at the same place with the same report."""
    windowed = _run(_singular, monkeypatch, False, 2.0)
    per_step = _run(_singular, monkeypatch, True, 2.0)
    assert windowed.early_stop.reason == per_step.early_stop.reason == "step_size"
    assert windowed.early_stop.time == pytest.approx(per_step.early_stop.time, abs=1e-9)
    assert 0.49 < windowed.early_stop.time < 0.51
    assert windowed.early_stop.blocks == per_step.early_stop.blocks == ("x",)


def test_a_run_is_diagnosed_once_after_it_ends(monkeypatch):
    """The post-run checks (the chattering switch, the early-stop report)
    read one diagnosis of the run, not one each."""
    from jaxonomy.simulation import early_stop

    calls = []
    real = early_stop.diagnose

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(early_stop, "diagnose", counted)
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    k = b.add(lib.Gain(-1.0, name="k"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    d = b.build()
    jaxonomy.simulate(d, d.create_context(), (0.0, 1.0))
    assert len(calls) == 1
