# SPDX-License-Identifier: MIT

"""BDF restarts at first order before it gives up on a step.

A sampled input that jumps at a discrete update changes the right-hand side
without an event, and the backward differences still carry the derivative
from before it: the error estimate stays of order ``h * jump`` and, under a
tight absolute tolerance, the step is driven below the floating-point
resolution of ``t``. Without the restart the solve aborted there (a NaN
state from the jump on). With it, the solver restarts at first order from
the last accepted point and the solution matches the analytic one.

Also: a run that ends non-finite warns even when the final context is not
returned (the recorded signals carry the symptom).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import SimulatorOptions, simulate
from jaxonomy.library import Adder, Constant, Gain, Integrator, Step, ZeroOrderHold
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

pytestmark = pytest.mark.minimal

JUMP_AT = 2.30005  # off the sampling grid: the hold takes it at 2.3001
RATE = 1000.0  # 1/s, a 1 ms lag
AMPLITUDE = 30.0


def _lag_behind_a_sampled_step():
    builder = jaxonomy.DiagramBuilder()
    step = builder.add(Step(start_value=0.0, end_value=AMPLITUDE, step_time=JUMP_AT, name="step"))
    hold = builder.add(ZeroOrderHold(dt=1e-4, name="hold"))
    error = builder.add(Adder(2, operators="+-", name="error"))
    gain = builder.add(Gain(RATE, name="gain"))
    lag = builder.add(Integrator(0.0, name="lag"))
    builder.connect(step.output_ports[0], hold.input_ports[0])
    builder.connect(hold.output_ports[0], error.input_ports[0])
    builder.connect(lag.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], gain.input_ports[0])
    builder.connect(gain.output_ports[0], lag.input_ports[0])
    return builder.build(name="sampled_jump"), lag


def test_tight_tolerance_survives_a_sampled_jump():
    diagram, lag = _lag_behind_a_sampled_step()
    options = SimulatorOptions(ode_solver_method="bdf", rtol=1e-10, atol=1e-12)
    end = 2.31
    results = simulate(diagram, diagram.create_context(), (0.0, end), options=options, recorded_signals={"x": lag.output_ports[0]})
    t = np.asarray(results.time)
    x = np.asarray(results.outputs["x"])
    assert np.isfinite(x).all()
    held_from = 2.3001
    expected = np.where(t > held_from, AMPLITUDE * (1.0 - np.exp(-RATE * (t - held_from))), 0.0)
    np.testing.assert_allclose(x, expected, atol=1e-6)


def test_non_finite_run_warns_without_a_final_context():
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(Constant(np.nan, name="nan"))
    integ = builder.add(Integrator(0.0, name="integ"))
    builder.connect(src.output_ports[0], integ.input_ports[0])
    diagram = builder.build(name="nan_source")
    options = SimulatorOptions(ode_solver_method="bdf", return_context=False)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        simulate(diagram, diagram.create_context(), (0.0, 0.1), options=options, recorded_signals={"x": integ.output_ports[0]})
    assert any("non-finite continuous state" in str(r.message) for r in records)
