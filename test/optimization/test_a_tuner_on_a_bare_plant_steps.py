# SPDX-License-Identifier: MIT

"""A tuner given a bare ``LTISystem`` and a step target builds its step loop and tunes, as it does with the same plant
inside a diagram: the step runs on a copy of the plant (the plant itself is in the frequency loop), its states laid
out on that copy."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import AutoTuner, StepTarget
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

A = np.array([[-2.0, -0.1], [5.0, -0.1]])  # a DC motor: current and speed
B, C, D = np.array([[2.0], [0.0]]), np.array([[0.0, 1.0]]), np.array([[0.0]])
KW = dict(n=100.0, sim_time=2.0, Ms=1.4, Mt=1.4, structure="PID", pid_gains_0=[0.5, 1.0, 0.01],
          pid_gains_upper_bounds=[20.0, 100.0, 1.0])


def _step():
    return StepTarget(final_value=1.0, initial_value=0.0, x0=np.array([0.0, 0.0]))


def _in_a_diagram():
    b = jaxonomy.DiagramBuilder()
    m = b.add(lib.LTISystem(A, B, C, D, name="plant"))
    b.export_input(m.input_ports[0])
    b.export_output(m.output_ports[0])
    return b.build(name="motor")


def test_a_tuner_on_a_bare_lti_plant_with_a_step_target_builds_and_tunes_as_in_a_diagram():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bare = AutoTuner(lib.LTISystem(A, B, C, D, name="plant"), step=_step(), **KW)
        wrapped = AutoTuner(_in_a_diagram(), x_op=jnp.zeros(2), u_op=jnp.array(0.0), step=_step(), **KW)
        gains, res = bare.tune()
        expected, _ = wrapped.tune()
    assert res.check is not None and np.isfinite(res.check.step.settling_time)
    np.testing.assert_allclose(gains, expected, rtol=1e-9, atol=1e-12)
    t, y, _, _ = bare.step_response(gains)
    _, y_wrapped, _, _ = wrapped.step_response(gains)
    np.testing.assert_allclose(y, y_wrapped, rtol=1e-9, atol=1e-12)
    assert abs(y[-1] - 1.0) < 0.05  # the speed reaches the step
