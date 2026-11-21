# SPDX-License-Identifier: MIT

"""A fixed RK4 step past the model's stability bound is said, once.

A 2 ms lag (``y' = 500 (1 - y)``) under ``ode_solver_method="rk4"`` with a
10 ms step: each step multiplies the error by ``R(-5) = 13.7``, so the run
returns a finite, growing answer (5e22 after 0.2 s). The step is fixed and
the model's fastest mode is known before the run, so ``simulate`` warns,
naming the mode, its state and the step that holds it; a stable step is
silent.
"""

import warnings

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _lag():
    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Constant(1.0, name="u"))
    e = b.add(lib.Adder(2, operators="+-", name="e"))
    k = b.add(lib.Gain(500.0, name="k"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(u.output_ports[0], e.input_ports[0])
    b.connect(y.output_ports[0], e.input_ports[1])
    b.connect(e.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], y.input_ports[0])
    return b.build(name="lag"), y


def _run(**options):
    d, y = _lag()
    opts = SimulatorOptions(
        ode_solver_method="rk4", max_major_steps=1000, buffer_length=1000, **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(d, d.create_context(), (0.0, 0.2), options=opts,
                                recorded_signals={"y": y.output_ports[0]})
    said = [str(w.message) for w in caught if "rk4" in str(w.message)]
    return np.asarray(res.outputs["y"]), said


def test_an_rk4_step_past_the_stability_bound_is_said_once():
    y, said = _run(max_major_step_length=1e-2)
    assert np.abs(y).max() > 1e10  # what the run returns
    assert len(said) == 1, said
    msg = said[0]
    for part in ("0.01 s", "-500", "'y'", "0.00557", "max_minor_step_size"):
        assert part in msg, msg


def test_a_stable_rk4_step_is_silent():
    y, said = _run(max_minor_step_size=1e-3)
    assert said == []
    assert abs(y[-1] - 1.0) < 1e-6


def test_an_rk4_run_whose_end_time_is_traced_runs_unchecked():
    # Under an outer jit over the end time there is no horizon to check the
    # step on, as for the ``auto`` decision: the run goes ahead, silent.
    d, y = _lag()
    opts = SimulatorOptions(
        ode_solver_method="rk4", max_minor_step_size=1e-3, max_major_steps=1000)
    ctx = d.create_context()

    @jax.jit
    def end(tf):
        res = jaxonomy.simulate(d, ctx, (0.0, tf), options=opts)
        return res.context[y.system_id].continuous_state

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traced = float(end(0.2))
    assert [w for w in caught if "rk4" in str(w.message)] == []
    res = jaxonomy.simulate(d, ctx, (0.0, 0.2), options=opts)
    assert traced == pytest.approx(
        float(res.context[y.system_id].continuous_state), abs=1e-12)
