# SPDX-License-Identifier: MIT

"""A batch's results grid gives the step metrics of every point.

``y' = k (1 - y)``, ``y(0) = 0``, swept over ``k``: a unit step whose
response ``1 - exp(-k t)`` enters a band of ``b`` around 1 for good at
``ln(1 / b) / k``, and never overshoots.
"""

import numpy as np
import pytest

import jax.numpy as jnp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, simulate_batch

pytestmark = pytest.mark.minimal

GAINS = np.array([1.0, 2.0, 4.0, 8.0])
DT = 1e-3


def _lag():
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    k = b.add(lib.Gain(1.0, name="k"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(one.output_ports[0], err.input_ports[0])
    b.connect(y.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], y.input_ports[0])
    return b.build(name="lag"), y


def _sweep(t_end=6.0):
    d, y = _lag()
    return simulate_batch(
        d, (0.0, t_end), {"k.gain": jnp.asarray(GAINS)},
        options=SimulatorOptions(rtol=1e-10, atol=1e-12, record_provenance=True, max_major_steps=50),
        recorded_signals={"y": y.output_ports[0]},
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=DT),
    )


def test_a_sweep_gives_the_settling_time_of_every_point_in_its_stated_band():
    sweep = _sweep()
    grid = sweep.step_metrics("y", settling_band=0.02, final_value=1.0)
    assert grid.settling_band == 0.02
    np.testing.assert_allclose(grid.settling_time, np.log(50.0) / GAINS, atol=1e-5)
    assert np.all(grid.overshoot < 1e-6)  # percent; the solver may round past 1
    assert grid.settled.all()
    wide = sweep.step_metrics("y", settling_band=0.05, final_value=1.0)
    np.testing.assert_allclose(wide.settling_time, np.log(20.0) / GAINS, atol=1e-5)


def test_each_point_of_the_grid_is_linked_to_its_run():
    sweep = _sweep()
    grid = sweep.step_metrics("y", final_value=1.0)
    member = grid.member(2)
    assert float(member.parameters["k.gain"]) == GAINS[2]
    assert member.manifest is sweep.manifests[2]
    assert member.values["settling_time"] == grid.settling_time[2]
    alone = member.replay()
    again = jaxonomy.library.step_metrics(alone.time, alone.outputs["y"], final_value=1.0)
    assert again.settling_time == pytest.approx(grid.settling_time[2], abs=1e-12)


def test_a_point_that_has_not_settled_says_so():
    sweep = _sweep(t_end=2.0)  # k = 1 needs 3.9 s to enter a 2 % band
    grid = sweep.step_metrics("y", final_value=1.0)
    assert list(grid.settled) == [False, True, True, True]
    assert np.isinf(grid.settling_time[0])
