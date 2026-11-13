# SPDX-License-Identifier: MIT

"""Trade-offs: a non-dominated filter over objective values, and a front
traced over a design box whose points are batch members that replay alone."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import non_dominated, pareto_front
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def test_non_dominated_keeps_exactly_the_front():
    v = np.array([[1, 5], [2, 3], [3, 3], [4, 1], [2, 4], [5, 5], [2, 3]], dtype=float)
    np.testing.assert_array_equal(non_dominated(v), [True, True, False, True, False, False, True])
    # Maximizing the second objective: (1, 5) is now no worse than any row.
    np.testing.assert_array_equal(
        non_dominated(v, ["min", "max"]), [True, False, False, False, False, False, False]
    )


def _two_integrators():
    """x1(t) = p1 t, x2(t) = p2 t: at t = 1 the design itself."""
    b = jaxonomy.DiagramBuilder()
    outs = []
    for i in (1, 2):
        c = b.add(lib.Constant(0.0, name=f"p{i}"))
        x = b.add(lib.Integrator(0.0, name=f"x{i}"))
        b.connect(c.output_ports[0], x.input_ports[0])
        outs.append(x)
    return b.build(name="design"), outs


def test_the_front_lies_on_the_analytic_one_and_its_points_replay():
    d, (x1, x2) = _two_integrators()

    def f1(run):  # distance squared to (0, 0) ...
        return run.outputs["x1"][-1] ** 2 + run.outputs["x2"][-1] ** 2

    def f2(run):  # ... and to (1, 1): the front is the segment between them
        return (run.outputs["x1"][-1] - 1.0) ** 2 + (run.outputs["x2"][-1] - 1.0) ** 2

    front = pareto_front(
        {"f1": f1, "f2": f2}, {"p1.value": (-0.5, 1.5), "p2.value": (-0.5, 1.5)},
        diagram=d, t_span=(0.0, 1.0), recorded_signals={"x1": x1.output_ports[0], "x2": x2.output_ports[0]},
        record_interval=0.1, options=SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12),
        n_points=9, start={"p1.value": 1.2, "p2.value": -0.3},
    )
    v = front.values
    assert len(front.points) >= 7
    # On the analytic front: sqrt(f1) + sqrt(f2) = sqrt(2).
    np.testing.assert_allclose(np.sqrt(v[:, 0]) + np.sqrt(v[:, 1]), np.sqrt(2.0), atol=1e-3)
    assert np.all(non_dominated(v))
    assert v[0, 0] == pytest.approx(0.0, abs=1e-6) and v[-1, 1] == pytest.approx(0.0, abs=1e-6)
    for point in front.points:
        run = point.replay()
        assert float(f1(run)) == point.values["f1"]
        assert float(f2(run)) == point.values["f2"]
    pick = front.pick(lambda o: o["f1"] + 3.0 * o["f2"])  # a stated reason for the choice
    assert pick in front.points
