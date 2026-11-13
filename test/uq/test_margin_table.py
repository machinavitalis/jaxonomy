# SPDX-License-Identifier: MIT

"""A design sweep scored against requirements: the margin of each design and
requirement, the feasible set, and the binding requirement of each design."""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import trajectory_metrics as tm
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, simulate_batch
from jaxonomy.testing.markers import skip_if_not_jax
from jaxonomy.uq import Requirement, margin_table

skip_if_not_jax()

GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.05)


def _sweep():
    """x' = a (K - x): 50 designs over a 10 x 5 grid of K and a."""
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    k = b.add(lib.Gain(1.0, name="K"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    a = b.add(lib.Gain(1.0, name="a"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(one.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], a.input_ports[0])
    b.connect(a.output_ports[0], x.input_ports[0])
    d = b.build()
    K, A = np.meshgrid(np.linspace(0.5, 3.0, 10), np.linspace(0.5, 4.0, 5), indexing="ij")
    batch = simulate_batch(
        d, (0.0, 3.0), {"K.gain": jnp.asarray(K.ravel()), "a.gain": jnp.asarray(A.ravel())},
        SimulatorOptions(math_backend="jax", max_major_steps=200, rtol=1e-8, atol=1e-10),
        {"x": x.output_ports[0]}, results_options=GRID,
    )
    return batch


def _final(run):
    return run.outputs["x"][-1]


def _rise(run):  # time to reach 90 % of the final sample
    x = np.asarray(run.outputs["x"])
    return float(np.asarray(run.time)[np.argmax(x >= 0.9 * x[-1])])


REQS = [
    Requirement("reach", _final, 1.2, sense=">="),
    Requirement("peak", "peak", 2.5, signal="x"),
    Requirement("rise", _rise, 1.0),
]


def test_margins_match_the_hand_computed_ones_exactly():
    batch = _sweep()
    table = margin_table(batch, REQS)
    assert table.values.shape == table.margins.shape == (50, 3)
    assert table.requirements == ["reach", "peak", "rise"]

    t = np.asarray(batch.time)
    for i in range(50):
        x = np.asarray(batch.outputs["x"][i])
        run = type("Run", (), {"time": t, "outputs": {"x": x}})
        by_hand = [
            (float(x[-1]) - 1.2) / 1.2,
            (2.5 - float(tm.peak(t, x))) / 2.5,
            (1.0 - _rise(run)) / 1.0,
        ]
        np.testing.assert_array_equal(table.margins[i], by_hand)
    assert np.array_equal(table.feasible, np.all(table.margins >= 0.0, axis=1))
    assert 0 < table.feasible.sum() < 50  # some designs pass, some do not


def test_each_rejected_design_is_bound_by_its_most_negative_margin():
    table = margin_table(_sweep(), REQS)
    assert len(table.rejected) > 0
    for i in table.rejected:
        worst = table.requirements[int(np.argmin(table.margins[i]))]
        assert table.binding[i] == worst
        assert table.margins_of(i)[worst] < 0
    chosen = table.most_robust()
    assert table.feasible[chosen]
    assert min(table.margins_of(chosen).values()) == table.margins[table.feasible].min(axis=1).max()
    rows = table.rows()
    assert rows[chosen]["feasible"] and set(rows[chosen]) >= {"K.gain", "a.gain", "reach margin"}


def test_values_computed_elsewhere_enter_the_table():
    table = margin_table(None, [Requirement("mass", bound=2.0)], values={"mass": [1.0, 2.0, 3.0]})
    np.testing.assert_array_equal(table.margins[:, 0], [0.5, 0.0, -0.5])
    assert list(table.feasible) == [True, True, False]
    with pytest.raises(ValueError, match="no batch"):
        margin_table(None, REQS)
