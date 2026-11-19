# SPDX-License-Identifier: MIT

"""A batch over an initial condition starts each row at its own value.

``simulate_batch`` over ``{"intg.initial_state": [0.5, 2.0]}`` patches the
parameter into one context per member; the state that parameter seeds is
seeded again from it, as a ``with_parameters`` copy's fresh context seeds
it, so each row starts at its value and ``replay(i)`` gives its row.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal

X0 = [0.5, 2.0, -1.25]
# Rows on one grid, so a member's replay is compared row for row.
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1)


def _decay():
    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Gain(-1.0, name="g"))
    x = b.add(lib.Integrator(1.0, name="intg"))
    b.connect(x.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], x.input_ports[0])
    return b.build(), x


@pytest.mark.parametrize("use_vmap", [False, True])
def test_each_row_starts_at_its_own_initial_state(use_vmap):
    d, x = _decay()
    res = jaxonomy.simulate_batch(
        d, (0.0, 1.0),
        param_batches={"intg.initial_state": jnp.array(X0)},
        recorded_signals={"y": x.output_ports[0]},
        options=SimulatorOptions(max_major_steps=200),
        results_options=GRID,
        use_vmap=use_vmap,
    )
    y = np.asarray(res.outputs["y"])
    np.testing.assert_array_equal(y[:, 0], X0)
    np.testing.assert_allclose(y[:, -1], np.array(X0) * np.exp(-1.0), rtol=1e-5)
    for i in range(len(X0)):
        np.testing.assert_array_equal(np.asarray(res.replay(i).outputs["y"]), y[i])


def test_a_discrete_initial_state_is_swept_too():
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    acc = b.add(lib.Adder(2, name="acc"))
    z = b.add(lib.UnitDelay(dt=0.1, initial_state=0.0, name="z"))
    b.connect(one.output_ports[0], acc.input_ports[0])
    b.connect(z.output_ports[0], acc.input_ports[1])
    b.connect(acc.output_ports[0], z.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate_batch(
        d, (0.0, 0.35),
        param_batches={"z.initial_state": jnp.array([0.0, 10.0])},
        recorded_signals={"z": z.output_ports[0]},
        options=SimulatorOptions(max_major_steps=200),
    )
    z_rows = np.asarray(res.outputs["z"])
    np.testing.assert_array_equal(z_rows[:, 0], [0.0, 10.0])
    assert z_rows[1, -1] - z_rows[0, -1] == pytest.approx(10.0)


def test_a_batch_over_a_gain_keeps_the_state_it_was_given():
    # A swept parameter that seeds no state leaves the states as they were.
    d, x = _decay()
    res = jaxonomy.simulate_batch(
        d, (0.0, 1.0),
        param_batches={"g.gain": jnp.array([-1.0, -2.0])},
        recorded_signals={"y": x.output_ports[0]},
        options=SimulatorOptions(max_major_steps=200),
    )
    np.testing.assert_array_equal(np.asarray(res.outputs["y"])[:, 0], [1.0, 1.0])
