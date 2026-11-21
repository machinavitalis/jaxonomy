# SPDX-License-Identifier: MIT

"""A vectorised batch's member run alone, against its row.

``simulate_batch(use_vmap=True)`` evaluates its members side by side. Where
the model's blocks do elementwise arithmetic (sums, gains, integrators), the
vectorised kernel takes the same operations in the same order as a single
run, so ``simulate`` on a member's values and seed gives its row bit for
bit. Where a block multiplies matrices (an ``LTISystem``), XLA takes the
batch's matrix-vector products as one matrix-matrix product, which sums in
another order: the member alone differs from its row in the last digits,
and ``BatchSimulationResults.replay(i)`` gives the row bit for bit.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, simulate_batch

pytestmark = pytest.mark.minimal

_OPTIONS = SimulatorOptions(max_major_steps=400, buffer_length=600)
_GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1)


def _chain(n=6):
    b = jaxonomy.DiagramBuilder()
    prev, last = None, None
    for i in range(n):
        a = b.add(lib.Adder(2, operators="+-", name=f"a{i}"))
        k = b.add(lib.Gain(4.0, name=f"k{i}"))
        v = b.add(lib.Integrator(0.0, name=f"v{i}"))
        x = b.add(lib.Integrator(1.0 if i == 0 else 0.0, name=f"x{i}"))
        b.connect(x.output_ports[0], k.input_ports[0])
        b.connect(k.output_ports[0], a.input_ports[1])
        b.connect(a.output_ports[0], v.input_ports[0])
        b.connect(v.output_ports[0], x.input_ports[0])
        src = b.add(lib.Constant(0.0, name="f")) if prev is None else prev
        b.connect(src.output_ports[0], a.input_ports[0])
        prev = last = x
    return b.build(), "k0.gain", last.name


def _state_space():
    rng = np.random.default_rng(3)
    n = 6
    A = -np.eye(n) + 0.3 * rng.standard_normal((n, n))
    B, C = rng.standard_normal((n, 1)), rng.standard_normal((1, n))
    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Sine(frequency=1.0, amplitude=1.0, name="u"))
    k = b.add(lib.Gain(1.0, name="k"))
    p = b.add(lib.LTISystem(A, B, C, np.zeros((1, 1)), name="plant"))
    b.connect(u.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], p.input_ports[0])
    return b.build(), "k.gain", "plant"


def _rows_and_members(diagram, swept, recorded):
    values = np.linspace(0.5, 1.5, 12)
    batch = simulate_batch(
        diagram, (0.0, 5.0), {swept: values}, options=_OPTIONS,
        recorded_signals={"y": diagram[recorded].output_ports[0]},
        results_options=_GRID, use_vmap=True, seed=7,
    )
    alone = []
    for i, value in enumerate(values):
        d = diagram.with_parameters({swept: value})
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 5.0), options=_OPTIONS, seed=batch.seeds[i],
            recorded_signals={"y": d[recorded].output_ports[0]}, results_options=_GRID,
        )
        alone.append(np.asarray(res.outputs["y"]))
    return batch, np.asarray(batch.outputs["y"]), np.stack(alone)


def test_a_member_of_elementwise_blocks_runs_alone_bit_for_bit():
    _, rows, alone = _rows_and_members(*_chain())
    np.testing.assert_array_equal(alone, rows)


def test_a_member_through_a_matrix_product_differs_alone_in_its_last_digits_only():
    batch, rows, alone = _rows_and_members(*_state_space())
    scale = np.abs(rows).max()
    assert np.abs(alone - rows).max() <= 16 * np.finfo(float).eps * scale
    for i in (0, 5, 11):
        np.testing.assert_array_equal(np.asarray(batch.replay(i).outputs["y"]), rows[i])
