# SPDX-License-Identifier: MIT
"""BatteryPack: n_series x n_parallel Tremblay-Dessaint cells.

A pack of one string with no spread is ``n_series`` BatteryCells in series;
parallel strings share the pack current so that their terminal voltages are
equal, and every cell integrates its own string's current; the spread of
capacity and resistance is a seeded draw.
"""

import time

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal

Ah_to_As = 3600.0

# Cell parameters away from the defaults, so a parameter the pack dropped or
# defaulted would show.
_CELL = dict(E0=3.6, K=0.008, Q=3.0, R=0.02, A=0.3, B=20.0, initial_SOC=0.9)


class _Load(library.SourceBlock):
    """Pack current (A, positive = discharge) with steps: a discharge, a rest,
    a charge long enough to turn the polarization current negative, a pulse."""

    def __init__(self, scale=1.0, **kwargs):
        self.scale = scale
        super().__init__(self._func, **kwargs)

    def _func(self, t):
        i = jnp.where(t >= 10.0, 15.0, 0.0)
        i = jnp.where(t >= 120.0, 0.0, i)
        i = jnp.where(t >= 150.0, -10.0, i)
        i = jnp.where(t >= 300.0, 30.0, i)
        i = jnp.where(t >= 320.0, 0.0, i)
        return self.scale * i


def _run(builder, t_end, recorded):
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=jaxonomy.SimulatorOptions(buffer_length=20000),
        recorded_signals=recorded,
    )
    assert results.time[0] == 0.0 and results.time[-1] == t_end
    return {k: np.asarray(v) for k, v in results.outputs.items()}


def test_a_series_pack_without_spread_is_its_cell_times_the_count():
    """One string, no spread: S cells in series, against a BatteryCell fed the
    same current in the same diagram (so both see the same solver steps)."""
    n_series = 12
    b = jaxonomy.DiagramBuilder()
    load = b.add(_Load(name="load"))
    cell = b.add(library.BatteryCell(**_CELL, name="cell"))
    pack = b.add(library.BatteryPack(n_series, 1, **_CELL, name="pack"))
    b.connect(load.output_ports[0], cell.input_ports[0])
    b.connect(load.output_ports[0], pack.input_ports[0])
    out = _run(
        b,
        500.0,
        {
            "i": load.output_ports[0],
            "v_cell": cell.output_ports[0],
            "soc_cell": cell.output_ports[1],
            "v_pack": pack.get_output_port("voltage"),
            "soc_pack": pack.get_output_port("soc"),
            "i_string": pack.get_output_port("string_current"),
        },
    )

    assert out["soc_pack"].shape[1:] == (n_series, 1)
    assert out["i_string"].shape[1:] == (1,)
    # the load swept the cell through discharge, rest, charge and a pulse:
    # 0.9 - 1650 As / 3 Ah, then + 1500 As and - 600 As
    np.testing.assert_allclose(
        [out["soc_cell"].min(), out["soc_cell"][-1]], [0.7472, 0.8306], atol=1e-3
    )
    np.testing.assert_allclose(out["v_pack"], n_series * out["v_cell"], rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        out["soc_pack"],
        np.broadcast_to(out["soc_cell"][:, None, None], out["soc_pack"].shape),
        rtol=1e-9,
        atol=0,
    )
    np.testing.assert_array_equal(out["i_string"][:, 0], out["i"])


def test_parallel_string_currents_sum_to_the_pack_current_and_drive_each_cells_soc():
    pack_ = library.BatteryPack(
        8, 3, **_CELL, capacity_spread=0.05, resistance_spread=0.1, seed=1, name="pack"
    )
    b = jaxonomy.DiagramBuilder()
    load = b.add(_Load(scale=3.0, name="load"))
    pack = b.add(pack_)
    charge = b.add(library.Integrator(jnp.zeros(3), name="charge"))
    b.connect(load.output_ports[0], pack.input_ports[0])
    b.connect(pack.get_output_port("string_current"), charge.input_ports[0])
    out = _run(
        b,
        500.0,
        {
            "i": load.output_ports[0],
            "i_string": pack.get_output_port("string_current"),
            "soc": pack.get_output_port("soc"),
            "charge": charge.output_ports[0],
        },
    )

    # the split is not trivial: the strings differ and carry different currents
    i_on = out["i_string"][np.abs(out["i"]) > 0]
    assert np.ptp(i_on, axis=1).min() > 1e-3
    np.testing.assert_allclose(out["i_string"].sum(axis=1), out["i"], rtol=0, atol=1e-10)

    # each cell's SOC is its string's charge over its own capacity
    capacity = pack_.cell_capacity
    expected = _CELL["initial_SOC"] - out["charge"][:, None, :] / (capacity * Ah_to_As)
    assert 0.0 < out["soc"].min() and out["soc"].max() < 1.0  # never saturated
    np.testing.assert_allclose(out["soc"], expected, rtol=0, atol=1e-10)


def test_the_spread_is_a_seeded_draw_with_the_stated_spread():
    def pack(seed, spread=0.05):
        return library.BatteryPack(
            96, 4, capacity_spread=spread, resistance_spread=2 * spread, seed=seed
        )

    a, again, other = pack(7), pack(7), pack(8)
    np.testing.assert_array_equal(again.cell_capacity, a.cell_capacity)
    np.testing.assert_array_equal(again.cell_resistance, a.cell_resistance)
    assert not np.allclose(other.cell_capacity, a.cell_capacity)
    assert not np.allclose(other.cell_resistance, a.cell_resistance)
    # capacity and resistance are drawn independently
    assert abs(np.corrcoef(a.cell_capacity.ravel(), a.cell_resistance.ravel())[0, 1]) < 0.2

    # unit-mean lognormal factors with the stated relative standard deviation,
    # within sampling error over 384 cells
    for values, nominal, spread in (
        (a.cell_capacity, 2.3, 0.05),
        (a.cell_resistance, 0.01, 0.10),
    ):
        assert values.shape == (96, 4)
        factor = values / nominal
        assert abs(factor.mean() - 1.0) < 4 * spread / np.sqrt(factor.size)
        assert abs(factor.std() / spread - 1.0) < 0.15

    # positive however wide the spread
    wide = pack(7, spread=1.0)
    assert wide.cell_capacity.min() > 0.0 and wide.cell_resistance.min() > 0.0
    # no spread: every cell is the nominal cell
    flat = pack(7, spread=0.0)
    np.testing.assert_array_equal(flat.cell_capacity, np.full((96, 4), 2.3))
    np.testing.assert_array_equal(flat.cell_resistance, np.full((96, 4), 0.01))


def test_the_same_seed_runs_the_same_pack_and_another_seed_another():
    def string_currents(seed):
        b = jaxonomy.DiagramBuilder()
        load = b.add(library.Constant(20.0, name="load"))
        pack = b.add(
            library.BatteryPack(
                6, 3, capacity_spread=0.05, resistance_spread=0.1, seed=seed, name="pack"
            )
        )
        b.connect(load.output_ports[0], pack.input_ports[0])
        out = _run(b, 100.0, {"i_string": pack.get_output_port("string_current")})
        r_string = pack.cell_resistance.sum(axis=0)
        return out["i_string"], r_string

    a, r_a = string_currents(5)
    again, _ = string_currents(5)
    other, _ = string_currents(6)
    np.testing.assert_array_equal(again, a)
    assert not np.allclose(other[-1], a[-1])

    # full cells all have the same open-circuit voltage, so at the start the
    # strings share the current in proportion to their conductance
    g = 1.0 / r_a
    np.testing.assert_allclose(a[0], 20.0 * g / g.sum(), rtol=1e-12)


def test_weaker_strings_carry_less_current_and_smaller_cells_drain_faster():
    """Explicit per-cell arrays: string 2 has 1.5x the resistance in every
    cell; cell (0, 0) has 80 % of the capacity of the others."""
    n_series, n_parallel = 4, 3
    Q = np.full((n_series, n_parallel), 2.3)
    Q[0, 0] = 0.8 * 2.3
    R = np.full((n_series, n_parallel), 0.01)
    R[:, 2] *= 1.5
    b = jaxonomy.DiagramBuilder()
    load = b.add(library.Constant(10.0, name="load"))
    pack_ = library.BatteryPack(n_series, n_parallel, Q=Q, R=R, initial_SOC=0.95, name="pack")
    pack = b.add(pack_)
    b.connect(load.output_ports[0], pack.input_ports[0])
    out = _run(
        b,
        900.0,
        {
            "i_string": pack.get_output_port("string_current"),
            "soc": pack.get_output_port("soc"),
        },
    )
    np.testing.assert_array_equal(pack_.cell_capacity, Q)
    np.testing.assert_array_equal(pack_.cell_resistance, R)

    i_string, soc = out["i_string"], out["soc"]
    # the resistive string carries the least current at every recorded time
    assert (i_string[:, 2] < i_string[:, 1]).all()
    assert (i_string[:, 2] < i_string[:, 0]).all()
    # the small cell drains faster than its string-mates, which carry the same
    # current, and as it drains it pulls its string's voltage down, so the
    # string ends up carrying less than an equal string without it
    assert (soc[-1, 0, 0] < soc[-1, 1:, 0] - 0.05).all()
    np.testing.assert_allclose(soc[-1, 1:, 0], soc[-1, 1, 0], rtol=1e-12)
    assert i_string[-1, 0] < i_string[-1, 1] - 0.05


def test_strings_split_the_current_so_their_terminal_voltages_are_equal():
    """Full cells, one E0 and R per string: string 0 has 0.1 V less per cell
    and a third of string 1's resistance."""
    A = 0.26422
    pack = library.BatteryPack(
        4, 2, E0=np.array([3.3, 3.4]), R=np.array([0.01, 0.03]), A=A
    )
    pack.input_ports[0].fix_value(10.0)
    ctx = pack.create_context()
    i_string = np.asarray(pack.get_output_port("string_current").eval(ctx))
    emf = 4 * (np.array([3.3, 3.4]) + A)  # full cells: E0 + A each
    r_string = 4 * np.array([0.01, 0.03])
    np.testing.assert_allclose(i_string, [5.0, 5.0], rtol=1e-12)
    terminal = emf - r_string * i_string
    np.testing.assert_allclose(terminal[1], terminal[0], rtol=1e-14)
    # before any current has flowed through the loop-breaking filter, the
    # voltage output is the conductance-weighted mean open-circuit voltage
    g = 1.0 / r_string
    np.testing.assert_allclose(
        pack.get_output_port("voltage").eval(ctx), (g * emf).sum() / g.sum(), rtol=1e-14
    )


def test_the_pack_parameters_must_fit_the_pack_shape():
    with pytest.raises(BlockParameterError, match="n_parallel"):
        library.BatteryPack(4, 0)
    with pytest.raises(BlockParameterError, match="n_series"):
        library.BatteryPack(2.5, 2)
    with pytest.raises(BlockParameterError, match="capacity_spread"):
        library.BatteryPack(4, 2, capacity_spread=-0.1)
    with pytest.raises(BlockParameterError, match=r"Q .*\(4, 2\)"):
        library.BatteryPack(4, 2, Q=np.ones(3))
    with pytest.raises(BlockParameterError, match="initial_SOC"):
        library.BatteryPack(4, 2, initial_SOC=np.ones((2, 4)))
    # one value per string broadcasts, and each cell can start at its own SOC
    library.BatteryPack(4, 2, R=np.array([0.01, 0.02]))
    soc0 = np.linspace(0.5, 0.9, 8).reshape(4, 2)
    pack = library.BatteryPack(4, 2, initial_SOC=soc0)
    pack.input_ports[0].fix_value(0.0)
    np.testing.assert_array_equal(pack.create_context().continuous_state.soc, soc0)


def test_a_96s4p_pack_builds_and_runs_a_load_profile():
    n_series, n_parallel = 96, 4
    start = time.perf_counter()
    b = jaxonomy.DiagramBuilder()
    load = b.add(_Load(scale=4.0 / 6.0, name="load"))
    pack = b.add(
        library.BatteryPack(
            n_series, n_parallel, capacity_spread=0.03, resistance_spread=0.05, seed=2,
            initial_SOC=0.8, name="pack",
        )
    )
    b.connect(load.output_ports[0], pack.input_ports[0])
    out = _run(
        b,
        60.0,
        {
            "i": load.output_ports[0],
            "v": pack.get_output_port("voltage"),
            "i_string": pack.get_output_port("string_current"),
            "soc": pack.get_output_port("soc"),
        },
    )
    elapsed = time.perf_counter() - start
    print(f"\n96s4p pack: built and ran 60 s in {elapsed:.1f} s wall")

    assert out["soc"].shape[1:] == (n_series, n_parallel)
    assert np.isfinite(out["v"]).all() and np.isfinite(out["soc"]).all()
    np.testing.assert_allclose(out["i_string"].sum(axis=1), out["i"], rtol=0, atol=1e-9)
    # 96 cells of about 3.4 V, sagging under the 10 A step
    assert 300.0 < out["v"].min() < out["v"][0] < 360.0
