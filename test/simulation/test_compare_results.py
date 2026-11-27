# SPDX-License-Identifier: MIT

"""Two runs compared signal by signal (a data inspector's run comparison):
per-signal absolute, relative and time tolerances, the largest difference
against what is allowed, and the first time the tolerance is broken."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions, Tolerance, compare_results


def _run(t, **outputs):
    return SimpleNamespace(time=np.asarray(t, dtype=float), outputs={k: np.asarray(v, dtype=float) for k, v in outputs.items()})


T = np.linspace(0.0, 4.0, 401)


def test_the_same_run_passes_every_signal_with_no_difference():
    a = _run(T, x=np.sin(T), v=np.cos(T))
    c = compare_results(a, _run(T, x=np.sin(T), v=np.cos(T)))
    assert c.passed and c.first_divergence is None and len(c) == 2
    assert [s.name for s in c] == ["x", "v"]
    assert all(s.max_difference == 0.0 and s.first_failure is None and s.max_excess == 0.0 for s in c)


def test_a_signal_past_its_absolute_tolerance_fails_at_the_first_instant_it_breaks_it():
    a = _run(T, x=np.sin(T), v=np.cos(T))
    b = _run(T, x=np.sin(T) + 0.02 * (T >= 2.0), v=np.cos(T))
    c = compare_results(a, b, tolerances={"x": 0.01, "v": 0.01})
    assert not c.passed and c.failed == ["x"] and c["v"].passed
    x = c["x"]
    assert x.first_failure == 2.0 and c.first_divergence == ("x", 2.0)
    assert x.max_difference == pytest.approx(0.02) and x.allowed_at_max_difference == 0.01
    assert x.max_excess == pytest.approx(0.01)
    # Within a wider tolerance it passes, and says how close it came.
    wide = compare_results(a, b, tolerances={"x": 0.025, "v": 0.0})
    assert wide.passed and wide["x"].max_difference == pytest.approx(0.02)


def test_a_relative_tolerance_scales_with_the_baseline():
    a = _run(T, x=1.0 + T)
    b = _run(T, x=1.04 * (1.0 + T))  # 4 % off everywhere
    assert compare_results(a, b, tolerances={"x": Tolerance(rel=0.05)}).passed
    tight = compare_results(a, b, tolerances={"x": {"rel": 0.03}})
    assert not tight.passed and tight["x"].first_failure == 0.0
    # The larger of the two tolerances holds at each instant: 0.04 (1 + t) + 0.05 off is within 0.101 up to
    # t = 0.275, and within 8 % of the baseline from t = 0.25; neither alone covers the run, both together do.
    c = _run(T, x=1.04 * (1.0 + T) + 0.05)
    assert not compare_results(a, c, tolerances={"x": Tolerance(abs=0.101)}).passed
    assert compare_results(a, c, tolerances={"x": Tolerance(rel=0.08)})["x"].first_failure == 0.0
    assert compare_results(a, c, tolerances={"x": Tolerance(abs=0.101, rel=0.08)}).passed


def test_a_signal_shifted_in_time_passes_within_its_time_tolerance_and_not_without():
    t = np.linspace(0.0, 4.0, 4001)
    a = _run(t, y=np.tanh((t - 2.0) / 0.1))
    b = _run(t, y=np.tanh((t - 2.05) / 0.1))  # the same edge, 50 ms late
    assert not compare_results(a, b, tolerances={"y": Tolerance(abs=1e-3)}).passed
    assert not compare_results(a, b, tolerances={"y": Tolerance(abs=1e-3, time=0.04)}).passed
    late = compare_results(a, b, tolerances={"y": Tolerance(abs=1e-3, time=0.051)})
    assert late.passed, late["y"].max_excess
    assert late["y"].max_difference > 0.4  # the plain difference is large; the shift is within tolerance


def test_runs_on_different_time_grids_are_read_on_the_union_of_their_samples():
    coarse, fine = np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 101)
    c = compare_results(_run(coarse, y=3.0 * coarse + 1.0), _run(fine, y=3.0 * fine + 1.0), tolerances=1e-12)
    assert c.passed and set(coarse) <= set(c["y"].time) and set(fine) <= set(c["y"].time)
    assert "union" in c.time_base and "linearly" in c.time_base
    # Only the span both runs cover is compared.
    c = compare_results(_run(coarse, y=coarse), _run(fine[:51], y=fine[:51]), tolerances=1e-12)
    assert c.span == (0.0, 0.5) and c["y"].time[-1] == 0.5


def test_a_discrete_signal_is_held_between_its_samples_on_request():
    fine = np.linspace(0.0, 1.0, 1001)
    ticks = fine[::100]  # a tick every 0.1 s, at the same instants
    held = np.arange(11.0)
    stairs = np.minimum(np.searchsorted(ticks, fine, side="right") - 1, 10).astype(float)
    assert compare_results(_run(ticks, u=held), _run(fine, u=stairs), interpolation="zoh").passed
    assert not compare_results(_run(ticks, u=held), _run(fine, u=stairs)).passed  # a line through the stairs


def test_a_vector_signal_is_judged_element_by_element():
    a = _run(T, q=np.stack([np.sin(T), np.cos(T)], axis=1))
    b = _run(T, q=np.stack([np.sin(T), np.cos(T) + 0.01 * (T > 3.0)], axis=1))
    c = compare_results(a, b, tolerances={"q": 0.005})
    assert not c.passed and c["q"].first_failure == pytest.approx(3.01) and c["q"].baseline.shape == (401, 2)


def test_signals_one_run_lacks_are_listed_and_not_judged():
    c = compare_results(_run(T, x=T, only_a=T), _run(T, x=T, only_b=T))
    assert list(c.signals) == ["x"] and c.only_in_baseline == ["only_a"] and c.only_in_compared == ["only_b"]
    assert "only in the baseline" in c.table()
    with pytest.raises(ValueError, match="only_b"):
        compare_results(_run(T, x=T, only_a=T), _run(T, x=T, only_b=T), tolerances={"only_b": 0.1})
    with pytest.raises(ValueError, match="share no span"):
        compare_results(_run(T, x=T), _run(T + 10.0, x=T))


def _decay(rate):
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    g = b.add(lib.Gain(-rate, name="g"))
    b.connect(x.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], x.input_ports[0])
    d = b.build(name="decay")
    return d, x


def _simulate(rate, **options):
    d, x = _decay(rate)
    opts = SimulatorOptions(rtol=1e-10, atol=1e-12, max_major_step_length=0.01, **options)
    return jaxonomy.simulate(d, d.create_context(), (0.0, 3.0), options=opts,
                             recorded_signals={"x": x.output_ports[0], "rate": g_out(d)})


def g_out(d):
    return d["g"].output_ports[0]


def test_two_simulated_runs_name_the_first_divergence_where_the_closed_form_puts_it():
    base, edited = _simulate(1.0), _simulate(1.1)
    tol = 0.02
    c = jaxonomy.compare_results(base, edited, tolerances={"x": tol, "rate": 1.0})
    assert not c.passed and c.first_divergence[0] == "x" and c["rate"].passed
    # exp(-t) - exp(-1.1 t) first exceeds the tolerance at the root of that difference.
    t = np.linspace(0.0, 3.0, 300_001)
    crossing = float(t[np.argmax(np.exp(-t) - np.exp(-1.1 * t) > tol)])
    assert crossing <= c["x"].first_failure <= crossing + 0.011
    assert c["x"].max_difference == pytest.approx(np.max(np.exp(-t) - np.exp(-1.1 * t)), rel=1e-4)  # the peak falls between samples
    assert compare_results(base, _simulate(1.0), tolerances=1e-12).passed


def test_a_baseline_saved_to_parquet_and_read_back_compares_as_the_run():
    pytest.importorskip("polars")
    import tempfile
    from pathlib import Path

    from jaxonomy.simulation.lazy_results import LazyResults

    base = _simulate(1.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "baseline.parquet"
        LazyResults.from_results(base).to_parquet(path)
        saved = LazyResults.from_parquet(path)
        c = compare_results(saved, _simulate(1.0), tolerances={"x": 1e-12, "rate": 1e-12})
        assert c.passed and len(c) == 2
        assert not compare_results(saved, _simulate(1.1), tolerances={"x": 0.02, "rate": 1.0}).passed


def test_a_comparison_says_where_it_read_a_run_between_its_samples():
    fine = np.linspace(0.0, 1.0, 101)
    coarse = fine[::10]  # the same instants, every tenth
    same = compare_results(_run(fine, y=fine), _run(fine, y=fine))
    assert same.read_between == [] and same["y"].alignment["baseline"] == {"samples": 101, "read_between": 0, "how": "linear"}
    c = compare_results(_run(coarse, y=coarse), _run(fine, y=fine), tolerances=1e-12)
    a = c["y"].alignment
    assert c.read_between == ["y"] and a["compared"]["read_between"] == 0
    assert a["baseline"]["samples"] == 11 and a["baseline"]["read_between"] == len(c["y"].time) - 11
    assert "the baseline read between its 11 samples" in c.table() and "on one grid" in c.table()
    assert c.to_dict()["signals"]["y"]["alignment"] == a


def _msd_like(rtol, grid=None):
    from jaxonomy.simulation import ResultsMode, ResultsOptions

    d, x = _decay(1.0)
    opts = SimulatorOptions(rtol=rtol, atol=rtol * 1e-2)
    results = None if grid is None else ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=grid)
    return jaxonomy.simulate(d, d.create_context(), (0.0, 3.0), options=opts, recorded_signals={"x": x.output_ports[0]},
                             results_options=results)


def test_runs_at_other_tolerances_are_read_between_steps_and_on_one_grid_are_not():
    # A baseline at the default tolerance, against the same model run tighter: its steps are read between.
    loose, tight = _msd_like(1e-6), _msd_like(1e-10)
    c = compare_results(loose, tight)
    assert c.read_between == ["x"] and c["x"].alignment["baseline"]["read_between"] > 0
    # Both on one grid: every instant is each run's own sample, and the difference is the runs' own.
    on_grid = compare_results(_msd_like(1e-6, grid=0.01), _msd_like(1e-10, grid=0.01), tolerances={"x": 1e-3})
    assert on_grid.read_between == [] and on_grid.passed
    assert on_grid["x"].max_difference < c["x"].max_difference


def test_the_docstrings_example_runs():
    from jaxonomy.simulation import ResultsMode, ResultsOptions, Tolerance, simulate

    d, x = _decay(1.0)
    edited, _ = _decay(1.05)
    signals = {"x": x.output_ports[0]}
    grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01)
    base = simulate(d, d.create_context(), (0.0, 3.0), recorded_signals=signals, results_options=grid)
    new = simulate(edited, edited.create_context(), (0.0, 3.0), recorded_signals={"x": edited["x"].output_ports[0]},
                   results_options=grid)
    c = compare_results(base, new, tolerances={"x": Tolerance(abs=1e-3, rel=1e-3)})
    assert not c.read_between
    assert "x" in str(c) and c.first_divergence[0] == "x"
