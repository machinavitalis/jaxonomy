# SPDX-License-Identifier: MIT

"""A batch member can be replayed alone, named, and the batch priced.

``simulate_batch(..., seed=N)`` runs member ``i`` with the job seed
``member_seed(N, i)``, so ``simulate`` on the member's parameter values with
that seed gives the row bit for bit. A random block built with
``fold_in_batch_index=True`` draws a stream of its own in each member, member
0 being the model run alone. The result carries the swept values and one
manifest per row, ``estimate_batch_cost`` prices a batch from one warm member,
and a second batch on the same model reuses the compiled kernel.
"""

import json
import time

import blake3
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import PRBS, PRBSLFSR, BandLimitedNoise, RandomSource
from jaxonomy.simulation import (
    BatchCostEstimate,
    ResultsMode,
    ResultsOptions,
    SimulatorOptions,
    estimate_batch_cost,
    member_seed,
    simulate_batch,
)
from jaxonomy.simulation.seeding import MAX_JOB_SEED
from jaxonomy.simulation.simulator import (
    _SIMULATE_CACHE,
    clear_simulate_cache,
    simulate_cache_info,
)
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

PATHS = {
    "vmap": {"use_vmap": True},
    "kernel": {},
    "loop": {"_force_loop": True},
}
GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1)


def _noisy_integrator():
    """Three random blocks summed into an integrator: one drawing entropy, one
    seeded by its author with a stream per member, one pinned."""
    b = jaxonomy.DiagramBuilder()
    free = b.add(lib.UniformRandomNumber(0.1, low=-1.0, high=1.0, name="free"))
    folded = b.add(
        lib.UniformRandomNumber(
            0.1, low=-1.0, high=1.0, seed=7, fold_in_batch_index=True, name="folded"
        )
    )
    pinned = b.add(lib.RandomNumber(dt=0.1, seed=3, name="pinned"))
    total = b.add(lib.Adder(3, name="sum"))
    g = b.add(lib.Gain(1.0, name="gain"))
    y = b.add(lib.Integrator(0.0, name="y"))
    for k, src in enumerate((free, folded, pinned)):
        b.connect(src.output_ports[0], total.input_ports[k])
    b.connect(total.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], y.input_ports[0])
    return b.build(name="root")


def _replay(diagram, res, i, t_span, options, results_options=GRID):
    row = {name: values[i] for name, values in res.parameters.items()}
    member = diagram.with_parameters(row)
    seed = None if res.seeds is None else res.seeds[i]
    return jaxonomy.simulate(
        member,
        member.create_context(),
        t_span,
        options=options,
        recorded_signals={"y": member["y"].output_ports[0]},
        results_options=results_options,
        seed=seed,
    )


# --- the two cases this module was written for -----------------------------


def test_a_fold_in_member_equals_the_model_run_alone():
    b = jaxonomy.DiagramBuilder()
    noise = b.add(lib.UniformRandomNumber(0.1, low=-1.0, high=1.0, seed=7, fold_in_batch_index=True, name='noise'))
    g = b.add(lib.Gain(1.0, name='gain')); y = b.add(lib.Integrator(0.0, name='y'))
    b.connect(noise.output_ports[0], g.input_ports[0]); b.connect(g.output_ports[0], y.input_ports[0])
    d = b.build(); rec = {'y': y.output_ports[0]}
    opts = SimulatorOptions(math_backend='jax', max_major_steps=200, buffer_length=2000)
    grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1)
    rows = np.asarray(simulate_batch(d, (0.0, 5.0), {'gain.gain': jnp.ones(4)}, opts, rec, results_options=grid, use_vmap=True).outputs['y'])
    alone = np.asarray(jaxonomy.simulate(d, d.create_context(), (0.0, 5.0), options=opts, recorded_signals=rec, results_options=grid).outputs['y'])
    assert any(np.array_equal(alone, r) for r in rows)
    # Member 0 is that one, and the others draw streams of their own.
    assert np.array_equal(alone, rows[0])
    assert len({r.tobytes() for r in rows}) == 4


def test_batch_result_carries_the_swept_values():
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name='c')); g = b.add(lib.Gain(2.0, name='g')); i = b.add(lib.Integrator(0.0, name='i'))
    b.connect(c.output_ports[0], g.input_ports[0]); b.connect(g.output_ports[0], i.input_ports[0])
    d = b.build()
    res = simulate_batch(d, (0.0, 1.0), {'g.gain': jnp.asarray([1.0, 2.0, 3.0])},
                         options=SimulatorOptions(math_backend='jax', max_major_steps=50, record_provenance=True),
                         recorded_signals={'y': i.output_ports[0]})
    assert getattr(res, 'parameters', None) is not None
    assert list(res.parameters) == ["g.gain"]
    np.testing.assert_array_equal(res.parameters["g.gain"], [1.0, 2.0, 3.0])
    assert res.seeds is None
    assert len(res.manifests) == 3
    assert len({m.config_hash for m in res.manifests}) == 3


# --- replaying a member ---------------------------------------------------


@pytest.mark.parametrize("path", list(PATHS))
def test_each_member_replays_alone_from_its_seed(path):
    d = _noisy_integrator()
    opts = SimulatorOptions(
        math_backend="jax", max_major_steps=100, buffer_length=500, record_provenance=True
    )
    res = simulate_batch(
        d, (0.0, 1.0), {"gain.gain": jnp.asarray([1.0, 2.0, 0.5])}, opts,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=42, **PATHS[path],
    )
    assert res.seeds == [member_seed(42, i) for i in range(3)]
    assert res.seeds[0] == 42
    for i in range(3):
        alone = _replay(d, res, i, (0.0, 1.0), opts)
        assert np.array_equal(np.asarray(alone.outputs["y"]), np.asarray(res.outputs["y"][i]))
        # The row's manifest is the one its replay records.
        assert alone.provenance.config_hash == res.manifests[i].config_hash
        assert res.manifests[i].seed == res.seeds[i]
    assert len({m.config_hash for m in res.manifests}) == 3


def _motor_loop():
    """A PI speed loop around a DC motor: a model on which the vectorised
    kernel and a single run round differently."""
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(40.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp, ki = b.add(lib.Gain(0.2, name="kp")), b.add(lib.Gain(2.0, name="ki"))
    integ = b.add(lib.Integrator(0.0, name="err_int"))
    v = b.add(lib.Adder(2, name="v"))
    volt = b.add(lib.Adder(3, operators="+--", name="volt"))
    i, w = b.add(lib.Integrator(0.0, name="i")), b.add(lib.Integrator(0.0, name="w"))
    gains = {n: b.add(lib.Gain(g, name=n)) for n, g in
             (("inv_L", 100.0), ("R", 2.0), ("Ke", 0.1), ("Kt", 0.1), ("b", 0.001), ("inv_J", 500.0))}
    torque = b.add(lib.Adder(2, operators="+-", name="torque"))
    g = gains
    for src, (dst, k) in (
        (ref, (err, 0)), (w, (err, 1)), (err, (kp, 0)), (err, (integ, 0)), (integ, (ki, 0)),
        (kp, (v, 0)), (ki, (v, 1)), (v, (volt, 0)), (g["R"], (volt, 1)), (g["Ke"], (volt, 2)),
        (volt, (g["inv_L"], 0)), (g["inv_L"], (i, 0)), (i, (g["R"], 0)), (i, (g["Kt"], 0)),
        (w, (g["Ke"], 0)), (w, (g["b"], 0)), (g["Kt"], (torque, 0)), (g["b"], (torque, 1)),
        (torque, (g["inv_J"], 0)), (g["inv_J"], (w, 0)),
    ):
        b.connect(src.output_ports[0], dst.input_ports[k])
    return b.build(name="loop"), {"w": w.output_ports[0]}


def _folded_integrator():
    """A random block with a stream per member and a pinned one, summed into
    an integrator: no draw from entropy, so it replays without a job seed."""
    b = jaxonomy.DiagramBuilder()
    folded = b.add(lib.UniformRandomNumber(
        0.1, low=-1.0, high=1.0, seed=7, fold_in_batch_index=True, name="folded"))
    pinned = b.add(lib.RandomNumber(dt=0.1, seed=3, name="pinned"))
    total = b.add(lib.Adder(2, name="sum"))
    g = b.add(lib.Gain(1.0, name="gain"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(folded.output_ports[0], total.input_ports[0])
    b.connect(pinned.output_ports[0], total.input_ports[1])
    b.connect(total.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], y.input_ports[0])
    return b.build(name="root")


@pytest.mark.parametrize("seed", [3, None], ids=["job_seed", "no_job_seed"])
def test_a_vmapped_member_replays_bit_for_bit(seed):
    """A vmap batch's member replays through the batch's own vectorised
    kernel, so its replay equals its row bit for bit even where a single run
    rounds differently (the motor), with its random blocks seeded as in the
    batch (the noisy integrator)."""
    opts = SimulatorOptions(max_major_steps=2000, buffer_length=1000, record_provenance=True)
    grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01)
    motor, motor_rec = _motor_loop()
    noisy = _noisy_integrator() if seed is not None else _folded_integrator()
    cases = (
        (motor, motor_rec, {"kp.gain": jnp.linspace(0.1, 0.5, 5)}),
        (noisy, {"y": noisy["y"].output_ports[0]}, {"gain.gain": jnp.asarray([1.0, 2.0, 0.5])}),
    )
    for d, rec, sweep in cases:
        res = simulate_batch(d, (0.0, 1.0), sweep, opts, rec, results_options=grid,
                             seed=seed, use_vmap=True)
        (name,) = rec
        misses = simulate_cache_info()["misses"]
        for i in range(res.size):
            row = np.asarray(res.outputs[name][i])
            for alone in (res.replay(i), res.member(i).replay()):
                assert np.array_equal(np.asarray(alone.outputs[name]), row), (d.name, i)
                np.testing.assert_array_equal(alone.time, res.time)
                assert alone.provenance.config_hash == res.manifests[i].config_hash
        # the batch's compiled kernel runs the replays
        assert simulate_cache_info()["misses"] == misses


def test_members_differ_by_their_seed_alone():
    d = _noisy_integrator()
    opts = SimulatorOptions(math_backend="jax", max_major_steps=100, buffer_length=500)
    res = simulate_batch(
        d, (0.0, 1.0), {"gain.gain": jnp.ones(3)}, opts,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=5, use_vmap=True,
    )
    rows = np.asarray(res.outputs["y"])
    assert len({r.tobytes() for r in rows}) == 3
    again = simulate_batch(
        d, (0.0, 1.0), {"gain.gain": jnp.ones(3)}, opts,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=5,
    )
    assert np.array_equal(rows, np.asarray(again.outputs["y"]))


def test_without_a_job_seed_rows_are_the_same_on_every_path():
    b = jaxonomy.DiagramBuilder()
    noise = b.add(
        lib.UniformRandomNumber(0.1, low=-1.0, high=1.0, seed=7, fold_in_batch_index=True, name="noise")
    )
    g = b.add(lib.Gain(1.0, name="gain"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(noise.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], y.input_ports[0])
    d = b.build(name="root")
    opts = SimulatorOptions(math_backend="jax", max_major_steps=100, buffer_length=500)
    rows = {
        path: np.asarray(
            simulate_batch(
                d, (0.0, 1.0), {"gain.gain": jnp.ones(3)}, opts,
                {"y": y.output_ports[0]}, results_options=GRID, **kw,
            ).outputs["y"]
        )
        for path, kw in PATHS.items()
    }
    assert np.array_equal(rows["vmap"], rows["kernel"])
    assert np.array_equal(rows["vmap"], rows["loop"])
    # Member i is the block built with seed=member_seed(7, i), run alone.
    for i in range(3):
        b = jaxonomy.DiagramBuilder()
        alone_noise = b.add(
            lib.UniformRandomNumber(0.1, low=-1.0, high=1.0, seed=member_seed(7, i), name="noise")
        )
        alone_y = b.add(lib.Integrator(0.0, name="y"))
        b.connect(alone_noise.output_ports[0], alone_y.input_ports[0])
        alone = b.build(name="root")
        out = jaxonomy.simulate(
            alone, alone.create_context(), (0.0, 1.0), options=opts,
            recorded_signals={"y": alone_y.output_ports[0]}, results_options=GRID,
        )
        assert np.array_equal(np.asarray(out.outputs["y"]), rows["vmap"][i])


_FOLD_IN_BLOCKS = {
    "PRBS": lambda: PRBS(sample_time=0.05, amplitude=2.0, seed=11, fold_in_batch_index=True, name="src"),
    "BandLimitedNoise": lambda: BandLimitedNoise(
        sample_time=0.05, tau=0.5, sigma=1.0, mean=0.0, seed=5, fold_in_batch_index=True, name="src"
    ),
    "RandomSource": lambda: RandomSource(
        sample_time=0.1, distribution="normal", params={"mean": 0.0, "std": 1.0},
        seed=21, fold_in_batch_index=True, name="src",
    ),
    "PRBSLFSR": lambda: PRBSLFSR(
        sample_time=0.01, register_length=15, seed=1, amplitude=1.0, fold_in_batch_index=True, name="src"
    ),
}
_SWEPT = {"PRBS": "amplitude", "BandLimitedNoise": "mean", "RandomSource": "mean", "PRBSLFSR": "amplitude"}
_VALUE = {"PRBS": 2.0, "BandLimitedNoise": 0.0, "RandomSource": 0.0, "PRBSLFSR": 1.0}


@pytest.mark.parametrize("kind", list(_FOLD_IN_BLOCKS))
def test_every_fold_in_source_starts_member_zero_as_the_block_alone(kind):
    b = jaxonomy.DiagramBuilder()
    src = b.add(_FOLD_IN_BLOCKS[kind]())
    d = b.build(name="root")
    opts = SimulatorOptions(math_backend="jax", max_major_steps=100)
    rec = {"x": src.output_ports[0]}
    batch = np.asarray(
        simulate_batch(
            d, (0.0, 0.5), {f"src.{_SWEPT[kind]}": jnp.full((3,), _VALUE[kind])},
            opts, rec, use_vmap=True,
        ).outputs["x"]
    )
    alone = np.asarray(
        jaxonomy.simulate(d, d.create_context(), (0.0, 0.5), options=opts, recorded_signals=rec).outputs["x"]
    )
    assert np.array_equal(batch[0], alone)
    assert len({r.tobytes() for r in batch}) == 3


def test_a_job_seed_picks_the_stream_of_a_fold_in_block():
    def run(**kw):
        b = jaxonomy.DiagramBuilder()
        noise = b.add(
            lib.UniformRandomNumber(0.1, seed=7, fold_in_batch_index=True, name="noise")
        )
        d = b.build(name="root")
        out = jaxonomy.simulate(
            d, d.create_context(), (0.0, 0.5), recorded_signals={"x": noise.output_ports[0]}, **kw
        )
        return np.asarray(out.outputs["x"])

    own = run()
    assert np.array_equal(own, run())
    assert not np.array_equal(own, run(seed=1))
    assert not np.array_equal(run(seed=1), run(seed=2))
    assert np.array_equal(run(seed=1), run(seed=1))


# --- the member seed --------------------------------------------------------


def _reference_member_seed(seed, index):
    text = json.dumps(
        {"index": index, "scope": "member", "seed": seed},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(blake3.blake3(text).digest()[:8], "little") & ((1 << 63) - 1)


def test_member_seed_is_a_direct_function_of_seed_and_index():
    for seed in (0, 1, 42, MAX_JOB_SEED):
        assert member_seed(seed, 0) == seed
        for index in (1, 2, 63, 10**6):
            assert member_seed(seed, index) == _reference_member_seed(seed, index)
    seeds = [member_seed(42, i) for i in range(1000)]
    assert len(set(seeds)) == 1000
    assert all(0 <= s <= MAX_JOB_SEED for s in seeds)


# Literal values: every host must produce these.
@pytest.mark.parametrize(
    ("seed", "index", "expected"),
    [
        (42, 1, 6058090503253963975),
        (42, 63, 5312768940696645585),
        (0, 7, 2686070065436175681),
        (1099511627783, 3, 3704126723267148851),
    ],
)
def test_member_seed_vectors(seed, index, expected):
    assert member_seed(seed, index) == expected


@pytest.mark.parametrize("bad", [-1, 1.0, True, "1"])
def test_a_member_index_is_a_non_negative_integer(bad):
    with pytest.raises(ValueError, match="member index"):
        member_seed(1, bad)


def test_simulate_batch_checks_its_seed():
    d = _noisy_integrator()
    opts = SimulatorOptions(math_backend="jax", max_major_steps=20)
    with pytest.raises(ValueError, match="seed must be"):
        simulate_batch(d, (0.0, 0.1), {"gain.gain": jnp.ones(2)}, opts,
                       {"y": d["y"].output_ports[0]}, seed=-3)


# --- pricing ----------------------------------------------------------------


def _decay_batch_args():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    k = b.add(lib.Gain(-1.0, name="k"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    d = b.build(name="root")
    opts = SimulatorOptions(math_backend="jax", max_major_steps=100, buffer_length=400)
    return d, (0.0, 2.0), {"k.gain": -jnp.linspace(0.5, 2.0, 16)}, opts, {"x": x.output_ports[0]}


@pytest.mark.parametrize("use_vmap", [False, True], ids=["kernel", "vmap"])
def test_estimate_batch_cost_returns_positive_numbers_and_its_method(use_vmap):
    d, span, params, opts, rec = _decay_batch_args()
    est = estimate_batch_cost(d, span, params, opts, rec, use_vmap=use_vmap)
    assert isinstance(est, BatchCostEstimate)
    assert est.n == 16
    for value in (est.wall_time, est.memory, est.time_per_member,
                  est.state_bytes_per_member, est.result_bytes_per_member):
        assert np.isfinite(value) and value > 0
    assert est.compile_time >= 0
    assert est.wall_time == pytest.approx(est.compile_time + 16 * est.time_per_member)
    # 400 rows of time and one float64 signal, at the least.
    assert est.state_bytes_per_member >= 400 * 16
    resident = 16 if use_vmap else 1
    assert est.memory > resident * est.state_bytes_per_member + 16 * est.result_bytes_per_member
    for words in ("first 8 member(s)", "warm", "linear", "not counted"):
        assert words in est.method
    assert estimate_batch_cost(d, span, params, opts, rec, n=1000).n == 1000


# The estimate and a measured cold batch of 16 members must agree within this
# factor either way. Both are dominated by one compile at this size, so the
# factor absorbs machine load, not a modelling error.
_TIME_FACTOR = 5.0


def test_estimated_wall_time_is_within_a_factor_of_a_measured_batch():
    d, span, params, opts, rec = _decay_batch_args()
    clear_simulate_cache()
    est = estimate_batch_cost(d, span, params, opts, rec)
    clear_simulate_cache()
    start = time.perf_counter()
    simulate_batch(d, span, params, opts, rec)
    measured = time.perf_counter() - start
    assert est.wall_time / _TIME_FACTOR <= measured <= est.wall_time * _TIME_FACTOR, (
        est.method, measured,
    )


# --- kernel reuse -----------------------------------------------------------


def _batch_kernels():
    return [e.run for key, e in _SIMULATE_CACHE.items() if key[0] == "simulate_batch"]


@pytest.mark.parametrize("use_vmap", [False, True], ids=["kernel", "vmap"])
def test_a_second_batch_with_the_same_structure_compiles_nothing(use_vmap):
    import jax

    d, span, params, opts, rec = _decay_batch_args()
    clear_simulate_cache()
    first = simulate_batch(d, span, params, opts, rec, use_vmap=use_vmap)
    before = simulate_cache_info()
    other = {"k.gain": params["k.gain"] * 1.5}
    compiled = []

    def on_span(event, start, end, **kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(kwargs.get("fun_name"))

    jax.monitoring.register_event_time_span_listener(on_span)
    try:
        second = simulate_batch(d, span, other, opts, rec, use_vmap=use_vmap)
    finally:
        jax.monitoring.unregister_event_time_span_listener(on_span)
    after = simulate_cache_info()
    assert after["misses"] == before["misses"]
    assert after["hits"] == before["hits"] + 1
    (kernel,) = _batch_kernels()
    # XLA's own record: the batch kernel is not compiled again.
    assert f"jit({kernel.__name__})" not in compiled, compiled
    # The reused kernel computes the new values.
    assert not np.array_equal(np.asarray(first.outputs["x"]), np.asarray(second.outputs["x"]))


def test_a_batch_over_another_horizon_compiles_again():
    d, span, params, opts, rec = _decay_batch_args()
    clear_simulate_cache()
    simulate_batch(d, span, params, opts, rec)
    before = simulate_cache_info()
    res = simulate_batch(d, (0.0, 1.0), params, opts, rec)
    assert simulate_cache_info()["misses"] == before["misses"] + 1
    assert float(res.time[-1]) == pytest.approx(1.0)


def test_a_replayed_row_verifies_against_the_rows_manifest():
    from jaxonomy.simulation.provenance import compare_manifests, verify_manifest

    d = _noisy_integrator()
    opts = SimulatorOptions(
        math_backend="jax", max_major_steps=100, buffer_length=500, record_provenance=True
    )
    res = simulate_batch(
        d, (0.0, 1.0), {"gain.gain": jnp.asarray([1.0, 2.0])}, opts,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=42, use_vmap=True,
    )
    alone = _replay(d, res, 1, (0.0, 1.0), opts)
    # The replay runs on a copy, whose per-process id differs; nothing else may.
    assert alone.provenance.system["system_id"] != res.manifests[1].system["system_id"]
    verify_manifest(alone.provenance, res.manifests[1])
    # Asked to compare everything, the id is reported, as a dotted path.
    paths = [p for p, _, _ in compare_manifests(alone.provenance, res.manifests[1], ignore_fields=set())]
    assert "system.system_id" in paths


@pytest.mark.parametrize("seed", [42, None], ids=["job_seed", "no_job_seed"])
def test_member_manifests_name_each_random_blocks_seed_and_source(seed):
    from jaxonomy.simulation.seeding import derive_block_seed, find_random_blocks

    d = _noisy_integrator()
    opts = SimulatorOptions(
        math_backend="jax", max_major_steps=100, buffer_length=500, record_provenance=True
    )
    res = simulate_batch(
        d, (0.0, 1.0), {"gain.gain": jnp.asarray([1.0, 2.0])}, opts,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=seed,
    )
    ids = {b.name_path: b.block_id for b in find_random_blocks(d)}
    free, folded, pinned = (d[n].name_path_str for n in ("free", "folded", "pinned"))
    for i in range(2):
        seeds = res.manifests[i].random_seeds
        assert set(seeds) == set(ids)
        assert seeds[pinned] == {"seed": 3, "source": "author"}
        if seed is None:
            assert seeds[free] == {"seed": None, "source": "entropy"}
            assert seeds[folded] == {"seed": member_seed(7, i), "source": "fold_in"}
        else:
            # The job seed reseeds the author-seeded block with a stream per
            # member too.
            for path in (free, folded):
                job = derive_block_seed(res.seeds[i], ids[path])
                assert seeds[path] == {"seed": job, "source": "job"}
        assert res.replay(i).provenance.random_seeds == seeds
