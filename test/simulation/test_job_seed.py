# SPDX-License-Identifier: MIT
"""One job seed reaches every random block.

A random block without a seed of its own used to draw one from
``numpy.random``, so two runs of the same model differed. ``simulate(seed=)``
derives each such block's seed from the job seed and the block's id.
"""

import json

import blake3
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.library import RandomNumber, WhiteNoise
from jaxonomy.library.sources import (
    BandLimitedNoise,
    PRBS,
    RandomSource,
    UniformRandomNumber,
)
from jaxonomy.simulation import (
    UnseededRandomBlockError,
    derive_block_seed,
    seed_context,
    unseeded_random_blocks,
)
from jaxonomy.simulation.seeding import MAX_JOB_SEED, find_random_blocks

pytestmark = pytest.mark.minimal


def _random_number(name, **kw):
    return RandomNumber(dt=0.1, shape=(2,), name=name, **kw)


def _white_noise(name, **kw):
    return WhiteNoise(correlation_time=0.1, name=name, **kw)


def _uniform(name, **kw):
    return UniformRandomNumber(sample_time=0.1, name=name, **kw)


def _prbs(name, **kw):
    return PRBS(sample_time=0.1, name=name, **kw)


def _band_limited(name, **kw):
    return BandLimitedNoise(sample_time=0.1, name=name, **kw)


def _random_source(name, **kw):
    return RandomSource(
        sample_time=0.1,
        distribution="uniform",
        params={"low": 0.0, "high": 1.0},
        name=name,
        **kw,
    )


FACTORIES = [
    _random_number,
    _white_noise,
    _uniform,
    _prbs,
    _band_limited,
    _random_source,
]
IDS = ["RandomNumber", "WhiteNoise", "Uniform", "PRBS", "BandLimited", "Source"]


def _run(diagram, blocks, **kw):
    context = diagram.create_context()
    recorded = {name: block.output_ports[0] for name, block in blocks.items()}
    results = jaxonomy.simulate(
        diagram, context, (0.0, 1.0), recorded_signals=recorded, **kw
    )
    return {name: np.asarray(results.outputs[name]) for name in blocks}


def _single(factory, **block_kw):
    builder = DiagramBuilder()
    block = builder.add(factory("noise", **block_kw))
    return builder.build(name="root"), {"noise": block}


def _bits(array) -> bytes:
    return np.ascontiguousarray(array).tobytes()


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_same_seed_is_bit_identical(factory):
    first = _run(*_single(factory), seed=1234)
    again = _run(*_single(factory), seed=1234)
    assert _bits(first["noise"]) == _bits(again["noise"])


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_different_seeds_differ(factory):
    a = _run(*_single(factory), seed=1)
    b = _run(*_single(factory), seed=2)
    assert not np.array_equal(a["noise"], b["noise"])


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_without_a_seed_the_interactive_path_still_draws_fresh_entropy(factory):
    a = _run(*_single(factory))
    b = _run(*_single(factory))
    assert not np.array_equal(a["noise"], b["noise"])


def test_blocks_of_one_model_get_independent_streams():
    builder = DiagramBuilder()
    blocks = {
        name: builder.add(_random_number(name)) for name in ("a", "b")
    }
    out = _run(builder.build(name="root"), blocks, seed=5)
    assert not np.array_equal(out["a"], out["b"])


def test_a_block_seeded_by_its_author_keeps_its_seed():
    builder = DiagramBuilder()
    blocks = {
        "pinned": builder.add(_random_number("pinned", seed=3)),
        "keyed": builder.add(
            RandomNumber.with_key(jax.random.PRNGKey(9), dt=0.1, shape=(2,), name="keyed")
        ),
        "free": builder.add(_random_number("free")),
    }
    diagram = builder.build(name="root")
    one = _run(diagram, blocks, seed=1)
    two = _run(diagram, blocks, seed=2)
    assert np.array_equal(one["pinned"], two["pinned"])
    assert np.array_equal(one["keyed"], two["keyed"])
    assert not np.array_equal(one["free"], two["free"])


def test_seed_changes_nothing_in_a_model_without_random_blocks():
    def run(**kw):
        builder = DiagramBuilder()
        src = builder.add(library.Sine(name="sine"))
        gain = builder.add(library.Gain(gain=2.0, name="gain"))
        builder.connect(src.output_ports[0], gain.input_ports[0])
        diagram = builder.build(name="root")
        return _run(diagram, {"y": gain}, **kw)["y"]

    assert np.array_equal(run(), run(seed=7))
    run(require_seed=True)


def test_nested_and_flattened_diagrams_draw_the_same_streams():
    def build():
        # flattening needs leaf names that are unique across the whole tree
        inner = DiagramBuilder()
        noise = inner.add(_random_number("inner"))
        inner.export_output(noise.output_ports[0], name="y")
        group = inner.build(name="group")

        outer = DiagramBuilder()
        top = outer.add(_random_number("top"))
        sub = outer.add(group)
        return outer.build(name="root"), {"top": top, "sub": sub}

    out = _run(*build(), seed=21)
    assert not np.array_equal(out["top"], out["sub"])

    diagram, blocks = build()
    flat = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1.0),
        recorded_signals={n: b.output_ports[0] for n, b in blocks.items()},
        flatten=True,
        seed=21,
    )
    for name in blocks:
        assert _bits(np.asarray(flat.outputs[name])) == _bits(out[name])


def test_seed_context_is_what_simulate_does():
    diagram, blocks = _single(_random_number)
    via_simulate = _run(diagram, blocks, seed=77)

    context = seed_context(diagram, diagram.create_context(), 77)
    results = jaxonomy.simulate(
        diagram,
        context,
        (0.0, 1.0),
        recorded_signals={"noise": blocks["noise"].output_ports[0]},
    )
    assert _bits(np.asarray(results.outputs["noise"])) == _bits(
        via_simulate["noise"]
    )


@pytest.mark.parametrize(
    "factory", [_random_number, _uniform, _prbs, _random_source], ids=["RandomNumber", "Uniform", "PRBS", "Source"]
)
def test_the_held_output_follows_the_seeded_state(factory):
    # A context holds each sample-and-hold output from the state it was created
    # with. If that were the entropy draw, the solver's first step-size estimate
    # would depend on it, and runs of one job would differ in the last digits.
    diagram, blocks = _single(factory)
    block = blocks["noise"]
    context = seed_context(diagram, diagram.create_context(), 5)
    leaf = context[block.system_id]
    assert np.array_equal(
        np.asarray(leaf.state.cache[0]), np.asarray(leaf.discrete_state.val)
    )


def test_results_of_one_job_agree_to_the_last_bit_through_an_integrator():
    def run():
        builder = DiagramBuilder()
        noise = builder.add(_random_number("noise"))
        integ = builder.add(library.Integrator(jnp.zeros(2), name="integ"))
        builder.connect(noise.output_ports[0], integ.input_ports[0])
        diagram = builder.build(name="root")
        results = jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, 0.5), seed=2024
        )
        return np.asarray(results.context[integ.system_id].continuous_state)

    first = run()
    assert all(_bits(run()) == _bits(first) for _ in range(4))


# --- the strict path ------------------------------------------------------


def test_require_seed_refuses_an_unseeded_block_and_names_it():
    builder = DiagramBuilder()
    builder.add(_random_number("pinned", seed=1))
    builder.add(_random_number("loose"))
    diagram = builder.build(name="root")
    context = diagram.create_context()

    with pytest.raises(UnseededRandomBlockError) as info:
        jaxonomy.simulate(diagram, context, (0.0, 1.0), require_seed=True)
    assert "loose" in str(info.value)
    assert "pinned" not in str(info.value)
    assert unseeded_random_blocks(diagram) == ["loose"]


def test_require_seed_accepts_a_job_seed_or_seeded_blocks():
    diagram, blocks = _single(_random_number)
    _run(diagram, blocks, seed=1, require_seed=True)

    pinned, blocks = _single(_random_number, seed=4)
    a = _run(pinned, blocks, require_seed=True)
    b = _run(pinned, blocks, require_seed=True)
    assert np.array_equal(a["noise"], b["noise"])


def test_a_strictly_loaded_document_is_refused_without_a_seed():
    document = convert(_single(_random_number)[0])[0].to_dict()
    loaded = load_model_strict(document)
    context = loaded.diagram.create_context()

    with pytest.raises(UnseededRandomBlockError):
        jaxonomy.simulate(
            loaded.diagram, context, (0.0, 1.0), require_seed=True
        )


def test_a_document_seed_satisfies_the_strict_path():
    diagram = _single(_random_number, seed=6)[0]
    document = convert(diagram)[0].to_dict()
    loaded = load_model_strict(document)
    jaxonomy.simulate(
        loaded.diagram,
        loaded.diagram.create_context(),
        (0.0, 1.0),
        require_seed=True,
    )


# --- block ids ------------------------------------------------------------


def _grouped():
    inner = DiagramBuilder()
    noise = inner.add(_random_number("noise"))
    inner.export_output(noise.output_ports[0], name="y")
    group = inner.build(name="group")

    outer = DiagramBuilder()
    top = outer.add(_white_noise("white"))
    sub = outer.add(group)
    return outer.build(name="root"), {"white": top, "group": sub}


def _node_uuids(document):
    by_name = {n["name"]: n["uuid"] for n in document["diagram"]["nodes"]}
    (inner,) = document["submodels"]["diagrams"].values()
    by_name.update({"group/" + n["name"]: n["uuid"] for n in inner["nodes"]})
    return by_name


def test_a_block_id_is_the_id_of_its_exported_node():
    diagram, _ = _grouped()
    uuids = _node_uuids(convert(diagram)[0].to_dict())
    ids = {b.name_path: b.block_id for b in find_random_blocks(diagram)}
    assert ids == {
        "white": uuids["white"],
        "group.noise": f"{uuids['group']}/{uuids['group/noise']}",
    }


def test_an_exported_and_strictly_reloaded_diagram_draws_the_same_streams():
    diagram, blocks = _grouped()
    original = _run(diagram, blocks, seed=2024)

    loaded = load_model_strict(convert(diagram)[0].to_dict()).diagram
    reloaded_blocks = {
        "white": loaded["white"],
        "group": loaded["group"],
    }
    again = _run(loaded, reloaded_blocks, seed=2024)
    for name in original:
        assert _bits(again[name]) == _bits(original[name])


def test_renaming_a_loaded_block_does_not_move_its_stream():
    diagram, blocks = _grouped()
    document = convert(diagram)[0].to_dict()
    renamed = json.loads(json.dumps(document))
    for node in renamed["diagram"]["nodes"]:
        if node["name"] == "white":
            node["name"] = "white_renamed"
    for link in renamed["diagram"]["links"]:
        for end in ("src", "dst"):
            if link[end]["node"] == "white":
                link[end]["node"] = "white_renamed"

    base = load_model_strict(document).diagram
    other = load_model_strict(renamed).diagram
    a = _run(base, {"white": base["white"]}, seed=8)
    b = _run(other, {"white": other["white_renamed"]}, seed=8)
    assert _bits(a["white"]) == _bits(b["white"])


# --- the derivation -------------------------------------------------------


def test_block_seed_is_the_pinned_function_of_seed_and_id():
    # The seed is the first eight bytes, little-endian, of the BLAKE3 digest of
    # the canonical JSON of the document, masked to 63 bits.
    def reference(seed, block_id):
        text = json.dumps(
            {"index": block_id, "scope": "block", "seed": seed},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        digest = blake3.blake3(text).digest()
        return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)

    cases = [
        (0, "a"),
        (1, "a"),
        (1, "b"),
        (2**62, "x/y"),
        (7, "\u00e9"),
        (MAX_JOB_SEED, "a"),
    ]
    for seed, block_id in cases:
        assert derive_block_seed(seed, block_id) == reference(seed, block_id)
    assert all(0 <= derive_block_seed(s, i) < 2**63 for s, i in cases)


# Literal values: every host must produce these, whatever it has installed.
_VECTORS = [
    (42, "Gain_1", 8126971381036434015),
    (0, "a", 7494375689088742481),
    (1099511627783, "sub/noise", 8659961747517040735),
    (123456789, "\u00fcn\u00efcode", 1889622717624771211),
    (7, "RandomNumber_3", 3816354722259783691),
]


@pytest.mark.parametrize(
    ("seed", "block_id", "expected"), _VECTORS, ids=[v[1] for v in _VECTORS]
)
def test_block_seed_vectors(seed, block_id, expected):
    assert derive_block_seed(seed, block_id) == expected


def test_the_hashed_bytes_are_the_canonical_json():
    from jaxonomy.simulation.canonical import canonical_dumps

    document = {"index": "Gain_1", "scope": "block", "seed": 42}
    assert canonical_dumps(document) == (
        b'{"index":"Gain_1","scope":"block","seed":42}'
    )


def test_block_seeds_do_not_depend_on_the_precision_flag():
    # A seed is up to 63 bits; ``PRNGKey`` drops the high word with x64 off, so
    # the blocks build their key from the two 32-bit words themselves.
    from jaxonomy.library._primitives_common import prng_key

    seeds = [derive_block_seed(s, f"block-{i}") for s in range(5) for i in range(5)]
    assert max(seeds) >= 2**32

    with jax.enable_x64(True):
        kept = [np.asarray(jax.random.PRNGKey(seed)) for seed in seeds]
    with jax.enable_x64(False):
        narrow = [np.asarray(prng_key(seed)) for seed in seeds]
    with jax.enable_x64(True):
        wide = [np.asarray(prng_key(seed)) for seed in seeds]
    assert all(np.array_equal(a, b) for a, b in zip(kept, narrow))
    assert all(np.array_equal(a, b) for a, b in zip(kept, wide))

    factories = [
        _random_number,
        _white_noise,
        _uniform,
        _prbs,
        _band_limited,
        _random_source,
    ]
    for factory in factories:
        diagram, blocks = _single(factory)
        diagram.create_context()  # initialises the block
        block = blocks["noise"]

        def keys():
            # The key is the first field of every block's random state; the
            # drawn value after it differs with precision by design.
            return [
                np.asarray(block.rng_state_for_seed(seed).key) for seed in seeds
            ]

        with jax.enable_x64(False):
            narrow = keys()
        with jax.enable_x64(True):
            wide = keys()
        assert all(np.array_equal(a, b) for a, b in zip(narrow, wide)), factory.__name__


@pytest.mark.parametrize(
    "bad",
    [True, 1.5, "1", jnp.array(1.0), -1, MAX_JOB_SEED + 1],
    ids=["bool", "float", "str", "float-array", "negative", "too-large"],
)
def test_a_seed_is_a_non_negative_63_bit_integer(bad):
    diagram, blocks = _single(_random_number)
    with pytest.raises(ValueError, match="seed must be"):
        jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, 1.0), seed=bad
        )


def test_the_largest_job_seed_and_numpy_integers_are_accepted():
    diagram, blocks = _single(_random_number)
    a = _run(diagram, blocks, seed=MAX_JOB_SEED)
    b = _run(diagram, blocks, seed=np.int64(MAX_JOB_SEED))
    assert np.array_equal(a["noise"], b["noise"])
