# SPDX-License-Identifier: MIT

"""The provenance manifest records the run's seed, and a stochastic run
replayed from its manifest alone matches bit for bit."""

import dataclasses
import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ProvenanceManifest, SimulatorOptions

pytestmark = pytest.mark.minimal

_OPTIONS = dict(record_provenance=True, max_major_step_length=0.01, buffer_length=4000)


def _noisy_integrator():
    b = jaxonomy.DiagramBuilder()
    n = b.add(lib.WhiteNoise(0.01, 1.0, name="n"))
    g = b.add(lib.Integrator(0.0, name="i"))
    b.connect(n.output_ports[0], g.input_ports[0])
    return b.build(), g


def _run(seed, options=None):
    d, g = _noisy_integrator()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 2.0), seed=seed,
        recorded_signals={"y": g.output_ports[0]},
        options=options or SimulatorOptions(**_OPTIONS),
    )
    return r.provenance, np.asarray(r.outputs["y"])


def test_config_hash_changes_with_the_seed():
    (m1, y1), (m2, y2) = _run(1), _run(2)
    assert not np.array_equal(y1, y2)
    assert m1.seed == 1 and m2.seed == 2
    assert m1.config_hash != m2.config_hash


def test_same_seed_gives_same_hash_and_bit_identical_output():
    """The block has no seed of its own: the job seed decides its stream."""
    (m1, y1), (m2, y2) = _run(7), _run(7)
    assert m1.config_hash == m2.config_hash
    assert np.array_equal(y1, y2)


def test_stochastic_run_replays_from_its_manifest_alone():
    manifest, y = _run(11)
    saved = ProvenanceManifest.from_dict(json.loads(manifest.to_json()))
    fields = {f.name for f in dataclasses.fields(SimulatorOptions)}
    options = SimulatorOptions(
        **{k: v for k, v in saved.options.items() if k in fields},
    )
    replayed, y_again = _run(saved.seed, options)
    assert np.array_equal(y, y_again)
    assert replayed.config_hash == saved.config_hash
    assert replayed.random_states == saved.random_states


def test_manifest_records_block_states_without_a_seed():
    """Without ``seed``, each block's own initial state is the run's randomness."""
    b = jaxonomy.DiagramBuilder()
    n = b.add(lib.WhiteNoise(0.01, 1.0, seed=3, name="n"))
    g = b.add(lib.Integrator(0.0, name="i"))
    b.connect(n.output_ports[0], g.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(d, d.create_context(), (0.0, 0.1),
                          options=SimulatorOptions(record_provenance=True))
    assert r.provenance.seed is None
    assert list(r.provenance.random_states) == ["n"]


def test_deterministic_model_hash_is_unchanged_by_seed_recording():
    from jaxonomy.simulation.provenance import _compute_config_hash

    base = dict(options={"rtol": 1e-6}, system={"hash": "x"},
                jaxonomy_version="v", jax_version="j")
    assert _compute_config_hash(**base) == _compute_config_hash(**base, seed=None, random_states={})
    assert _compute_config_hash(**base) != _compute_config_hash(**base, seed=0)
