# SPDX-License-Identifier: MIT

"""A run's provenance names each block's fingerprint hash, by name path.

The manifest's ``system["hash"]`` digests the closed loop. ``blocks`` adds
the same hash for every block in it (a diagram's over its children), so a
reader can check that a run exercised a part it holds apart, a controller
say, by computing that part's own hash and finding it at its path.
"""

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions, compute_provenance
from jaxonomy.simulation.provenance import ProvenanceManifest

pytestmark = pytest.mark.minimal


def _controller(gain=2.0):
    b = jaxonomy.DiagramBuilder()
    k = b.add(lib.Gain(gain, name="k"))
    b.export_input(k.input_ports[0], name="e")
    b.export_output(k.output_ports[0], name="u")
    return b.build(name="ctl")


def _loop(gain=2.0):
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    ctl = b.add(_controller(gain))
    plant = b.add(lib.Integrator(0.0, name="plant"))
    b.connect(ref.output_ports[0], ctl.input_ports[0])
    b.connect(ctl.output_ports[0], plant.input_ports[0])
    return b.build(name="loop")


def _manifest(diagram):
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.1),
        options=SimulatorOptions(record_provenance=True, provenance_git=False),
    )
    return res.provenance


def test_each_block_s_hash_is_in_the_manifest_by_name_path():
    manifest = _manifest(_loop())
    assert set(manifest.blocks) == {"ref", "ctl", "ctl.k", "plant"}
    # The controller held apart hashes to what the run names at its path.
    held_apart = compute_provenance(_controller(), include_git=False).system["hash"]
    assert manifest.blocks["ctl"] == held_apart
    assert manifest.blocks["ctl.k"] == compute_provenance(
        lib.Gain(2.0), include_git=False
    ).system["hash"]


def test_a_changed_part_moves_its_hash_and_its_parents_only():
    a, b = _manifest(_loop(2.0)), _manifest(_loop(3.0))
    assert a.blocks["ctl"] != b.blocks["ctl"]
    assert a.blocks["ctl.k"] != b.blocks["ctl.k"]
    assert a.blocks["ref"] == b.blocks["ref"]
    assert a.blocks["plant"] == b.blocks["plant"]
    assert a.system["hash"] != b.system["hash"]


def test_the_block_hashes_round_trip():
    manifest = _manifest(_loop())
    again = ProvenanceManifest.from_dict(manifest.to_dict())
    assert again.blocks == manifest.blocks
    # A manifest saved before blocks were recorded reads None: nothing to check.
    old = manifest.to_dict()
    del old["blocks"]
    assert ProvenanceManifest.from_dict(old).blocks is None
