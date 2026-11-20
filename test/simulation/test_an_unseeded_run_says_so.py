# SPDX-License-Identifier: MIT

"""A run with an unseeded random block says so, once, naming the block.

A random block built without a seed draws one from ``numpy.random``, so a
run of it without a job seed cannot be reproduced from its record. Such a
run warns (``UnseededRandomWarning``) naming the blocks and the ways to seed
them, ``require_seed=True`` among them; a seeded block, or a job seed, runs
silently, and ``require_seed=True`` still refuses the run.
"""

import warnings

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import UnseededRandomBlockError, UnseededRandomWarning

pytestmark = pytest.mark.minimal


def _noisy(seed=None):
    b = jaxonomy.DiagramBuilder()
    noise = b.add(lib.RandomNumber(dt=0.1, seed=seed, name="noise"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(noise.output_ports[0], x.input_ports[0])
    return b.build(name="root")


def _said(diagram, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0), **kwargs)
    return [str(w.message) for w in caught if issubclass(w.category, UnseededRandomWarning)]


def test_an_unseeded_run_warns_once_naming_the_block_and_require_seed():
    said = _said(_noisy())
    assert len(said) == 1, said
    assert ": noise." in said[0] and "require_seed=True" in said[0] and "seed=" in said[0]


def test_a_seeded_block_or_a_job_seed_runs_silently():
    assert _said(_noisy(seed=3)) == []
    assert _said(_noisy(), seed=7) == []


def test_require_seed_still_refuses_an_unseeded_run():
    d = _noisy()
    with pytest.raises(UnseededRandomBlockError):
        jaxonomy.simulate(d, d.create_context(), (0.0, 1.0), require_seed=True)
