# SPDX-License-Identifier: MIT

"""A run's provenance can leave git out.

``SimulatorOptions(record_provenance=True)`` asks git for the working
directory's commit on every run, a subprocess; with
``provenance_git=False`` it does not, the manifest's git fields are
``None``, and the run's ``config_hash`` is the one it has with git.
"""

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import provenance

pytestmark = pytest.mark.minimal


def _run(**options):
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(c.output_ports[0], x.input_ports[0])
    d = b.build()
    opts = jaxonomy.SimulatorOptions(record_provenance=True, **options)
    return jaxonomy.simulate(d, d.create_context(), (0.0, 1.0), options=opts).provenance


def test_a_run_without_git_asks_no_git_and_keeps_its_config_hash(monkeypatch):
    with_git = _run()
    asked = []
    real = provenance.gather_git_info
    monkeypatch.setattr(
        provenance, "gather_git_info", lambda *a, **k: asked.append(1) or real(*a, **k)
    )
    without = _run(provenance_git=False)
    assert asked == []
    assert without.git_head_sha is None and without.git_branch is None
    assert without.config_hash == with_git.config_hash
    _run()
    assert asked == [1]
