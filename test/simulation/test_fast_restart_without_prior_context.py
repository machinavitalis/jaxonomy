# SPDX-License-Identifier: MIT

"""FastRestartSimulator builds what it needs from a diagram that has never
had ``create_context()`` called on it."""

from __future__ import annotations

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import FastRestartSimulator

pytestmark = pytest.mark.minimal


def _fresh_diagram():
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    g = b.add(lib.Gain(2.0, name="g"))
    i = b.add(lib.Integrator(0.0, name="i"))
    b.connect(c.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], i.input_ports[0])
    return b.build(), i


def test_run_works_on_a_diagram_whose_context_was_never_created():
    d, i = _fresh_diagram()
    sim = FastRestartSimulator(
        d, t_span=(0.0, 1.0), recorded_signals={"y": i.output_ports[0]}
    )
    r = sim.run()
    # y' = 2 from y(0) = 0
    assert float(np.asarray(r.outputs["y"])[-1]) == pytest.approx(2.0, rel=1e-9)
    # the second run reuses the kernel and context built by the first
    kernel = sim._kernel
    r2 = sim.run()
    assert sim._kernel is kernel and sim.n_runs == 2
    assert float(np.asarray(r2.outputs["y"])[-1]) == pytest.approx(2.0, rel=1e-9)


def test_run_with_diagram_works_on_a_diagram_whose_context_was_never_created():
    d0, i0 = _fresh_diagram()
    d1, i1 = _fresh_diagram()
    sim = FastRestartSimulator(
        d0, t_span=(0.0, 1.0), recorded_signals={"y": i0.output_ports[0]}
    )
    r = sim.run_with_diagram(d1, recorded_signals={"y": i1.output_ports[0]})
    assert float(np.asarray(r.outputs["y"])[-1]) == pytest.approx(2.0, rel=1e-9)
