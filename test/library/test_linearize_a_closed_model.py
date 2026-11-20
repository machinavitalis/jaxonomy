# SPDX-License-Identifier: MIT

"""A closed model, with no input port, trims and linearizes with nothing held.

A loop whose reference is a source (``ref - y`` through a gain into a
first-order plant) has no input: ``findop`` trims it, and ``linearize``
gives its autonomous linear model, ``x' = A x`` with ``A = -1 - k`` and no
``B`` or ``D`` columns. A system with several inputs still asks which one,
and says how many it has.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import findop, linearize

pytestmark = pytest.mark.minimal


def _closed_loop(k=2.0):
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    gain = b.add(lib.Gain(k, name="k"))
    plant = b.add(lib.LTISystem([[-1.0]], [[1.0]], [[1.0]], [[0.0]], name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], plant.input_ports[0])
    b.export_output(plant.output_ports[0], "y")
    return b.build(name="loop")


def test_a_closed_model_trims_and_linearizes_with_no_input():
    d = _closed_loop()
    ctx = d.create_context()
    op = findop(d, ctx)
    assert op.converged and np.asarray(op.u).size == 0
    ctx = ctx.with_continuous_state(op.x)
    for kwargs in ({}, {"input_port": None}):
        lin = linearize(d, ctx, **kwargs)
        np.testing.assert_allclose(np.asarray(lin.A), [[-3.0]], atol=1e-12)
        assert np.asarray(lin.B).shape == (1, 0) and np.asarray(lin.D).shape == (1, 0)
        np.testing.assert_allclose(np.asarray(lin.C), [[1.0]], atol=1e-12)


def test_a_system_with_several_inputs_is_asked_which_one():
    b = jaxonomy.DiagramBuilder()
    add = b.add(lib.Adder(2, name="add"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(add.output_ports[0], x.input_ports[0])
    b.export_input(add.input_ports[0], "u")
    b.export_input(add.input_ports[1], "w")
    b.export_output(x.output_ports[0], "x")
    d = b.build(name="two_inputs")
    for port in d.input_ports:
        port.fix_value(0.0)
    with pytest.raises(ValueError, match=r"two_inputs has 2 input ports \(u, w\).*input_port="):
        linearize(d, d.create_context())
