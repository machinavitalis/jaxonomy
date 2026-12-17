# SPDX-License-Identifier: MIT

"""Memory: the input at the previous major step (exact on a fixed step)."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _run(h, tf, init=-1.0, source=None):
    b = jaxonomy.DiagramBuilder()
    clk = b.add(source or library.Clock())
    m = b.add(library.Memory(init))
    b.connect(clk.output_ports[0], m.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=SimulatorOptions(max_major_step_length=h),
        recorded_signals={"u": clk.output_ports[0], "y": m.output_ports[0]},
    )
    return np.asarray(r.time), np.asarray(r.outputs["u"]), np.asarray(r.outputs["y"])


def test_output_is_the_input_one_major_step_earlier():
    t, u, y = _run(0.25, 1.0)
    np.testing.assert_allclose(t, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-9)
    np.testing.assert_allclose(y, [-1.0, 0.0, 0.25, 0.5, 0.5], atol=1e-9)
    # (the sample at the end of the run starts no step: it shows the last one)


def test_result_depends_on_the_step_sequence():
    _, _, y_coarse = _run(0.5, 1.0)
    np.testing.assert_allclose(y_coarse, [-1.0, 0.0, 0.0], atol=1e-9)


def test_previous_value_comparison_and_edge_from_memory():
    # The step source adds a major step at its jump (t=0.6), so the steps start
    # at 0, 0.25, 0.5, 0.6, 0.85 and the run ends at 1.  The input is 0 until
    # 0.6; the output is the input one step back, so the two differ only at 0.6.
    src = library.Step(start_value=0.0, end_value=1.0, step_time=0.6)
    t, u, y = _run(0.25, 1.0, init=0.0, source=src)
    np.testing.assert_allclose(t, [0.0, 0.25, 0.5, 0.6, 0.85, 1.0], atol=1e-9)
    np.testing.assert_array_equal(u != y, [False, False, False, True, False, False])


def test_vector_start_takes_a_scalar_input():
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    m = b.add(library.Memory(np.zeros(2)))
    b.connect(clk.output_ports[0], m.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.75),
        options=SimulatorOptions(max_major_step_length=0.25),
        recorded_signals={"y": m.output_ports[0]},
    )
    np.testing.assert_allclose(np.asarray(r.outputs["y"])[-1], [0.25, 0.25], atol=1e-9)


def test_with_a_continuous_state_on_a_fixed_major_step():
    # x' = 1 from 0: x(t) = t exactly; Memory of x steps every 0.5.
    b = jaxonomy.DiagramBuilder()
    one = b.add(library.Constant(1.0))
    x = b.add(library.Integrator(0.0))
    m = b.add(library.Memory(-1.0))
    b.connect(one.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], m.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 2.0),
        options=SimulatorOptions(max_major_step_length=0.5),
        recorded_signals={"y": m.output_ports[0]},
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    at = lambda s: y[np.argmin(np.abs(t - s))]
    np.testing.assert_allclose([at(0.0), at(0.5), at(1.0), at(1.5)], [-1.0, 0.0, 0.5, 1.0], atol=1e-6)
