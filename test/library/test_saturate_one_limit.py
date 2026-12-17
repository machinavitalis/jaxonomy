# SPDX-License-Identifier: MIT

"""A saturation with one limit set leaves the other side unbounded."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _out(blk, u):
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(np.asarray(u)))
    s = b.add(blk)
    b.connect(src.output_ports[0], s.input_ports[0])
    d = b.build()
    return np.asarray(d[s.name].output_ports[0].eval(d.create_context()))


def test_upper_only():
    np.testing.assert_allclose(
        _out(library.Saturate(upper_limit=1.0), [3.0, -5.0, 0.5]), [1.0, -5.0, 0.5]
    )


def test_lower_only():
    np.testing.assert_allclose(
        _out(library.Saturate(lower_limit=-1.0), [3.0, -5.0, 0.5]), [3.0, -1.0, 0.5]
    )


def test_upper_only_positional():
    np.testing.assert_allclose(_out(library.Saturate(1.0), [3.0, -5.0]), [1.0, -5.0])


def test_one_limit_ahead_of_an_integrator_runs():
    # The block declares crossings on both sides; the open side must not
    # disturb the solver.  dx/dt = clip(sin(t) * 3, upper=1) over [0, 1] has
    # no sign change to find, so x(1) = integral of min(3 sin t, 1).
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Sine(amplitude=3.0, frequency=1.0))
    sat = b.add(library.Saturate(upper_limit=1.0))
    integ = b.add(library.Integrator(0.0))
    b.connect(src.output_ports[0], sat.input_ports[0])
    b.connect(sat.output_ports[0], integ.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"x": integ.output_ports[0]},
        options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10),
    )
    t0 = np.arcsin(1.0 / 3.0)  # 3 sin t = 1
    exact = 3.0 * (1 - np.cos(t0)) + (1.0 - t0)
    np.testing.assert_allclose(np.asarray(r.outputs["x"])[-1], exact, rtol=1e-5)


def test_comparator_equality_is_exact_with_zero_tolerance():
    # Default equality is within a tolerance; atol = rtol = 0 makes it exact.
    def eq(**kw):
        b = jaxonomy.DiagramBuilder()
        a = b.add(library.Constant(1.0))
        c = b.add(library.Constant(1.0 + 1e-9))
        cmp = b.add(library.Comparator(operator="==", **kw))
        b.connect(a.output_ports[0], cmp.input_ports[0])
        b.connect(c.output_ports[0], cmp.input_ports[1])
        d = b.build()
        return bool(d[cmp.name].output_ports[0].eval(d.create_context()))

    assert eq() is True
    assert eq(atol=0.0, rtol=0.0) is False
