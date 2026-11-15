# SPDX-License-Identifier: MIT

"""``findop`` trims a loop through a ``TransportDelay``, its buffer taken at
its steady value, and the delay is folded into the loop's phase.

The loop is a PI speed controller, a 5 ms transport delay and a DC motor
(first order in the current, first order in the speed).
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

R, L, KT, KE, J, B = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001
DELAY = 0.005
W_REF = 40.0


def delayed_loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(W_REF, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pi = b.add(lib.PID(0.2, 2.0, 0.0, 100.0, name="pi"))
    delay = b.add(lib.TransportDelay(1e-4, DELAY, name="delay"))
    volt = b.add(lib.Adder(3, operators="+--", name="volt"))
    i, w = b.add(lib.Integrator(0.0, name="i")), b.add(lib.Integrator(0.0, name="w"))
    inv_l, r, ke, kt = (b.add(lib.Gain(g, name=n)) for n, g in (("inv_L", 1 / L), ("R", R), ("Ke", KE), ("Kt", KT)))
    fb, inv_j = b.add(lib.Gain(B, name="b")), b.add(lib.Gain(1 / J, name="inv_J"))
    torque = b.add(lib.Adder(2, operators="+-", name="torque"))
    for src, (dst, k) in (
        (ref, (err, 0)), (w, (err, 1)), (err, (pi, 0)), (pi, (delay, 0)), (delay, (volt, 0)), (r, (volt, 1)),
        (ke, (volt, 2)), (volt, (inv_l, 0)), (inv_l, (i, 0)), (i, (r, 0)), (i, (kt, 0)), (w, (ke, 0)),
        (w, (fb, 0)), (kt, (torque, 0)), (fb, (torque, 1)), (torque, (inv_j, 0)), (inv_j, (w, 0)),
    ):
        b.connect(src.output_ports[0], dst.input_ports[k])
    d = b.build(name="loop")
    return d, d["pi"], d["w"]


def test_findop_trims_through_the_delay_at_its_steady_value():
    d, pi, w = delayed_loop()
    op = lib.findop(d, d.create_context())
    assert op.converged and op.residual_norm < 1e-8
    trimmed = d.create_context().with_continuous_state(op.x)
    assert float(np.asarray(w.output_ports[0].eval(trimmed))) == pytest.approx(W_REF, rel=1e-9)


def test_the_delay_is_folded_into_the_loop_phase():
    d, pi, _ = delayed_loop()
    op = lib.findop(d, d.create_context())
    trimmed = d.create_context().with_continuous_state(op.x)
    loop = jaxonomy.linearize(d, trimmed, open_at=pi.output_ports[0])
    assert loop.delay == pytest.approx(DELAY)
    with_delay = lib.loop_margins(loop)
    without = lib.loop_margins(lib.LinearizedSystem(loop.A, loop.B, loop.C, loop.D, {}))
    wc = without.gain_crossover_frequency
    assert with_delay.gain_crossover_frequency == pytest.approx(wc)
    assert without.phase_margin - with_delay.phase_margin == pytest.approx(np.degrees(wc * DELAY), rel=1e-6)
