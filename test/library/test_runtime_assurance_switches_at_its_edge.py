# SPDX-License-Identifier: MIT

"""A runtime assurance switch whose command feeds an ODE switches at its edge.

A unit ramp ``x' = 1`` on the primary, ``x' = -1`` on the fallback, guarded
by the box ``x <= 1`` with a margin of 0.1 and a hysteresis of 0.2: the
fallback takes over at ``x = 0.9`` (t = 0.9), hands back at ``x = 0.7``
(t = 1.1), takes over again at t = 1.3, and so on, 0.2 s apart. A command
that followed the safety rule at every solver stage read the fallback past
the edge inside a step, so the steps crept up on the edge and the first
switch came at t = 0.90028.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import RuntimeAssurance

pytestmark = pytest.mark.minimal


@pytest.mark.parametrize("method", ["dopri5", "bdf"])
def test_a_ramp_guarded_by_a_box_switches_at_the_edge(method):
    b = jaxonomy.DiagramBuilder()
    up = b.add(lib.Constant(1.0, name="up"))
    down = b.add(lib.Constant(-1.0, name="down"))
    rta = b.add(RuntimeAssurance(upper=1.0, margin=0.1, hysteresis=0.2, name="rta"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(up.output_ports[0], rta.input_ports[0])
    b.connect(down.output_ports[0], rta.input_ports[1])
    b.connect(x.output_ports[0], rta.input_ports[2])
    b.connect(rta.output_ports[0], x.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 2.0),
        options=jaxonomy.SimulatorOptions(ode_solver_method=method),
        recorded_signals={"x": x.output_ports[0], "fallback": rta.output_ports[1]},
    )
    t = np.asarray(res.time)
    takeovers = RuntimeAssurance.takeovers(t, np.asarray(res.outputs["fallback"]))
    starts = [k.start for k in takeovers]
    ends = [k.end for k in takeovers if k.end is not None]
    np.testing.assert_allclose(starts, [0.9, 1.3, 1.7], atol=1e-6)
    np.testing.assert_allclose(ends, [1.1, 1.5, 1.9], atol=1e-6)
    xx = np.asarray(res.outputs["x"])
    assert xx.max() <= 0.9 + 1e-6 and xx[t > 1.0].min() >= 0.7 - 1e-6
