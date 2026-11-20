# SPDX-License-Identifier: MIT

"""The event-time gradient of a switch a comparison drives, through an ODE.

``Integrator(Switch(Comparator(u > th)))`` integrates 6 from the instant
``u`` passes ``th`` to ``T``. The comparator is a stateless block, so the
gradient in anything that moves the crossing (the threshold, or the state
the comparison reads) comes from the event-time term alone; the value
switched in has a plain gradient. The closed forms are in each test.
"""

from __future__ import annotations

import jax
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

T = 5.0
TH = 2.5
A = 6.0


def _switched(drive):
    """``x' = A`` while ``drive > th``, else 0, with ``drive`` a ramp or an
    integrator of 1 (its initial state ``x1``)."""
    b = jaxonomy.DiagramBuilder()
    if drive == "ramp":
        u = b.add(lib.Ramp(slope=1.0, start_time=0.0, name="u"))
        src = None
    else:
        one = b.add(lib.Constant(1.0, name="one"))
        u = b.add(lib.Integrator(0.0, name="u"))
        b.connect(one.output_ports[0], u.input_ports[0])
        src = u
    th = b.add(lib.Constant(TH, name="th"))
    cmp_ = b.add(lib.Comparator(operator=">", name="cmp"))
    a = b.add(lib.Constant(A, name="a"))
    z = b.add(lib.Constant(0.0, name="z"))
    sw = b.add(lib.Switch(threshold=0.5, name="sw"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(u.output_ports[0], cmp_.input_ports[0])
    b.connect(th.output_ports[0], cmp_.input_ports[1])
    b.connect(a.output_ports[0], sw.input_ports[0])
    b.connect(cmp_.output_ports[0], sw.input_ports[1])
    b.connect(z.output_ports[0], sw.input_ports[2])
    b.connect(sw.output_ports[0], x.input_ports[0])
    return b.build(), x, th, a, src


def _end_state(drive, solver):
    diagram, x, th, a, src = _switched(drive)
    ctx = diagram.create_context()
    opts = SimulatorOptions(
        enable_autodiff=True, max_major_steps=200, ode_solver_method=solver
    )

    def end(p_th, p_a, x1):
        c = ctx.with_subcontext(
            th.system_id, ctx[th.system_id].with_parameter("value", p_th)
        )
        c = c.with_subcontext(a.system_id, c[a.system_id].with_parameter("value", p_a))
        if src is not None:
            c = c.with_subcontext(
                src.system_id, c[src.system_id].with_continuous_state(x1)
            )
        res = jaxonomy.simulate(diagram, c, (0.0, T), options=opts)
        return res.context[x.system_id].continuous_state

    return end


@pytest.mark.parametrize("solver", ["dopri5", "bdf"])
def test_threshold_gradient_through_a_time_driven_switch(solver):
    # x(T) = A (T - th): d/dth = -A, d/dA = T - th.
    end = _end_state("ramp", solver)
    assert float(end(TH, A, 0.0)) == pytest.approx(A * (T - TH), rel=1e-6)
    d_th, d_a = jax.grad(end, argnums=(0, 1))(TH, A, 0.0)
    assert float(d_th) == pytest.approx(-A, rel=1e-5)
    assert float(d_a) == pytest.approx(T - TH, rel=1e-5)


@pytest.mark.parametrize("solver", ["dopri5", "bdf"])
def test_threshold_and_initial_state_gradients_through_a_state_driven_switch(solver):
    # The comparison reads u = x1 + t: x(T) = A (T - th + x1), so d/dth = -A
    # and d/dx1 = A, both through the crossing time alone.
    end = _end_state("state", solver)
    assert float(end(TH, A, 0.0)) == pytest.approx(A * (T - TH), rel=1e-6)
    d_th, d_a, d_x1 = jax.grad(end, argnums=(0, 1, 2))(TH, A, 0.0)
    assert float(d_th) == pytest.approx(-A, rel=1e-5)
    assert float(d_a) == pytest.approx(T - TH, rel=1e-5)
    assert float(d_x1) == pytest.approx(A, rel=1e-5)
