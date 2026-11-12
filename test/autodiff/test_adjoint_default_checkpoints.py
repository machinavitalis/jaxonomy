# SPDX-License-Identifier: MIT

"""Reverse-mode gradients through ``simulate`` at the default checkpoint count.

A stiff proportional loop (fast pole near -200 rad/s) takes far more solver
steps over 1 s than the default 16 adjoint checkpoints, so several steps
separate consecutive checkpoints.  The gradient must still match a central
finite difference: the backward pass takes the primal state from a forward
re-run of each checkpoint interval, so the checkpoint count trades memory
for recomputation and never accuracy.
"""

import jax
import jax.numpy as jnp
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import requires_jax, skip_if_not_jax

skip_if_not_jax()

A = jnp.array([[-200.0, -10.0], [50.0, -0.5]])
B = jnp.array([[100.0], [0.0]])
C = jnp.array([[0.0, 1.0]])
D = jnp.zeros((1, 1))


def _stiff_loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(100.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp = b.add(lib.Gain(0.5, name="kp"))
    plant = b.add(lib.LTISystem(A, B, C, D, jnp.zeros(2), name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], kp.input_ports[0])
    b.connect(kp.output_ports[0], plant.input_ports[0])
    return b.build(name="loop"), kp, plant


def _y_end_fn(ode_solver_method="auto", **kw):
    diagram, kp, plant = _stiff_loop()
    ctx = diagram.create_context()
    opts = SimulatorOptions(
        enable_autodiff=True,
        max_major_steps=2000,
        ode_solver_method=ode_solver_method,
        **kw,
    )

    def y_end(gain):
        c = ctx.with_subcontext(
            kp.system_id, ctx[kp.system_id].with_parameter("gain", gain)
        )
        r = jaxonomy.simulate(diagram, c, (0.0, 1.0), options=opts)
        return plant.output_ports[0].eval(r.context)

    return y_end


def _central_difference(f, x, h=1e-4):
    return float((f(x + h) - f(x - h)) / (2 * h))


@requires_jax()
@pytest.mark.parametrize("method", ["dopri5", "bdf"])
def test_gradient_matches_finite_difference_at_default_checkpoints(method):
    y_end = _y_end_fn(ode_solver_method=method)
    fd = _central_difference(y_end, 0.5)
    ad = float(jax.grad(y_end)(0.5))
    assert ad == pytest.approx(fd, rel=1e-3), (ad, fd)


@requires_jax()
def test_gradient_does_not_depend_on_checkpoint_count():
    ad_default = float(jax.grad(_y_end_fn())(0.5))
    ad_few = float(jax.grad(_y_end_fn(max_checkpoints=4))(0.5))
    ad_many = float(jax.grad(_y_end_fn(max_checkpoints=512))(0.5))
    assert ad_default == pytest.approx(ad_many, rel=1e-4)
    assert ad_few == pytest.approx(ad_many, rel=1e-4)
