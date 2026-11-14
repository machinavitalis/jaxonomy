# SPDX-License-Identifier: MIT

"""Trims to an output, trims over a grid, and the ports they leave behind.

``findop`` solves for free inputs that hold outputs at targets, runs under
``jax.vmap`` (with ``linearize``) to give a family of linear models over a
grid of operating points, and leaves every input port as it found it, also
when it fails.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

# A DC motor with quadratic drag: L di/dt = v - R i - Ke w,
# J dw/dt = Kt i - b w - c w|w|; input the voltage v, output the speed w.
R, L, KT, KE, J, B, DRAG = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001, 1e-4
V_GUESS = 6.0


def _motor():
    b = jaxonomy.DiagramBuilder()
    v_in = b.add(lib.Gain(1.0, name="v_in"))
    volts = b.add(lib.Adder(3, operators="+--", name="volts"))
    i = b.add(lib.Integrator(0.0, name="i"))
    w = b.add(lib.Integrator(0.0, name="w"))
    inv_l = b.add(lib.Gain(1.0 / L, name="inv_L"))
    r = b.add(lib.Gain(R, name="R"))
    ke = b.add(lib.Gain(KE, name="Ke"))
    kt = b.add(lib.Gain(KT, name="Kt"))
    friction = b.add(lib.Gain(B, name="b"))
    drag = b.add(lib.FeedthroughBlock(lambda x: DRAG * x * jnp.abs(x), name="drag"))
    torque = b.add(lib.Adder(3, operators="+--", name="torque"))
    inv_j = b.add(lib.Gain(1.0 / J, name="inv_J"))
    for src, dst in [
        (v_in, volts.input_ports[0]), (r, volts.input_ports[1]),
        (ke, volts.input_ports[2]), (volts, inv_l.input_ports[0]),
        (inv_l, i.input_ports[0]), (i, r.input_ports[0]), (i, kt.input_ports[0]),
        (kt, torque.input_ports[0]), (friction, torque.input_ports[1]),
        (drag, torque.input_ports[2]), (torque, inv_j.input_ports[0]),
        (inv_j, w.input_ports[0]), (w, ke.input_ports[0]),
        (w, friction.input_ports[0]), (w, drag.input_ports[0]),
    ]:
        b.connect(src.output_ports[0], dst)
    b.export_input(v_in.input_ports[0], "v")
    b.export_output(w.output_ports[0], "omega")
    return b.build(name="motor")


def _trim_closed_form(w):
    i = (B * w + DRAG * w * abs(w)) / KT
    return i, R * i + KE * w


def _a_closed_form(w):
    return np.array([[-R / L, -KE / L], [KT / J, -(B + 2 * DRAG * w) / J]])


# --- trim to an output ------------------------------------------------------


def test_findop_trims_a_motor_to_a_target_speed():
    motor = _motor()
    port = motor.input_ports[0]
    port.fix_value(jnp.array(V_GUESS))
    op = lib.findop(
        motor, motor.create_context(),
        output_targets={motor.output_ports[0]: 40.0}, free_inputs=port,
    )
    i_star, v_star = _trim_closed_form(40.0)
    assert op.converged
    assert abs(float(op.u) - v_star) < 1e-8
    np.testing.assert_allclose(np.ravel(jnp.stack(op.x)), [i_star, 40.0], rtol=0, atol=1e-8)
    assert len(op.inputs) == 1 and op.inputs[0] is op.u
    # The search leaves the port fixed where the caller had it.
    assert port.is_fixed and float(port.eval(motor.create_context())) == V_GUESS


# --- trims over a grid ------------------------------------------------------

SPEEDS = jnp.linspace(10.0, 50.0, 20)


def _trim_and_linearize(motor, ctx, w_target):
    op = lib.findop(
        motor, ctx, output_targets={motor.output_ports[0]: w_target},
        free_inputs=motor.input_ports[0],
    )
    lin = jaxonomy.linearize(
        motor, ctx.with_continuous_state(op.x), input_value=op.u
    )
    return op, lin


def test_findop_and_linearize_vmap_over_a_grid_of_trims():
    motor = _motor()
    motor.input_ports[0].fix_value(jnp.array(V_GUESS))
    ctx = motor.create_context()
    ops, family = jax.vmap(lambda w: _trim_and_linearize(motor, ctx, w))(SPEEDS)
    assert family.A.shape == (SPEEDS.size, 2, 2)
    assert "family=(20,), n_states=2, n_inputs=1, n_outputs=1" in repr(family)
    assert np.all(np.asarray(ops.converged))
    poles = np.asarray(family.eigenvalues())
    assert poles.shape == (SPEEDS.size, 2)
    for k, w in enumerate(np.asarray(SPEEDS)):
        op, lin = _trim_and_linearize(motor, ctx, float(w))
        for batched, single in [
            (family.A[k], lin.A), (family.B[k], lin.B),
            (family.C[k], lin.C), (family.D[k], lin.D),
            (ops.u[k], op.u), (jnp.stack(ops.x)[:, k], jnp.stack(op.x)),
        ]:
            np.testing.assert_allclose(batched, single, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            np.sort(poles[k].real), np.sort(np.linalg.eigvals(_a_closed_form(w)).real),
            rtol=1e-8,
        )
    assert motor.input_ports[0].is_fixed


def _fails_under_a_trace(x):
    return x * float(x[0])  # a host conversion: raises on a tracer


@pytest.mark.parametrize("fixed_before", [False, True])
def test_a_failed_vmapped_trim_leaves_every_port_as_it_was(fixed_before):
    motor = _motor()
    port = motor.input_ports[0]
    port.fix_value(jnp.array(V_GUESS))  # a context needs the input's type
    ctx = motor.create_context()
    if not fixed_before:
        port.unfix()  # the guess below stands in for the port's value
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.vmap(
            lambda w: lib.findop(
                motor, ctx,
                output_targets={motor.output_ports[0]: w},
                free_inputs={port: V_GUESS},
                residual_fn=lambda x: _fails_under_a_trace(jnp.stack(x)),
            ).x
        )(SPEEDS)
    assert port.is_fixed == fixed_before
    if fixed_before:
        assert float(port.eval(motor.create_context())) == V_GUESS


def test_a_failed_linearization_leaves_the_port_fixed():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(0.0, name="x"))
    host = b.add(lib.FeedthroughBlock(lambda u: u * float(u), name="host"))
    b.connect(host.output_ports[0], x.input_ports[0])
    b.export_input(host.input_ports[0], "u")
    b.export_output(x.output_ports[0], "y")
    d = b.build(name="d")
    d.input_ports[0].fix_value(jnp.array(1.0))
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jaxonomy.linearize(d, d.create_context())
    assert d.input_ports[0].is_fixed
    assert float(d.input_ports[0].eval(d.create_context())) == 1.0


def test_findop_trims_a_closed_loop_with_no_input():
    """A closed loop with no external input is trimmed with nothing held:
    x' = -x + 1 settles at x = 1."""
    import jaxonomy
    from jaxonomy import library as lib

    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    x = b.add(lib.Integrator(0.0, name="x"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    b.connect(one.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], x.input_ports[0])
    d = b.build()
    assert not d.input_ports
    op = lib.findop(d, d.create_context())
    assert bool(op.converged)
    assert float(jax.tree_util.tree_leaves(op.x)[0]) == pytest.approx(1.0)
    assert np.asarray(op.u).size == 0
