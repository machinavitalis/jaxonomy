# SPDX-License-Identifier: MIT

"""Trimming and linearizing an ordinary block diagram."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal


def _first_order_loop():
    """x' = -x + u, y = x, with a scalar exported input (Gain/Integrator)."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(0.0, name="x"))
    k = b.add(lib.Gain(-1.0, name="k"))
    s = b.add(lib.Adder(2, operators="++", name="s"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], x.input_ports[0])
    b.export_input(s.input_ports[1], "u")
    b.export_output(x.output_ports[0], "y")
    d = b.build(name="d")
    d.input_ports[0].fix_value(1.0)
    return d, d.create_context()


# --- 2.1 ----------------------------------------------------------------------


def test_findop_trims_a_diagram_directly():
    d, ctx = _first_order_loop()
    op = lib.findop(d, ctx)
    assert op.converged

    # The hand-written path the direct call replaces.
    x0, unravel = ravel_pytree(ctx.continuous_state)

    def residual(x):
        xdot = d.eval_time_derivatives(ctx.with_continuous_state(unravel(x)))
        return ravel_pytree(xdot)[0]

    by_hand = lib.findop(d, ctx, initial_guess=x0, residual_fn=residual)
    assert by_hand.converged
    np.testing.assert_allclose(ravel_pytree(op.x)[0], by_hand.x, atol=1e-10)
    np.testing.assert_allclose(ravel_pytree(op.x)[0], [1.0], atol=1e-10)
    # The state keeps the diagram's structure, so it drops back into a context.
    ctx.with_continuous_state(op.x)


# --- 2.2 ----------------------------------------------------------------------


def _lti():
    sys_ = lib.LTISystem(
        A=jnp.array([[-1.0]]), B=jnp.array([[1.0]]),
        C=jnp.array([[1.0]]), D=jnp.array([[0.0]]),
    )
    sys_.input_ports[0].fix_value(jnp.array([0.0]))
    return sys_, sys_.create_context()


def test_findop_uses_every_residual_entry():
    sys_, ctx = _lti()
    op = lib.findop(
        sys_, ctx, residual_fn=lambda x: jnp.array([x[0] - 1.0, x[0] - 2.0]), tol=1e-9
    )
    assert not op.converged
    # Least squares meets neither equation: x = 1.5, residual (0.5, -0.5).
    np.testing.assert_allclose(op.x, [1.5], atol=1e-8)
    np.testing.assert_allclose(op.residual, [0.5, -0.5], atol=1e-8)
    assert op.residual_norm == pytest.approx(0.5, abs=1e-8)


def test_findop_converges_on_a_consistent_overdetermined_residual():
    sys_, ctx = _lti()
    op = lib.findop(
        sys_, ctx, residual_fn=lambda x: jnp.array([x[0] - 1.0, 2.0 * x[0] - 2.0]), tol=1e-9
    )
    assert op.converged
    np.testing.assert_allclose(op.x, [1.0], atol=1e-9)


# --- 2.3 ----------------------------------------------------------------------


def test_linearize_takes_a_scalar_exported_input():
    d, ctx = _first_order_loop()
    lin = jaxonomy.linearize(d, ctx)
    np.testing.assert_allclose(lin.A, [[-1.0]])
    np.testing.assert_allclose(lin.B, [[1.0]])
    np.testing.assert_allclose(lin.C, [[1.0]])
    np.testing.assert_allclose(lin.D, [[0.0]])


def test_linearize_names_the_port_and_shape_it_cannot_take():
    """An integer-valued input (a count) cannot be perturbed."""
    b = jaxonomy.DiagramBuilder()
    to_float = b.add(lib.FeedthroughBlock(lambda u: jnp.asarray(u, float), name="to_float"))
    x = b.add(lib.Integrator(jnp.zeros(2), name="x"))
    b.connect(to_float.output_ports[0], x.input_ports[0])
    b.export_input(to_float.input_ports[0], "count")
    b.export_output(x.output_ports[0], "y")
    d = b.build(name="d")
    d.input_ports[0].fix_value(jnp.array([1, 2], dtype=jnp.int32))
    ctx = d.create_context()
    with pytest.raises(TypeError, match=r"count.*\(2,\).*int32"):
        jaxonomy.linearize(d, ctx)


# --- 2.4 ----------------------------------------------------------------------


def _loop_through(block):
    b = jaxonomy.DiagramBuilder()
    a = b.add(lib.FeedthroughBlock(lambda u: u[0], name="adapter"))
    z = b.add(block)
    x = b.add(lib.Integrator(0.0, name="x"))
    k = b.add(lib.Gain(-1.0, name="k"))
    s = b.add(lib.Adder(2, operators="++", name="s"))
    b.connect(a.output_ports[0], z.input_ports[0])
    b.connect(z.output_ports[0], s.input_ports[0])
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[1])
    b.connect(s.output_ports[0], x.input_ports[0])
    b.export_input(a.input_ports[0], "u")
    b.export_output(x.output_ports[0], "y")
    d = b.build(name="d")
    d.input_ports[0].fix_value(jnp.array([1.0]))
    return d, d.create_context()


@pytest.mark.parametrize(
    "block, delay",
    [
        (lambda: lib.ZeroOrderHold(0.01, name="zoh"), ("zoh", 0.005)),
        (lambda: lib.TransportDelay(0.001, 0.005, name="delay"), ("delay", 0.005)),
    ],
    ids=["zoh", "transport_delay"],
)
def test_linearize_passes_zoh_and_delay_with_unit_gain(block, delay):
    blk = block()
    d, ctx = _loop_through(blk)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        lin = jaxonomy.linearize(d, ctx)
    # Gain 1 is the documented treatment, not something to warn about.
    assert not [w for w in record if "no continuous-time linearization" in str(w.message)]
    np.testing.assert_allclose(lin.A, [[-1.0]])
    np.testing.assert_allclose(lin.B, [[1.0]])
    name, value = delay
    assert lin.delays == {name: pytest.approx(value)}


def test_linearize_pade_option_models_the_delay():
    d, ctx = _loop_through(lib.TransportDelay(0.001, 0.005, name="delay"))
    lin = jaxonomy.linearize(d, ctx, pade_order=1)
    # One extra state, and the DC gain is unchanged: 1/(s+1) at s = 0.
    assert lin.A.shape == (2, 2)
    dc = lin.C @ np.linalg.solve(-np.asarray(lin.A), np.asarray(lin.B)) + lin.D
    np.testing.assert_allclose(dc, [[1.0]], atol=1e-9)
    # The delay is in the model now, so it is no longer left to the caller.
    assert lin.delays == {}
    # Phase at w = 1 rad/s: -atan(1) from the lag, -2 atan(w tau / 2) from
    # the first-order Pade approximant of exp(-s tau).
    w, tau = 1.0, 0.005
    s = 1j * w
    G = (np.asarray(lin.C) @ np.linalg.solve(s * np.eye(2) - np.asarray(lin.A), np.asarray(lin.B)))[0, 0]
    assert np.angle(G) == pytest.approx(-np.arctan(w) - 2 * np.arctan(w * tau / 2), abs=1e-9)


def test_linearize_does_not_hold_a_block_that_only_has_a_kink():
    """Saturate locates its limits with zero crossings; inside them it is gain 1."""
    d, ctx = _loop_through(lib.Saturate(upper_limit=10.0, lower_limit=-10.0, name="sat"))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        lin = jaxonomy.linearize(d, ctx)
    assert not [w for w in record if "no continuous-time linearization" in str(w.message)]
    np.testing.assert_allclose(lin.B, [[1.0]])


@pytest.mark.parametrize(
    "block, kind",
    [
        (lambda: lib.UnitDelay(0.01, 0.0, name="ud"), "UnitDelay"),
        (lambda: lib.Quantizer(0.1, name="quantizer"), "Quantizer"),
        (lambda: lib.Relay(0.5, -0.5, 1.0, -1.0, -1.0, name="relay"), "Relay"),
        (lambda: lib.Notch(0.01, name="notch"), "Notch"),
    ],
    ids=["unit_delay", "quantizer", "relay", "notch"],
)
def test_linearize_names_blocks_it_holds_in_one_warning(block, kind):
    blk = block()
    d, ctx = _loop_through(blk)
    with pytest.warns(UserWarning) as record:
        lin = jaxonomy.linearize(d, ctx)
    named = [w for w in record if f"{blk.name} (" in str(w.message)]
    assert len(named) == 1
    msg = str(named[0].message)
    assert kind in msg and "zero gain" in msg
    np.testing.assert_allclose(lin.B, [[0.0]])
