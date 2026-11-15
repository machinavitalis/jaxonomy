# SPDX-License-Identifier: MIT

"""BDF's step on an ODE does the work the method needs and no more.

A BDF step on CPU costs mostly its count of XLA operations, not their
arithmetic: each loop, conditional and copy is dispatched on its own. These
tests pin the structure that keeps an ODE step small (one Newton loop with
the Jacobian refresh inside it, no products with the identity mass matrix,
no rescale for a step bound that is not set), that a DAE keeps its own
path, and that the answer is the method's: Robertson's stiff kinetics
against scipy's Radau at tight tolerance.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.backend import ODESolver
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _first_order_chain():
    """Three lags from gains and integrators (no matrix product in the RHS)."""
    b = jaxonomy.DiagramBuilder()
    xs = [b.add(lib.Integrator(1.0, name=f"x{i}")) for i in range(3)]
    ks = [b.add(lib.Gain(-(i + 1.0), name=f"k{i}")) for i in range(3)]
    for x, k in zip(xs, ks):
        b.connect(x.output_ports[0], k.input_ports[0])
        b.connect(k.output_ports[0], x.input_ports[0])
    return b.build(name="chain")


def _step_jaxpr(diagram, options):
    ctx = diagram.create_context()
    solver = ODESolver(diagram, options=options.ode_options)
    state = solver.initialize(ctx)
    return jax.make_jaxpr(
        lambda s: solver.step(lambda y, t: solver.flat_ode_rhs(y, t, ctx), 1.0, s)
    )(state).jaxpr


def _census(jaxpr):
    """Deepest nesting of while loops; ``_update_D`` calls and dot products by loop depth."""
    out = {"depth": 0, "update_D": {}, "dot": {}}

    def walk(j, depth):
        for e in j.eqns:
            name = e.primitive.name
            if name == "while":
                out["depth"] = max(out["depth"], depth + 1)
                walk(e.params["body_jaxpr"].jaxpr, depth + 1)
                walk(e.params["cond_jaxpr"].jaxpr, depth + 1)
            elif name == "cond":
                for branch in e.params["branches"]:
                    walk(branch.jaxpr, depth)
            elif name in ("pjit", "jit", "closed_call"):
                if "_update_D" in str(e.params.get("name", "")):
                    out["update_D"][depth] = out["update_D"].get(depth, 0) + 1
                inner = e.params.get("jaxpr") or e.params.get("call_jaxpr")
                walk(getattr(inner, "jaxpr", inner), depth)
            elif name == "dot_general":
                out["dot"][depth] = out["dot"].get(depth, 0) + 1

    walk(jaxpr, 0)
    return out


def test_an_ode_step_runs_one_newton_loop_without_identity_products():
    census = _census(_step_jaxpr(_first_order_chain(), SimulatorOptions(ode_solver_method="bdf")))
    # the attempt loop and, inside it, one Newton loop (the Jacobian refresh in it)
    assert census["depth"] == 2
    # the RHS has no matrix product: nothing multiplies by the identity mass
    assert census["dot"].get(2, 0) == 0


def test_an_unset_step_bound_compiles_no_rescale():
    chain = _first_order_chain()
    # outside the loops, only an order change rescales the difference table
    assert _census(_step_jaxpr(chain, SimulatorOptions(ode_solver_method="bdf")))["update_D"].get(0) == 1
    bounded = SimulatorOptions(ode_solver_method="bdf", max_minor_step_size=0.1)
    assert _census(_step_jaxpr(chain, bounded))["update_D"].get(0) == 2
    both = SimulatorOptions(ode_solver_method="bdf", max_minor_step_size=0.1, min_minor_step_size=1e-6)
    assert _census(_step_jaxpr(chain, both))["update_D"].get(0) == 3


def _rc_circuit():
    """A source charging a capacitor through a resistor: a DAE (a singular mass matrix)."""
    from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
    from jaxonomy.acausal.component_library import electrical as elec

    ev, ad = EqnEnv(), AcausalDiagram()
    v1, r1 = elec.VoltageSource(ev, name="v1", v=1.0), elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=0.0, initial_voltage_fixed=True)
    gnd = elec.Ground(ev, name="gnd")
    ad.connect(v1, "p", r1, "n")
    ad.connect(r1, "p", c1, "p")
    ad.connect(c1, "n", v1, "n")
    ad.connect(v1, "n", gnd, "p")
    b = jaxonomy.DiagramBuilder()
    b.add(AcausalCompiler(ev, ad)())
    return b.build(name="rc")


def test_a_dae_step_keeps_its_fresh_jacobian_path():
    d = _rc_circuit()
    d.create_context()
    assert d.has_mass_matrix
    # attempt loop, the Jacobian-update loop and the Newton loop inside it
    assert _census(_step_jaxpr(d, SimulatorOptions(ode_solver_method="bdf")))["depth"] == 3


def _robertson():
    """Robertson's kinetics: y1' = -0.04 y1 + 1e4 y2 y3, y2' = 0.04 y1 - 1e4 y2 y3 - 3e7 y2^2, y3' = 3e7 y2^2."""

    def rhs(y):
        r1, r2, r3 = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return jnp.array([-r1 + r2, r1 - r2 - r3, r3])

    b = jaxonomy.DiagramBuilder()
    y = b.add(lib.Integrator(jnp.array([1.0, 0.0, 0.0]), name="y"))
    f = b.add(lib.FeedthroughBlock(rhs, name="f"))
    b.connect(y.output_ports[0], f.input_ports[0])
    b.connect(f.output_ports[0], y.input_ports[0])
    return b.build(name="robertson"), y, rhs


def test_robertson_on_bdf_matches_radau():
    """A stiff nonlinear ODE whose Jacobian moves (the reused one fails and is
    refreshed): each species within 1e-5 relative (plus 1e-10 absolute) of
    scipy's Radau at rtol 1e-12, at four times over seven decades."""
    d, y, rhs = _robertson()
    times = np.array([1e-2, 1.0, 40.0, 1e4])
    ref = scipy.integrate.solve_ivp(
        lambda t, s: np.asarray(rhs(jnp.asarray(s))), (0.0, times[-1]), [1.0, 0.0, 0.0],
        method="Radau", rtol=1e-12, atol=1e-16, t_eval=times,
    ).y.T
    got = []
    for t in times:
        res = jaxonomy.simulate(d, d.create_context(), (0.0, float(t)),
                                options=SimulatorOptions(ode_solver_method="bdf", rtol=1e-8, atol=1e-12,
                                                         max_major_steps=20000),
                                recorded_signals={"y": y.output_ports[0]})
        got.append(np.asarray(res.outputs["y"])[-1])
    np.testing.assert_allclose(np.array(got), ref, rtol=1e-5, atol=1e-10)
