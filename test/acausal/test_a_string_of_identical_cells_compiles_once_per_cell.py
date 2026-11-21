# SPDX-License-Identifier: MIT

"""A string of identical cells compiles in work that grows with its length,
not with its square.

A series string of ``BatteryCellECM`` cells poses the same three equations
once per cell, each in that cell's own symbols. The right-hand side is
lambdified one equation shape at a time and evaluated over the cells that
share it (``vectorized_lambdify``), so the traced program, the kernel XLA
compiles and the initial-condition solve hold one copy of a cell, not one
per cell. Alias elimination substitutes only into the equations and lookup
tables that hold the alias, Pantelides' search reads the graph through a
view instead of a copy per equation, and the derivatives are solved block
by block, which gives what one solve of the whole system gives.
"""

import types

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
import sympy as sp

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.component_library import base as acausal_base
from jaxonomy.acausal.component_library import electrical as elec
from jaxonomy.acausal.component_library.battery import BatteryCellECM, battery_pack
from jaxonomy.acausal.index_reduction import equation_utils, index_reduction
from jaxonomy.backend import numpy_api as npa

pytestmark = pytest.mark.minimal


def _string(n):
    ev, ad = EqnEnv(), AcausalDiagram()
    pack = battery_pack(ev, ad, 1, n, lambda ev_, name: BatteryCellECM(
        ev_, name=name, R0=0.02, R1=0.015, C1=2000.0, capacity_Ah=3.0,
        ocv_soc=(0.0, 0.5, 1.0), ocv_volts=(3.0, 3.7, 4.2), initial_soc=0.9,
        initial_soc_fixed=True, initial_v_rc=0.0, initial_v_rc_fixed=True))
    load = elec.CurrentSource(ev, name="load", enable_current_port=True)
    ground = elec.Ground(ev, name="ground")
    volts = elec.VoltageSensor(ev, name="v")
    pack.connect_pos(ad, load, "p")
    pack.connect_neg(ad, load, "n")
    pack.connect_neg(ad, ground, "p")
    pack.connect_pos(ad, volts, "p")
    pack.connect_neg(ad, volts, "n")
    return ev, ad, volts


def _rhs_args(system):
    sed, dp = system.sed, system.dp
    inputs = [s.s for s in dp.diagram.input_syms]
    params = [s.s for s in dp.params.keys()]
    return (dp.eqn_env.t, sed.x, sed.y, *inputs, *params), sed.f + sed.g


def _jaxpr_size(n):
    ev, ad, _ = _string(n)
    system = AcausalCompiler(ev, ad)()
    b = jaxonomy.DiagramBuilder()
    b.add(system)
    i = b.add(lib.Constant(1.0, name="i"))
    b.connect(i.output_ports[0], system.input_ports[0])
    ctx = b.build().create_context()[system.system_id]

    def rhs(x):
        return system._cs_base_ode(
            0.0, types.SimpleNamespace(continuous_state=x), jnp.asarray(1.0),
            **ctx.parameters)

    eqns = jax.make_jaxpr(rhs)(ctx.continuous_state).jaxpr.eqns
    # The arithmetic: gathering each cell's values (a slice, a reshape) is
    # data movement, and stays one operation per value.
    return sum(e.primitive.name in _ARITHMETIC for e in eqns)


_ARITHMETIC = {"add", "sub", "mul", "div", "neg", "pow", "integer_pow", "exp", "log"}


def test_the_rhs_of_identical_cells_is_one_program_per_cell_shape():
    # Three times the cells, about the same arithmetic (it was three times it).
    small, large = _jaxpr_size(8), _jaxpr_size(24)
    assert large < 1.3 * small, (small, large)


def test_the_vectorized_rhs_equals_the_equations_as_written():
    ev, ad, _ = _string(12)
    system = AcausalCompiler(ev, ad)()
    sym_args, exprs = _rhs_args(system)
    modules = ["jax", {"npa": npa}]
    listed = sp.lambdify(sym_args, exprs, modules=modules)
    stacked = equation_utils.vectorized_lambdify(sym_args, exprs, modules)
    assert stacked is not None
    values = [jnp.asarray(v) for v in system.dp.params.values()]
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = jnp.asarray(rng.uniform(0.1, 0.9, system.n_ode))
        y = jnp.asarray(rng.uniform(-2.0, 4.0, system.n_alg))
        u = jnp.asarray(rng.uniform(-6.0, 6.0))
        a = np.array([np.squeeze(v) for v in listed(0.3, x, y, u, *values)], dtype=float)
        b = np.asarray(stacked(0.3, x, y, u, *values))
        # The same terms, a sum's or product's taken in another order.
        np.testing.assert_allclose(b, a, rtol=4 * np.finfo(float).eps, atol=1e-15)


def test_a_few_components_keep_their_equations_as_written():
    # Below VECTORIZE_MIN_COPIES copies of a shape nothing changes.
    ev, ad, _ = _string(equation_utils.VECTORIZE_MIN_COPIES - 1)
    system = AcausalCompiler(ev, ad)()
    sym_args, exprs = _rhs_args(system)
    assert equation_utils.vectorized_lambdify(sym_args, exprs, ["jax"]) is None


def _counted(monkeypatch, owner, name):
    calls = [0]
    original = getattr(owner, name)

    def counting(*a, **k):
        calls[0] += 1
        return original(*a, **k)

    monkeypatch.setattr(owner, name, counting)
    return calls


def test_alias_elimination_substitutes_only_where_the_alias_is(monkeypatch):
    def substitutions(n):
        with monkeypatch.context() as m:
            into_syms = _counted(m, acausal_base.Sym, "subs")
            into_eqs = _counted(m, acausal_base.Eqn, "subs")
            ev, ad, _ = _string(n)
            AcausalCompiler(ev, ad).diagram_processing()
        return into_syms[0], into_eqs[0]

    (syms8, eqs8), (syms16, eqs16) = substitutions(8), substitutions(16)
    # Twice the cells, about twice the substitutions (it was four times).
    assert syms16 <= 2.5 * max(syms8, 1), (syms8, syms16)
    assert eqs16 <= 2.5 * eqs8, (eqs8, eqs16)


def test_pantelides_searches_the_graph_without_copying_it(monkeypatch):
    ev, ad, _ = _string(8)
    compiler = AcausalCompiler(ev, ad)
    compiler.diagram_processing()
    index_reduction.IndexReduction.clear_cache()
    copies = _counted(monkeypatch, nx.Graph, "copy")
    compiler.index_reduction()
    # It took a copy of the whole graph for each of its equations.
    assert copies[0] < 5, copies[0]


def test_the_derivatives_solved_by_blocks_are_what_one_solve_gives():
    t = sp.Symbol("t")
    x = [sp.Function(f"x{i}")(t) for i in range(6)]
    a, b = sp.symbols("a b")
    d = [xi.diff(t) for xi in x]
    eqs = [
        d[0] - a * x[1],               # alone
        d[1] + d[2] - x[0],            # a block of two
        d[2] - b * d[1] - x[3],
        d[3] - sp.sin(x[4]),           # alone
        2 * d[4] - x[5] + d[5] / 3,    # a block of two
        d[5] - x[4],
    ]
    joint = sp.solve(eqs, d, dict=True)[0]
    blocks = index_reduction._solve_by_blocks(eqs, d)
    assert list(blocks) == list(joint)
    assert all(sp.simplify(blocks[k] - joint[k]) == 0 for k in joint)
    assert [str(blocks[k]) for k in blocks] == [str(joint[k]) for k in joint]
