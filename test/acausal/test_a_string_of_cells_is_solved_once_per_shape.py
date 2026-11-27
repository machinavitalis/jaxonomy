# SPDX-License-Identifier: MIT
"""A string of identical cells compiles each cell's work once: its blocks of
derivatives are solved once by their shape and each copy takes that solution
under its own names, exactly as solving every block gives it; and the initial
conditions' Jacobian at t0 is built symbolically, the one autodiff gives,
with no program compiled."""

import numpy as np
import pytest

from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.component_library import electrical as elec
from jaxonomy.acausal.component_library.battery import BatteryCellECM, battery_pack
from jaxonomy.acausal.index_reduction import equation_utils
from jaxonomy.acausal.index_reduction import index_reduction as ir

N_CELLS = 12


def _string(n):
    ev, ad = EqnEnv(), AcausalDiagram()
    pack = battery_pack(ev, ad, 1, n, lambda ev_, name: BatteryCellECM(
        ev_, name=name, R0=0.02, R1=0.015, C1=2000.0, capacity_Ah=3.0,
        ocv_soc=(0.0, 0.5, 1.0), ocv_volts=(3.0, 3.7, 4.2), initial_soc=0.9,
        initial_soc_fixed=True, initial_v_rc=0.0, initial_v_rc_fixed=True))
    load = elec.CurrentSource(ev, name="load", enable_current_port=True)
    ground = elec.Ground(ev, name="ground")
    pack.connect_pos(ad, load, "p")
    pack.connect_neg(ad, load, "n")
    pack.connect_neg(ad, ground, "p")
    return ev, ad


@pytest.fixture(scope="module")
def calls():
    seen = {"blocks": [], "checks": []}
    mp = pytest.MonkeyPatch()
    solve, check = ir._solve_by_blocks, ir.compute_condition_number

    def solving(eqs, x_dot):
        seen["blocks"].append((list(eqs), list(x_dot)))
        return solve(eqs, x_dot)

    def checking(*args):
        seen["checks"].append(args)
        return check(*args)

    mp.setattr(ir, "_solve_by_blocks", solving)
    mp.setattr(ir, "compute_condition_number", checking)
    try:
        AcausalCompiler(*_string(N_CELLS))()
    finally:
        mp.undo()
    return seen


def test_each_block_shape_is_solved_once_and_every_copy_as_its_own_solve_gives_it(calls, monkeypatch):
    assert calls["blocks"]
    shapes = []
    real = ir._block_shape

    def counting(block, unknowns):
        shape = real(block, unknowns)
        shapes.append(shape[0])
        return shape

    monkeypatch.setattr(ir, "_block_shape", counting)
    for eqs, x_dot in calls["blocks"]:
        shapes.clear()
        cached = ir._solve_by_blocks(eqs, x_dot)
        # One shape a cell: every cell's block is one solve.
        assert len(shapes) >= N_CELLS and len(set(shapes)) < len(shapes)
        n = [0]

        def unique(block, unknowns):  # every block a shape of its own: each solved by itself
            n[0] += 1
            return (n[0],), real(block, unknowns)[1]

        monkeypatch.setattr(ir, "_block_shape", unique)
        alone = ir._solve_by_blocks(eqs, x_dot)
        monkeypatch.setattr(ir, "_block_shape", counting)
        assert list(cached) == list(alone)
        assert all(cached[k] == alone[k] for k in alone)


def test_the_jacobian_at_t0_is_built_symbolically_and_is_autodiffs(calls):
    assert calls["checks"]
    for t, eqs, X, ics, ics_weak, knowns in calls["checks"]:
        symbolic = equation_utils._symbolic_jacobian_at_t0(t, eqs, ics, ics_weak, knowns)
        assert symbolic is not None
        numeric = np.asarray(equation_utils._get_jacoboian_at_t0(t, eqs, X, ics, ics_weak, knowns, full_X=False))
        np.testing.assert_allclose(symbolic, numeric, rtol=1e-12, atol=0)
        assert np.linalg.cond(symbolic) == pytest.approx(float(np.linalg.cond(numeric)), rel=1e-10)
