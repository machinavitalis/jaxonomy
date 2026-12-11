# SPDX-License-Identifier: MIT
"""The start's Jacobians read a known computed from an unknown (a diode's
conductance in its mode, a cell's open-circuit voltage at its state of
charge) at the start's values, as the start's solve computes it, never at
the value it held when the network compiled."""

import numpy as np
import pytest
import sympy as sp

from jaxonomy.acausal.index_reduction import equation_utils
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def _blocking_diode():
    t = sp.Symbol("t")
    v, i = sp.Function("v")(t), sp.Function("i")(t)
    g_off = sp.Symbol("g_off")
    conductance = sp.Piecewise((g_off, v < 0), (1.0, True))
    eqs = [i - v * conductance, i + v + 2.0]
    # compiled while conducting: the conductance's held value is 1
    knowns = {g_off: 1e-3, conductance: 1.0}
    # the start blocks
    return t, eqs, [v, i], {}, {v: -2.0, i: 0.0}, knowns


def test_both_start_jacobians_read_a_diodes_conductance_at_its_start():
    t, eqs, X, ics, ics_weak, knowns = _blocking_diode()
    symbolic = equation_utils._symbolic_jacobian_at_t0(t, eqs, ics, ics_weak, knowns)
    numeric = np.asarray(
        equation_utils._get_jacoboian_at_t0(t, eqs, X, ics, ics_weak, knowns, full_X=False)
    )
    assert symbolic is not None
    assert symbolic[0, 0] == pytest.approx(-1e-3)
    np.testing.assert_allclose(symbolic, numeric, rtol=1e-12, atol=0)
    cond = equation_utils.compute_condition_number(t, eqs, X, ics, ics_weak, knowns)
    assert float(cond) == pytest.approx(float(np.linalg.cond(numeric)), rel=1e-10)
