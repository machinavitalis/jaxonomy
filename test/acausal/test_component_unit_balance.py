# SPDX-License-Identifier: MIT

"""A custom acausal component's equations are checked for units, term by
term, and a wrong term is named.

The component is a linear actuator: two electrical pins and a translational
flange, ``V - K v = R i + L di/dt`` and ``f = m a - K i``.
"""

import pytest

from jaxonomy.acausal import EqnEnv
from jaxonomy.acausal.component_library.base import SymKind
from jaxonomy.acausal.component_library.component_base import ComponentBase

sp = pytest.importorskip("sympy")

pytestmark = pytest.mark.minimal


class LinearActuator(ComponentBase):
    def __init__(self, ev, name="actuator", wrong_term=False):
        self.name = name
        super().__init__()
        vp, ip = self.declare_electrical_port(ev, "pos", I_ic=0.0, I_ic_fixed=True)
        vn, in_ = self.declare_electrical_port(ev, "neg")
        f, x, v, a = self.declare_translational_port(ev, "flange", v_ic=0.0, v_ic_fixed=True, x_ic=0.0, x_ic_fixed=True)
        R = self.declare_symbol(ev, "R", self.name, kind=SymKind.param, val=2.0, units="ohm")
        K = self.declare_symbol(ev, "K", self.name, kind=SymKind.param, val=0.5, units="N/A")
        L = self.declare_symbol(ev, "L", self.name, kind=SymKind.param, val=0.01, units="H")
        m = self.declare_symbol(ev, "mass", self.name, kind=SymKind.param, val=0.1, units="kg")
        di = self.declare_symbol(ev, "dI", self.name, kind=SymKind.var, int_sym=ip, ic=0.0)
        back_emf = K.s * (a.s if wrong_term else v.s)
        self.add_eqs([
            sp.Eq(0, ip.s + in_.s),
            sp.Eq(0, f.s + K.s * ip.s - m.s * a.s),
            sp.Eq(vp.s - vn.s - back_emf, ip.s * R.s + di.s * L.s),
        ])


def test_the_actuator_s_units_balance():
    assert LinearActuator(EqnEnv()).check_units() == ()


def test_a_wrong_term_fails_with_that_term_named():
    (bad,) = LinearActuator(EqnEnv(), wrong_term=True).check_units()
    assert bad.component == "actuator"
    assert "actuator_flange_a" in bad.term and "actuator_K" in bad.term
    assert bad.expected == (1, 2, -3, -1, 0, 0, 0)     # volts
    assert bad.units == (1, 2, -4, -1, 0, 0, 0)        # volts per second
    assert "the term" in str(bad) and bad.term in str(bad)
