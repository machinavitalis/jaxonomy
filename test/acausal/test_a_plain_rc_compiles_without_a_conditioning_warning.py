# SPDX-License-Identifier: MIT

"""A plain RC compiles without a conditioning warning; a Jacobian that the
working precision cannot carry still warns.

A 1 kOhm, 1 uF RC driven by 5 V has a Jacobian at t = 0 whose condition
number is 1.4e9, from its units alone, and its answer is right to 3e-6 in the
time constant: in float64 that costs at most about 1e-7 relative, so it
compiles silently. A threshold given to the compiler still warns where it
says (``test_v003_condition_number_threshold.py``).
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as e

pytestmark = pytest.mark.minimal


def _rc(v, r, c):
    ev, ad = EqnEnv(), AcausalDiagram()
    src = e.VoltageSource(ev, name="s", v=v)
    res = e.Resistor(ev, name="r", R=r)
    cap = e.Capacitor(ev, name="c", C=c, initial_voltage=0.0, initial_voltage_fixed=True)
    gnd = e.Ground(ev, name="g")
    ad.connect(src, "p", res, "n")
    ad.connect(res, "p", cap, "p")
    ad.connect(cap, "n", src, "n")
    ad.connect(src, "n", gnd, "p")
    return ev, ad


def _conditioning_warnings(ev, ad, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AcausalCompiler(ev, ad, **kwargs)()
    return [str(w.message) for w in caught if "ill-conditioned" in str(w.message)]


def test_a_plain_rc_compiles_without_a_conditioning_warning():
    assert _conditioning_warnings(*_rc(5.0, 1e3, 1e-6)) == []


def test_the_threshold_given_still_warns():
    said = _conditioning_warnings(*_rc(5.0, 1e3, 1e-6), condition_number_threshold=1e4)
    assert said and "threshold=1.000e+04" in said[0]
