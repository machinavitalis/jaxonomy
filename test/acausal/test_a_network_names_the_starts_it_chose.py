# SPDX-License-Identifier: MIT

"""A compiled network names the starts its index reduction chose, by Modelica's norm for an under-determined
initialisation: where the network fixes fewer starts than its states need, the variable it gave a start to, its part
and the value."""

from __future__ import annotations

import warnings

import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, ChosenStart, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def _series_rl(c1_start=0.0, c1_fixed=False):
    """A 5 V source, ``r1``, two inductors in series both starting at 1 A, ``r2`` back to the source, and a snubber
    capacitor ``c1`` across ``r2`` whose start is not fixed."""
    ev, ad = EqnEnv(), AcausalDiagram()
    vs = elec.VoltageSource(ev, name="vs", v=5.0)
    r1 = elec.Resistor(ev, name="r1", R=2.0)
    l1 = elec.Inductor(ev, name="l1", L=0.1, initial_current=1.0, initial_current_fixed=True)
    l2 = elec.Inductor(ev, name="l2", L=0.2, initial_current=1.0, initial_current_fixed=True)
    r2 = elec.Resistor(ev, name="r2", R=3.0)
    c1 = elec.Capacitor(ev, name="c1", C=0.01, initial_voltage=c1_start, initial_voltage_fixed=c1_fixed)
    ref = elec.Ground(ev, name="ref")
    for a, pa, b, pb in ((vs, "p", r1, "p"), (r1, "n", l1, "p"), (l1, "n", l2, "p"), (l2, "n", r2, "p"),
                         (r2, "n", vs, "n"), (vs, "n", ref, "p"), (l2, "n", c1, "p"), (c1, "n", vs, "n")):
        ad.connect(a, pa, b, pb)
    return ev, ad


def _compiled(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AcausalCompiler(*_series_rl(**kwargs))()


@pytest.mark.parametrize("c1_start", [0.0, 0.5])
def test_an_under_determined_network_names_the_start_it_chose_with_its_part_and_value(c1_start):
    system = _compiled(c1_start=c1_start)
    # Its two fixed currents are one (the inductors are in series), so one start more is needed: the index reduction
    # starts the capacitor's voltage's derivative (``dV``, der of ``V``) at its default, whatever the voltage declared.
    assert system.chosen_starts == (ChosenStart(part="c1", kind="Capacitor", variable="c1_dV", value=0.0),)
    # And again from the compile cache, which skips the index reduction.
    assert _compiled(c1_start=c1_start).chosen_starts == system.chosen_starts
    builder = jaxonomy.DiagramBuilder()
    builder.add(system)
    builder.build().create_context()  # it initialises


def test_a_network_whose_own_starts_are_enough_names_none():
    assert _compiled(c1_fixed=True).chosen_starts == ()
