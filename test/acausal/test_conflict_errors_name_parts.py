# SPDX-License-Identifier: MIT

"""Acausal compile errors name the parts that cause them.

Each conflict kind has a consistent twin that compiles and runs, so the
errors are known to come from the conflict and not from the circuit shape.
"""

import re

import numpy as np
import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal import translational as trans
from jaxonomy.acausal.error import AcausalModelError
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def _names(text, part):
    # a part counts as named when its name stands as a word of its own
    # (``Capacitor_c1`` and ``c1_V`` both name ``c1``)
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(part)}(?![A-Za-z0-9])", text)


def _run(ev, ad, t_end=0.1):
    system = AcausalCompiler(ev, ad)()
    builder = jaxonomy.DiagramBuilder()
    builder.add(system)
    diagram = builder.build()
    ctx = diagram.create_context()
    results = jaxonomy.simulate(diagram, ctx, (0.0, t_end))
    assert np.all(np.isfinite(np.asarray(results.context[system.system_id].continuous_state)))
    return results


def _series_inductors(i1, i2):
    ev, ad = EqnEnv(), AcausalDiagram()
    vs = elec.VoltageSource(ev, name="vs", v=5.0)
    r1 = elec.Resistor(ev, name="r1", R=2.0)
    l1 = elec.Inductor(ev, name="l1", L=0.1, initial_current=i1, initial_current_fixed=True)
    l2 = elec.Inductor(ev, name="l2", L=0.2, initial_current=i2, initial_current_fixed=True)
    ref = elec.Ground(ev, name="ref")
    ad.connect(vs, "p", r1, "p")
    ad.connect(r1, "n", l1, "p")
    ad.connect(l1, "n", l2, "p")
    ad.connect(l2, "n", vs, "n")
    ad.connect(vs, "n", ref, "p")
    return ev, ad


def _parallel_capacitors(v1, v2):
    ev, ad = EqnEnv(), AcausalDiagram()
    r1 = elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=v1, initial_voltage_fixed=True)
    c2 = elec.Capacitor(ev, name="c2", C=1.0, initial_voltage=v2, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    ad.connect(c1, "p", c2, "p")
    ad.connect(c1, "p", r1, "p")
    ad.connect(r1, "n", ref, "p")
    ad.connect(c1, "n", ref, "p")
    ad.connect(c2, "n", ref, "p")
    return ev, ad


def _parallel_sources(series_resistor):
    ev, ad = EqnEnv(), AcausalDiagram()
    a = elec.VoltageSource(ev, name="vs_a", v=5.0)
    b = elec.VoltageSource(ev, name="vs_b", v=3.0)
    r = elec.Resistor(ev, name="r1", R=1.0)
    c = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=0.0, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    ad.connect(a, "p", r, "p")
    ad.connect(r, "n", c, "p")
    ad.connect(c, "n", a, "n")
    ad.connect(a, "n", ref, "p")
    if series_resistor:
        r2 = elec.Resistor(ev, name="r2", R=1.0)
        ad.connect(a, "p", r2, "p")
        ad.connect(r2, "n", b, "p")
    else:
        ad.connect(a, "p", b, "p")
    ad.connect(b, "n", a, "n")
    return ev, ad


def _joined_masses(x1, x2):
    """A mass-spring-damper with a force, and a second mass on its node."""
    ev, ad = EqnEnv(), AcausalDiagram()
    force = trans.ForceSource(ev, name="push", f=1.0, enable_flange_b=True)
    m1 = trans.Mass(ev, name="m1", M=2.0, initial_position=x1, initial_position_fixed=True)
    m2 = trans.Mass(ev, name="m2", M=1.0, initial_position=x2, initial_position_fixed=True)
    spring = trans.Spring(ev, name="spring", K=2.0)
    damper = trans.Damper(ev, name="damper", D=0.4)
    wall = trans.FixedPosition(ev, name="wall", initial_position=0.0)
    for part in (spring, damper):
        ad.connect(force, "flange_b", part, "flange_a")
        ad.connect(force, "flange_a", part, "flange_b")
    ad.connect(force, "flange_b", wall, "flange")
    ad.connect(force, "flange_a", m1, "flange")
    ad.connect(m2, "flange", m1, "flange")
    return ev, ad


def test_conflicting_fixed_positions_name_both_masses():
    ev, ad = _joined_masses(0.1, 0.5)
    with pytest.raises(AcausalModelError) as exc:
        AcausalCompiler(ev, ad)()
    msg = str(exc.value)
    assert "m1_flange_x = 0.1" in msg and "m2_flange_x = 0.5" in msg, msg
    assert sorted(c.name for c in exc.value.components) == ["m1", "m2"]


def test_agreeing_fixed_mass_positions_compile_and_run():
    _run(*_joined_masses(0.1, 0.1))


def test_conflicting_fixed_currents_name_both_inductors_and_declared_values():
    ev, ad = _series_inductors(1.0, 2.0)
    with pytest.raises(AcausalModelError) as exc:
        AcausalCompiler(ev, ad)()
    msg = str(exc.value)
    assert _names(msg, "l1") and _names(msg, "l2"), msg
    assert not _names(msg, "r1"), msg  # r1 declares nothing
    # the variables and the values as declared, not their sign-flipped aliases
    assert "l1_p_I = 1.0" in msg and "l2_p_I = 2.0" in msg, msg
    assert "-1.0" not in msg and "-2.0" not in msg, msg
    assert sorted(c.name for c in exc.value.components) == ["l1", "l2"]


def test_conflicting_fixed_voltages_name_both_capacitors():
    ev, ad = _parallel_capacitors(1.0, 2.0)
    with pytest.raises(AcausalModelError) as exc:
        AcausalCompiler(ev, ad)()
    msg = str(exc.value)
    assert _names(msg, "c1") and _names(msg, "c2"), msg
    assert not _names(msg, "r1"), msg
    assert "c1_V = 1.0" in msg and "c2_V = 2.0" in msg, msg
    assert sorted(c.name for c in exc.value.components) == ["c1", "c2"]


def test_structurally_singular_system_names_sources_and_equations():
    ev, ad = _parallel_sources(series_resistor=False)
    with pytest.raises(AcausalModelError) as exc:
        AcausalCompiler(ev, ad)()
    msg = str(exc.value)
    assert "structurally singular" in msg
    assert _names(msg, "vs_a") and _names(msg, "vs_b"), msg
    # the over-determined block: the two source values forced equal
    assert "Over-determined block" in msg and "vs_a_v = vs_b_v" in msg, msg
    # the under-determined block: the two source currents nothing pins down
    assert "Under-determined block" in msg, msg
    assert _names(msg, "vs_a_p_I") and _names(msg, "vs_b_p_I"), msg
    names = {c.name for c in exc.value.components}
    assert {"vs_a", "vs_b"} <= names and "c1" not in names


def test_agreeing_fixed_inductor_currents_compile_and_run():
    _run(*_series_inductors(1.0, 1.0))


def test_agreeing_fixed_capacitor_voltages_compile_and_run():
    _run(*_parallel_capacitors(1.0, 1.0))


def test_sources_separated_by_a_resistor_compile_and_run():
    _run(*_parallel_sources(series_resistor=True))
