# SPDX-License-Identifier: MIT

"""A chart's structure check names its unreachable and dead-end states, and
a guard already true when its state is entered fires at that instant in the
default (zero-crossing) mode."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal


def thermostat(planted=False):
    smb = jaxonomy.StateMachineBuilder()
    off, heat = smb.add_state("off"), smb.add_state("heat")
    smb.set_initial_state(off)
    smb.add_transition(off, heat, guard="T < 19.0", actions=["q = 1.0"])
    smb.add_transition(heat, off, guard="T > 21.0", actions=["q = 0.0"])
    if planted:
        lost = smb.add_state("lost")      # nothing enters it, and it has no way out
        smb.add_transition(lost, lost, guard="T > 100.0")
    return smb.build(name="chart")


def _in_loop(chart, temperature):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(temperature, name="T"))
    b.add(chart)
    b.connect(src.output_ports[0], chart.input_ports[0])
    return b.build()


def test_a_chart_with_every_state_reachable_passes():
    report = thermostat().check_structure()
    assert report.ok and report.unreachable == () and report.dead_ends == ()


def test_a_planted_unreachable_state_is_named():
    report = thermostat(planted=True).check_structure()
    assert not report.ok
    assert report.unreachable == ("lost",)
    assert report.dead_ends == ("lost",)


def test_a_guard_true_on_entry_fires_at_that_instant_by_default():
    chart = thermostat()
    d = _in_loop(chart, 15.0)
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 1.0), recorded_signals={"q": chart.output_ports[0]})
    q = np.asarray(res.outputs["q"])
    assert q[0] == 1.0 and np.all(q == 1.0)
