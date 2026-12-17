# SPDX-License-Identifier: MIT

"""An integrator that resets takes the value on its reset-value port, not its
start parameter (continuous and discrete; hand-computed)."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal

START = 2.0


def _run(block, reset_value, trigger_at, tf=2.0):
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Constant(1.0))
    trig = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=trigger_at))
    rv = b.add(reset_value)
    blk = b.add(block)
    b.connect(u.output_ports[0], blk.input_ports[0])
    b.connect(trig.output_ports[0], blk.input_ports[1])
    b.connect(rv.output_ports[0], blk.input_ports[2])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf), recorded_signals={"y": blk.output_ports[0]}
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    return lambda s: y[np.argmin(np.abs(t - s))]


def test_continuous_integrator_resets_to_the_port_value():
    blk = library.Integrator(START, enable_reset=True, enable_external_reset=True)
    at = _run(blk, library.Constant(5.0), 1.05)
    assert at(0.0) == START
    assert at(2.0) == pytest.approx(5.0, abs=1e-6)  # the port value, not START


def test_continuous_integrator_takes_the_value_present_at_the_reset():
    # The port carries 10 + t; the reset at 1.05 takes 11.05.
    blk = library.Integrator(START, enable_reset=True, enable_external_reset=True)
    at = _run(blk, library.Ramp(start_value=10.0, slope=1.0, start_time=0.0), 1.05)
    assert at(2.0) == pytest.approx(11.05, abs=1e-6)


def test_discrete_integrator_resets_to_the_port_value():
    blk = library.IntegratorDiscrete(
        0.1, START, enable_reset=True, enable_external_reset=True
    )
    at = _run(blk, library.Constant(5.0), 1.05)
    assert at(1.0) == pytest.approx(START + 1.0)  # forward Euler: 2 + 10 * 0.1
    assert at(2.0) == pytest.approx(5.0)  # level reset: the port value, not 2


def test_discrete_integrator_edge_reset_then_integrates_from_the_port_value():
    blk = library.IntegratorDiscrete(
        0.1, START, enable_reset=True, enable_external_reset=True, reset_edge="rising"
    )
    at = _run(blk, library.Constant(5.0), 1.05)
    # The edge is seen at the sample t=1.1: x = 5 there, then 8 more samples of
    # u*dt = 0.1 before t=2.0 => 5.8
    assert at(2.0) == pytest.approx(5.8)
