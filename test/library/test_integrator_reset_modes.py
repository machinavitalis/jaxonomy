# SPDX-License-Identifier: MIT

"""Continuous Integrator reset: numeric triggers and no hold at the edge."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _x_at(integrator, trigger, t_end=2.0, value=None, rate=1.0):
    b = jaxonomy.DiagramBuilder()
    integ = b.add(integrator)
    u = b.add(library.Constant(rate))
    b.connect(u.output_ports[0], integ.input_ports[0])
    b.connect(b.add(trigger).output_ports[0], integ.input_ports[1])
    if value is not None:
        b.connect(b.add(value).output_ports[0], integ.input_ports[2])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        options=jaxonomy.SimulatorOptions(
            rtol=1e-8, atol=1e-10, max_major_step_length=0.05
        ),
        recorded_signals={"y": integ.output_ports[0]},
    )
    return float(np.asarray(r.outputs["y"])[-1])


def _float_trigger():
    # 0.0 before t = 1, then 1.0 and it stays: a numeric, not boolean, signal
    return library.Step(start_value=0.0, end_value=1.0, step_time=1.0)


def test_a_float_trigger_resets_and_holds_by_default():
    # rate 1 from 0: x(1) = 1, reset to 0 at the edge, held while high
    assert _x_at(library.Integrator(0.0, enable_reset=True), _float_trigger()) == (
        pytest.approx(0.0, abs=1e-6)
    )


def test_reset_at_the_edge_without_holding():
    # reset to 0 at t = 1, then integrates on: x(2) = 1
    got = _x_at(
        library.Integrator(0.0, enable_reset=True, hold_during_reset=False),
        _float_trigger(),
    )
    assert got == pytest.approx(1.0, abs=1e-6)


def test_reset_to_a_value_from_a_port_without_holding():
    got = _x_at(
        library.Integrator(
            0.0, enable_reset=True, enable_external_reset=True, hold_during_reset=False
        ),
        _float_trigger(),
        value=library.Constant(5.0),
    )
    assert got == pytest.approx(6.0, abs=1e-6)


def test_a_float_trigger_in_level_mode():
    got = _x_at(
        library.Integrator(0.0, enable_reset=True, reset_edge="level"),
        _float_trigger(),
    )
    assert got == pytest.approx(0.0, abs=1e-6)
