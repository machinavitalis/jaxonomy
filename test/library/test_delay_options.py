# SPDX-License-Identifier: MIT

"""N-step delay with reset, enable and a length from a port (hand-computed)."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _run(delay, reset_from=None, enable_until=None, length=None, tf=6.0):
    """u(t) = t sampled at dt = 1.  reset_from / enable_until: step times."""
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    d = b.add(delay)
    b.connect(clk.output_ports[0], d.input_ports[0])
    nxt = 1
    if length is not None:
        c = b.add(library.Constant(length))
        b.connect(c.output_ports[0], d.input_ports[nxt])
        nxt += 1
    if reset_from is not None:
        s = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=reset_from - 0.5))
        b.connect(s.output_ports[0], d.input_ports[nxt])
        nxt += 1
    if enable_until is not None:
        s = b.add(library.Step(start_value=1.0, end_value=0.0, step_time=enable_until - 0.5))
        b.connect(s.output_ports[0], d.input_ports[nxt])
    diagram = b.build()
    r = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, tf),
        recorded_signals={"y": d.output_ports[0]},
    )
    # A step's event adds a sample between the periods; keep the periods.
    t = np.asarray(r.time)
    keep = np.isclose(t, np.round(t))
    return np.asarray(r.outputs["y"])[keep]


def test_n_step_delay_starts_with_the_initial_value():
    y = _run(library.ShiftRegister(3, initial_value=-1.0, dt=1.0))
    np.testing.assert_allclose(y, [-1, -1, -1, 0, 1, 2, 3])


def test_reset_refills_the_line():
    # Reset high from t = 4: at t = 4 the output still reads u(1) = 1; the
    # line is refilled by that sample's update, so from t = 5 it reads -1.
    y = _run(
        library.ShiftRegister(3, initial_value=-1.0, dt=1.0, enable_reset=True),
        reset_from=4,
    )
    np.testing.assert_allclose(y, [-1, -1, -1, 0, 1, -1, -1])


def test_enable_low_holds_the_line():
    # Enabled at t = 0, 1, 2 only: two updates fill the line, the third
    # shifts u(2) in, then it holds; the output freezes at u(1) = 1.
    y = _run(
        library.ShiftRegister(2, initial_value=0.0, dt=1.0, enable_enable=True),
        enable_until=3,
    )
    np.testing.assert_allclose(y, [0, 0, 0, 1, 1, 1, 1])


def test_length_from_a_port():
    y = _run(
        library.MaskedDelayBuffer(5, initial_value=-1.0, dt=1.0), length=2
    )
    np.testing.assert_allclose(y, [-1, -1, 0, 1, 2, 3, 4])


def test_length_beyond_the_maximum_is_clipped():
    y = _run(library.MaskedDelayBuffer(2, initial_value=-1.0, dt=1.0), length=9)
    np.testing.assert_allclose(y, [-1, -1, 0, 1, 2, 3, 4])


def test_variable_length_with_reset():
    y = _run(
        library.MaskedDelayBuffer(
            5, initial_value=-1.0, dt=1.0, enable_reset=True
        ),
        length=3,
        reset_from=4,
    )
    np.testing.assert_allclose(y, [-1, -1, -1, 0, 1, -1, -1])
