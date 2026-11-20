# SPDX-License-Identifier: MIT

"""A transport delay longer than its buffer is refused or sized, never repeated.

``TransportDelay`` keeps ``history_length`` samples at its period ``dt``, so
it reaches back ``(history_length - 1) * dt``. A longer delay read from that
buffer would return its oldest sample, a wrong answer without a word: a delay
of 0.5 s on a ramp reads 0.93 at t = 1 where 0.5 is right.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _delayed_ramp(delay, history_length=None):
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(lib.Ramp(start_time=0.0, name="ramp"))
    d = b.add(lib.TransportDelay(
        dt=0.01, delay_seconds=delay, history_length=history_length, name="delay"))
    b.connect(ramp.output_ports[0], d.input_ports[0])
    return b.build(), d


def _end_value(diagram):
    d = diagram["delay"]
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 1.0),
        recorded_signals={"y": d.output_ports[0]},
    )
    return float(np.asarray(res.outputs["y"])[-1])


def test_a_delay_past_an_explicit_buffer_is_refused_naming_what_holds_it():
    diagram, _ = _delayed_ramp(0.5, history_length=8)
    with pytest.raises(BlockParameterError) as info:
        diagram.create_context()
    msg = str(info.value)
    assert "'delay'" in msg
    assert "delay_seconds=0.5" in msg
    assert "0.07 s" in msg  # what history_length=8 at dt=0.01 holds
    assert "history_length=51" in msg  # the length that holds 0.5 s


def test_a_delay_that_fills_its_buffer_exactly_runs():
    diagram, _ = _delayed_ramp(0.07, history_length=8)
    assert abs(_end_value(diagram) - 0.93) < 1e-9


def test_an_auto_sized_buffer_grows_with_an_edited_delay():
    diagram, _ = _delayed_ramp(0.05)
    edited = diagram.with_parameters({"delay.delay_seconds": 0.5})
    assert abs(_end_value(edited) - 0.5) < 1e-9
