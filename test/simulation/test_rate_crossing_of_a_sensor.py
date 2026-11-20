# SPDX-License-Identifier: MIT
"""A ``Sensor`` samples its input by design, as a ``ZeroOrderHold`` does.

A continuous signal a ``Sensor`` reads, directly or through a memoryless block
(a ``Multiplexer``), is the sampling a crossing asks for, so the rate check
lists none; a plain discrete block reading the same signal through the same
``Multiplexer`` is still a crossing.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation.rate_groups import detect_rate_mismatches

pytestmark = pytest.mark.minimal


def _continuous(b):
    one = b.add(lib.Constant(1.0, name="one"))
    x = b.add(lib.Integrator(0.0, name="position"))
    b.connect(one.output_ports[0], x.input_ports[0])
    return x.output_ports[0]


def _crossings(reader, through_a_mux):
    b = jaxonomy.DiagramBuilder()
    signal = _continuous(b)
    shape = (2,) if through_a_mux else ()
    if reader == "sensor":
        r = b.add(lib.Sensor(1.0, seed=0, shape=shape, name="gps"))
    else:
        r = b.add(lib.UnitDelay(1.0, np.zeros(shape), name="disc"))
    if through_a_mux:
        m = b.add(lib.Multiplexer(2, name="mux"))
        b.connect(signal, m.input_ports[0])
        b.connect(signal, m.input_ports[1])
        b.connect(m.output_ports[0], r.input_ports[0])
    else:
        b.connect(signal, r.input_ports[0])
    d = b.build()
    d.create_context()
    return [(m.src_system_name, m.dst_system_name)
            for m in detect_rate_mismatches(d, on_mismatch="collect")]


@pytest.mark.parametrize("through_a_mux", [False, True])
def test_a_sensor_reading_a_continuous_signal_is_its_sampler(through_a_mux):
    assert _crossings("sensor", through_a_mux) == []


@pytest.mark.parametrize("through_a_mux", [False, True])
def test_a_plain_discrete_block_reading_it_is_still_a_crossing(through_a_mux):
    assert _crossings("unit_delay", through_a_mux)
