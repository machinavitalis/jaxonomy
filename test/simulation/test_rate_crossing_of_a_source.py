# SPDX-License-Identifier: MIT
"""A source's output read by a discrete block is not a crossing.

A source with neither state nor a period (``Sine``, ``Step``, ``Ramp``) infers
as ``constant``: a discrete controller sampling its reference is the intended
pattern, so the rate check lists nothing. The check is for dynamics, a state or
a signal computed from one, read at another rate without a declared sampler:
the same source through an ``Integrator`` is a crossing.
"""

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation.rate_groups import detect_rate_mismatches

pytestmark = pytest.mark.minimal

SOURCES = {
    "sine": lambda: lib.Sine(amplitude=1.0, frequency=2.0, name="ref"),
    "step": lambda: lib.Step(start_value=0.0, end_value=1.0, step_time=0.3, name="ref"),
    "ramp": lambda: lib.Ramp(slope=1.0, start_time=0.0, name="ref"),
}


def _crossings(source, through_an_integrator):
    b = jaxonomy.DiagramBuilder()
    signal = b.add(SOURCES[source]()).output_ports[0]
    if through_an_integrator:
        x = b.add(lib.Integrator(0.0, name="x"))
        b.connect(signal, x.input_ports[0])
        signal = x.output_ports[0]
    disc = b.add(lib.UnitDelay(0.1, 0.0, name="disc"))
    b.connect(signal, disc.input_ports[0])
    d = b.build()
    d.create_context()
    return [(m.src_system_name, m.dst_system_name)
            for m in detect_rate_mismatches(d, on_mismatch="collect")]


@pytest.mark.parametrize("source", sorted(SOURCES))
def test_a_source_read_by_a_discrete_block_is_not_reported(source):
    assert _crossings(source, through_an_integrator=False) == []


@pytest.mark.parametrize("source", sorted(SOURCES))
def test_a_state_computed_from_it_is_still_a_crossing(source):
    assert _crossings(source, through_an_integrator=True) == [("x", "disc")]
