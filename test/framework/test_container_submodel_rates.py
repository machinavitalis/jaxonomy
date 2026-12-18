# SPDX-License-Identifier: MIT

"""A container whose submodel holds state at several rates, or updates at each
major step, is refused by naming the block and the reason, not with a bare
Python error."""

import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.library import EnabledSubsystem, TriggeredSubsystem

pytestmark = pytest.mark.minimal


def _chain(a, b):
    inner = jaxonomy.DiagramBuilder()
    x, y = inner.add(a), inner.add(b)
    inner.connect(x.output_ports[0], y.input_ports[0])
    inner.export_input(x.input_ports[0])
    inner.export_output(y.output_ports[0])
    return inner.build()


def test_two_rates_name_the_blocks():
    sub = _chain(
        library.UnitDelay(0.1, 0.0, name="fast"),
        library.UnitDelay(0.2, 0.0, name="slow"),
    )
    with pytest.raises(ValueError) as err:
        EnabledSubsystem(sub, n_inputs=1)
    msg = str(err.value)
    assert "more than one rate" in msg
    assert "'fast'" in msg and "'slow'" in msg  # each block, with its rate


def test_a_block_that_updates_at_major_steps_is_refused_by_name():
    sub = _chain(library.Memory(0.0, name="prev"), library.Gain(1.0, name="g"))
    with pytest.raises(ValueError, match=r"every major step.*'prev'"):
        EnabledSubsystem(sub, n_inputs=1)


def test_at_steps_blocks_are_refused_too():
    sub = _chain(
        library.UnitDelay(initial_state=0.0, at_steps=True, name="d"),
        library.Gain(1.0),
    )
    with pytest.raises(ValueError, match=r"every major step.*'d'"):
        EnabledSubsystem(sub, n_inputs=1)


def test_one_rate_still_builds():
    sub = _chain(library.UnitDelay(0.1, 0.0), library.UnitDelay(0.1, 0.0))
    EnabledSubsystem(sub, n_inputs=1)
