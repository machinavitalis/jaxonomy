# SPDX-License-Identifier: MIT

"""Merge: flagged inputs to one output that holds when none ran."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _run(flags, values, initial=-5.0, tf=3.0, h=0.5):
    b = jaxonomy.DiagramBuilder()
    m = b.add(library.Merge(len(values), initial))
    for i, v in enumerate(values):
        c = b.add(library.Constant(v))
        b.connect(c.output_ports[0], m.input_ports[i])
    for i, f in enumerate(flags):
        b.connect(b.add(f).output_ports[0], m.input_ports[len(values) + i])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=SimulatorOptions(max_major_step_length=h),
        recorded_signals={"y": m.output_ports[0]},
    )
    t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
    return lambda s: y[np.argmin(np.abs(t - s))]


def test_holds_the_last_flagged_value():
    at = _run(
        [
            library.Step(start_value=1.0, end_value=0.0, step_time=1.0),
            library.Step(start_value=0.0, end_value=1.0, step_time=2.0),
        ],
        [10.0, 20.0],
    )
    assert [at(0.0), at(0.5), at(1.0), at(1.5), at(2.0), at(2.5)] == [
        10.0, 10.0, 10.0, 10.0, 20.0, 20.0,
    ]


def test_initial_output_until_something_runs():
    at = _run(
        [library.Step(start_value=0.0, end_value=1.0, step_time=1.0)], [7.0]
    )
    assert [at(0.0), at(0.5), at(1.0), at(2.0)] == [-5.0, -5.0, 7.0, 7.0]


def test_highest_index_wins_when_both_run():
    at = _run([library.Constant(1.0), library.Constant(1.0)], [1.0, 2.0])
    assert at(1.0) == 2.0


def test_vector_output():
    at = _run([library.Constant(1.0)], [np.array([1.0, 2.0])], initial=np.zeros(2))
    np.testing.assert_allclose(at(1.0), [1.0, 2.0])
