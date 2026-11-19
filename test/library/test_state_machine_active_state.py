# SPDX-License-Identifier: MIT
"""A chart sampled every ``dt`` gives its active state as an output.

The chart run on its guards has always had one (its mode output, declared
after the named outputs); the sampled chart keeps the active state's index in
its discrete state, and now declares it at the same place.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal


def _chart(**kwargs):
    """idle -> run when u >= 1, run -> idle when u < 1."""
    smb = jaxonomy.StateMachineBuilder()
    idle, run = smb.add_state("idle"), smb.add_state("run")
    smb.set_initial_state(idle)
    smb.add_transition(idle, run, "u >= 1", ["y = 1.0"])
    smb.add_transition(run, idle, "u < 1", ["y = 0.0"])
    return smb.build(name="chart", **kwargs)


def _active_state(chart):
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Pulse(2.0, 0.5, 1.0, name="u"))
    b.add(chart)
    b.connect(u.output_ports[0], chart.input_ports[0])
    diagram = b.build()
    # the active state is the output after the chart's named ones (y)
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 3.0),
        options=SimulatorOptions(max_major_step_length=0.05),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.05
        ),
        recorded_signals={
            "active": chart.output_ports[1],
            "y": chart.output_ports[0],
        },
    )
    return np.asarray(res.time), np.asarray(res.outputs["active"]), np.asarray(res.outputs["y"])


def test_sampled_chart_declares_its_active_state_as_an_output():
    """The output after the named ones is the active state's index: 0 in
    idle, 1 in run, switching on the samples where the pulse changed."""
    chart = _chart(time_mode="discrete", dt=0.05)
    assert len(chart.output_ports) == 2
    t, active, y = _active_state(chart)
    assert set(np.unique(active)) == {0, 1}
    # the index tells the same as the output the actions set
    np.testing.assert_array_equal(active, y.astype(active.dtype))
    # the guard-driven chart gives the same index at every sample but the
    # first, before the sampled chart's first update at t = dt
    agnostic = _chart()
    _, mode, _ = _active_state(agnostic)
    assert len(agnostic.output_ports) == 2
    assert active[0] == 0 and mode[0] == 1
    np.testing.assert_array_equal(active[1:], mode[1:])
