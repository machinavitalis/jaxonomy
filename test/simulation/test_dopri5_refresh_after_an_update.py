# SPDX-License-Identifier: MIT

"""Dopri5 takes its first stage again after the update it starts from only.

Dopri5's first stage is the last stage of the step before. A discrete update
can change the right-hand side (a held input, a source's level), so a major
step that starts right after one takes it again, at its own start. A major
step that starts with no update just handled (here, at the major step's
length limit) keeps it: taking it there costs a right-hand-side evaluation
and changes the answer only by rounding.

The step before reads the right-hand side just short of its end (its left
limit, where a timed event may change it), so the only evaluation exactly at
a major step's start is that first stage taken again.
"""

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


class _TimedDecay(LeafSystem):
    """``x' = -x``, recording the time of each evaluation of its right-hand
    side."""

    def __init__(self, times, **kwargs):
        super().__init__(**kwargs)
        self._times = times
        self.declare_continuous_state(shape=(), ode=self._ode, default_value=1.0)
        self.declare_continuous_state_output()

    def _ode(self, time, state, **_params):
        jax.debug.callback(self._times.append, time)
        return -state.continuous_state


def _run():
    times = []
    b = jaxonomy.DiagramBuilder()
    plant = b.add(_TimedDecay(times, name="plant"))
    # An update every 0.1 s that reads the plant only.
    hold = b.add(lib.ZeroOrderHold(dt=0.1, name="hold"))
    b.connect(plant.output_ports[0], hold.input_ports[0])
    diagram = b.build()
    # Major steps of at most 0.05 s: every other one starts with no update.
    opts = SimulatorOptions(ode_solver_method="dopri5", max_major_step_length=0.05)
    res = jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0), options=opts)
    jax.effects_barrier()
    x = float(np.asarray(res.context[plant.system_id].continuous_state))
    return np.asarray([float(t) for t in times]), x


def _at(times, t):
    return int(np.sum(np.abs(times - t) < 5e-13))


def test_a_major_step_with_no_update_keeps_dopri5s_first_stage():
    times, x = _run()
    assert abs(x - np.exp(-1.0)) < 1e-6
    no_update = [0.05 + 0.1 * k for k in range(10)]
    update = [0.1 * k for k in range(1, 10)]
    assert [_at(times, t) for t in no_update] == [0] * 10
    # After each update the first stage is still taken again.
    assert all(_at(times, t) >= 1 for t in update)
