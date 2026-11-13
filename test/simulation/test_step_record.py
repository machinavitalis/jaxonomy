# SPDX-License-Identifier: MIT

"""The record of a run's ODE steps that the early-stop report reads.

It is kept on the default path, so a run that succeeds must pay as little
for it as possible, and it must not break a solver option it does not use.
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import LeafSystem, SimulatorOptions
from jaxonomy.simulation import EarlyStopWarning

pytestmark = pytest.mark.minimal


class Decay(LeafSystem):
    def __init__(self):
        super().__init__(name="decay")
        self.declare_continuous_state(
            default_value=np.array(1.0), ode=lambda t, s, *u: -s.continuous_state
        )


def _simulate(system, t_span, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = jaxonomy.simulate(
            system, system.create_context(), t_span,
            options=SimulatorOptions(**options),
        )
    stops = [w for w in caught if issubclass(w.category, EarlyStopWarning)]
    return res, stops


def test_bdf_runs_with_a_minimum_step_size():
    res, stops = _simulate(
        Decay(), (0.0, 1.0), ode_solver_method="bdf", min_minor_step_size=1e-6
    )
    assert float(res.context.time) == 1.0
    assert not stops and res.early_stop is None
    np.testing.assert_allclose(res.context.continuous_state, np.exp(-1.0), rtol=1e-4)


def test_a_run_that_succeeds_is_not_diagnosed(monkeypatch):
    # The record shows no collapse and no forced step, so the report builds
    # no labels or right-hand side for the run.
    import jaxonomy.simulation.step_sizes as step_sizes

    diagnosed = []
    monkeypatch.setattr(
        step_sizes, "state_labels", lambda *a: diagnosed.append(a) or []
    )
    res, stops = _simulate(Decay(), (0.0, 10.0), ode_solver_method="dopri5")
    assert not stops and res.early_stop is None
    assert diagnosed == []
