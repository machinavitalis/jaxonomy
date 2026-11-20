# SPDX-License-Identifier: MIT

"""A scenario run at several tolerances and compared, in one call.

``tolerance_convergence`` runs a model at stepped tolerances (loose to tight,
by default the options' own and a decade either side), records the signals
on one fixed grid, and gives each signal's largest change between successive
levels as a fraction of its range in the tighter run: what a convergence
check computes by hand.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, tolerance_convergence

pytestmark = pytest.mark.minimal


def _robertson():
    def rhs(t, x):
        import jax.numpy as jnp
        y1, y2, y3 = x
        return jnp.array([
            -0.04 * y1 + 1e4 * y2 * y3,
            0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2 * y2,
            3e7 * y2 * y2,
        ])

    class Robertson(jaxonomy.LeafSystem):
        def __init__(self):
            super().__init__(name="rob")
            self.declare_continuous_state(
                default_value=np.array([1.0, 0.0, 0.0]),
                ode=lambda t, s, **p: rhs(t, s.continuous_state),
            )
            self.declare_continuous_state_output(name="y")

    return Robertson()


def test_a_converged_run_reports_its_changes_by_signal_and_level():
    system = _robertson()
    opts = SimulatorOptions(ode_solver_method="bdf", rtol=1e-6, atol=1e-10, max_major_steps=4000)
    study = tolerance_convergence(
        system, system.create_context(), (0.0, 100.0),
        recorded_signals={"y": system.output_ports[0]}, options=opts,
    )
    np.testing.assert_allclose(study.tolerances, [(1e-5, 1e-9), (1e-6, 1e-10), (1e-7, 1e-11)], rtol=1e-12)
    assert len(study.time) == 101 and study.time[-1] == pytest.approx(100.0)
    change = study.changes["y"]
    assert change.shape == (2, 3)  # two tightenings, three species
    # The same as by hand: |a - b| over the grid, over b's range.
    a, b = (np.asarray(study.outputs[k]["y"]) for k in (1, 2))
    np.testing.assert_allclose(change[1], np.abs(a - b).max(axis=0) / np.ptp(b, axis=0))
    assert study.converged(0.01)
    signal, element, fraction = study.worst
    assert signal == "y" and fraction == change[1].max() and element == int(np.argmax(change[1]))


def test_a_run_that_has_not_converged_says_where():
    # Dopri5 at a loose tolerance on a fast oscillator moves by its range.
    b = jaxonomy.DiagramBuilder()
    sine = b.add(lib.Sine(frequency=50.0, name="u"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(sine.output_ports[0], x.input_ports[0])
    d = b.build()
    study = tolerance_convergence(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"x": x.output_ports[0]},
        tolerances=[(1e-1, 1e-1), (1e-8, 1e-10)],
        options=SimulatorOptions(ode_solver_method="dopri5"),
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01),
    )
    assert study.changes["x"].shape == (1,)
    assert not study.converged(1e-3)
    assert study.worst[0] == "x"


def test_tolerances_must_tighten():
    system = _robertson()
    with pytest.raises(ValueError, match="loose to tight"):
        tolerance_convergence(
            system, system.create_context(), (0.0, 1.0),
            recorded_signals={"y": system.output_ports[0]},
            tolerances=[(1e-7, 1e-11), (1e-5, 1e-9)],
        )
