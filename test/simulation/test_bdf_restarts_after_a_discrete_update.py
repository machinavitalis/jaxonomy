# SPDX-License-Identifier: MIT

"""BDF starts its history again after a discrete update that moves the
right-hand side.

An ``Integrator`` of a ``ZeroOrderHold(0.1)`` of a unit ramp integrates a
staircase: ``y(1) = 0.1 * (0 + 0.1 + ... + 0.9) = 0.45``, and the right-hand
side is constant between samples. Its backward differences carry the
derivative from before a sample, so a BDF step after one predicted the old
derivative; its error control met the tolerance only by shrinking the steps,
and ended 7.9e-7 off against a tolerance of 4.6e-7, in 162 rows. Restarted
at first order with the new derivative, as at an event, it is exact.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal


def _held_ramp_integral():
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(lib.Ramp(start_time=0.0, name="ramp"))
    hold = b.add(lib.ZeroOrderHold(0.1, name="hold"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(ramp.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], y.input_ports[0])
    return b.build(), y


def _staircase_integral(t):
    k = np.floor(t / 0.1 + 1e-9)
    return 0.01 * k * (k - 1) / 2 + 0.1 * k * (t - 0.1 * k)


@pytest.mark.parametrize("method", ["bdf", "dopri5"])
def test_an_integral_of_a_held_signal_is_within_tolerance(method):
    d, y = _held_ramp_integral()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0),
        options=jaxonomy.SimulatorOptions(ode_solver_method=method),
        recorded_signals={"y": y.output_ports[0]},
    )
    t, yy = np.asarray(res.time), np.asarray(res.outputs["y"])
    rtol, atol = 1e-6, 1e-8
    assert abs(yy[-1] - 0.45) <= rtol * 0.45 + atol, yy[-1] - 0.45
    np.testing.assert_allclose(yy, _staircase_integral(t), rtol=rtol, atol=atol)
