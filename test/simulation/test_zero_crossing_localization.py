# SPDX-License-Identifier: MIT

"""A localized zero crossing always moves the run forward.

The float -> integer time conversion truncates, so a step that starts on an
instant ``k`` ticks after zero can be read as starting at ``k - 1``.  When a
crossing was just localized at ``k`` (its guard within rounding of zero there),
the next step's bracket then re-localizes it at ``k``, the step's own start: a
step of zero length, repeated until the major-step budget runs out.
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _chirp_into_saturation():
    """A chirp that drives a Saturate through its lower limit, into an integrator."""
    b = jaxonomy.DiagramBuilder()
    chirp = b.add(lib.Chirp(f0=0.2, f1=12.0, stop_time=120.0, name="chirp"))
    amp = b.add(lib.Gain(20.0, name="amp"))
    bias = b.add(lib.Constant(6.4, name="bias"))
    total = b.add(lib.Adder(2, operators="++", name="total"))
    sat = b.add(lib.Saturate(upper_limit=12.0, lower_limit=-12.0, name="sat"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(chirp.output_ports[0], amp.input_ports[0])
    b.connect(amp.output_ports[0], total.input_ports[0])
    b.connect(bias.output_ports[0], total.input_ports[1])
    b.connect(total.output_ports[0], sat.input_ports[0])
    b.connect(sat.output_ports[0], x.input_ports[0])
    return b.build(name="rig")


@pytest.mark.parametrize("enable_autodiff", [False, True])
def test_a_crossing_at_a_truncated_instant_does_not_stall_the_run(enable_autodiff):
    # The lower-limit crossing near t = 67.9258 s sits on such an instant: the
    # guard is ~1e-12 from zero there, and the instant does not survive the
    # integer round trip.  With autodiff the bisection runs its full count,
    # so it also probes the bracket's left end itself.
    d = _chirp_into_saturation()
    t0, tf = 67.9, 68.0
    options = SimulatorOptions(max_major_step_length=0.005, record_event_times=True)
    if enable_autodiff:
        options = SimulatorOptions(
            max_major_step_length=0.005, enable_autodiff=True, max_major_steps=200
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = jaxonomy.simulate(
            d, d.create_context().with_time(t0), (t0, tf), options=options
        )
    assert res.early_stop is None, res.early_stop
    assert float(res.context.time) == pytest.approx(tf)
    if not enable_autodiff:
        # One lower-limit crossing in the window, fired once or twice (a guard
        # within rounding of zero may read as crossed on both sides of a
        # tick), not thousands of times.
        llim = np.asarray(res.event_times[0])
        assert 1 <= llim.size <= 2
        assert np.all(np.abs(llim - 67.925794053116) < 1e-9)
