# SPDX-License-Identifier: MIT

"""A per-signal recording is never cut without a word.

With ``per_signal_timestamps_mode="ticks"`` each signal is written to a ring
of its own. A signal recorded once per tick gets a ring for every tick of
the run, whatever ``buffer_length``; a signal recorded at every solver step
whose rows outnumber its ring keeps its first rows, and ``simulate`` names
it, the rows it kept and the time of the last one in a
``RecordingCutWarning``.
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import RecordingCutWarning

pytestmark = pytest.mark.minimal


def _held_ramp():
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    x = b.add(lib.Integrator(0.0, name="x"))
    held = b.add(lib.ZeroOrderHold(0.01, name="held"))
    b.connect(one.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], held.input_ports[0])
    return b.build(), x, held


def _options(buffer_length=1000):
    return jaxonomy.SimulatorOptions(
        per_signal_timestamps=True,
        per_signal_timestamps_mode="ticks",
        buffer_length=buffer_length,
    )


def test_a_signal_recorded_once_per_tick_keeps_every_tick():
    d, _, held = _held_ramp()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RecordingCutWarning)
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 30.0), options=_options(),
            recorded_signals={"held": held.output_ports[0]},
        )
    t = np.asarray(res.time_for("held"))
    assert len(t) == 3001
    np.testing.assert_allclose(t, np.arange(3001) * 0.01, atol=1e-9)
    # The value held at each tick is the ramp sampled there.
    np.testing.assert_allclose(np.asarray(res.outputs["held"]), t, atol=1e-6)


def test_a_signal_cut_at_its_buffer_is_named_with_where():
    d, x, held = _held_ramp()
    with pytest.warns(RecordingCutWarning) as caught:
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 30.0), options=_options(),
            recorded_signals={"x": x.output_ports[0], "held": held.output_ports[0]},
        )
    message = str(caught[0].message)
    t_x = np.asarray(res.time_for("x"))
    assert len(t_x) == 1000
    assert "'x' kept 1000 of" in message
    assert f"up to t = {t_x[-1]:g}" in message
    assert "'held'" not in message
    # The rows kept are the signal's first ones, from t0.
    assert t_x[0] == 0.0
    assert np.all(np.diff(t_x) > 0)
    assert float(np.asarray(res.time_for("held"))[-1]) == pytest.approx(30.0)


def test_nothing_is_said_when_every_signal_fits():
    d, x, held = _held_ramp()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RecordingCutWarning)
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 1.0), options=_options(buffer_length=5000),
            recorded_signals={"x": x.output_ports[0], "held": held.output_ports[0]},
        )
    assert float(np.asarray(res.time_for("x"))[-1]) == pytest.approx(1.0)
