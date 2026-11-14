# SPDX-License-Identifier: MIT

"""An ``EnabledSubsystem`` whose submodel diagram holds discrete state.

The block holds the submodel blocks' discrete state and held outputs and
runs their periodic updates at their own rate while enabled; ``state_mode``
says what happens while it is disabled, as for continuous state.
"""

from __future__ import annotations

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework import EnabledSubsystem
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

pytestmark = pytest.mark.minimal

DT = 0.1


def _counter():
    """A submodel with no input whose output counts its samples."""
    b = jaxonomy.DiagramBuilder()
    count = b.add(library.UnitDelay(DT, initial_state=0.0, name="count"))
    one = b.add(library.Constant(1.0, name="one"))
    add = b.add(library.Adder(2, name="add"))
    b.connect(count.output_ports[0], add.input_ports[0])
    b.connect(one.output_ports[0], add.input_ports[1])
    b.connect(add.output_ports[0], count.input_ports[0])
    b.export_output(count.output_ports[0], name="n")
    return b.build(name="counter")


def _sampler(kind):
    """A submodel that samples its input every ``DT``."""
    b = jaxonomy.DiagramBuilder()
    if kind == "unit_delay":
        blk = b.add(library.UnitDelay(DT, initial_state=0.0, name="blk"))
    else:
        blk = b.add(library.ZeroOrderHold(DT, name="blk"))
    gain = b.add(library.Gain(2.0, name="gain"))
    b.connect(blk.output_ports[0], gain.input_ports[0])
    b.export_input(blk.input_ports[0], name="u")
    b.export_output(gain.output_ports[0], name="y")
    return b.build(name="sampler")


def _run(block, t_end, enable=None, u=None):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    if enable is None:
        enable = library.Constant(1.0, name="enable")
    en = b.add(enable)
    b.connect(en.output_ports[0], blk.input_ports[0])
    if u is not None:
        src = b.add(u)
        b.connect(src.output_ports[0], blk.input_ports[1])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.time), np.asarray(r.outputs["y"])


@pytest.mark.parametrize("kind", ["unit_delay", "zero_order_hold"])
def test_always_enabled_matches_the_submodel_run_alone(kind):
    t, y = _run(
        EnabledSubsystem(_sampler(kind), n_inputs=1, name="blk"),
        1.0,
        u=library.Sine(frequency=3.0, name="u"),
    )
    b = jaxonomy.DiagramBuilder()
    sub = b.add(_sampler(kind))
    u = b.add(library.Sine(frequency=3.0, name="u"))
    b.connect(u.output_ports[0], sub.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"y": sub.output_ports[0]}
    )
    alone = np.interp(t, np.asarray(r.time), np.asarray(r.outputs["y"]))
    # Compared between samples, away from the instants the held value jumps.
    between = np.abs((t / DT) - np.round(t / DT)) > 1e-3
    np.testing.assert_allclose(y[between], alone[between], atol=1e-12)
    assert np.unique(np.round(y, 9)).size > 5  # it does sample a varying input


# Enabled on [0, 0.4275) and [0.95, 1.3775), edges off the sample instants.
# The counter's state counts its updates (at 0.1, 0.2, ...) and its output
# is sampled at 0, 0.1, ... before the update of that instant, so at 1.35
# it reads the updates up to 1.2: twelve run alone; four (0.1 .. 0.4) and
# three (1.0 .. 1.2) while enabled; three after the reset at 0.95.
_ENABLE = dict(amplitude=1.0, pulse_width=0.45, period=0.95, name="enable")


@pytest.mark.parametrize(
    "state_mode, count",
    [("hold", 7.0), ("free", 12.0), ("reset", 3.0)],
)
def test_state_mode_holds_frees_or_resets_the_discrete_state(state_mode, count):
    block = EnabledSubsystem(_counter(), n_inputs=0, state_mode=state_mode, name="blk")
    t, y = _run(block, 1.35, enable=library.Pulse(**_ENABLE))
    assert y[-1] == pytest.approx(count)
    if state_mode == "free":
        b = jaxonomy.DiagramBuilder()
        alone = b.add(_counter())
        d = b.build()
        r = jaxonomy.simulate(
            d, d.create_context(), (0.0, 1.35),
            recorded_signals={"y": alone.output_ports[0]},
        )
        assert float(np.asarray(r.outputs["y"])[-1]) == count


def test_hold_output_mode_with_a_discrete_submodel():
    block = EnabledSubsystem(
        _counter(), n_inputs=0, mode="hold", hold_period=DT, name="blk"
    )
    t, y = _run(block, 0.8, enable=library.Pulse(**_ENABLE))
    # Disabled from 0.4275: the output holds its last sample, at 0.4.
    assert y[-1] == pytest.approx(3.0)
    assert y[np.searchsorted(t, 0.4 + 1e-9)] == pytest.approx(3.0)


def test_a_submodel_at_two_rates_is_refused():
    b = jaxonomy.DiagramBuilder()
    fast = b.add(library.UnitDelay(DT, initial_state=0.0, name="fast"))
    slow = b.add(library.UnitDelay(2 * DT, initial_state=0.0, name="slow"))
    b.connect(fast.output_ports[0], slow.input_ports[0])
    b.export_input(fast.input_ports[0], name="u")
    b.export_output(slow.output_ports[0], name="y")
    sub = b.build(name="sub")
    with pytest.raises(ValueError, match="more than one rate"):
        EnabledSubsystem(sub, n_inputs=1, name="blk")


def test_a_submodel_with_zero_crossings_is_still_refused():
    b = jaxonomy.DiagramBuilder()
    relay = b.add(
        library.Relay(
            on_threshold=0.5, off_threshold=-0.5, on_value=1.0, off_value=0.0,
            initial_state=0.0, name="relay",
        )
    )
    b.export_input(relay.input_ports[0], name="u")
    b.export_output(relay.output_ports[0], name="y")
    sub = b.build(name="sub")
    with pytest.raises(ValueError, match="'relay'.*zero-crossing events"):
        EnabledSubsystem(sub, n_inputs=1, name="blk")


def test_a_discrete_submodel_round_trips_through_the_model_format():
    from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    b = jaxonomy.DiagramBuilder()
    blk = b.add(EnabledSubsystem(_counter(), n_inputs=0, name="blk"))
    en = b.add(library.Pulse(**_ENABLE))
    b.connect(en.output_ports[0], blk.input_ports[0])
    model, _ = convert(b.build(name="root"))
    loaded = load_model_strict(model.to_dict()).diagram
    r = jaxonomy.simulate(
        loaded, loaded.create_context(), (0.0, 1.35),
        recorded_signals={"y": loaded["blk"].output_ports[0]},
    )
    assert float(np.asarray(r.outputs["y"])[-1]) == 7.0
