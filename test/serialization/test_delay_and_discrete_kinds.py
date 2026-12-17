# SPDX-License-Identifier: MIT

"""N-step delays, the variable transport delay and the discrete state-space
system save to model JSON and run the same after loading (hand-computed)."""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal


def _reload(diagram):
    model, _ = convert(diagram)
    return load_model(json.loads(json.dumps(model.to_dict()))).diagram


def _build(make, sources):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(make())
    for i, src in enumerate(sources):
        s = b.add(src())
        b.connect(s.output_ports[0], blk.input_ports[i])
    return b.build(name="d")


def _y(diagram, tf, name="blk"):
    r = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, tf),
        recorded_signals={"y": diagram[name].output_ports[0]},
    )
    return np.asarray(r.time), np.asarray(r.outputs["y"])


def _at(t, y, times):
    return np.array([y[np.argmin(np.abs(t - x))] for x in times])


def test_shift_register_saves_with_its_options():
    make = lambda: library.ShiftRegister(
        2, initial_value=-1.0, dt=1.0, enable_reset=True, name="blk"
    )
    srcs = [
        lambda: library.Clock(),
        lambda: library.Step(start_value=0.0, end_value=1.0, step_time=3.5),
    ]
    d = _build(make, srcs)
    again = _reload(d)
    blk = again["blk"]
    assert type(blk) is library.ShiftRegister
    assert len(blk.input_ports) == 2
    for diagram in (d, again):
        t, y = _y(diagram, 6.0)
        # u(t)=t, two samples late, -1 before; the reset at 3.5 refills the
        # line at the sample at t=4 and shows from t=5.
        np.testing.assert_allclose(
            _at(t, y, [0, 1, 2, 3, 4, 5]), [-1, -1, 0, 1, 2, -1]
        )


def test_masked_delay_buffer_saves_with_initial_value_and_enable():
    make = lambda: library.MaskedDelayBuffer(
        4, initial_value=7.0, dt=1.0, enable_enable=True, name="blk"
    )
    srcs = [
        lambda: library.Clock(),
        lambda: library.Constant(2.0),
        lambda: library.Constant(1.0),
    ]
    d = _build(make, srcs)
    again = _reload(d)
    assert type(again["blk"]) is library.MaskedDelayBuffer
    assert again["blk"].static_parameters["max_steps"].get() == 4
    for diagram in (d, again):
        t, y = _y(diagram, 5.0)
        np.testing.assert_allclose(_at(t, y, [0, 1, 2, 3, 4, 5]), [7, 7, 0, 1, 2, 3])


def test_variable_transport_delay_saves_and_delays_a_ramp():
    make = lambda: library.VariableTransportDelay(
        0.05, 1.0, initial_output=-5.0, name="blk"
    )
    srcs = [lambda: library.Clock(), lambda: library.Constant(0.5)]
    d = _build(make, srcs)
    again = _reload(d)
    assert type(again["blk"]) is library.VariableTransportDelay
    for diagram in (d, again):
        t, y = _y(diagram, 2.0)
        np.testing.assert_allclose(_at(t, y, [1.0, 1.5, 2.0]), [0.5, 1.0, 1.5], atol=1e-6)
        assert y[0] == -5.0


def test_discrete_state_space_saves_and_steps():
    A, B = np.array([[0.5]]), np.array([[1.0]])
    C, D = np.array([[2.0]]), np.array([[0.0]])
    make = lambda: library.LTISystemDiscrete(
        A, B, C, D, dt=1.0, initialize_states=np.array([4.0]), name="blk"
    )
    d = _build(make, [lambda: library.Constant(1.0)])
    again = _reload(d)
    assert type(again["blk"]) is library.LTISystemDiscrete
    for diagram in (d, again):
        t, y = _y(diagram, 3.0)
        # x: 4, 3, 2.5, 2.25 ; y = 2 x
        np.testing.assert_allclose(_at(t, y, [0, 1, 2, 3]), [8.0, 6.0, 5.0, 4.5])
