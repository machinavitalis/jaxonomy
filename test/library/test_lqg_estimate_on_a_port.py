# SPDX-License-Identifier: MIT

"""An LQG controller's state estimate on a port of its own.

``LinearQuadraticGaussian(..., state_output=True)`` declares a second output,
``x_hat``, carrying the observer's estimate, so it can be recorded beside the
plant's state; the control it outputs is ``-K @ x_hat`` at every instant.
Without the option the block has the one output ``u``, as before.
"""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytest.importorskip("control")

pytestmark = pytest.mark.minimal

A = np.array([[0.0, 1.0], [-2.0, -0.5]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
D = np.zeros((1, 1))


def _lqg(**kwargs):
    return lib.LinearQuadraticGaussian(
        A, B, C, D, Qn=0.1 * np.eye(1), Rn=0.01 * np.eye(1), Qc=np.eye(2),
        Rc=np.eye(1), G=B, name="lqg", **kwargs,
    )


def _loop(**kwargs):
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.LTISystem(A, B, np.eye(2), np.zeros((2, 1)),
                                initialize_states=np.array([1.0, 0.0]), name="plant"))
    measure = b.add(lib.Slice("0:1", name="measure"))
    lqg = b.add(_lqg(**kwargs))
    b.connect(plant.output_ports[0], measure.input_ports[0])
    b.connect(measure.output_ports[0], lqg.input_ports[0])
    b.connect(lqg.output_ports[0], plant.input_ports[0])
    return b.build(name="root")


def test_the_block_has_one_output_by_default():
    assert [p.name for p in _lqg().output_ports] == ["u"]


def test_the_estimate_is_on_a_port_and_tracks_the_plant():
    d = _loop(state_output=True)
    lqg = d["lqg"]
    assert [p.name for p in lqg.output_ports] == ["u", "x_hat"]
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 20.0),
        options=SimulatorOptions(rtol=1e-9, atol=1e-12),
        recorded_signals={
            "x": d["plant"].output_ports[0],
            "x_hat": lqg.get_output_port("x_hat"),
            "u": lqg.output_ports[0],
        },
    )
    t = np.asarray(res.time)
    x, x_hat, u = (np.asarray(res.outputs[k]) for k in ("x", "x_hat", "u"))
    assert x_hat.shape == x.shape
    np.testing.assert_allclose(x_hat[0], [0.0, 0.0])
    np.testing.assert_allclose(u, -(x_hat @ lqg.K.T), rtol=0, atol=1e-12)
    # The estimate starts 1.0 off and the error decays at the observer's rate.
    error = np.max(np.abs(x_hat - x), axis=1)
    assert error[0] == pytest.approx(1.0)
    rate = float(np.max(lqg.observer_poles.real))
    assert np.all(error[t >= 2.0] <= 3.0 * np.exp(rate * t[t >= 2.0]))
    assert error[-1] < 1e-7
    np.testing.assert_allclose(
        np.asarray(res.context[lqg.system_id].continuous_state), x_hat[-1],
        rtol=0, atol=1e-12)


def test_the_estimate_port_round_trips_through_a_model_document():
    from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    d = _loop(state_output=True)
    first = json.dumps(convert(d)[0].to_dict())
    reloaded = load_model_strict(json.loads(first)).diagram
    assert [p.name for p in reloaded["lqg"].output_ports] == ["u", "x_hat"]
    assert json.dumps(convert(reloaded)[0].to_dict()) == first
