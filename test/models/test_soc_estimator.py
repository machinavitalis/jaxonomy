# SPDX-License-Identifier: MIT

"""A packaged state-of-charge estimator for the equivalent-circuit cell.

``soc_estimator`` wraps an extended Kalman filter around the cell's own model
(``jaxonomy.models.Battery``: state of charge and RC voltage, current in,
terminal voltage out), with its sensors' noise as parameters. From a charge
0.4 off it converges on the cell's own model and on a cell whose capacity
differs from the model's, within the bounds its docstring states.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import SimulatorOptions
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.models import Battery, soc_estimator

DT = 1.0
OCV = jnp.array([3.00, 3.45, 3.58, 3.65, 3.70, 3.76, 3.84, 3.93, 4.03, 4.12, 4.20])
TABLES = dict(
    soc_points=jnp.linspace(0.0, 1.0, 11), v0_points=OCV, Rs_points=jnp.full(11, 0.020),
    R1_points=jnp.full(11, 0.015), C1_points=jnp.full(11, 2000.0),
)
SIG_V, SIG_I = 0.005, 0.05  # V, A


def _run(true_capacity=3.0, true_rs=0.020, true_soc0=0.9, est_soc0=0.5, current_noise=0.0,
         horizon=3600.0):
    """A 3 Ah cell under 1 C pulses (50 % duty over 600 s), its terminal
    voltage measured with 5 mV of noise; the estimator holds the datasheet's
    3 Ah and starts at ``est_soc0``."""
    datasheet = Battery(Q=3.0, **TABLES)
    b = jaxonomy.DiagramBuilder()
    truth = b.add(Battery(soc_0=true_soc0, Q=true_capacity,
                          **dict(TABLES, Rs_points=jnp.full(11, true_rs)), name="cell"))
    load = b.add(lib.Pulse(3.0, 0.5, 600.0, name="load"))
    v_noise = b.add(lib.RandomNumber(DT, "normal", seed=7, name="v_noise"))
    v_gain = b.add(lib.Gain(SIG_V, name="v_gain"))
    v_meas = b.add(lib.Adder(2, name="v_meas"))
    i_noise = b.add(lib.RandomNumber(DT, "normal", seed=11, name="i_noise"))
    i_gain = b.add(lib.Gain(current_noise, name="i_gain"))
    i_meas = b.add(lib.Adder(2, name="i_meas"))
    est = b.add(soc_estimator(
        datasheet, DT, voltage_noise_std=SIG_V, current_noise_std=max(current_noise, 0.01),
        initial_soc=est_soc0, name="soc_est",
    ))
    b.connect(load.output_ports[0], truth.input_ports[0])
    b.connect(truth.output_ports[1], v_meas.input_ports[0])
    b.connect(v_noise.output_ports[0], v_gain.input_ports[0])
    b.connect(v_gain.output_ports[0], v_meas.input_ports[1])
    b.connect(load.output_ports[0], i_meas.input_ports[0])
    b.connect(i_noise.output_ports[0], i_gain.input_ports[0])
    b.connect(i_gain.output_ports[0], i_meas.input_ports[1])
    b.connect(i_meas.output_ports[0], est.input_ports[0])
    b.connect(v_meas.output_ports[0], est.input_ports[1])
    d = b.build(name="soc_loop")
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, horizon),
        recorded_signals={"soc": truth.output_ports[0], "hat": est.output_ports[0]},
        options=SimulatorOptions(max_major_step_length=DT),
    )
    t = np.asarray(res.time)
    err = np.asarray(res.outputs["hat"])[:, 0] - np.asarray(res.outputs["soc"])
    return t, err, np.asarray(res.outputs["soc"])


def _settled_from(t, err, bound):
    """The first time from which the error stays within ``bound``."""
    outside = np.flatnonzero(np.abs(err) > bound)
    return t[0] if outside.size == 0 else t[min(outside[-1] + 1, len(t) - 1)]


def test_it_converges_from_a_wrong_charge_on_the_cells_own_model():
    t, err, soc = _run()
    assert _settled_from(t, err, 0.03) <= 30.0  # within 3 % of charge by 30 s, and stays
    assert np.max(np.abs(err[t >= 300.0])) <= 0.002
    assert soc[-1] < 0.45  # over the discharge, not at a standstill


@pytest.mark.parametrize("capacity", [2.85, 3.15], ids=["5pct_less", "5pct_more"])
def test_it_converges_on_a_cell_whose_capacity_differs_from_the_model(capacity):
    t, err, _ = _run(true_capacity=capacity)
    assert _settled_from(t, err, 0.03) <= 30.0
    assert np.max(np.abs(err[t >= 300.0])) <= 0.01


def test_it_holds_its_bound_on_an_aged_cell_and_a_noisy_current_sensor():
    """10 % more capacity and a series resistance 10 % up, the current measured
    with 50 mA of noise."""
    t, err, _ = _run(true_capacity=3.3, true_rs=0.022, current_noise=SIG_I)
    assert _settled_from(t, err, 0.03) <= 30.0
    assert np.max(np.abs(err[t >= 300.0])) <= 0.02


def test_it_converges_from_above_and_from_below():
    for true0, est0 in ((0.8, 0.2), (0.6, 1.0)):
        t, err, _ = _run(true_soc0=true0, est_soc0=est0, horizon=1800.0)
        assert _settled_from(t, err, 0.03) <= 30.0


def test_the_estimator_is_a_filter_block_a_model_document_holds():
    est = soc_estimator(Battery(Q=3.0, **TABLES), DT, voltage_noise_std=SIG_V,
                        current_noise_std=0.01, initial_soc=0.5, name="soc_est")
    assert isinstance(est, lib.ExtendedKalmanFilter)
    b = jaxonomy.DiagramBuilder()
    b.add(est)
    b.export_input(est.input_ports[0], "current")
    b.export_input(est.input_ports[1], "vt")
    b.export_output(est.output_ports[0], "x_hat")
    doc = json.dumps(convert(b.build(name="root"))[0].to_dict())
    loaded = load_model_strict(json.loads(doc)).diagram
    assert json.dumps(convert(loaded)[0].to_dict()) == doc


@pytest.mark.parametrize("bad", [
    dict(voltage_noise_std=0.0), dict(current_noise_std=-1.0), dict(initial_soc=1.2),
    dict(capacity_std=-0.1), dict(initial_soc_std=0.0),
])
def test_it_refuses_a_noise_or_a_charge_that_means_nothing(bad):
    kwargs = dict(voltage_noise_std=SIG_V, current_noise_std=0.01, initial_soc=0.5)
    kwargs.update(bad)
    with pytest.raises(ValueError, match=next(iter(bad))):
        soc_estimator(Battery(Q=3.0, **TABLES), DT, **kwargs)
