# SPDX-License-Identifier: MIT

"""
Test for autotuner with constraints in frequency domain. The autotuner tested
here is part of the jaxonomy/optimization suite.
"""

import importlib.util

import pytest
import numpy as np

if importlib.util.find_spec("control") is None:
    pytest.skip("python-control not installed", allow_module_level=True)
from jaxonomy.library import (
    TransferFunction,
)
from jaxonomy.optimization import AutoTuner
from jaxonomy.testing.markers import requires_jax


def get_plant():
    plant_tf_num = [1.0]
    plant_tf_den = [2.0, 6.0, 4.5, 1.0]
    plant = TransferFunction(plant_tf_num, plant_tf_den)
    return plant


@requires_jax()
@pytest.mark.parametrize(
    "Mt, Ms",
    [
        (100.0, 100.0),
        (1.2, 1.2),
    ],
)
def test_autotuner(Mt, Ms):
    plant = get_plant()
    params_0 = np.array([0.1, 0.1, 0.1])

    tuner = AutoTuner(
        plant,
        n=100,
        sim_time=10.0,
        metric="IAE",
        pid_gains_0=params_0,
        Ms=Ms,
        Mt=Mt,
        method="scipy-slsqp",  # choose scipy method test for all platforms
    )
    _, res = tuner.tune()
    assert res.success


# A small servo motor, speed per volt. With these bounds its best design
# crosses over near 150-270 rad/s, above 100 rad/s.
_SERVO_NUM, _SERVO_DEN = [0.1], [2e-5, 4.03e-3, 0.016]
_MS_45_DEG = 1.3066  # the sensitivity peak a 45 degree phase margin implies


def _servo_tuner(**kwargs):
    return AutoTuner(
        TransferFunction(_SERVO_NUM, _SERVO_DEN, name="plant"),
        n=100,
        sim_time=1.0,
        metric="IAE",
        pid_gains_0=[1.0, 5.0, 0.0],
        pid_gains_upper_bounds=[5.0, 50.0, 0.1],
        Ms=_MS_45_DEG,
        Mt=_MS_45_DEG,
        method="scipy-slsqp",
        **kwargs,
    )


def _servo_peaks(kp, ki, kd, n=100):
    """|S| and |T| peaks of the servo loop with the PID block (filter n)."""
    s = 1j * np.logspace(-2, 4, 20000)
    L = np.polyval(_SERVO_NUM, s) / np.polyval(_SERVO_DEN, s) * (
        kp + ki / s + kd * n * s / (s + n)
    )
    return np.max(np.abs(1.0 / (1.0 + L))), np.max(np.abs(L / (1.0 + L)))


@requires_jax()
def test_autotuner_peaks_hold_on_the_pid_block_it_designs():
    (kp, ki, kd), res = _servo_tuner().tune()
    ms, mt = _servo_peaks(kp, ki, kd)
    assert ms <= _MS_45_DEG + 1e-3, (ms, (kp, ki, kd))
    assert mt <= _MS_45_DEG + 1e-3, (mt, (kp, ki, kd))
    assert res.success
    assert abs(res.Ms_realized - ms) < 1e-3
    assert abs(res.Mt_realized - mt) < 1e-3


@requires_jax()
def test_autotuner_reports_missed_peaks_when_its_grid_stops_short():
    grid_short_of_crossover = 10.0 ** np.linspace(-2, 2, 1000)
    with pytest.warns(UserWarning, match="sensitivity peak"):
        (kp, ki, kd), res = _servo_tuner(omega_grid=grid_short_of_crossover).tune()
    ms, _ = _servo_peaks(kp, ki, kd)
    assert ms > _MS_45_DEG + 1e-3  # the design misses Ms ...
    assert not res.success  # ... and says so,
    assert abs(res.Ms_realized - ms) < 1e-3  # with the peak it reached
    assert "Ms" in res.message


@requires_jax()
def test_autotuner_success_means_the_peaks_do_not_exceed_the_request():
    plant = TransferFunction([0.1], [2e-5, 4.05e-3, 0.02], name="plant")
    ms = 1.30656
    tuner = AutoTuner(
        plant, n=100, sim_time=1.0, metric="IAE", pid_gains_0=[0.5, 5.0, 0.0],
        pid_gains_upper_bounds=[5.0, 50.0, 0.1], Ms=ms, Mt=ms, method="scipy-slsqp",
    )
    _, res = tuner.tune()
    if res.success:
        assert res.Ms_realized <= ms, res.Ms_realized
        assert res.Mt_realized <= ms, res.Mt_realized
    else:
        assert res.Ms_realized > ms or res.Mt_realized > ms

if __name__ == "__main__":
    test_autotuner(100.0, 100.0)
    test_autotuner(1.2, 1.2)
