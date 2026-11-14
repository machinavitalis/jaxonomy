# SPDX-License-Identifier: MIT

"""``AutoTuner`` reports failure whenever the realised peak exceeds the
request: the peaks it verifies are those ``loop_margins`` finds on the loop
with the PID block it designs, also on a lightly damped loop whose peak is
narrow."""

import warnings

import numpy as np
import pytest

from jaxonomy import library as lib
from jaxonomy.optimization import AutoTuner

pytestmark = pytest.mark.minimal


def _resonant_plant():
    """A first-order lag times a lightly damped pole-zero pair (61.7 rad/s,
    damping 1e-3): the loop's peaks are a few hundredths of a percent wide."""
    wp, zeta, wz = 61.7, 1e-3, 61.7 * 1.03
    num = np.polymul([1.0, 2 * zeta * wz, wz**2], [wp**2 / wz**2])
    den = np.polymul([1.0, 1.0], [1.0, 2 * zeta * wp, wp**2])
    return lib.TransferFunction(list(num), list(den), name="plant")


def _loop(tuner, gains):
    """L = P C with the library's PID block, from the blocks' own matrices."""
    import control

    pid = lib.PID(*[float(g) for g in gains], float(tuner.n), name="pid")
    plant = control.ss(*[np.asarray(m, dtype=float) for m in (tuner.A, tuner.B, tuner.C, tuner.D)])
    ctrl = control.ss(*[np.atleast_2d(np.asarray(m, dtype=float)) for m in (pid.A, pid.B, pid.C, pid.D)])
    L = control.ss(plant * ctrl)
    return lib.LinearizedSystem(L.A, L.B, L.C, L.D, {})


def _dense_peaks(loop):
    w = np.unique(np.concatenate([np.logspace(-3, 5, 40001), np.abs(np.linalg.eigvals(loop.A))]))
    L = np.asarray(lib.frequency_response(loop, w).response)[:, 0, 0]
    return float(np.max(np.abs(1 / (1 + L)))), float(np.max(np.abs(L / (1 + L))))


@pytest.mark.parametrize("ms", [1.3, 1.6, 2.5])
def test_autotuner_success_means_the_loop_meets_its_peaks(ms):
    pytest.importorskip("control")
    tuner = AutoTuner(
        _resonant_plant(), n=100, sim_time=2.0, pid_gains_0=[2.0, 3.0, 0.0],
        pid_gains_upper_bounds=[10.0, 30.0, 0.05], Ms=ms, Mt=ms,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gains, res = tuner.tune()
    loop = _loop(tuner, gains)
    margins = lib.loop_margins(loop)
    if margins.closed_loop_stable:
        # The realised peaks are loop_margins' on the PID block's loop, which
        # a dense independent sweep of the same loop does not beat.
        assert res.Ms_realized == pytest.approx(margins.sensitivity_peak, rel=1e-9)
        assert res.Mt_realized == pytest.approx(margins.complementary_sensitivity_peak, rel=1e-9)
        dense_ms, dense_mt = _dense_peaks(loop)
        assert dense_ms <= res.Ms_realized * (1 + 1e-6)
        assert dense_mt <= res.Mt_realized * (1 + 1e-6)
    met = (
        bool(margins.closed_loop_stable)
        and margins.sensitivity_peak <= ms
        and margins.complementary_sensitivity_peak <= ms
    )
    assert not res.success or met  # success only when the loop meets both peaks


def test_autotuner_fails_a_design_whose_narrow_peak_exceeds_the_request():
    """Bounded to kp <= 2, ki <= 3, kd ~ 0 on the resonant plant, the design
    has a sensitivity peak of about 14.3 at the lightly damped pair, a few
    hundredths of a percent wide; asked for 14.2, the tuner must not report
    success."""
    pytest.importorskip("control")
    tuner = AutoTuner(
        _resonant_plant(), n=100, sim_time=2.0, pid_gains_0=[2.0, 3.0, 0.0],
        pid_gains_upper_bounds=[2.0, 3.0, 1e-9], Ms=14.2, Mt=100.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gains, res = tuner.tune()
    margins = lib.loop_margins(_loop(tuner, gains))
    if margins.sensitivity_peak > 14.2:
        assert not res.success
        assert res.Ms_realized == pytest.approx(margins.sensitivity_peak, rel=1e-9)
    else:  # the optimizer found a design under the request: then it says so
        assert res.success
