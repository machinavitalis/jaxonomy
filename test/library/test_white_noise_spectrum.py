# SPDX-License-Identifier: MIT

"""``WhiteNoise`` of noise power ``A`` and correlation time ``1 / fs`` has the
variance ``A`` and the one-sided power spectral density ``2 A / fs`` up to
``fs / 2``, nothing above, as its docstring states."""

import numpy as np
import pytest
import scipy.signal as sps

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions

pytestmark = pytest.mark.minimal


def test_white_noise_one_sided_density_is_two_a_over_fs():
    A, fs, t_end = 4.0, 100.0, 200.0
    record = 0.25 / fs  # four rows per noise sample, to see above fs / 2
    b = jaxonomy.DiagramBuilder()
    noise = b.add(lib.WhiteNoise(1.0 / fs, noise_power=A, seed=3, name="noise"))
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        recorded_signals={"w": noise.output_ports[0]},
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=record),
        options=jaxonomy.SimulatorOptions(buffer_length=int(t_end / record) + 10),
    )
    w = np.asarray(res.outputs["w"])
    f, psd = sps.welch(w, fs=1.0 / record, nperseg=1024)  # one-sided

    # 80 000 rows, 156 Welch segments: each band mean is within a few percent
    assert abs(np.var(w) / A - 1.0) < 0.05
    inside = (f >= 1.0) & (f <= 0.4 * fs)
    assert abs(np.mean(psd[inside]) / (2 * A / fs) - 1.0) < 0.05
    above = f >= 0.6 * fs
    assert np.mean(psd[above]) < 0.01 * (2 * A / fs)
