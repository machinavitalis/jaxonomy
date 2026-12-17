# SPDX-License-Identifier: MIT

"""Seeded normal and band-limited white noise sources: statistics and seeds."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def _samples(block, tf):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf), recorded_signals={"y": blk.output_ports[0]}
    )
    return np.asarray(r.outputs["y"])


def _normal(seed, mean=2.0, variance=9.0, sample_time=0.01):
    return library.RandomSource(
        sample_time, distribution="normal",
        params={"mean": mean, "std": np.sqrt(variance)}, seed=seed,
    )


def test_normal_source_mean_and_variance():
    y = _samples(_normal(seed=7), 100.0)  # about 10^4 samples
    n = len(y)
    # Standard errors: sigma / sqrt(n) for the mean, sigma^2 sqrt(2 / n) for
    # the variance; four of them is a safe band for a fixed seed.
    assert abs(y.mean() - 2.0) < 4 * 3.0 / np.sqrt(n)
    assert abs(y.var() - 9.0) < 4 * 9.0 * np.sqrt(2.0 / n)


def test_normal_source_is_reproducible_from_its_seed():
    a = _samples(_normal(seed=3), 5.0)
    b = _samples(_normal(seed=3), 5.0)
    c = _samples(_normal(seed=4), 5.0)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_white_noise_power_and_seed():
    def noise(seed):
        return library.WhiteNoise(0.1, noise_power=4.0, seed=seed)

    y = _samples(noise(5), 1000.0)  # one sample per 0.1 s: about 10^4
    n = len(y)
    assert abs(y.mean()) < 4 * 2.0 / np.sqrt(n)
    assert abs(y.var() - 4.0) < 4 * 4.0 * np.sqrt(2.0 / n)
    np.testing.assert_array_equal(y[:50], _samples(noise(5), 5.0)[:50])
    assert not np.allclose(y[:50], _samples(noise(6), 5.0)[:50])
