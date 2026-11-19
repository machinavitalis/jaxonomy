# SPDX-License-Identifier: MIT

"""``allan_terms`` reads the white noise ``N``, bias instability ``B`` and rate
random walk ``K`` of IEEE Std 952-1997 (Annex C) back from an Allan deviation:
exactly from the model's own curve, and from a long record of the library's
``Sensor`` built with known figures."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

FLOOR = np.sqrt(2 * np.log(2) / np.pi)  # the Allan floor per unit of bias instability
DT, T_END = 0.1, 20000.0
SAMPLES = int(round(T_END / DT))
# deg/s/sqrt(Hz), deg/s, deg/s/sqrt(s): the white noise meets the floor at
# 1 s and the random walk meets it at 30 s
N, B, K = 0.01, 0.01 / FLOOR, 0.01 * np.sqrt(3 / 30)
# Cluster times from one sample to a tenth of the record (at least 9
# independent clusters each).
TAUS = np.geomspace(DT, T_END / 10, 40)


def model(tau, n, b, k):
    return np.sqrt(n**2 / tau + (FLOOR * b) ** 2 + k**2 * tau / 3)


@pytest.fixture(scope="module")
def record():
    """A gyro at rest, 10 Hz for 20 000 s: all three terms, and white noise alone."""
    builder = jaxonomy.DiagramBuilder()
    still = builder.add(lib.Constant(0.0, name="still"))
    sensors = [
        lib.Sensor(DT, noise_density=N, bias_instability=B, rate_random_walk=K, name="all"),
        lib.Sensor(DT, noise_density=N, name="white"),
    ]
    for s in sensors:
        builder.add(s)
        builder.connect(still.output_ports[0], s.input_ports[0])
    diagram = builder.build()
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, T_END), seed=4,
        recorded_signals={s.name: s.output_ports[0] for s in sensors},
        options=jaxonomy.SimulatorOptions(buffer_length=SAMPLES + 10, max_major_steps=2 * SAMPLES + 10),
    )
    return {k: np.asarray(v) for k, v in res.outputs.items()}


def test_allan_terms_reads_the_model_curve_back_exactly():
    tau = TAUS
    adev = model(tau, N, B, K)
    terms = lib.allan_terms(tau, adev, SAMPLES, DT)
    np.testing.assert_allclose([terms.N, terms.B, terms.K], [N, B, K], rtol=1e-9)
    np.testing.assert_allclose(terms.tau, tau, rtol=0.0)
    np.testing.assert_allclose(terms.fitted_adev, adev, rtol=1e-9)


def test_allan_terms_recovers_a_sensors_datasheet_figures(record):
    """N and K within 10 %, B within 15 %: the flat stretch is the shortest of
    the three, and the sensor's flicker model holds the floor only to 2 %."""
    tau, adev = lib.allan_deviation(record["all"], DT, TAUS)
    terms = lib.allan_terms(tau, adev, SAMPLES, DT)
    assert abs(terms.N / N - 1) <= 0.10, terms
    assert abs(terms.K / K - 1) <= 0.10, terms
    assert abs(terms.B / B - 1) <= 0.15, terms
    # the fitted curve follows the estimate within its scatter (9 clusters
    # at the longest cluster time: about 24 % one-sigma)
    assert np.all(np.abs(terms.fitted_adev / adev - 1) <= 0.5)


def test_allan_terms_of_white_noise_finds_no_floor_or_walk(record):
    """N within 10 %; B and K below 5 % of the combined record's figures."""
    tau, adev = lib.allan_deviation(record["white"], DT, TAUS)
    terms = lib.allan_terms(tau, adev, SAMPLES, DT)
    assert abs(terms.N / N - 1) <= 0.10, terms
    assert 0.0 <= terms.B <= 0.05 * B, terms
    assert 0.0 <= terms.K <= 0.05 * K, terms


def test_allan_terms_refuses_a_cluster_time_beyond_half_the_record():
    tau = np.array([1.0, 10.0, 0.6 * SAMPLES * DT])
    with pytest.raises(ValueError, match="cluster times must lie between dt"):
        lib.allan_terms(tau, model(tau, N, B, K), SAMPLES, DT)


def test_allan_terms_takes_one_channel():
    adev = np.stack([model(TAUS, N, B, K)] * 2, axis=1)
    with pytest.raises(ValueError, match="one channel"):
        lib.allan_terms(TAUS, adev, SAMPLES, DT)
