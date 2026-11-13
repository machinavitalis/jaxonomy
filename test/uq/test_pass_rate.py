# SPDX-License-Identifier: MIT

"""A Monte Carlo batch scored against a requirement: the pass rate, its exact
(Clopper-Pearson) bound, and the failing members, each replayable alone."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import step_metrics
from jaxonomy.library import trajectory_metrics as tm
from jaxonomy.simulation import (
    ResultsMode,
    ResultsOptions,
    SimulatorOptions,
    member_seed,
    simulate_batch,
)
from jaxonomy.testing.markers import skip_if_not_jax
from jaxonomy.uq import Requirement, Uniform, clopper_pearson, pass_rate, sample_parameters

skip_if_not_jax()

GRID = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.05)
OPTIONS = SimulatorOptions(math_backend="jax", max_major_steps=100, record_provenance=True)
N = 500
SEED = 11
FAIL_ABOVE = 0.97  # members with p above this miss the requirement: a 3 % region


def _ramp():
    """y = (1 + p) * t: the peak over one second is 1 + p."""
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    k = b.add(lib.Gain(1.0, name="k"))
    y = b.add(lib.Integrator(0.0, name="y"))
    b.connect(one.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], y.input_ports[0])
    return b.build(name="ramp")


def _batch():
    d = _ramp()
    p = sample_parameters({"p": Uniform(0.0, 1.0)}, N, jax.random.PRNGKey(3))["p"]
    batch = simulate_batch(
        d, (0.0, 1.0), {"k.gain": 1.0 + p}, OPTIONS,
        {"y": d["y"].output_ports[0]}, results_options=GRID, seed=SEED,
    )
    return d, np.asarray(p), batch


REQ = Requirement("peak", "peak", 1.0 + FAIL_ABOVE, signal="y")


def test_pass_rate_and_bound_match_the_exact_binomial_interval():
    _, p, batch = _batch()
    rate = pass_rate(batch, REQ, confidence=0.95)

    k = int(np.sum(p <= FAIL_ABOVE))  # the known region
    assert rate.n == N and rate.passed == k and 0 < N - k < N
    assert rate.rate == k / N
    exact = scipy.stats.binomtest(k, N).proportion_ci(confidence_level=0.95, method="exact")
    assert abs(rate.interval[0] - exact.low) <= 1e-9
    assert abs(rate.interval[1] - exact.high) <= 1e-9
    one_sided = scipy.stats.binomtest(k, N, alternative="greater").proportion_ci(
        confidence_level=0.95, method="exact"
    )
    assert abs(rate.lower - one_sided.low) <= 1e-9
    assert rate.lower <= rate.rate <= rate.upper
    np.testing.assert_array_equal(rate.mask, p <= FAIL_ABOVE)


def test_every_failing_member_replays_to_its_failing_value():
    _, p, batch = _batch()
    rate = pass_rate(batch, [REQ])
    assert len(rate.failures) == N - rate.passed
    for member in rate.failures:
        i = member.index
        assert p[i] > FAIL_ABOVE
        assert member.seed == member_seed(SEED, i)
        assert member.parameters["k.gain"] == batch.parameters["k.gain"][i]
        alone = member.replay()
        value = float(REQ.value(alone))
        assert value == member.values["peak"]
        assert REQ.margin(value) < 0
        assert alone.provenance.config_hash == member.manifest.config_hash


def test_pass_rate_takes_a_predicate():
    _, p, batch = _batch()
    rate = pass_rate(batch, lambda run: float(np.max(run.outputs["y"])) <= 1.0 + FAIL_ABOVE)
    assert rate.passed == int(np.sum(p <= FAIL_ABOVE))
    assert {m.index for m in rate.failures} == set(np.flatnonzero(p > FAIL_ABOVE).tolist())


@pytest.mark.parametrize("k", [0, 1, 250, 499, 500])
def test_clopper_pearson_edges(k):
    lower, upper, (lo, hi) = clopper_pearson(k, 500, 0.9)
    assert 0.0 <= lo <= lower <= k / 500 <= upper <= hi <= 1.0
    assert (lower == 0.0) == (k == 0) and (upper == 1.0) == (k == 500)


def test_named_metrics_agree_with_step_metrics():
    """The differentiable metrics a requirement names follow step_metrics."""
    t = np.linspace(0.0, 6.0, 601)
    wn, zeta = 3.0, 0.3
    wd = wn * np.sqrt(1 - zeta**2)
    y = 2.0 * (1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta / np.sqrt(1 - zeta**2) * np.sin(wd * t)))
    ref = step_metrics(t, y, final_value=2.0)
    assert float(tm.overshoot(t, y, 2.0)) == pytest.approx(ref.overshoot, rel=1e-12)
    assert float(tm.settling_time(t, y, 2.0)) == pytest.approx(ref.settling_time, rel=1e-12)
    assert float(tm.settling_time(t, y, 2.0, band=0.05)) == pytest.approx(
        step_metrics(t, y, final_value=2.0, settling_band=0.05).settling_time, rel=1e-12
    )
    # Gradients go through them.
    g = jax.grad(lambda a: tm.settling_time(t, a * jnp.asarray(y), 2.0))(1.0)
    assert np.isfinite(float(g))
