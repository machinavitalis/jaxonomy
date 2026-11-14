# SPDX-License-Identifier: MIT

"""``campaign``: sample a box, score every member, map pass and fail, and
bracket the boundary between them by bisection."""

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.uq import BoundaryPoint, CampaignResult, Requirement, campaign

pytestmark = pytest.mark.minimal

# A position-hold loop, m x'' = b v_gust - kp x - kd x', under a discrete
# gust: wn = 2 rad/s, zeta = 0.3. A gust of amplitude A deflects it A b / kp
# once it is fully in (a slow gust), and up to (1 + overshoot) times that
# when it rises in a fraction of the loop's period (a short gust).
KP, KD, B = 4.0, 1.2, 1.0
FENCE = 1.0  # m
OVERSHOOT = np.exp(-np.pi * 0.3 / np.sqrt(1 - 0.3**2))
BOX = {"gust.amplitude": (1.0, 6.0), "gust.length": (5.0, 200.0)}  # m/s, m
TOL = 0.01  # bracket width, in units of the box (each axis scaled to [0, 1])


def _hold_loop():
    b = jaxonomy.DiagramBuilder()
    gust = b.add(lib.DiscreteGust(amplitude=3.0, length=50.0, airspeed=50.0,
                                  start_time=0.5, name="gust"))
    push = b.add(lib.Gain(B, name="push"))
    force = b.add(lib.Adder(3, operators="+--", name="force"))
    v = b.add(lib.Integrator(0.0, name="v"))
    x = b.add(lib.Integrator(0.0, name="x"))
    kp = b.add(lib.Gain(KP, name="kp"))
    kd = b.add(lib.Gain(KD, name="kd"))
    b.connect(gust.output_ports[0], push.input_ports[0])
    b.connect(push.output_ports[0], force.input_ports[0])
    b.connect(kp.output_ports[0], force.input_ports[1])
    b.connect(kd.output_ports[0], force.input_ports[2])
    b.connect(force.output_ports[0], v.input_ports[0])
    b.connect(v.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], kp.input_ports[0])
    b.connect(v.output_ports[0], kd.input_ports[0])
    return b.build(), x


def test_campaign_maps_pass_and_fail_and_refines_the_boundary():
    diagram, x = _hold_loop()
    result = campaign(
        diagram,
        BOX,
        Requirement("fence", "peak", FENCE, signal="x"),
        t_span=(0.0, 12.0),
        n_samples=32,
        key=jax.random.PRNGKey(0),
        tol=TOL,
        options=SimulatorOptions(max_major_steps=400),
        recorded_signals={"x": x.output_ports[0]},
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.02
        ),
    )
    assert isinstance(result, CampaignResult)
    # the map: every sample scored, both outcomes present
    amplitude = np.asarray(result.samples["gust.amplitude"])
    assert result.passed.shape == amplitude.shape == (32,)
    assert 0 < result.passed.sum() < 32
    # what the loop's statics and step response bound: below KP*FENCE/B/(1+os)
    # every gust passes, above KP*FENCE/B every gust fails
    assert result.passed[amplitude < KP * FENCE / B / (1 + OVERSHOOT)].all()
    assert not result.passed[amplitude > KP * FENCE / B].any()

    assert result.boundary
    for point in result.boundary:
        assert isinstance(point, BoundaryPoint)
        assert point.width < TOL
        a = point.point["gust.amplitude"]
        assert KP * FENCE / B / (1 + OVERSHOOT) - 0.05 < a < KP * FENCE / B + 0.05
    # a bracket is real: a run at its passing end passes, at its failing end fails
    point = result.boundary[0]
    for end, passes in ((point.passing, True), (point.failing, False)):
        alone = diagram.with_parameters(end)
        run = jaxonomy.simulate(
            alone,
            alone.create_context(),
            (0.0, 12.0),
            options=SimulatorOptions(max_major_steps=400),
            recorded_signals={"x": alone["x"].output_ports[0]},
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=0.02
            ),
        )
        assert (np.max(np.abs(np.asarray(run.outputs["x"]))) <= FENCE) == passes
    assert result.simulations > 32
    assert "boundary" in result.summary()


def test_a_box_that_all_passes_has_no_boundary():
    diagram, x = _hold_loop()
    result = campaign(
        diagram,
        {"gust.amplitude": (0.1, 1.0)},
        lambda run: np.max(np.abs(run.outputs["x"])) <= FENCE,
        t_span=(0.0, 6.0),
        n_samples=4,
        key=jax.random.PRNGKey(1),
        options=SimulatorOptions(max_major_steps=200),
        recorded_signals={"x": x.output_ports[0]},
    )
    assert result.passed.all() and result.boundary == []
    assert result.simulations == 4
