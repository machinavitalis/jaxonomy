# SPDX-License-Identifier: MIT

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.library import RuntimeAssurance, Takeover

pytestmark = pytest.mark.minimal

# A cart on a track (position p, velocity v, acceleration limited to A_MAX)
# with a wall at P_MAX. The primary controller, standing in for a learned
# policy, is an aggressive PD loop to a set point just short of the wall: it
# overshoots through the wall. The fallback brakes and backs off to a parked
# position. The monitored safe set keeps the stopping distance in front of
# the wall: h = P_MAX - p - max(v, 0)^2 / (2 A_MAX).
A_MAX, P_MAX = 10.0, 1.0
MARGIN, HYSTERESIS = 0.05, 0.1


def _primary(x):
    return 40.0 * (0.95 - x[0]) - 2.0 * x[1]


def _fallback(x):
    return jnp.clip(-20.0 * x[1] - 5.0 * (x[0] - 0.6), -A_MAX, A_MAX)


def _h(x):
    return P_MAX - x[0] - jnp.maximum(x[1], 0.0) ** 2 / (2.0 * A_MAX)


def _cart(with_assurance=True, **rta):
    b = jaxonomy.DiagramBuilder()
    cart = b.add(
        library.LTISystem(
            jnp.array([[0.0, 1.0], [0.0, 0.0]]),
            jnp.array([[0.0], [1.0]]),
            jnp.eye(2),
            jnp.zeros((2, 1)),
            name="cart",
        )
    )
    primary = b.add(library.FeedthroughBlock(_primary, name="policy"))
    limit = b.add(library.Saturate(upper_limit=A_MAX, lower_limit=-A_MAX, name="limit"))
    b.connect(cart.output_ports[0], primary.input_ports[0])
    recorded = {"x": cart.output_ports[0]}
    if with_assurance:
        fallback = b.add(library.FeedthroughBlock(_fallback, name="brake"))
        rta = b.add(RuntimeAssurance(**rta, name="rta"))
        b.connect(cart.output_ports[0], fallback.input_ports[0])
        b.connect(primary.output_ports[0], rta.input_ports[0])
        b.connect(fallback.output_ports[0], rta.input_ports[1])
        b.connect(cart.output_ports[0], rta.input_ports[2])
        b.connect(rta.output_ports[0], limit.input_ports[0])
        recorded["fallback"] = rta.output_ports[1]
    else:
        b.connect(primary.output_ports[0], limit.input_ports[0])
    b.connect(limit.output_ports[0], cart.input_ports[0])
    diagram = b.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 4.0),
        recorded_signals=recorded,
        options=jaxonomy.SimulatorOptions(max_major_steps=5000),
    )
    return {k: np.asarray(v) for k, v in results.outputs.items()}, np.asarray(results.time)


def test_the_primary_alone_leaves_the_safe_set():
    out, _ = _cart(with_assurance=False)
    assert out["x"][:, 0].max() > P_MAX + 0.2


def test_a_policy_inside_runtime_assurance_never_leaves_the_safe_set_and_each_takeover_is_reported():
    out, t = _cart(h=_h, margin=MARGIN, hysteresis=HYSTERESIS)
    p, v = out["x"][:, 0], out["x"][:, 1]
    h = P_MAX - p - np.maximum(v, 0.0) ** 2 / (2.0 * A_MAX)
    assert p.max() < P_MAX
    assert h.min() >= 0.0

    takeovers = RuntimeAssurance.takeovers(t, out["fallback"])
    # The policy pushes for the wall again each time it is handed back.
    assert len(takeovers) >= 2
    for k, takeover in enumerate(takeovers):
        assert isinstance(takeover, Takeover)
        # Each takeover is at the instant h fell to the margin (an event)...
        i = int(np.searchsorted(t, takeover.start))
        assert h[i] == pytest.approx(MARGIN, abs=1e-6)
        since = t[:i] > (takeovers[k - 1].end if k else -1.0)
        assert (h[:i][since] >= MARGIN - 1e-6).all()
        # ... and the primary resumed once h was back above the margin plus
        # the hysteresis.
        if takeover.end is not None:
            j = int(np.searchsorted(t, takeover.end))
            assert h[j] == pytest.approx(MARGIN + HYSTERESIS, abs=1e-6)
    on = out["fallback"] > 0.5
    assert on.any() and not on.all()


def test_box_bounds_are_a_safe_set():
    # The box on position alone, with the margin as the stopping distance at
    # the speed the policy reaches (about 3.4 m/s).
    out, t = _cart(lower=[-jnp.inf, -jnp.inf], upper=[P_MAX, jnp.inf], margin=0.6)
    assert out["x"][:, 0].max() < P_MAX
    assert RuntimeAssurance.takeovers(t, out["fallback"])


def test_a_run_that_starts_outside_the_margin_starts_on_the_fallback():
    out, t = _cart(h=lambda x: -1.0 + 0.0 * x[0], margin=MARGIN)
    assert out["fallback"].all()
    assert RuntimeAssurance.takeovers(t, out["fallback"]) == [Takeover(t[0], None)]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "not both or neither"),
        ({"h": _h, "upper": [1.0, 1.0]}, "not both or neither"),
        ({"h": _h, "hysteresis": 0.0}, "hysteresis must be positive"),
    ],
)
def test_a_safe_set_given_twice_or_without_hysteresis_is_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RuntimeAssurance(**kwargs)
