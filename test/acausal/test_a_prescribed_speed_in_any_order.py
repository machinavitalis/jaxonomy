# SPDX-License-Identifier: MIT

"""A speed source driving a free inertia or mass, relative to a fixed flange or
absolute, compiles and moves it at that speed in any order its links are
connected in and whichever end each is drawn from.

The source fixes the speed by a parameter while the angle it is the rate of
stays a state, so the speed's equation stays in the system until its angle is
known too."""

import itertools

import numpy as np
import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, AcausalModelError, EqnEnv
from jaxonomy.acausal import rotational as rot
from jaxonomy.acausal import translational as trans
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

SPEED = 1.5


def _network(domain, relative, order, drawn_back):
    ev = EqnEnv()
    if domain == "rotational":
        src = rot.SpeedSource(ev, name="src", w_ref=SPEED, enable_flange_b=relative)
        body = rot.Inertia(ev, name="body", initial_angle=0.0, initial_angle_fixed=True)
        ref = rot.FixedAngle(ev, name="ref")
        sensor = rot.MotionSensor(
            ev, name="sensor", enable_flange_b=False, enable_angle_port=True,
            enable_velocity_port=False,
        )
    else:
        src = trans.SpeedSource(ev, name="src", v_ref=SPEED, enable_flange_b=relative)
        body = trans.Mass(ev, name="body", initial_position=0.0, initial_position_fixed=True)
        ref = trans.FixedPosition(ev, name="ref")
        sensor = trans.MotionSensor(
            ev, name="sensor", enable_flange_b=False, enable_position_port=True,
            enable_velocity_port=False,
        )
    if relative:
        links = [(ref, "flange", src, "flange_a"), (src, "flange_b", body, "flange")]
    else:
        links = [(src, "flange_a", body, "flange")]
    links.append((body, "flange", sensor, "flange_a"))
    ad = AcausalDiagram()
    for i in order:
        a, pa, b, pb = links[i]
        if drawn_back[i]:
            a, pa, b, pb = b, pb, a, pa
        ad.connect(a, pa, b, pb)
    return ev, ad


def _orders(n):
    for order in itertools.permutations(range(n)):
        for drawn_back in itertools.product((False, True), repeat=n):
            yield order, drawn_back


@pytest.mark.parametrize("domain", ["rotational", "translational"])
@pytest.mark.parametrize("relative", [True, False], ids=["relative", "absolute"])
def test_a_speed_source_compiles_in_every_order(domain, relative):
    for order, drawn_back in _orders(3 if relative else 2):
        ev, ad = _network(domain, relative, order, drawn_back)
        AcausalCompiler(ev, ad)(name="net")


@pytest.mark.parametrize("domain", ["rotational", "translational"])
@pytest.mark.parametrize("relative", [True, False], ids=["relative", "absolute"])
def test_a_speed_source_moves_its_load_at_its_speed(domain, relative):
    # relative to the fixed flange, flange_b moves at minus the source's speed
    expected = (-SPEED if relative else SPEED) * 2.0
    n = 3 if relative else 2
    for order, drawn_back in [(tuple(range(n)), (False,) * n), (tuple(reversed(range(n))), (True,) * n)]:
        ev, ad = _network(domain, relative, order, drawn_back)
        net = AcausalCompiler(ev, ad)(name="net")
        builder = jaxonomy.DiagramBuilder()
        net = builder.add(net)
        diagram = builder.build()
        results = jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, 2.0),
            recorded_signals={"x": net.output_ports[0]},
        )
        x = np.asarray(results.outputs["x"])
        assert x[-1] == pytest.approx(expected, abs=1e-6), (order, drawn_back)


@pytest.mark.parametrize("domain", ["rotational", "translational"])
@pytest.mark.parametrize("relative", [True, False], ids=["relative", "absolute"])
def test_a_speed_from_an_input_is_refused_by_name(domain, relative):
    # The load would need the input's derivative, which an input does not
    # give: the compiler refuses the network, naming the input and its part.
    ev = EqnEnv()
    if domain == "rotational":
        src = rot.SpeedSource(ev, name="src", enable_flange_b=relative, enable_speed_port=True)
        body = rot.Inertia(ev, name="body", initial_angle=0.0, initial_angle_fixed=True)
        ref = rot.FixedAngle(ev, name="ref")
    else:
        src = trans.SpeedSource(ev, name="src", enable_flange_b=relative, enable_speed_port=True)
        body = trans.Mass(ev, name="body", initial_position=0.0, initial_position_fixed=True)
        ref = trans.FixedPosition(ev, name="ref")
    ad = AcausalDiagram()
    if relative:
        ad.connect(ref, "flange", src, "flange_a")
        ad.connect(src, "flange_b", body, "flange")
    else:
        ad.connect(src, "flange_a", body, "flange")
    speed = "src_w_ref" if domain == "rotational" else "src_v_ref"
    with pytest.raises(AcausalModelError, match=f"time derivative of the input `{speed}` \\(src\\).*cannot be given an input's derivative"):
        AcausalCompiler(ev, ad)(name="net")
