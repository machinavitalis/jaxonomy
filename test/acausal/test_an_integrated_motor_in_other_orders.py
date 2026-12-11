# SPDX-License-Identifier: MIT

"""An integrated motor fed from a voltage source runs to its answer whatever
order its parts are connected in and whichever end each link is drawn from.

The motor and its answer are ``test_electrical.test_integrated_motor``'s.
"""

import functools
import os

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal import rotational as rot
from jaxonomy.acausal import thermal as ht

_ANSWER = os.path.join(os.path.dirname(__file__), "integrated_motor_pass_conditions.npz")

AS_DECLARED = (
    "v1.p sensI.p", "sensI.n IntegratedMotor.pos", "v1.n IntegratedMotor.neg",
    "v1.n gnd.p", "IntegratedMotor.shaft rotSpd.flange_a",
    "IntegratedMotor.shaft rotTrq.flange_a", "rotTrq.flange_b jj.flange",
    "jj.flange dd.flange_a", "dd.flange_b FixedAngle.flange",
    "IntegratedMotor.heat hc.port", "IntegratedMotor.heat ts.port_a",
)
# Two orders in which the source's voltage was once kept as an unknown
# starting at zero, so the motor's current divided by it.
SHUFFLED = (
    "jj.flange dd.flange_a", "IntegratedMotor.heat ts.port_a", "gnd.p v1.n",
    "rotSpd.flange_a IntegratedMotor.shaft", "IntegratedMotor.neg v1.n",
    "dd.flange_b FixedAngle.flange", "rotTrq.flange_b jj.flange",
    "IntegratedMotor.shaft rotTrq.flange_a", "IntegratedMotor.heat hc.port",
    "IntegratedMotor.pos sensI.n", "sensI.p v1.p",
)
SHUFFLED_AGAIN = (
    "sensI.n IntegratedMotor.pos", "ts.port_a IntegratedMotor.heat", "gnd.p v1.n",
    "hc.port IntegratedMotor.heat", "FixedAngle.flange dd.flange_b",
    "IntegratedMotor.shaft rotSpd.flange_a", "dd.flange_a jj.flange",
    "v1.p sensI.p", "rotTrq.flange_b jj.flange", "v1.n IntegratedMotor.neg",
    "IntegratedMotor.shaft rotTrq.flange_a",
)


def _motor(links):
    ev, ad = EqnEnv(), AcausalDiagram()
    parts = [
        elec.IntegratedMotor(ev, enable_heat_port=True),
        elec.VoltageSource(ev, name="v1", v=500, enable_voltage_port=False),
        elec.Ground(ev, name="gnd"),
        ht.HeatCapacitor(ev, name="hc", C=100, initial_temperature=300, initial_temperature_fixed=True),
        rot.Inertia(
            ev, "jj", I=0.1, initial_angle=0.0, initial_angle_fixed=True,
            initial_velocity=0.0, initial_velocity_fixed=True,
        ),
        rot.Damper(ev, name="dd", D=0.01),
        rot.FixedAngle(ev),
        rot.MotionSensor(ev, name="rotSpd", enable_flange_b=False),
        rot.TorqueSensor(ev, "rotTrq"),
        elec.CurrentSensor(ev, name="sensI"),
        ht.TemperatureSensor(ev, name="ts", enable_port_b=False),
    ]
    by_name = {p.name: p for p in parts}
    for link in links:
        (a, pa), (b, pb) = (end.split(".") for end in link.split())
        ad.connect(by_name[a], pa, by_name[b], pb)
    return ev, ad, by_name


def _run(links):
    """The motor's speed over 4 s under a step in its demand: (t, w)."""
    ev, ad, parts = _motor(links)
    net = AcausalCompiler(ev, ad)()
    builder = jaxonomy.DiagramBuilder()
    net = builder.add(net)
    demand = builder.add(lib.Step(start_value=0.5, end_value=-0.2, step_time=2.0))
    builder.connect(demand.output_ports[0], net.input_ports[0])
    diagram = builder.build()
    speed = net.output_ports[net.outsym_to_portid[parts["rotSpd"].get_sym_by_port_name("w_rel")]]
    results = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 4.0), recorded_signals={"speed": speed}
    )
    return np.asarray(results.time), np.asarray(results.outputs["speed"])


def _assert_the_answer(t, w):
    answer = np.load(_ANSWER)
    assert np.isfinite(w).all()
    assert np.allclose(w, np.interp(t, answer["t"], answer["rotSpd"]), rtol=1e-2, atol=1)


@functools.lru_cache(maxsize=1)
def _as_declared():
    return _run(AS_DECLARED)


@st.composite
def _orders(draw):
    """The motor's links in any order, each drawn from either end."""
    links = draw(st.permutations(AS_DECLARED))
    back = draw(st.lists(st.booleans(), min_size=len(links), max_size=len(links)))
    return tuple(
        " ".join(reversed(link.split())) if flip else link for link, flip in zip(links, back)
    )


@pytest.mark.parametrize(
    "links",
    [
        pytest.param(AS_DECLARED, id="as_declared"),
        pytest.param(SHUFFLED, id="shuffled"),
        pytest.param(SHUFFLED_AGAIN, id="shuffled_again"),
    ],
)
def test_the_motor_runs_to_its_answer(links):
    _assert_the_answer(*_run(links))


@settings(
    max_examples=6,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(links=_orders())
def test_the_motor_runs_to_its_answer_in_any_order(links):
    t, w = _run(links)
    _assert_the_answer(t, w)
    t0, w0 = _as_declared()
    assert t0.tobytes() == t.tobytes() and w0.tobytes() == w.tobytes()


@pytest.mark.parametrize("links", [SHUFFLED, SHUFFLED_AGAIN], ids=["shuffled", "shuffled_again"])
def test_the_motor_runs_the_same_bits_in_another_order(links):
    """Its parts' and ports' names, not the order they were connected in,
    order its nodes, equations and unknowns."""
    t0, w0 = _as_declared()
    t1, w1 = _run(links)
    assert t0.tobytes() == t1.tobytes() and w0.tobytes() == w1.tobytes()
