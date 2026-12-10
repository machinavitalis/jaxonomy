# SPDX-License-Identifier: MIT

"""An integrated motor fed from a voltage source, connected in other orders.

Connected as ``test_electrical.test_integrated_motor`` connects it, the motor
runs to its answer. In some other orders alias elimination leaves the
source's voltage as an unknown that starts at zero, the motor's current
divides by it, and the run is not finite from its first step: strict xfails,
so we notice the moment they start working.
"""

import os

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal import rotational as rot
from jaxonomy.acausal import thermal as ht

# The motor of test_electrical.test_integrated_motor, and its answer.
_ANSWER = os.path.join(os.path.dirname(__file__), "integrated_motor_pass_conditions.npz")

AS_DECLARED = (
    "v1.p sensI.p", "sensI.n IntegratedMotor.pos", "v1.n IntegratedMotor.neg",
    "v1.n gnd.p", "IntegratedMotor.shaft rotSpd.flange_a",
    "IntegratedMotor.shaft rotTrq.flange_a", "rotTrq.flange_b jj.flange",
    "jj.flange dd.flange_a", "dd.flange_b FixedAngle.flange",
    "IntegratedMotor.heat hc.port", "IntegratedMotor.heat ts.port_a",
)
# Two orders in which the source's voltage is left as an unknown starting
# at zero, so the motor's current divides by it.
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


_ORDER_MATTERS = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="alias elimination follows the order equations are visited, and in "
    "this order keeps the source's voltage as an unknown starting at zero",
)


@pytest.mark.parametrize(
    "links",
    [
        pytest.param(AS_DECLARED, id="as_declared"),
        pytest.param(SHUFFLED, id="shuffled", marks=_ORDER_MATTERS),
        pytest.param(SHUFFLED_AGAIN, id="shuffled_again", marks=_ORDER_MATTERS),
    ],
)
def test_the_motor_runs_to_its_answer(links):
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
    t, w = np.asarray(results.time), np.asarray(results.outputs["speed"])
    answer = np.load(_ANSWER)
    assert np.isfinite(w).all()
    assert np.allclose(w, np.interp(t, answer["t"], answer["rotSpd"]), rtol=1e-2, atol=1)
