# SPDX-License-Identifier: MIT

"""A current source charging a capacitor, with and without a current sensor,
compiles and charges the same way in every order its parts are connected in
and whichever end each link is drawn from."""

import itertools

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec


def _loop(order, drawn_back, sensor):
    """The loop's links connected in ``order``, each drawn from its second end
    where ``drawn_back`` says so; the circuit is the same every way."""
    ev, ad = EqnEnv(), AcausalDiagram()
    parts = {
        "source": elec.CurrentSource(ev, name="load", enable_current_port=True),
        "cap": elec.Capacitor(ev, name="cap", C=1.0, initial_voltage_fixed=True),
        "gnd": elec.Ground(ev, name="gnd"),
    }
    top = [("source", "p", "cap", "p")]
    if sensor:
        parts["amps"] = elec.CurrentSensor(ev, name="amps")
        top = [("source", "p", "amps", "p"), ("amps", "n", "cap", "p")]
    links = top + [("cap", "n", "source", "n"), ("source", "n", "gnd", "p")]
    for i in order:
        a, pa, b, pb = links[i]
        if drawn_back[i]:
            a, pa, b, pb = b, pb, a, pa
        ad.connect(parts[a], pa, parts[b], pb)
    return ev, ad


def _orders(n):
    """Every order of ``n`` links, each drawn either way."""
    for order in itertools.permutations(range(n)):
        for drawn_back in itertools.product((False, True), repeat=n):
            yield order, drawn_back


@pytest.mark.parametrize("sensor", [False, True], ids=["alone", "with_a_sensor"])
def test_the_loop_compiles_in_every_order(sensor):
    # 48 orders and directions alone, 384 with the sensor in series.
    for order, drawn_back in _orders(4 if sensor else 3):
        ev, ad = _loop(order, drawn_back, sensor)
        net = AcausalCompiler(ev, ad)(name="net")
        assert net.chosen_starts == (), (order, drawn_back)


@pytest.mark.parametrize(
    "order, drawn_back",
    [
        pytest.param((2, 0, 1), (False, False, False), id="ground_first"),
        pytest.param((0, 1, 2), (False, False, False), id="ground_last"),
        pytest.param((0, 1, 2), (True, False, False), id="ground_last_top_drawn_back"),
    ],
)
def test_the_loop_charges_the_capacitor_the_same_in_any_order(order, drawn_back):
    # The source's p_I = i leaves the network at its p pin, so 1 A takes a
    # 1 F capacitor's voltage down 1 V a second.
    ev, ad = _loop(order, drawn_back, sensor=False)
    net = AcausalCompiler(ev, ad)(name="net")
    builder = jaxonomy.DiagramBuilder()
    net = builder.add(net)
    amps = builder.add(lib.Constant(1.0))
    builder.connect(amps.output_ports[0], net.input_ports[0])
    diagram = builder.build()
    results = jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0))
    rows = [r["row"] for r in net.continuous_state_layout() if r["kind"] == "differential"]
    assert len(rows) == 1
    x = np.asarray(results.context[net.system_id].continuous_state)
    np.testing.assert_allclose(x[rows[0]], -1.0, atol=1e-6)
