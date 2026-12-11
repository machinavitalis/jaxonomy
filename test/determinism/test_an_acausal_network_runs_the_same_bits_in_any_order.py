# SPDX-License-Identifier: MIT

"""An acausal network runs the same bits whatever order it is listed in.

The RC network V = 1, R = 2, C = 0.5 charging its capacitor through 5 s, its
capacitor read by a voltmeter, with its links connected in any order and
each drawn from either end; and the lowpass document, its blocks and links
listed in any order and each physical link drawn from either end. Each runs
the bytes its declared order runs, and the RC network the charge a hand
calculation gives, ``1 - exp(-t / RC)``.
"""

import copy
import functools
import json
from pathlib import Path

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

_LOWPASS = Path(__file__).resolve().parents[1] / "app" / "Acausal" / "lowpass_filter.json"

_ANY_ORDER = settings(
    max_examples=8,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

RC = (
    ("src", "p", "r", "p"),
    ("r", "n", "c", "p"),
    ("c", "n", "gnd", "p"),
    ("src", "n", "gnd", "p"),
    ("vm", "p", "c", "p"),
    ("vm", "n", "gnd", "p"),
)


def _rc(links):
    """The RC network's recorded times and voltmeter readings."""
    ev = EqnEnv()
    parts = {
        "src": elec.VoltageSource(ev, name="src", v=1.0),
        "r": elec.Resistor(ev, name="r", R=2.0),
        "c": elec.Capacitor(ev, name="c", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True),
        "gnd": elec.Ground(ev, name="gnd"),
        "vm": elec.VoltageSensor(ev, name="vm"),
    }
    ad = AcausalDiagram()
    for a, pa, b, pb in links:
        ad.connect(parts[a], pa, parts[b], pb)
    plant = AcausalCompiler(ev, ad)(name="rc")
    builder = jaxonomy.DiagramBuilder()
    builder.add(plant)
    diagram = builder.build(name="rc_bench")
    v = plant.output_ports[plant.outsym_to_portid[parts["vm"].get_sym_by_port_name("v")]]
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 5.0), recorded_signals={"v": v}
    )
    return np.asarray(res.time), np.asarray(res.outputs["v"])


@functools.lru_cache(maxsize=1)
def _rc_as_declared():
    return _rc(RC)


@st.composite
def _rc_orders(draw):
    links = draw(st.permutations(RC))
    back = draw(st.lists(st.booleans(), min_size=len(RC), max_size=len(RC)))
    return [(b, pb, a, pa) if flip else (a, pa, b, pb) for (a, pa, b, pb), flip in zip(links, back)]


@_ANY_ORDER
@given(links=_rc_orders())
def test_the_rc_network_runs_the_same_bits_in_any_order(links):
    t0, v0 = _rc_as_declared()
    t, v = _rc(links)
    assert t.tobytes() == t0.tobytes() and v.tobytes() == v0.tobytes()
    assert np.max(np.abs(v - (1.0 - np.exp(-t)))) < 1e-4


def _lowpass_document():
    with open(_LOWPASS, encoding="utf-8") as f:
        return json.load(f)


def _run_document(document):
    """The document's recorded times and its voltmeter's readings."""
    model = load_model(document)
    v = model.recorded_signals["VoltageSensor_0.v"]
    res = jaxonomy.simulate(
        model.diagram, model.diagram.create_context(), (0.0, 10.0), recorded_signals={"v": v}
    )
    return np.asarray(res.time), np.asarray(res.outputs["v"])


@functools.lru_cache(maxsize=1)
def _lowpass_as_declared():
    return _run_document(_lowpass_document())


@st.composite
def _lowpass_orders(draw):
    """The lowpass document with its blocks and links in any order, each link
    between two physical ports drawn from either end."""
    document = copy.deepcopy(_lowpass_document())
    diagram = document["diagram"]
    kinds = {node["uuid"]: node["type"] for node in diagram["nodes"]}
    diagram["nodes"] = draw(st.permutations(diagram["nodes"]))
    diagram["links"] = draw(st.permutations(diagram["links"]))
    for link in diagram["links"]:
        physical = all(kinds[link[end]["node"]].startswith("acausal.") for end in ("src", "dst"))
        if physical and draw(st.booleans()):
            src = dict(link["src"], port_side=link["src"].get("port_side", "outputs"))
            dst = dict(link["dst"], port_side=link["dst"].get("port_side", "inputs"))
            link["src"], link["dst"] = dst, src
    return document


@_ANY_ORDER
@given(document=_lowpass_orders())
def test_the_lowpass_document_runs_the_same_bits_in_any_order(document):
    t0, v0 = _lowpass_as_declared()
    t, v = _run_document(document)
    assert t.tobytes() == t0.tobytes() and v.tobytes() == v0.tobytes()
