# SPDX-License-Identifier: MIT

"""``InfluenceGraph.report`` ranks blocks and their parameters in one call,
with magnitudes that match the closed form.

The model is ``y = k3 (k1 u1 + k2 u2 + k4 u3)``: the elasticity of ``y`` to a
block of branch ``i`` and to each of its parameters is that branch's share
of the sum; to ``k3`` it is exactly 1.
"""

import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

U = {"u1": 2.0, "u2": 3.0, "u3": 5.0}
K = {"k1": 1.0, "k2": 0.5, "k4": 1.0e-4, "k3": 4.0}
BRANCHES = (("u1", "k1"), ("u2", "k2"), ("u3", "k4"))


def network():
    b = jaxonomy.DiagramBuilder()
    sources = {n: b.add(lib.Constant(v, name=n)) for n, v in U.items()}
    gains = {n: b.add(lib.Gain(v, name=n)) for n, v in K.items()}
    total = b.add(lib.Adder(3, name="sum"))
    for slot, (u, k) in enumerate(BRANCHES):
        b.connect(sources[u].output_ports[0], gains[k].input_ports[0])
        b.connect(gains[k].output_ports[0], total.input_ports[slot])
    b.connect(total.output_ports[0], gains["k3"].input_ports[0])
    return b.build(name="network")


def shares():
    total = sum(K[k] * U[u] for u, k in BRANCHES)
    out = {"k3": 1.0, "sum": 1.0}
    for u, k in BRANCHES:
        out[u] = out[k] = K[k] * U[u] / total
    return out


def test_blocks_and_parameters_are_ranked_in_one_call_with_closed_form_magnitudes():
    d = network()
    ctx = d.create_context()
    report = jaxonomy.influence_graph(d, ctx).report(d["k3"].output_ports[0], ctx, threshold=0.01)
    expected = shares()
    for block, score in report.blocks.items():
        assert score == pytest.approx(expected[block], rel=1e-6)
    assert set(list(report.blocks)[:2]) == {"k3", "sum"} and "k4" not in report.blocks
    params = report.parameters
    assert set(params) == {"u1.value", "u2.value", "u3.value", "k1.gain", "k2.gain", "k3.gain", "k4.gain"}
    for key, value in params.items():
        assert value == pytest.approx(expected[key.split(".")[0]], rel=1e-6)
    assert list(params)[0] == "k3.gain"
    assert set(list(params)[1:3]) == {"u1.value", "k1.gain"}
    assert set(list(params)[-2:]) == {"u3.value", "k4.gain"}
