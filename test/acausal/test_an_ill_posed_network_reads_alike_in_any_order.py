"""An ill-posed network is diagnosed from its structure, before any alias is
eliminated, so what the error says does not follow the order the parts were
connected in, nor which way round each link was written."""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal.error import AcausalModelError
from jaxonomy.acausal.network_structure import _maximum_matching


def _three_sources(ev):
    parts = {
        "vs1": elec.VoltageSource(ev, name="vs1", v=1.0),
        "vs2": elec.VoltageSource(ev, name="vs2", v=2.0),
        "vs3": elec.VoltageSource(ev, name="vs3", v=3.0),
        "r1": elec.Resistor(ev, name="r1", R=1.0),
        "gnd": elec.Ground(ev, name="gnd"),
    }
    links = [
        ("vs1", "p", "vs2", "p"),
        ("vs2", "p", "vs3", "p"),
        ("vs3", "p", "r1", "p"),
        ("vs1", "n", "vs2", "n"),
        ("vs2", "n", "vs3", "n"),
        ("vs3", "n", "r1", "n"),
        ("vs1", "n", "gnd", "p"),
    ]
    return parts, links


def _two_grounds(ev):
    parts = {
        "vs1": elec.VoltageSource(ev, name="vs1", v=1.0),
        "r1": elec.Resistor(ev, name="r1", R=1.0),
        "gnd1": elec.Ground(ev, name="gnd1"),
        "gnd2": elec.Ground(ev, name="gnd2"),
    }
    links = [
        ("vs1", "p", "r1", "p"),
        ("r1", "n", "vs1", "n"),
        ("vs1", "n", "gnd1", "p"),
        ("vs1", "n", "gnd2", "p"),
    ]
    return parts, links


def _opposed_sources(ev):
    parts = {
        "vs_a": elec.VoltageSource(ev, name="vs_a", v=1.0),
        "vs_b": elec.VoltageSource(ev, name="vs_b", v=1.0),
        "r": elec.Resistor(ev, name="r", R=1.0),
        "c": elec.Capacitor(ev, name="c", C=1.0, initial_voltage=0.0),
        "gnd": elec.Ground(ev, name="gnd"),
    }
    links = [
        ("vs_a", "p", "vs_b", "n"),
        ("vs_a", "n", "vs_b", "p"),
        ("vs_a", "p", "r", "p"),
        ("r", "n", "c", "p"),
        ("c", "n", "vs_a", "n"),
        ("vs_a", "n", "gnd", "p"),
    ]
    return parts, links


NETWORKS = {
    "three_sources": (_three_sources, 7),
    "two_grounds": (_two_grounds, 4),
    "opposed_sources": (_opposed_sources, 6),
}


def _reading(build, order=None, flips=None):
    """What the error says, less the names the compiler gives the nodes,
    which are numbered in the order the nodes were found."""
    ev, ad = EqnEnv(), AcausalDiagram()
    parts, links = build(ev)
    order = range(len(links)) if order is None else order
    for k in order:
        a, pa, b, pb = links[k]
        if flips is not None and flips[k]:
            a, pa, b, pb = b, pb, a, pa
        ad.connect(parts[a], pa, parts[b], pb)
    with pytest.raises(AcausalModelError) as info:
        AcausalCompiler(ev, ad)()
    message = str(info.value)
    kept = [
        line.strip()
        for line in message.splitlines()
        if re.match(
            r"\s*(The system of equations|Inconsistent alias|- part constrains|"
            r"and the connections|These equations hold|Under-determined block|"
            r"- parallel group|Likely cause)",
            line,
        )
    ]
    blocks = re.findall(
        r"Over-determined block: \d+ equation\(s\) for \d+ unknown\(s\)", message
    )
    return kept + blocks, sorted(c.name for c in info.value.components)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_an_ill_posed_network_is_read_from_its_structure(name):
    build, _ = NETWORKS[name]
    kept, parts = _reading(build)
    assert any(
        line.startswith("The system of equations is structurally singular")
        for line in kept
    )
    assert any(line.startswith("Under-determined block") for line in kept)
    expected = {
        "three_sources": ["vs1", "vs2", "vs3"],
        "two_grounds": ["gnd1", "gnd2"],
        "opposed_sources": ["vs_a", "vs_b"],
    }[name]
    assert set(expected) <= set(parts)
    assert f"- parallel group: [{', '.join(expected)}]" in kept


def test_two_opposed_sources_are_named_as_a_sign_flip():
    kept, _ = _reading(_opposed_sources)
    assert kept[0].startswith(
        "Inconsistent alias declarations through canonical variable"
    )
    assert "and the connections between them hold only if 'vs_a_v = -vs_b_v'." in kept


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_an_ill_posed_network_reads_alike_in_any_connect_order(name):
    build, n = NETWORKS[name]
    declared = _reading(build)

    @settings(max_examples=30, derandomize=True, database=None, deadline=None)
    @given(
        order=st.permutations(range(n)),
        flips=st.lists(st.booleans(), min_size=n, max_size=n),
    )
    def reads_alike(order, flips):
        assert _reading(build, order, flips) == declared

    reads_alike()


def test_the_matching_walks_a_long_augmenting_path_without_recursing():
    # A greedy start leaves the last left node free, and the only path that
    # frees a right node for it runs back through every other node: as long
    # as a pack of ten thousand cells' string of equations.
    n = 20_000
    adjacency = [[u + 1, u] for u in range(n - 1)] + [[n - 1]]
    left, right = _maximum_matching(adjacency, n)
    assert left == list(range(n))
    assert right == list(range(n))
