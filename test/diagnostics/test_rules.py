# SPDX-License-Identifier: MIT

"""``check_rules``: the static checks of a diagram as one rule set, each
failure with the path of the element at fault, and waivers with reasons."""

import jax.numpy as jnp
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.diagnostics import (
    DEFAULT_RULES,
    Rule,
    RuleReport,
    Waiver,
    check_rules,
)
from jaxonomy.framework.units import meter, newton

pytestmark = pytest.mark.minimal

RULE_IDS = (
    "units",
    "types",
    "shapes",
    "algebraic_loops",
    "unconnected_inputs",
    "dead_outputs",
    "naming",
    "scripts",
)


def _build(*faults):
    """A position loop with no fault (ref - x -> k -> x), plus the faults
    named. Every block output feeds something or is exported."""
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref", units=newton if "units" in faults else None))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    k = b.add(lib.Gain(2.0, name="k"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    b.export_output(x.output_ports[0], name="y")
    if "units" in faults:
        # newtons minus metres at the adder
        x.output_ports[0].units = meter
    if "types" in faults:
        count = b.add(lib.Constant(jnp.array(1, dtype=jnp.int64), name="count"))
        total = b.add(lib.Integrator(0.0, name="total"))
        b.connect(count.output_ports[0], total.input_ports[0])
        b.export_output(total.output_ports[0], name="total")
    if "shapes" in faults:
        wide = b.add(lib.Constant(jnp.ones(3), name="wide"))
        narrow = b.add(lib.Integrator(jnp.zeros(2), name="narrow"))
        b.connect(wide.output_ports[0], narrow.input_ports[0])
        b.export_output(narrow.output_ports[0], name="narrow")
    if "algebraic_loops" in faults:
        bias = b.add(lib.Constant(0.5, name="bias"))
        mix = b.add(lib.Adder(2, name="mix"))
        echo = b.add(lib.Gain(0.5, name="echo"))
        b.connect(bias.output_ports[0], mix.input_ports[0])
        b.connect(mix.output_ports[0], echo.input_ports[0])
        b.connect(echo.output_ports[0], mix.input_ports[1])
    if "unconnected_inputs" in faults:
        idle = b.add(lib.Gain(3.0, name="idle"))
        b.export_output(idle.output_ports[0], name="idle")
    if "dead_outputs" in faults:
        probe = b.add(lib.Gain(1.0, name="probe"))
        b.connect(x.output_ports[0], probe.input_ports[0])
    if "naming" in faults:
        unnamed = b.add(lib.Gain(1.0))
        b.connect(x.output_ports[0], unnamed.input_ports[0])
        b.export_output(unnamed.output_ports[0], name="unnamed")
    if "scripts" in faults:
        script = b.add(
            lib.CustomJaxBlock(
                dt=0.1,
                inputs=["u"],
                outputs=["out_a"],
                init_script="out_a = 0.0\noutput_a = 1.0",
                user_statements="out_a = u",
                name="script",
            )
        )
        b.connect(x.output_ports[0], script.input_ports[0])
        b.export_output(script.output_ports[0], name="script")
    return b.build()


# The element each planted fault is reported at.
PLANTED_AT = {
    "units": "err.in_1",  # the adder input whose unit disagrees
    "types": "total.in_0",  # the integrator input the integer constant drives
    "shapes": "narrow.in_0",  # the integrator input the wider constant drives
    "algebraic_loops": "echo.in_0",
    "unconnected_inputs": "idle.in_0",
    "dead_outputs": "probe.out_0",
    "naming": None,  # the block's generated name
    "scripts": "script",
}


def _by_rule(report):
    found = {}
    for f in report.failures:
        found.setdefault(f.rule, []).append(f)
    return found


def test_the_rule_set_has_an_id_and_a_severity_per_rule():
    assert tuple(r.id for r in DEFAULT_RULES) == RULE_IDS
    assert all(isinstance(r, Rule) and r.severity in ("error", "warning") for r in DEFAULT_RULES)


def test_a_clean_diagram_passes_every_rule():
    diagram = _build()
    report = check_rules(diagram)
    assert isinstance(report, RuleReport)
    assert report.failures == [] and report.not_run == {}
    assert report.passed
    # the checks leave the diagram as they found it: it still simulates
    jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0))
    assert diagram["x"].output_ports[0].units is None


def test_faults_inside_a_subsystem_are_found_at_their_path():
    inner = jaxonomy.DiagramBuilder()
    g = inner.add(lib.Gain(2.0, name="g"))
    spare = inner.add(lib.Gain(1.0, name="spare"))
    inner.connect(g.output_ports[0], spare.input_ports[0])
    inner.export_input(g.input_ports[0], name="u")
    inner.export_output(g.output_ports[0], name="y")
    b = jaxonomy.DiagramBuilder()
    sub = b.add(inner.build(name="sub"))
    c = b.add(lib.Constant(1.0, name="c"))
    b.connect(c.output_ports[0], sub.input_ports[0])
    b.export_output(sub.output_ports[0], name="y")
    diagram = b.build()
    report = check_rules(diagram)
    assert [(f.rule, f.path) for f in report.failures] == [
        ("dead_outputs", "sub.spare.out_0")
    ]
    # a subsystem's path covers what is inside it
    report = check_rules(diagram, waivers=[Waiver("dead_outputs", "sub", "vendor block")])
    assert report.passed and report.waived[0].waiver == "vendor block"


@pytest.mark.parametrize("rule", RULE_IDS)
def test_each_planted_fault_is_found_with_its_path(rule):
    diagram = _build(rule)
    report = check_rules(diagram)
    found = _by_rule(report)
    assert set(found) == {rule}, report.summary()
    paths = [f.path for f in found[rule]]
    if rule == "naming":
        (unnamed,) = [n for n in diagram.nodes if n.name.startswith("Gain_")]
        assert paths == [unnamed.name]
    else:
        assert PLANTED_AT[rule] in paths, paths
    assert not report.passed


def test_all_faults_at_once_and_a_waiver_with_its_reason():
    # A loop or an open input stops the context the type and shape checks
    # need: those two rules are reported as not run, not as passed.
    blocking = ("algebraic_loops", "unconnected_inputs")
    others = tuple(r for r in RULE_IDS if r not in blocking)
    reason = "kept on purpose: a probe point for the bench"
    waivers = [Waiver("dead_outputs", "probe", reason)]

    report = check_rules(_build(*others), waivers=waivers)
    found = _by_rule(report)
    assert set(found) == set(others)
    (probe,) = found["dead_outputs"]
    assert probe.waiver == reason
    assert probe not in report.open and probe in report.waived
    assert reason in report.summary()
    assert {f.rule for f in report.open} == set(others) - {"dead_outputs"}

    blocked = check_rules(_build(*RULE_IDS), waivers=waivers)
    assert set(blocked.not_run) == {"types", "shapes"}
    assert set(_by_rule(blocked)) == set(RULE_IDS) - {"types", "shapes"}
    assert "algebraic loop" in blocked.not_run["types"]
    assert "not run" in blocked.summary()


def test_a_subset_of_rules_and_a_rule_of_ones_own():
    def no_gain_above_ten(diagram):
        return [
            (node.name_path_str, f"gain {float(node.parameters['gain'].get())} > 10")
            for node in diagram.leaf_systems
            if isinstance(node, lib.Gain) and float(node.parameters["gain"].get()) > 10
        ]

    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    g = b.add(lib.Gain(20.0, name="big"))
    b.connect(c.output_ports[0], g.input_ports[0])
    diagram = b.build()
    rules = [r for r in DEFAULT_RULES if r.id == "dead_outputs"]
    rules.append(Rule("gain_limit", "warning", "no gain above 10", no_gain_above_ten))
    report = check_rules(diagram, rules=rules)
    assert [(f.rule, f.path, f.severity) for f in report.failures] == [
        ("dead_outputs", "big.out_0", "warning"),
        ("gain_limit", "big", "warning"),
    ]


def test_a_waiver_must_name_a_rule_of_the_set():
    with pytest.raises(ValueError, match="no rule"):
        check_rules(_build(), waivers=[Waiver("dead_output", "probe", "typo")])


def test_an_unused_waiver_is_listed():
    report = check_rules(_build(), waivers=[Waiver("naming", "ref", "legacy name")])
    assert [w.item for w in report.unused_waivers] == ["ref"]
