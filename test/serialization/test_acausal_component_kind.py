# SPDX-License-Identifier: MIT
"""An acausal component written as data in a model document
(``acausal.Component``) loads, compiles and runs like the same component
written in Python, and its equations are read by a grammar, never evaluated.

- a nonlinear spring (``f = k x + k3 x**3`` between two flanges) and a linear
  actuator (two pins and a flange: ``V - K v = R i + L di/dt``,
  ``f = m a - K i``, with ``der()``) load by both loaders, pass their unit
  balance, reduce to the same differential and algebraic state counts as the
  Python components and give the same outputs on a fixed grid;
- an equation naming anything outside the grammar is refused at its
  equation, line and column, on both paths, and nothing in it runs;
- ``load -> convert -> load`` gives the same simulation, and the export is a
  fixed point;
- parameters whose units do not balance are reported by the unit check
  exactly as for the Python component.
"""

from __future__ import annotations

import builtins
import json
import os
import sys
import uuid

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, Parameter
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec, translational as trans
from jaxonomy.acausal.acausal_compiler import AcausalSystem
from jaxonomy.acausal.component_library import equation_component
from jaxonomy.acausal.component_library.base import SymKind
from jaxonomy.acausal.component_library.component_base import ComponentBase
from jaxonomy.acausal.component_library.equation_component import EquationComponent
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import AcausalExportError, convert
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.testing.markers import requires_jax

sp = pytest.importorskip("sympy")

pytestmark = pytest.mark.minimal

_LOADERS = [load_model, load_model_strict]
_LOADER_IDS = ["loader", "strict"]


# --- the components, written in Python ---------------------------------------


class NonlinearSpring(ComponentBase):
    """``f = k x + k3 x**3`` between two flanges, ``x = x_a - x_b``."""

    def __init__(self, ev, name="spring", k=4.0, k3=40.0, k3_units="N/m**3"):
        self.name = name
        super().__init__()
        fa, xa, va, aa = self.declare_translational_port(ev, "flange_a")
        fb, xb, vb, ab = self.declare_translational_port(ev, "flange_b")
        self.port_idx_to_name = {-1: "flange_a", 1: "flange_b"}
        k = self.declare_symbol(ev, "k", self.name, kind=SymKind.param, val=k, units="N/m")
        k3 = self.declare_symbol(ev, "k3", self.name, kind=SymKind.param, val=k3, units=k3_units)
        x = self.declare_symbol(ev, "x", self.name, kind=SymKind.var, units="m")
        self.add_eqs([
            sp.Eq(x.s, xa.s - xb.s),
            sp.Eq(fa.s, k.s * x.s + k3.s * x.s**3),
            sp.Eq(0, fa.s + fb.s),
        ])


class LinearActuator(ComponentBase):
    """Two pins and a flange: ``V - K v = R i + L di/dt`` and ``f = m a - K i``."""

    def __init__(self, ev, name="actuator"):
        self.name = name
        super().__init__()
        vp, ip = self.declare_electrical_port(ev, "pos", I_ic=0.0, I_ic_fixed=True)
        vn, in_ = self.declare_electrical_port(ev, "neg")
        f, x, v, a = self.declare_translational_port(
            ev, "flange", v_ic=0.0, v_ic_fixed=True, x_ic=0.0, x_ic_fixed=True
        )
        self.port_idx_to_name = {-1: "pos", -2: "neg", 1: "flange"}
        R = self.declare_symbol(ev, "R", self.name, kind=SymKind.param, val=2.0, units="ohm")
        K = self.declare_symbol(ev, "K", self.name, kind=SymKind.param, val=0.5, units="N/A")
        L = self.declare_symbol(ev, "L", self.name, kind=SymKind.param, val=0.01, units="H")
        m = self.declare_symbol(ev, "m", self.name, kind=SymKind.param, val=0.1, units="kg")
        di = self.declare_symbol(ev, "der_pos_I", self.name, kind=SymKind.var, int_sym=ip)
        ip.der_sym = di
        self.add_eqs([
            sp.Eq(0, ip.s + in_.s),
            sp.Eq(vp.s - vn.s - K.s * v.s, R.s * ip.s + L.s * di.s),
            sp.Eq(f.s, m.s * a.s - K.s * ip.s),
        ])


# --- the same components, written as data -------------------------------------

_SPRING_EQUATIONS = [
    "x = flange_a.x - flange_b.x",
    "flange_a.f = k * x + k3 * x**3",
    "0 = flange_a.f + flange_b.f",
]


def _spring_definition(k3_units="N/m**3", equations=None):
    return {
        "ports": [
            {"name": "flange_a", "domain": "translational"},
            {"name": "flange_b", "domain": "translational", "side": "outputs"},
        ],
        "parameters": [
            {"name": "k", "value": 4.0, "units": "N/m"},
            {"name": "k3", "value": 40.0, "units": k3_units},
        ],
        "variables": [{"name": "x", "units": "m"}],
        "equations": list(_SPRING_EQUATIONS if equations is None else equations),
    }


_ACTUATOR_DEFINITION = {
    "ports": [
        {"name": "pos", "domain": "electrical", "I_ic": 0.0, "I_ic_fixed": True},
        {"name": "neg", "domain": "electrical"},
        {
            "name": "flange", "domain": "translational", "side": "outputs",
            "v_ic": 0.0, "v_ic_fixed": True, "x_ic": 0.0, "x_ic_fixed": True,
        },
    ],
    "parameters": [
        {"name": "R", "value": 2.0, "units": "ohm"},
        {"name": "K", "value": 0.5, "units": "N/A"},
        {"name": "L", "value": 0.01, "units": "H"},
        {"name": "m", "value": 0.1, "units": "kg"},
    ],
    "equations": [
        "0 = pos.I + neg.I",
        "pos.V - neg.V - K * flange.v = R * pos.I + L * der(pos.I)",
        "flange.f = m * der(flange.v) - K * pos.I",
    ],
}


# --- documents ---------------------------------------------------------------


def _uuid(name):
    return str(uuid.uuid5(uuid.NAMESPACE_OID, name))


def _acausal(name, domain):
    return {
        "name": name, "kind": "static", "parameters": {},
        "variant": {"variant_kind": "acausal", "acausal_domain": domain},
    }


def _node(name, kind, inputs=(), outputs=(), parameters=None):
    return {
        "name": name,
        "type": kind,
        "uuid": _uuid(name),
        "inputs": list(inputs),
        "outputs": list(outputs),
        "parameters": {k: {"value": v} for k, v in (parameters or {}).items()},
    }


def _component(name, definition, inputs, outputs):
    node = _node(name, "acausal.Component", inputs, outputs)
    node["parameters"] = {
        key: {"value": json.dumps(value), "is_string": True}
        for key, value in definition.items()
    }
    return node


def _link(a, a_port, a_side, b, b_port, b_side):
    return {
        "uuid": _uuid(f"{a}{a_port}{a_side}{b}{b_port}{b_side}"),
        "src": {"node": _uuid(a), "port": a_port, "port_side": a_side},
        "dst": {"node": _uuid(b), "port": b_port, "port_side": b_side},
    }


def _document(nodes, links):
    return {
        "schema_version": 1,
        "uuid": "00000000-0000-4000-8000-000000000000",
        "name": "doc",
        "diagram": {
            "uuid": "00000000-0000-4000-8000-000000000001",
            "nodes": nodes,
            "links": links,
        },
        "configuration": {"stop_time": 2.0},
    }


def _flange(name):
    return _acausal(name, "translational")


def _pin(name):
    return _acausal(name, "electrical")


_VELOCITY = {"name": "v_rel", "kind": "static", "parameters": {}}
_SENSOR_PARAMETERS = {
    "enable_flange_b": "False",
    "enable_velocity_port": "True",
}


def _spring_document(definition=None):
    """A constant force on a mass held to a wall by the nonlinear spring; the
    mass's velocity is the network's output."""
    definition = _spring_definition() if definition is None else definition
    nodes = [
        _node("force", "acausal.translational.ForceSource", [_flange("flange_a")], [],
              {"f": "1.5", "enable_flange_b": "False"}),
        _node("mass", "acausal.translational.Mass", [_flange("flange")], [],
              {"M": "0.5", "initial_position": "0.0", "initial_position_fixed": "True",
               "initial_velocity": "0.0", "initial_velocity_fixed": "True"}),
        _component("spring", definition, [_flange("flange_a")], [_flange("flange_b")]),
        _node("wall", "acausal.translational.FixedPosition", [], [_flange("flange")]),
        _node("sensor", "acausal.translational.MotionSensor", [_flange("flange_a")],
              [_VELOCITY], _SENSOR_PARAMETERS),
    ]
    links = [
        _link("force", 0, "inputs", "mass", 0, "inputs"),
        _link("mass", 0, "inputs", "spring", 0, "inputs"),
        _link("spring", 0, "outputs", "wall", 0, "outputs"),
        _link("mass", 0, "inputs", "sensor", 0, "inputs"),
    ]
    return _document(nodes, links)


def _actuator_document():
    """The actuator, driven from a voltage source, pushes a spring against a
    wall; its flange's velocity is the network's output."""
    nodes = [
        _node("source", "acausal.electrical.VoltageSource", [_pin("p")], [_pin("n")],
              {"v": "3.0"}),
        _node("ground", "acausal.electrical.Ground", [_pin("p")], []),
        _component("actuator", _ACTUATOR_DEFINITION,
                   [_pin("pos"), _pin("neg")], [_flange("flange")]),
        _node("spring", "acausal.translational.Spring", [_flange("flange_a")],
              [_flange("flange_b")], {"K": "20.0"}),
        _node("wall", "acausal.translational.FixedPosition", [], [_flange("flange")]),
        _node("sensor", "acausal.translational.MotionSensor", [_flange("flange_a")],
              [_VELOCITY], _SENSOR_PARAMETERS),
    ]
    links = [
        _link("source", 0, "inputs", "actuator", 0, "inputs"),
        _link("source", 0, "outputs", "actuator", 1, "inputs"),
        _link("source", 0, "outputs", "ground", 0, "inputs"),
        _link("actuator", 0, "outputs", "spring", 0, "inputs"),
        _link("spring", 0, "outputs", "wall", 0, "outputs"),
        _link("actuator", 0, "outputs", "sensor", 0, "inputs"),
    ]
    return _document(nodes, links)


# --- the same networks, in Python ---------------------------------------------


def _compiled(ad, ev, name):
    builder = DiagramBuilder()
    builder.add(AcausalCompiler(ev, ad)(name=name))
    return builder.build(name="d")


def _python_spring_network(**spring):
    ev = EqnEnv()
    force = trans.ForceSource(ev, name="force", f=1.5, enable_flange_b=False)
    mass = trans.Mass(ev, name="mass", M=0.5, initial_position=0.0, initial_position_fixed=True,
                      initial_velocity=0.0, initial_velocity_fixed=True)
    spring = NonlinearSpring(ev, **spring)
    wall = trans.FixedPosition(ev, name="wall")
    sensor = trans.MotionSensor(ev, name="sensor", enable_flange_b=False)
    ad = AcausalDiagram()
    ad.connect(force, "flange_a", mass, "flange")
    ad.connect(mass, "flange", spring, "flange_a")
    ad.connect(spring, "flange_b", wall, "flange")
    ad.connect(mass, "flange", sensor, "flange_a")
    return _compiled(ad, ev, "net")


def _python_actuator_network():
    ev = EqnEnv()
    source = elec.VoltageSource(ev, name="source", v=3.0)
    ground = elec.Ground(ev, name="ground")
    actuator = LinearActuator(ev)
    spring = trans.Spring(ev, name="spring", K=20.0)
    wall = trans.FixedPosition(ev, name="wall")
    sensor = trans.MotionSensor(ev, name="sensor", enable_flange_b=False)
    ad = AcausalDiagram()
    ad.connect(source, "p", actuator, "pos")
    ad.connect(source, "n", actuator, "neg")
    ad.connect(source, "n", ground, "p")
    ad.connect(actuator, "flange", spring, "flange_a")
    ad.connect(spring, "flange_b", wall, "flange")
    ad.connect(actuator, "flange", sensor, "flange_a")
    return _compiled(ad, ev, "net")


def _system(diagram) -> AcausalSystem:
    (system,) = [n for n in diagram.nodes if isinstance(n, AcausalSystem)]
    return system


def _component_of(diagram, name):
    (comp,) = [c for c in _system(diagram).dp.diagram.comps if c.name == name]
    return comp


def _velocity(diagram):
    """The sensor's velocity on a fixed 10 ms grid over 2 s."""
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 2.0),
        options=SimulatorOptions(atol=1e-10, rtol=1e-10),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.01
        ),
        recorded_signals={"v": _system(diagram).output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["v"]).astype(float)


def _assert_same_run(diagram, reference):
    t, v = _velocity(diagram)
    t_ref, v_ref = _velocity(reference)
    assert np.ptp(v_ref) > 0.1, "the reference never moves; the check is void"
    np.testing.assert_array_equal(t, t_ref)
    np.testing.assert_allclose(v, v_ref, rtol=0.0, atol=1e-9)


# --- 1. written as data, it runs like the Python component --------------------


def _from_node(document, name):
    """The component a document's node defines, built on its own: the unit
    check reads a component's equations as written, and compiling a network
    rewrites them in place."""
    (node,) = [n for n in document["diagram"]["nodes"] if n["name"] == name]
    definition = {k: json.loads(p["value"]) for k, p in node["parameters"].items()}
    return EquationComponent(EqnEnv(), name=name, **definition)


_CASES = {
    "spring": (_spring_document, _python_spring_network, NonlinearSpring, "spring"),
    "actuator": (_actuator_document, _python_actuator_network, LinearActuator, "actuator"),
}


@requires_jax()
@pytest.mark.parametrize("load", _LOADERS, ids=_LOADER_IDS)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_component_written_as_data_runs_like_the_python_one(case, load):
    document, python_network, python_class, name = _CASES[case]
    diagram = load(document()).diagram
    reference = python_network()
    assert type(_component_of(diagram, name)) is EquationComponent
    assert _from_node(document(), name).check_units() == ()
    assert python_class(EqnEnv()).check_units() == ()
    system, reference_system = _system(diagram), _system(reference)
    assert (system.n_ode, system.n_alg) == (reference_system.n_ode, reference_system.n_alg)
    assert system.n_ode > 0
    _assert_same_run(diagram, reference)


def test_the_port_variables_are_the_symbols_the_ports_declare():
    comp = EquationComponent(EqnEnv(), name="c", **_ACTUATOR_DEFINITION)
    names = {s.name for s in comp.syms}
    assert {"c_pos_V", "c_pos_I", "c_neg_V", "c_neg_I"} <= names
    assert {"c_flange_f", "c_flange_x", "c_flange_v", "c_flange_a"} <= names
    # der(pos.I) declared the derivative of the pin current; der(flange.v)
    # is the flange's own acceleration
    (di,) = [s for s in comp.syms if s.name == "c_der_pos_I"]
    assert di.int_sym.name == "c_pos_I" and di.int_sym.der_sym is di
    assert "c_der_flange_v" not in names
    assert comp.port_idx_to_name == {-1: "pos", -2: "neg", 1: "flange"}


# --- 2. outside the grammar: refused at its position, nothing runs -------------

# (equation replacing the spring's second one, line, column, what the
# message says); ``{path}`` is a file that exists only if something ran
_REFUSED = {
    "unknown name": ("flange_a.f = k * y", 1, 18, "'y' is not a parameter"),
    "import": (
        "flange_a.f = __import__('os').system('touch {path}')",
        1, 14, "a call to \"__import__('os').system\"",
    ),
    "call to open": ("flange_a.f = k * open('{path}', 'w')", 1, 18, "a call to 'open'"),
    "dunder attribute": ("flange_a.f = k * x.__class__", 1, 18, "'x' is not a port"),
    "port attribute": ("flange_a.f = k * flange_a.__class__", 1, 18, "has no variable '__class__'"),
    "unlisted function": ("flange_a.f = k * cosh(x)", 1, 18, "a call to 'cosh'"),
    "lambda": ("flange_a.f = k * (lambda: x)()", 1, 18, "a call to 'lambda: x'"),
    "bare lambda": ("flange_a.f = k * (lambda: x)", 1, 19, "a lambda"),
    "subscript": ("flange_a.f = k * x[0]", 1, 18, "an index or slice"),
    "keyword": ("flange_a.f = k * sin(x=1)", 1, 22, "a keyword argument"),
    "comparison": ("flange_a.f = k * (x < 1)", 1, 19, "a comparison"),
    "string": ("flange_a.f = 'k'", 1, 14, "a str literal"),
    "second line": ("flange_a.f = (k * x\n    + k3 * y)", 2, 12, "'y' is not a parameter"),
    "der of a parameter": ("flange_a.f = der(k) * x", 1, 18, "der() of the parameter 'k'"),
}


def _recording(real, calls, module):
    """eval/exec as before, noting each call made from the component module
    or handed the equation text (the permissive loader evaluates the other
    nodes' parameters, and swallows what it raises, so calls are noted)."""

    def recording(*args, **kwargs):
        caller = os.path.abspath(sys._getframe(1).f_code.co_filename)
        if caller == module or any(isinstance(a, str) and "flange_a.f" in a for a in args):
            calls.append((real.__name__, caller, args[:1]))
        return real(*args, **kwargs)

    return recording


@pytest.mark.parametrize("load", _LOADERS, ids=_LOADER_IDS)
@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_an_equation_outside_the_grammar_is_refused_at_its_position(
    case, load, tmp_path, monkeypatch
):
    text, line, column, says = _REFUSED[case]
    ran = tmp_path / "ran"
    text = text.replace("{path}", str(ran))
    equations = [_SPRING_EQUATIONS[0], text, _SPRING_EQUATIONS[2]]
    document = _spring_document(_spring_definition(equations=equations))
    calls = []
    module = os.path.abspath(equation_component.__file__)
    for name in ("eval", "exec"):
        monkeypatch.setattr(builtins, name, _recording(getattr(builtins, name), calls, module))
    expected = StrictLoadError if load is load_model_strict else BlockParameterError
    with pytest.raises(expected) as exc:
        load(document)
    monkeypatch.undo()
    message = str(exc.value)
    assert "'spring'" in message, message
    assert f"equations[1], line {line}, column {column}" in message, message
    assert says in message, message
    assert exc.value.name_path == ["spring"]
    assert exc.value.parameter_name == "equations"
    assert calls == []
    assert not ran.exists()


def test_the_grammar_error_carries_its_position():
    equations = [_SPRING_EQUATIONS[0], "flange_a.f = k * y", _SPRING_EQUATIONS[2]]
    with pytest.raises(equation_component.EquationGrammarError) as exc:
        EquationComponent(EqnEnv(), name="spring", **_spring_definition(equations=equations))
    error = exc.value
    assert (error.index, error.line, error.column) == (1, 1, 18)
    assert error.equation == "flange_a.f = k * y"


@pytest.mark.parametrize(
    "change, says",
    [
        (lambda d: d["ports"][0].update(domain="fluid"), "ports[0]"),
        (lambda d: d["ports"][0].update(side="left"), "ports[0]"),
        (lambda d: d["parameters"][0].update(value="4.0"), "parameters[0]"),
        (lambda d: d["parameters"][0].update(name="flange_a"), "parameters[0]"),
        (lambda d: d["variables"][0].update(der_of="k"), "variables[0]"),
        (lambda d: d["equations"].append("x = 1 = 2"), "equations[3]"),
    ],
    ids=[
        "fluid port", "unknown side", "quoted value", "name taken",
        "der of a parameter", "two equals",
    ],
)
def test_a_definition_that_does_not_hold_together_is_refused_naming_its_field(change, says):
    definition = json.loads(json.dumps(_spring_definition()))
    change(definition)
    with pytest.raises(StrictLoadError, match="'spring'") as exc:
        load_model_strict(_spring_document(definition))
    assert says in str(exc.value)


def test_the_node_ports_must_be_the_definition_s_ports():
    document = _spring_document()
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == "spring")
    node["inputs"], node["outputs"] = node["outputs"], node["inputs"]
    with pytest.raises(StrictLoadError, match="flange_a"):
        load_model_strict(document)


# --- 3. round trip ------------------------------------------------------------


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


@requires_jax()
@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_component_written_as_data_round_trips(case):
    document, python_network, _, name = _CASES[case]
    loaded = load_model_strict(document()).diagram
    first = _dumps(loaded)
    exported = json.loads(first)
    (node,) = [n for n in exported["diagram"]["nodes"] if n["name"] == name]
    assert node["type"] == "acausal.Component"
    assert sorted(node["parameters"]) == ["equations", "parameters", "ports", "variables"]
    assert json.loads(node["parameters"]["equations"]["value"]) == (
        _SPRING_EQUATIONS if case == "spring" else _ACTUATOR_DEFINITION["equations"]
    )
    for load in _LOADERS:
        again = load(json.loads(first)).diagram
        assert _dumps(again) == first
        _assert_same_run(again, loaded)
    _assert_same_run(loaded, python_network())


def test_a_parameter_replaced_after_compilation_is_exported():
    diagram = load_model(_spring_document()).diagram
    system = _system(diagram)
    replaced = diagram.with_parameters({f"{system.name}.spring_k": 9.0})
    exported = json.loads(_dumps(replaced))
    (node,) = [n for n in exported["diagram"]["nodes"] if n["name"] == "spring"]
    parameters = json.loads(node["parameters"]["parameters"]["value"])
    assert parameters[0] == {"name": "k", "value": 9.0, "units": "N/m"}
    again = _system(load_model_strict(exported).diagram)
    assert float(Parameter.unwrap(again.dynamic_parameters["spring_k"])) == 9.0


def test_a_component_subclassed_in_python_is_refused_by_name():
    with pytest.raises(AcausalExportError, match="'spring' is a NonlinearSpring"):
        convert(_python_spring_network())


# --- 4. unit balance ----------------------------------------------------------


def test_parameters_whose_units_do_not_balance_are_reported_as_for_python():
    document = _spring_document(_spring_definition(k3_units="N/m**2"))
    found = _from_node(document, "spring").check_units()
    reference = NonlinearSpring(EqnEnv(), k3_units="N/m**2").check_units()
    (bad,) = found
    assert bad.term == "spring_k3*spring_x(t)**3"
    assert bad.units == (1, 2, -2, 0, 0, 0, 0) and bad.expected == (1, 1, -2, 0, 0, 0, 0)
    assert found == reference
    # the document still loads: the unit check reports, it does not refuse
    load_model_strict(document)
