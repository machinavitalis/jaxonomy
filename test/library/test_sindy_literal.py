# SPDX-License-Identifier: MIT

"""A SINDy block built from the model it holds: literal coefficients and
feature names, as a model document gives them.

- lists build the block as arrays do, and it runs the identified model;
- feature names are read by a closed grammar (pysindy's polynomial and
  Fourier names, alone or tensored), never by SymPy; a name outside it is
  refused naming the name;
- the strict loader takes such a block, and still refuses one that names a
  file or a custom basis function;
- a gradient through the block with respect to its input and its start
  matches finite differences.
"""

import copy
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.dashboard.serialization.from_model_json import (
    StrictLoadError,
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.library.sindy import SindyFeatureError, parse_feature
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

# The pendulum SINDy identifies from a driven swing (x0 = theta, x1 = omega,
# u0 = torque): theta' = omega, omega' = -9.806 sin(theta) - 0.4 omega + u.
BASE = ["x0", "x1", "u0"]
NAMES = ["1", "x0", "x1", "u0", "sin(1 x0)", "cos(1 x0)"]
COEFFICIENTS = [
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, -0.002, -0.4, 1.0, -9.806, 0.0],
]


def _pendulum_rhs(x, u):
    return np.array([x[1], -0.002 * x[0] - 0.4 * x[1] + u - 9.806 * np.sin(x[0])])


def _sindy(**kwargs):
    args = dict(
        coefficients=COEFFICIENTS,
        feature_names=NAMES,
        base_feature_names=BASE,
        initial_state=[2.0, 0.5],
        name="sindy",
    )
    args.update(kwargs)
    return library.Sindy(**args)


def _loop(u=0.3, **kwargs):
    b = jaxonomy.DiagramBuilder()
    sindy = b.add(_sindy(**kwargs))
    torque = b.add(library.Constant(u, name="torque"))
    b.connect(torque.output_ports[0], sindy.input_ports[0])
    return b.build(name="root")


def _final_state(diagram, t=1.0):
    context = diagram.create_context()
    r = jaxonomy.simulate(diagram, context, (0.0, t))
    return np.asarray(r.context[diagram["sindy"].system_id].continuous_state)


def _rk4(x, u, t, n=2000):
    h = t / n
    for _ in range(n):
        k1 = _pendulum_rhs(x, u)
        k2 = _pendulum_rhs(x + h / 2 * k1, u)
        k3 = _pendulum_rhs(x + h / 2 * k2, u)
        k4 = _pendulum_rhs(x + h * k3, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


# ---------------------------------------------------------------------------
# Literal coefficients
# ---------------------------------------------------------------------------


def test_lists_build_the_block_and_it_runs_the_identified_model():
    # A document gives lists; they used to fail with "'list' object has no
    # attribute 'tolist'".
    final = _final_state(_loop())
    expected = _rk4(np.array([2.0, 0.5]), 0.3, 1.0)
    np.testing.assert_allclose(final, expected, rtol=1e-4, atol=1e-5)


def test_arrays_and_lists_build_the_same_block():
    from_arrays = _final_state(
        _loop(
            coefficients=np.array(COEFFICIENTS),
            feature_names=np.array(NAMES),
            base_feature_names=np.array(BASE),
        )
    )
    np.testing.assert_array_equal(_final_state(_loop()), from_arrays)


def test_a_model_without_input_has_no_input_port():
    block = library.Sindy(
        coefficients=[[0.0, 1.0], [-1.0, 0.0]],
        feature_names=["x0", "x1"],
        base_feature_names=["x0", "x1"],
        has_control_input=False,
        initial_state=[1.0, 0.0],
        name="sindy",
    )
    assert not block.input_ports
    b = jaxonomy.DiagramBuilder()
    b.add(block)
    final = _final_state(b.build(), t=np.pi / 2)
    np.testing.assert_allclose(final, [0.0, -1.0], atol=1e-5)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"coefficients": [1.0, 2.0]}, "must be a matrix"),
        ({"feature_names": NAMES[:-1]}, "6 coefficient columns for 5 feature names"),
        ({"base_feature_names": ["x0"]}, "1 base feature names for 2 states"),
        ({"base_feature_names": "x0 x1 u0"}, "must be a list of strings"),
    ],
)
def test_coefficients_that_disagree_with_their_names_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _sindy(**kwargs)


# ---------------------------------------------------------------------------
# The feature grammar
# ---------------------------------------------------------------------------

# Names as pysindy 2 writes them for polynomial and Fourier libraries,
# generalized and tensored.
PYSINDY_NAMES = [
    "1", "x0", "u0", "x0^2", "x0 x1", "x0^2 u0", "x0 x1 u0", "x1^3",
    "sin(1 x0)", "cos(1 x1)", "sin(2 u0)", "cos(3 x0)",
    "1 sin(1 x0)", "x0 cos(1 x1)", "x0^2 sin(1 u0)", "x0 u0 cos(2 x0)",
]


def _sympy_features(names, x):
    sp = pytest.importorskip("sympy")
    symbols = sp.symbols(BASE)
    exprs = [sp.sympify(n.replace(" ", "*")) for n in names]
    return np.array([float(e.subs(dict(zip(symbols, x)))) for e in exprs])


def test_the_grammar_reads_pysindy_names_as_sympy_did():
    block = _sindy(
        coefficients=np.ones((2, len(PYSINDY_NAMES))),
        feature_names=PYSINDY_NAMES,
    )
    x = np.array([0.7, -1.3, 0.4])
    got = np.asarray(block.features_func(jnp.asarray(x)))
    np.testing.assert_allclose(got, _sympy_features(PYSINDY_NAMES, x), rtol=1e-12)


def test_custom_base_names_are_identifiers():
    factors = parse_feature("theta^2 sin(1 tau)", ["theta", "omega", "tau"])
    assert factors == (("pow", 0, 2), ("sin", 2, 1))


HOSTILE = [
    "__import__('os').system('true')",
    "exp(x0)",
    "x0**2",
    "x0*x1",
    "sin(x0)",
    "sin(1.5 x0)",
    "x9",
    "x0  x1",
    " x0",
    "lambda: 0",
    "x0^-1",
    "",
]


@pytest.mark.parametrize("name", HOSTILE)
def test_a_name_outside_the_grammar_is_refused_naming_it(name, monkeypatch):
    sympy = pytest.importorskip("sympy")

    def no_sympify(*args, **kwargs):
        raise AssertionError("sympify reached on a literal SINDy block")

    monkeypatch.setattr(sympy, "sympify", no_sympify)
    with pytest.raises(SindyFeatureError) as info:
        _sindy(feature_names=NAMES[:-1] + [name])
    assert repr(name) in str(info.value)


def test_a_base_name_that_is_not_an_identifier_is_refused():
    with pytest.raises(SindyFeatureError, match="'x0\\)' is not an identifier"):
        _sindy(base_feature_names=["x0)", "x1", "u0"], feature_names=["1"] * 6)


# ---------------------------------------------------------------------------
# The strict loader
# ---------------------------------------------------------------------------


def _document():
    model, _ = convert(_loop())
    return json.loads(json.dumps(model.to_dict()))


def _sindy_node(document):
    return next(n for n in document["diagram"]["nodes"] if n["type"] == "core.SINDy")


def test_the_strict_loader_takes_a_sindy_block_that_holds_its_model(monkeypatch):
    sympy = pytest.importorskip("sympy")

    def no_sympify(*args, **kwargs):
        raise AssertionError("sympify reached during a strict load")

    monkeypatch.setattr(sympy, "sympify", no_sympify)
    document = _document()
    strict = load_model_strict(copy.deepcopy(document)).diagram
    permissive = load_model(copy.deepcopy(document)).diagram
    np.testing.assert_array_equal(_final_state(strict), _final_state(permissive))
    np.testing.assert_array_equal(_final_state(strict), _final_state(_loop()))


@pytest.mark.parametrize(
    "field, value",
    [
        ("file_name", {"value": "pend.csv", "is_string": True}),
        ("pretrained_file_path", {"value": "model.json", "is_string": True}),
        ("custom_basis_functions", {"value": "[lambda x: x]"}),
    ],
)
def test_the_strict_loader_refuses_a_sindy_block_that_names_a_file_or_code(field, value):
    document = _document()
    _sindy_node(document)["parameters"][field] = value
    with pytest.raises(StrictLoadError, match=rf"carries \['{field}'\]"):
        load_model_strict(document)


def test_the_strict_loader_refuses_a_sindy_block_with_no_model():
    document = _document()
    del _sindy_node(document)["parameters"]["coefficients"]
    with pytest.raises(StrictLoadError, match=r"core.SINDy without \['coefficients'\]"):
        load_model_strict(document)


def test_the_strict_loader_refuses_a_feature_outside_the_grammar():
    document = _document()
    hostile = "__import__('os').system('true')"
    names = NAMES[:-1] + [hostile]
    _sindy_node(document)["parameters"]["feature_names"] = {"value": json.dumps(names)}
    with pytest.raises(Exception) as info:
        load_model_strict(document)
    text = repr(info.value) + repr(getattr(info.value, "__cause__", None))
    assert "outside the feature grammar" in text


# ---------------------------------------------------------------------------
# Gradient
# ---------------------------------------------------------------------------


def test_a_gradient_through_the_block_matches_finite_differences():
    diagram = _loop()
    sindy, torque = diagram["sindy"], diagram["torque"]
    base = diagram.create_context()
    options = SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12)

    def final_theta(u, x0):
        ctx = base.with_subcontext(
            torque.system_id, base[torque.system_id].with_parameters({"value": u})
        )
        ctx = ctx.with_subcontext(
            sindy.system_id, ctx[sindy.system_id].with_continuous_state(x0)
        )
        r = jaxonomy.simulate(diagram, ctx, (0.0, 1.0), options=options)
        return r.context[sindy.system_id].continuous_state[0]

    u, x0 = jnp.array(0.3), jnp.array([2.0, 0.5])
    du, dx0 = jax.grad(final_theta, argnums=(0, 1))(u, x0)
    eps = 1e-5
    fd_u = (final_theta(u + eps, x0) - final_theta(u - eps, x0)) / (2 * eps)
    fd_x0 = np.array([
        (final_theta(u, x0.at[i].add(eps)) - final_theta(u, x0.at[i].add(-eps)))
        / (2 * eps)
        for i in range(2)
    ])
    assert float(du) != 0.0
    np.testing.assert_allclose(float(du), float(fd_u), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dx0), fd_x0, rtol=1e-5)
