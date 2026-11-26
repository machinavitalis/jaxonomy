# SPDX-License-Identifier: MIT
"""``Expression``: a formula over a block's inputs and parameters.

The formula is parsed with ``ast`` against a whitelist and evaluated by walking
the checked tree with the backend's array operations; nothing is compiled to
code or run. Covered here: a truth table (eagerly and under ``jit``), a
gradient through a parameter, an input and a conditional, a vector input (and
``vmap`` over a batch of them), a comparison's switching instant located as an
event, each refusal with the offending node and its column, and the names a
block may take.
"""

from __future__ import annotations

import ast
import builtins
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.library import (
    Constant,
    Expression,
    ExpressionError,
    Integrator,
    Ramp,
    ZeroOrderHold,
)
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _wired(expression, inputs, parameters=None):
    """A diagram feeding each named input from a Constant; returns the
    diagram, its context, the sources by name and the block."""
    b = jaxonomy.DiagramBuilder()
    sources = {
        name: b.add(Constant(jnp.asarray(value, dtype=jnp.float64), name=f"src_{name}"))
        for name, value in inputs.items()
    }
    block = b.add(
        Expression(expression, input_names=tuple(inputs), parameters=parameters, name="expr")
    )
    for i, name in enumerate(inputs):
        b.connect(sources[name].output_ports[0], block.input_ports[i])
    diagram = b.build()
    return diagram, diagram.create_context(), sources, block


def _output(ctx, sources, block, **values):
    for name, value in values.items():
        src = sources[name]
        ctx = ctx.with_subcontext(src.system_id, ctx[src.system_id].with_parameter("value", value))
    return block.output_ports[0].eval(ctx)


# --- a truth table --------------------------------------------------------------------------------

_ROWS = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]

_TABLE = {
    "a and b": [0, 0, 0, 1],
    "a or b": [0, 1, 1, 1],
    "(a or b) and not (a and b)": [0, 1, 1, 0],
    "not a": [1, 1, 0, 0],
    "a > 0.5 and b <= 0.5": [0, 0, 1, 0],
    "0 < a + b < 2": [0, 1, 1, 0],
    "a == b": [1, 0, 0, 1],
    "a != b": [0, 1, 1, 0],
    "10 if a >= 0.5 else 20": [20, 20, 10, 10],
    # the engine journey's code block, as one formula
    "(3 if b > 0.5 else 1) if a > 0.5 else (2 if b > 0.5 else 0)": [0, 2, 1, 3],
}


@pytest.mark.parametrize("expression", sorted(_TABLE))
def test_outputs_match_a_truth_table(expression):
    _, ctx, sources, block = _wired(expression, {"a": 0.0, "b": 0.0})
    got = [float(_output(ctx, sources, block, a=a, b=b)) for a, b in _ROWS]
    assert got == [float(v) for v in _TABLE[expression]]


@pytest.mark.parametrize("expression", sorted(_TABLE))
def test_the_truth_table_holds_under_jit(expression):
    _, ctx, sources, block = _wired(expression, {"a": 0.0, "b": 0.0})
    table = jax.jit(lambda a, b: _output(ctx, sources, block, a=a, b=b))
    got = [float(table(jnp.float64(a), jnp.float64(b))) for a, b in _ROWS]
    assert got == [float(v) for v in _TABLE[expression]]


@pytest.mark.parametrize("expression", ["5 if u > 2.5 else -1", "u > 0.5 and u < 2", "2 * 3", "u"])
def test_the_output_is_a_real_number(expression):
    """As Simulink's Fcn gives a double: an integer or true/false result is given as a float, so it feeds an
    integrator; a float input keeps its precision."""
    _, ctx, sources, block = _wired(expression, {"u": 1.0})
    y = _output(ctx, sources, block, u=jnp.float64(3.0))
    assert jnp.issubdtype(y.dtype, jnp.floating), y.dtype
    _, ctx32, sources32, block32 = _wired("u * 2", {"u": 1.0})
    y32 = _output(ctx32, sources32, block32, u=jnp.float32(3.0))
    assert y32.dtype == jnp.float32


def test_functions_and_arithmetic_match_numpy():
    expression = "k * u ** 2 - sqrt(abs(u)) / 2 + atan2(u, k) + max(u, 0) * min(u, k) + log10(k) * exp(-u)"
    _, ctx, sources, block = _wired(expression, {"u": 0.0}, parameters={"k": 3.0})
    for u in (-1.5, 0.25, 2.0):
        want = (
            3.0 * u**2 - np.sqrt(abs(u)) / 2 + np.arctan2(u, 3.0)
            + max(u, 0) * min(u, 3.0) + np.log10(3.0) * np.exp(-u)
        )
        assert float(_output(ctx, sources, block, u=u)) == pytest.approx(want, rel=1e-12)


# --- a gradient -----------------------------------------------------------------------------------


def test_the_gradient_through_an_input_and_a_parameter():
    _, ctx, sources, block = _wired("k * u ** 2 + sin(u)", {"u": 0.0}, parameters={"k": 3.0})

    def of_u(u):
        return _output(ctx, sources, block, u=u)

    def of_k(k):
        c = ctx.with_subcontext(block.system_id, ctx[block.system_id].with_parameter("k", k))
        return _output(c, sources, block, u=jnp.float64(0.7))

    assert float(jax.grad(of_u)(jnp.float64(0.7))) == pytest.approx(2 * 3.0 * 0.7 + np.cos(0.7), rel=1e-12)
    assert float(jax.grad(of_k)(jnp.float64(3.0))) == pytest.approx(0.7**2, rel=1e-12)


def test_the_gradient_follows_the_branch_a_conditional_takes():
    _, ctx, sources, block = _wired("u if u > 0 else -2 * u", {"u": 0.0})
    grad = jax.grad(lambda u: _output(ctx, sources, block, u=u))
    assert float(grad(jnp.float64(1.5))) == 1.0
    assert float(grad(jnp.float64(-1.0))) == -2.0


def test_a_comparison_has_no_gradient():
    _, ctx, sources, block = _wired("u > 0", {"u": 0.0})
    grad = jax.grad(lambda u: _output(ctx, sources, block, u=u).astype(jnp.float64))
    assert float(grad(jnp.float64(0.3))) == 0.0


# --- a vector input -------------------------------------------------------------------------------


def test_a_vector_input_is_computed_element_by_element():
    _, ctx, sources, block = _wired(
        "max(u, lo) * g if u < hi else hi", {"u": [0.0, 0.0, 0.0, 0.0]},
        parameters={"lo": 0.0, "g": [1.0, 2.0, 3.0, 4.0], "hi": 3.0},
    )
    y = _output(ctx, sources, block, u=jnp.array([-1.0, 0.5, 2.0, 5.0]))
    assert y.shape == (4,)
    np.testing.assert_array_equal(np.asarray(y), [0.0, 1.0, 6.0, 3.0])


def test_vmap_over_a_batch_of_vector_inputs():
    _, ctx, sources, block = _wired("tanh(u) * k", {"u": [0.0, 0.0, 0.0]}, parameters={"k": 2.0})
    batch = jnp.linspace(-2.0, 2.0, 15).reshape(5, 3)
    y = jax.vmap(lambda u: _output(ctx, sources, block, u=u))(batch)
    assert y.shape == (5, 3)
    np.testing.assert_allclose(np.asarray(y), 2.0 * np.tanh(np.asarray(batch)), rtol=1e-14)


# --- the switching instant ------------------------------------------------------------------------


def test_a_comparison_read_by_an_integrator_switches_at_its_crossing():
    """A ramp crossing 2.5 selects the integrator's rate: the event is located at
    t = 2.5, and the integral is -2.5 + 5 * 2.5 = 10 at t = 5."""
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="ramp"))
    rate = b.add(
        Expression(
            "up if u > limit else down", input_names=("u",),
            parameters={"up": 5.0, "down": -1.0, "limit": 2.5}, name="rate",
        )
    )
    plant = b.add(Integrator(0.0, name="plant"))
    b.connect(ramp.output_ports[0], rate.input_ports[0])
    b.connect(rate.output_ports[0], plant.input_ports[0])
    diagram = b.build()
    results = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 5.0),
        options=SimulatorOptions(record_event_times=True, max_major_steps=50),
        recorded_signals={"y": plant.output_ports[0]},
    )
    assert rate.has_zero_crossing_events
    fired = np.asarray(results.event_times[0])
    assert len(fired) >= 1
    assert abs(float(fired[0]) - 2.5) <= 1e-9
    assert float(np.asarray(results.outputs["y"])[-1]) == pytest.approx(10.0, rel=1e-6)


def test_an_expression_read_only_at_samples_declares_no_event():
    """As a Comparator: only its value at the samples matters, so an event
    would only add samples."""
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="ramp"))
    rate = b.add(Expression("u > 0.5", input_names=("u",), name="rate"))
    held = b.add(ZeroOrderHold(0.1, name="held"))
    b.connect(ramp.output_ports[0], rate.input_ports[0])
    b.connect(rate.output_ports[0], held.input_ports[0])
    diagram = b.build()
    diagram.create_context()
    assert not rate.has_zero_crossing_events


# --- refusals: the node and its column ------------------------------------------------------------

_REFUSED = {
    # text: (node, line, column, what the message says)
    "u + np.pi": ("Attribute", 1, 5, "an attribute access"),
    "u.real": ("Attribute", 1, 1, "an attribute access"),
    "u[0]": ("Subscript", 1, 1, "an index or slice"),
    "import os": ("Import", 1, 1, "an import"),
    "from os import path": ("ImportFrom", 1, 1, "an import"),
    "lambda x: x": ("Lambda", 1, 1, "a lambda"),
    "u + w": ("Name", 1, 5, "'w' is not an input or parameter"),
    "2 * foo(u)": ("Call", 1, 5, "a call to 'foo' is not allowed"),
    "__import__('os')": ("Call", 1, 1, "a call to '__import__' is not allowed"),
    "eval('u')": ("Call", 1, 1, "a call to 'eval' is not allowed"),
    "jnp.sin(u)": ("Attribute", 1, 1, "an attribute access"),
    "sin(u, u)": ("Call", 1, 1, "sin() takes 1 argument"),
    "sin(x=u)": ("keyword", 1, 5, "a keyword argument"),
    "u + 'two'": ("Constant", 1, 5, "a str literal"),
    "True": ("Constant", 1, 1, "a true/false literal"),
    "u @ u": ("BinOp", 1, 1, "the operator '@'"),
    "u // 2": ("BinOp", 1, 1, "the operator '//'"),
    "u is None": ("Compare", 1, 1, "the comparison 'is'"),
    "[u, u]": ("List", 1, 1, "a list"),
    "(y := u)": ("NamedExpr", 1, 2, "an assignment expression"),
    "y = u": ("Assign", 1, 1, "a statement"),
    "u\n+ v": ("Expr", 2, 1, "a statement"),
    "u +": ("SyntaxError", 1, 4, "not valid syntax"),
    # another language's operators, named at their own column with what a formula writes instead
    "3 if u > 0.5 && v > 0.5 else 0": ("operator", 1, 14, "write and"),
    "u || v": ("operator", 1, 3, "write or"),
    "!u": ("operator", 1, 1, "write not"),
    "u ? 1 : 0": ("operator", 1, 3, "write a if condition else b"),
    "u ~= v": ("operator", 1, 3, "write !="),
    "sin": ("Name", 1, 1, "'sin' is a function"),
    "u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u ** u": (
        "BinOp", 1, 1, "nested more than",
    ),
}


@pytest.mark.parametrize("text", sorted(_REFUSED))
def test_a_refusal_names_the_node_and_its_column(text):
    node, line, column, says = _REFUSED[text]
    with pytest.raises(ExpressionError) as exc:
        Expression(text, input_names=("u", "v"), name="code")
    error = exc.value
    assert (error.node, error.line, error.column) == (node, line, column), str(error)
    assert says in error.reason, error.reason
    assert error.expression == text
    message = str(error)
    assert "'code'" in message and f"column {column}" in message and node in message, message
    assert error.parameter_name == "expression"


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "text, column",
    [("9**9**9", 1), ("2**10**10", 1), ("u ** (9**9**9)", 7), ("999999999**999999", 1)],
)
def test_a_power_tower_is_refused_at_once_at_its_node(text, column):
    """A constant part is computed in floating point: a tower overflows at once and is refused as not finite, where
    Python's exact integer power would have taken forever."""
    started = time.perf_counter()
    with pytest.raises(ExpressionError) as exc:
        Expression(text, input_names=("u",), name="code")
    assert time.perf_counter() - started < 5.0
    assert (exc.value.node, exc.value.column) == ("BinOp", column), str(exc.value)
    assert "is not a finite number" in exc.value.reason


def test_a_power_whose_value_fits_is_built():
    _, ctx, sources, block = _wired("u ** 9**9 + 2 ** 10", {"u": 0.0})
    assert float(_output(ctx, sources, block, u=1.0)) == 1.0 + 1024.0


def test_a_long_expression_is_refused_before_it_is_parsed():
    with pytest.raises(ExpressionError, match="characters; the limit is"):
        Expression(" + ".join(["u"] * 600), input_names=("u",))


def test_a_non_ascii_character_is_refused_at_its_column():
    with pytest.raises(ExpressionError) as exc:
        Expression("u × 2", input_names=("u",))
    assert (exc.value.node, exc.value.column) == ("character", 3)


@pytest.mark.parametrize(
    "inputs, parameters, says",
    [
        (("u", "u"), None, "'u' is named twice"),
        (("u",), {"u": 1.0}, "'u' is named twice"),
        (("sin",), None, "'sin' is reserved"),
        (("if",), None, "'if' is reserved"),
        (("u",), {"expression": 1.0}, "'expression' is reserved"),
        (("2u",), None, "'2u' is not a name"),
        (("u",), {"k": "fast"}, "parameter 'k' is a number or an array of numbers"),
    ],
)
def test_the_names_a_block_takes(inputs, parameters, says):
    with pytest.raises(ExpressionError, match=says):
        Expression("1", input_names=inputs, parameters=parameters)


def test_nothing_is_compiled_or_run(monkeypatch):
    """The formula is parsed (``compile`` with ``PyCF_ONLY_AST``, which is what
    ``ast.parse`` calls) and walked; ``eval``, ``exec`` and a ``compile`` that
    makes code are never called."""
    calls = []

    def refuse(name, real):
        def guarded(*args, **kwargs):
            flags = kwargs.get("flags", args[3] if len(args) > 3 else 0)
            if name == "compile" and flags & ast.PyCF_ONLY_AST:
                return real(*args, **kwargs)
            calls.append(name)
            return real(*args, **kwargs)

        return guarded

    for name in ("eval", "exec", "compile"):
        monkeypatch.setattr(builtins, name, refuse(name, getattr(builtins, name)))
    _, ctx, sources, block = _wired("(3 if b > 0.5 else 1) if a > 0.5 else 2 * sin(a)", {"a": 0.0, "b": 0.0})
    y = _output(ctx, sources, block, a=1.0, b=1.0)
    monkeypatch.undo()
    assert float(y) == 3.0
    assert calls == []
