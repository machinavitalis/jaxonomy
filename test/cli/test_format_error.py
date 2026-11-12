# SPDX-License-Identifier: MIT

"""The CLI's error formatter drops the JAX runtime error a failure chains to,
so its internal stack trace does not reach the user."""

import jax

from jaxonomy.cli.run_jaxonomy import _format_error


def test_format_error_drops_a_chained_jax_runtime_error():
    inner = jax.errors.JaxRuntimeError("internal stack")
    outer = ValueError("model failed")
    outer.__cause__ = inner
    assert _format_error(outer) == "ValueError: model failed"
    assert outer.__cause__ is None


def test_format_error_keeps_other_causes():
    outer = ValueError("model failed")
    outer.__cause__ = KeyError("x")
    assert _format_error(outer) == "ValueError: model failed"
    assert isinstance(outer.__cause__, KeyError)
