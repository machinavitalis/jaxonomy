# SPDX-License-Identifier: MIT

"""Importing jaxonomy compiles nothing and leaves its heavy parts for first use (the scientific-Python norm, SPEC 1:
small one-off values as NumPy, heavy submodules loaded by PEP 562's module ``__getattr__``), and every public name
still resolves."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

_IMPORT = textwrap.dedent('''
    import json, sys
    import jax, jax.monitoring
    compiled = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda name, secs, **kw: compiled.append(kw.get("fun_name")) if name == "/jax/core/compile/backend_compile_duration" else None)
    import jaxonomy
    heavy = ["jaxonomy.library", "jaxonomy.cli", "jaxonomy.acausal", "jaxonomy.dashboard", "sympy"]
    loaded = [m for m in heavy if m in sys.modules]
    missing = [n for n in jaxonomy.__all__ if n not in dir(jaxonomy)]
    resolved = {n: getattr(jaxonomy, n).__name__ for n in ("linearize", "trajopt", "load_model", "discretize")}
    library = jaxonomy.library.Gain.__name__   # a submodule as an attribute, loaded on use
    print(json.dumps({"compiled": compiled, "loaded": loaded, "missing": missing, "resolved": resolved, "library": library}))
''')


def test_importing_jaxonomy_compiles_nothing_and_loads_its_heavy_parts_on_use():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), p] if (p := os.environ.get("PYTHONPATH")) else [str(ROOT)]))
    out = subprocess.run([sys.executable, "-c", _IMPORT], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["compiled"] == [], seen  # was 29: BDF's constants, the rotations' and four models' defaults
    assert seen["loaded"] == [], seen
    assert seen["missing"] == [], seen
    assert seen["resolved"] == {"linearize": "linearize", "trajopt": "trajopt", "load_model": "load_model",
                                "discretize": "discretize"}
    assert seen["library"] == "Gain"


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_bdfs_coefficients_are_the_bits_jaxs_ops_give_in_each_dtype(x64):
    import jax

    with jax.enable_x64(x64):
        import jax.numpy as jnp

        from jaxonomy.backend._jax.bdf import MAX_ORDER, _coefficient

        kappa = jnp.array([0, -0.1850, -1 / 9, -0.0823, -0.0415, 0])
        gamma = jnp.hstack((0, jnp.cumsum(1 / jnp.arange(1, MAX_ORDER + 1))))
        expected = {"kappa": kappa, "gamma": gamma, "alpha": (1 - kappa) * gamma,
                    "error_const": kappa * gamma + 1 / jnp.arange(1, MAX_ORDER + 2)}
        for name, want in expected.items():
            got = _coefficient(name)
            assert got.dtype == want.dtype, name
            assert np.asarray(got).tobytes() == np.asarray(want).tobytes(), name
