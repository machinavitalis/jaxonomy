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


def _fresh(code):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), p] if (p := os.environ.get("PYTHONPATH")) else [str(ROOT)]))
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_public_name_is_listed_and_seen_by_static_tools():
    import ast

    import jaxonomy

    lazy = set(jaxonomy._LAZY)
    assert lazy <= set(jaxonomy.__all__) and set(jaxonomy.__all__) <= set(dir(jaxonomy))
    # Each name loaded on use is imported under ``if TYPE_CHECKING:``, so a type checker and an editor see it.
    tree = ast.parse((ROOT / "jaxonomy" / "__init__.py").read_text())
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for stmt in node.body:
                guarded |= {a.asname or a.name for a in getattr(stmt, "names", [])}
    assert lazy | {"acausal", "library"} <= guarded, sorted(lazy | {"acausal", "library"} - guarded)


def test_star_import_and_the_librarys_import_forms_all_work_in_a_fresh_process():
    seen = _fresh("""
        import json
        ns = {}
        exec("from jaxonomy import *", ns)
        import jaxonomy
        star = sorted(set(jaxonomy.__all__) - set(ns))
        import jaxonomy.library as lib
        from jaxonomy.library import Gain
        print(json.dumps({"star_missing": star, "lib": lib.Integrator.__name__, "from": Gain.__name__}))
    """)
    assert seen == {"star_missing": [], "lib": "Integrator", "from": "Gain"}
    touched = _fresh("""
        import json, sys, jaxonomy
        before = "jaxonomy.library" in sys.modules
        block = jaxonomy.library.Gain(2.0)       # the first touch loads it
        print(json.dumps({"before": before, "after": "jaxonomy.library" in sys.modules, "block": type(block).__name__}))
    """)
    assert touched == {"before": False, "after": True, "block": "Gain"}


def test_a_library_block_round_trips_through_cloudpickle_by_reference(tmp_path):
    pytest.importorskip("cloudpickle")
    blob = tmp_path / "block.pkl"
    _fresh(f"""
        import json, cloudpickle, jaxonomy
        block = jaxonomy.library.Gain(2.5, name="g")
        open({str(blob)!r}, "wb").write(cloudpickle.dumps(block))
        print(json.dumps({{}}))
    """)
    back = _fresh(f"""
        import json, sys, pickle
        block = pickle.loads(open({str(blob)!r}, "rb").read())   # by reference: the class is imported by its module's name
        print(json.dumps({{"type": type(block).__module__ + "." + type(block).__qualname__, "name": block.name,
                           "gain": float(block.dynamic_parameters["gain"].get())}}))
    """)
    assert back == {"type": "jaxonomy.library.math_ops.Gain", "name": "g", "gain": 2.5}


@pytest.mark.parametrize("x64", ["1", "0"], ids=["float64", "float32"])
def test_the_batterys_state_of_charge_points_are_jaxs_linspace_bit_for_bit(x64):
    env = dict(os.environ, JAX_ENABLE_X64=x64,
               PYTHONPATH=os.pathsep.join([str(ROOT), p] if (p := os.environ.get("PYTHONPATH")) else [str(ROOT)]))
    code = textwrap.dedent('''
        import inspect, json, numpy as np, jax.numpy as jnp
        from jaxonomy.models.battery_ecm import Battery
        default = inspect.signature(Battery).parameters["soc_points"].default
        want = np.asarray(jnp.linspace(0, 1, 11))
        print(json.dumps({"numpy": type(default).__module__ == "numpy", "dtype": str(default.dtype), "want": str(want.dtype),
                          "same": default.tobytes() == want.tobytes()}))
    ''')
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["numpy"] and seen["dtype"] == seen["want"] and seen["same"], seen
