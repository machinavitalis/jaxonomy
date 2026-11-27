# SPDX-License-Identifier: MIT

"""A tuning's programs are kept by structure, its numbers their arguments: a
second solve in one tuner runs the programs it compiled, and a second tuning
of the same structure, its plant's numbers changed, loads every program from
the persistent compilation cache and compiles none; with a step target, the
step loop's context its objective's argument too, its solve compiles none."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import jax
import jax.monitoring
import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import library as lib
from jaxonomy.optimization.pid_autotuning import AutoTuner, _padded_grid
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

ROOT = Path(__file__).resolve().parents[2]


def _motor(scale=1.0):
    R, L, Kt, Ke, J, b = 1.0, 0.5 * scale, 0.05, 0.05, 0.01 * scale, 0.001
    A = np.array([[-R / L, -Ke / L], [Kt / J, -b / J]])
    return lib.LTISystem(A, np.array([[1.0 / L], [0.0]]), np.array([[0.0, 1.0]]), np.array([[0.0]]), name="plant")


def _tuner(scale=1.0, step=False):
    from jaxonomy.optimization import StepTarget

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not step:
            return AutoTuner(_motor(scale), n=100.0, sim_time=2.0, Ms=1.4, Mt=1.4, structure="PID",
                             pid_gains_0=[0.5, 1.0, 0.01], pid_gains_upper_bounds=[20.0, 100.0, 1.0])
        # A step target on a plant given as a diagram and its operating point (the tuner linearises it), as a model is.
        import jaxonomy

        b = jaxonomy.DiagramBuilder()
        m = b.add(_motor(scale))
        b.export_input(m.input_ports[0])
        b.export_output(m.output_ports[0])
        return AutoTuner(b.build(name="motor"), n=100.0, sim_time=2.0, Ms=1.4, Mt=1.4, structure="PID",
                         x_op=jnp.zeros(2), u_op=jnp.array(0.0), pid_gains_0=[0.5, 1.0, 0.01],
                         pid_gains_upper_bounds=[20.0, 100.0, 1.0],
                         step=StepTarget(final_value=1.0, initial_value=0.0, x0=np.zeros(2)))


def test_a_padded_grid_gives_the_grids_own_constraints_and_their_gradient_to_rounding():
    t = _tuner()
    grid = jnp.asarray(t.omega_grid)[:300]  # 300 points, padded to 512
    padded = _padded_grid(grid)
    assert padded.shape == (512,) and np.all(np.asarray(padded[300:]) == float(grid[-1]))
    p = jnp.array([2.0, 1.5, 0.3])
    v = t._values()
    np.testing.assert_array_equal(t._constraints_at(p, padded, v), t._constraints_at(p, grid, v))
    jac = jax.jacfwd(lambda q, g: t._constraints_at(q, g, v))
    # The same peaks; their gradient as the grid's own to its last bits (XLA reduces an array of another length in
    # another order).
    np.testing.assert_allclose(jac(p, padded), jac(p, grid), rtol=1e-12, atol=0)


def test_a_second_solve_in_one_tuner_compiles_nothing():
    t = _tuner()
    compiled = []
    listener = lambda name, secs, **kw: compiled.append(kw.get("fun_name")) if name == "/jax/core/compile/backend_compile_duration" else None  # noqa: E731
    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        x0 = jnp.asarray(t._full(t.pid_gains_0[: t._nvar]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = t._solve(x0, jnp.asarray(t.omega_grid))
            n = len(compiled)
            # The next solve, from its own start on a grid refined to a few more points (as tune() does).
            grid = np.unique(np.concatenate([np.asarray(t.omega_grid), np.asarray(t.omega_grid)[:7] * 1.001]))
            t._solve(jnp.asarray(first.x), jnp.asarray(grid))
        assert compiled[n:] == [], compiled[n:]
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)


_SECOND_TUNING = textwrap.dedent('''
    import json, os, sys, traceback, warnings
    warnings.filterwarnings("ignore")
    import jax, jax.monitoring, numpy as np
    events, hit = [], {"now": False}
    def on_event(name, **kw):
        if name == "/jax/compilation_cache/cache_hits":
            hit["now"] = True
    def on_duration(name, secs, **kw):
        if name == "/jax/core/compile/backend_compile_duration":
            solving = any(f.name == "_solve" and f.filename.endswith("pid_autotuning.py") for f in traceback.extract_stack())
            events.append((kw.get("fun_name"), hit["now"], solving))
            hit["now"] = False
    jax.monitoring.register_event_listener(on_event)
    jax.monitoring.register_event_duration_secs_listener(on_duration)
    sys.path.insert(0, sys.argv[1])
    from test_tuning_compiles_once import _tuner
    step = sys.argv[2] == "step"
    _tuner(1.0, step).tune()
    n = len(events)
    gains, _ = _tuner(1.3, step).tune()  # the same structure, its plant's numbers changed (a version a commit changed)
    print(json.dumps({"compiled": [f for f, loaded, _ in events[n:] if not loaded],
                      "solve_compiled": [f for f, loaded, solving in events[n:] if solving and not loaded],
                      "loaded": [f for f, loaded, _ in events[n:] if loaded]}))
''')


@pytest.mark.parametrize("step", [False, True], ids=["frequency", "step"])
def test_a_second_tuning_of_one_structure_compiles_nothing(tmp_path, step):
    # The persistent cache is set as a process starts (JAX fixes it at its first compile): in a process of its own.
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(tmp_path / "cache"), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
               PYTHONPATH=os.pathsep.join([str(ROOT), env_path] if (env_path := os.environ.get("PYTHONPATH")) else [str(ROOT)]))
    out = subprocess.run([sys.executable, "-c", _SECOND_TUNING, str(Path(__file__).parent), "step" if step else "plain"], env=env, capture_output=True,
                         text=True, timeout=600, cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["solve_compiled"] == [], seen
    if not step:
        assert seen["compiled"] == [], seen
    # A step tuning's plant, a diagram, is linearised (``linearize`` bakes its context) and its design checked on a
    # simulation of the step whose auto method estimates the plant's stiffness; those compile outside the solve.
    assert {"jit(_step_objective_at)" if step else "jit(_objective_at)", "jit(constraints)"} <= set(seen["loaded"]), seen
