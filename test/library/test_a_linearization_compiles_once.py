# SPDX-License-Identifier: MIT

"""A linearization's programs take the model's context and its operating
point as arguments: a second linearization of the same structure, the
model's numbers and operating point changed, loads every program from the
persistent compilation cache and compiles none."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

ROOT = Path(__file__).resolve().parents[2]

_SECOND_LINEARIZATION = textwrap.dedent('''
    import json, warnings
    warnings.filterwarnings("ignore")
    import jax, jax.monitoring, numpy as np
    import jaxonomy
    from jaxonomy import library as lib
    events, hit = [], {"now": False}
    def on_event(name, **kw):
        if name == "/jax/compilation_cache/cache_hits":
            hit["now"] = True
    def on_duration(name, secs, **kw):
        if name == "/jax/core/compile/backend_compile_duration":
            events.append((kw.get("fun_name"), hit["now"]))
            hit["now"] = False
    jax.monitoring.register_event_listener(on_event)
    jax.monitoring.register_event_duration_secs_listener(on_duration)

    def linearized(scale, x0):
        R, L, Kt, Ke, J, b = 1.0, 0.5 * scale, 0.05, 0.05, 0.01 * scale, 0.001
        A = np.array([[-R / L, -Ke / L], [Kt / J, -b / J]])
        builder = jaxonomy.DiagramBuilder()
        plant = builder.add(lib.LTISystem(A, np.array([[1.0 / L], [0.0]]), np.array([[0.0, 1.0]]), np.array([[0.0]]), name="plant"))
        builder.export_input(plant.input_ports[0])
        builder.export_output(plant.output_ports[0])
        motor = builder.build(name="motor")
        with motor.input_ports[0].fixed(0.0):
            context = motor.create_context()
            context = context.with_subcontext(plant.system_id, context[plant.system_id].with_continuous_state(np.asarray(x0)))
            return jaxonomy.linearize(motor, context), A

    linearized(1.0, [0.0, 0.0])
    n = len(events)
    lin, A = linearized(1.3, [0.1, 0.2])  # the same structure, its numbers and operating point changed
    print(json.dumps({"compiled": [f for f, loaded in events[n:] if not loaded], "loaded": [f for f, loaded in events[n:] if loaded],
                      "A": np.asarray(lin.A).tolist(), "A_plant": A.tolist()}))
''')


def test_a_second_linearization_of_one_structure_compiles_nothing(tmp_path):
    # The persistent cache is set as a process starts (JAX fixes it at its first compile): in a process of its own.
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(tmp_path / "cache"), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
               PYTHONPATH=os.pathsep.join([str(ROOT), env_path] if (env_path := os.environ.get("PYTHONPATH")) else [str(ROOT)]))
    out = subprocess.run([sys.executable, "-c", _SECOND_LINEARIZATION], env=env, capture_output=True, text=True, timeout=600,
                         cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["compiled"] == [], seen
    assert {"jit(f)", "jit(_jvp_to_ss)"} <= set(seen["loaded"]), seen
    # The second model's own A, not the first's.
    assert seen["A"] == seen["A_plant"]
