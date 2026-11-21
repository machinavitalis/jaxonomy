# SPDX-License-Identifier: MIT

"""A model built the same way in two processes compiles to the same programs,
so a persistent compilation cache filled by one serves the other.

JAX keys a cached executable on its program: a constant that differed
between two identical builds (an object's id, a set's iteration order under
another ``PYTHONHASHSEED``) would make every new process compile again. Two
fresh processes with different hash seeds share one cache directory here:
the second compiles nothing and writes nothing, for a block diagram, an
acausal string of identical cells (its equations evaluated per cell shape)
and a vectorised batch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

_CHILD = r'''
import json, os, sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.monitoring as mon
seen = {"hits": 0, "misses": 0}
def _event(name, **kw):
    if name.endswith("/cache_hits"): seen["hits"] += 1
    elif name.endswith("/cache_misses"): seen["misses"] += 1
mon.register_event_listener(_event)
import numpy as np
import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.component_library import electrical as elec
from jaxonomy.acausal.component_library.battery import BatteryCellECM, battery_pack
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions, simulate_batch
cache = sys.argv[1]
jaxonomy.enable_persistent_jit_cache(cache)
before = len(os.listdir(cache))

# A loop of blocks.
b = jaxonomy.DiagramBuilder()
r = b.add(lib.Step(0.0, 1.0, 0.1, name="r")); e = b.add(lib.Adder(2, operators="+-", name="e"))
c = b.add(lib.PID(kp=2.0, ki=1.0, kd=0.1, n=100.0, name="pid"))
p = b.add(lib.TransferFunction([1.0], [0.5, 1.0], name="plant"))
b.connect(r.output_ports[0], e.input_ports[0]); b.connect(p.output_ports[0], e.input_ports[1])
b.connect(e.output_ports[0], c.input_ports[0]); b.connect(c.output_ports[0], p.input_ports[0])
d = b.build()
loop = jaxonomy.simulate(d, d.create_context(), (0.0, 2.0), recorded_signals={"y": p.output_ports[0]})
gains = np.linspace(1.0, 3.0, 4)
batch = simulate_batch(d, (0.0, 2.0), {"pid.kp": gains}, options=SimulatorOptions(max_major_steps=200),
                       recorded_signals={"y": p.output_ports[0]},
                       results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1),
                       use_vmap=True)

# A string of identical acausal cells.
ev, ad = EqnEnv(), AcausalDiagram()
pack = battery_pack(ev, ad, 1, 9, lambda ev_, name: BatteryCellECM(
    ev_, name=name, R0=0.02, R1=0.015, C1=2000.0, capacity_Ah=3.0, ocv_soc=(0.0, 0.5, 1.0),
    ocv_volts=(3.0, 3.7, 4.2), initial_soc=0.9, initial_soc_fixed=True, initial_v_rc=0.0,
    initial_v_rc_fixed=True))
load = elec.CurrentSource(ev, name="load", i=3.0); ground = elec.Ground(ev, name="ground")
volts = elec.VoltageSensor(ev, name="v")
pack.connect_pos(ad, load, "p"); pack.connect_neg(ad, load, "n"); pack.connect_neg(ad, ground, "p")
pack.connect_pos(ad, volts, "p"); pack.connect_neg(ad, volts, "n")
system = AcausalCompiler(ev, ad)()
b = jaxonomy.DiagramBuilder(); b.add(system); d = b.build()
v = system.output_ports[system.outsym_to_portid[volts.get_sym_by_port_name("v")]]
string = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), recorded_signals={"v": v})

print(json.dumps({
    "written": len(os.listdir(cache)) - before, **seen,
    "values": [float(np.asarray(loop.outputs["y"])[-1]), float(np.asarray(batch.outputs["y"])[:, -1].sum()),
               float(np.asarray(string.outputs["v"])[-1])],
}))
'''


def _process(cache, hash_seed):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR")
    }
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONWARNINGS"] = "ignore"
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(cache)],
        capture_output=True, text=True, timeout=170, env=env, cwd=str(cache.parent),
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.timeout(400)
def test_a_later_process_with_another_hash_seed_compiles_nothing(tmp_path):
    cache = tmp_path / "jit"
    cache.mkdir()
    first = _process(cache, 1)
    assert first["written"] > 0 and first["misses"] > 0
    later = _process(cache, 2)
    assert later["misses"] == 0, later
    assert later["written"] == 0, later
    assert later["hits"] > 0
    assert later["values"] == first["values"]
