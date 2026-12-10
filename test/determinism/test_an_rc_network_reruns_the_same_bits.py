# SPDX-License-Identifier: MIT

"""An acausal RC network, made the same way, reruns the same bits.

The RC network V = 1, R = 2, C = 0.5 charging its capacitor through 5 s under
the default solver, its capacitor read by a voltmeter: run twice in one
process, and once in each of two processes under different hash seeds, the
recorded times and voltages are the same bytes. The charge is the one a hand
calculation gives, ``1 - exp(-t / RC)``.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

# The children import the tree under test, not an install of another checkout.
_REPO = Path(__file__).resolve().parents[2]

_RUN = r"""
import hashlib
import numpy as np
import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec


def run():
    ev = EqnEnv()
    src = elec.VoltageSource(ev, name="src", v=1.0)
    r = elec.Resistor(ev, name="r", R=2.0)
    c = elec.Capacitor(ev, name="c", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True)
    gnd = elec.Ground(ev, name="gnd")
    vm = elec.VoltageSensor(ev, name="vm")
    ad = AcausalDiagram()
    ad.connect(src, "p", r, "p")
    ad.connect(r, "n", c, "p")
    ad.connect(c, "n", gnd, "p")
    ad.connect(src, "n", gnd, "p")
    ad.connect(vm, "p", c, "p")
    ad.connect(vm, "n", gnd, "p")
    plant = AcausalCompiler(ev, ad)(name="rc")
    builder = jaxonomy.DiagramBuilder()
    builder.add(plant)
    diagram = builder.build(name="rc_bench")
    v = plant.output_ports[plant.outsym_to_portid[vm.get_sym_by_port_name("v")]]
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 5.0), recorded_signals={"v": v}
    )
    return np.asarray(res.time), np.asarray(res.outputs["v"])


def digest(t, v):
    return hashlib.sha256(t.tobytes() + v.tobytes()).hexdigest()
"""


def _namespace():
    ns = {}
    exec(compile(_RUN, "rc_bench", "exec"), ns)  # noqa: S102  the source above
    return ns


def test_the_rc_network_reruns_the_same_bits_in_one_process():
    ns = _namespace()
    t0, v0 = ns["run"]()
    t1, v1 = ns["run"]()
    assert t0.tobytes() == t1.tobytes() and v0.tobytes() == v1.tobytes()
    assert np.max(np.abs(v0 - (1.0 - np.exp(-t0)))) < 1e-4


def test_the_rc_network_runs_the_same_bits_in_two_processes():
    child = _RUN + "\nprint(digest(*run()))\n"
    digests = []
    for seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        out = subprocess.run(
            [sys.executable, "-c", child], env=env, capture_output=True, text=True, check=True
        )
        digests.append(out.stdout.strip().splitlines()[-1])
    ns = _namespace()
    assert digests[0] == digests[1] == ns["digest"](*ns["run"]())
