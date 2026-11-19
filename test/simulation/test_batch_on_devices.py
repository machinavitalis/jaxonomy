# SPDX-License-Identifier: MIT

"""A vectorised batch sharded over several devices, one per CPU core.

JAX gets several CPU devices only if asked before it starts, so each check
runs in a fresh interpreter with ``jax_num_cpu_devices`` set.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.minimal

REPO_ROOT = Path(__file__).resolve().parents[2]

_PRELUDE = r"""
import json, time, statistics
import jax
jax.config.update("jax_num_cpu_devices", 4)
jax.config.update("jax_enable_x64", True)
import numpy as np, jax.numpy as jnp
import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import (
    ResultsMode, ResultsOptions, SimulatorOptions, estimate_batch_cost, simulate_batch,
)

def chain(n):
    b = jaxonomy.DiagramBuilder()
    prev, last = None, None
    for j in range(n):
        f = b.add(lib.Constant(1.0, name=f"f{j}") if prev is None else lib.Gain(0.5, name=f"c{j}"))
        add = b.add(lib.Adder(3, operators="+--", name=f"a{j}"))
        k = b.add(lib.Gain(4.0 + 0.1 * j, name=f"k{j}"))
        c = b.add(lib.Gain(0.4, name=f"d{j}"))
        v = b.add(lib.Integrator(0.0, name=f"v{j}"))
        x = b.add(lib.Integrator(0.0, name=f"x{j}"))
        b.connect(f.output_ports[0], add.input_ports[0]); b.connect(k.output_ports[0], add.input_ports[1])
        b.connect(c.output_ports[0], add.input_ports[2]); b.connect(add.output_ports[0], v.input_ports[0])
        b.connect(v.output_ports[0], x.input_ports[0]); b.connect(x.output_ports[0], k.input_ports[0])
        b.connect(v.output_ports[0], c.input_ports[0])
        if prev is not None:
            b.connect(prev.output_ports[0], f.input_ports[0])
        prev = last = x
    return b.build(name="chain"), last

d, x = chain(4)
opts = SimulatorOptions(max_major_steps=400, buffer_length=600)
grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.1)
rec = {"x": x.output_ports[0]}
"""

_ROWS = _PRELUDE + r"""
k = jnp.linspace(3.0, 5.0, 10)  # 10 members: 4 devices pad it to 12
batches = {"k0.gain": k}
one = simulate_batch(d, (0.0, 5.0), batches, options=opts, recorded_signals=rec,
                     results_options=grid, use_vmap=True, seed=7)
four = simulate_batch(d, (0.0, 5.0), batches, options=opts, recorded_signals=rec,
                      results_options=grid, use_vmap=True, seed=7, devices=4)
i = 3
di = d.with_parameters({"k0.gain": k[i]})
alone = jaxonomy.simulate(di, di.create_context(), (0.0, 5.0), options=opts,
                          recorded_signals={"x": di[x.name].output_ports[0]}, results_options=grid,
                          seed=four.seeds[i])
price = estimate_batch_cost(d, (0.0, 5.0), batches, options=opts, recorded_signals=rec,
                            results_options=grid, use_vmap=True, devices=4)
try:
    simulate_batch(d, (0.0, 5.0), batches, options=opts, recorded_signals=rec, use_vmap=True, devices=64)
    too_many = ""
except ValueError as e:
    too_many = str(e)
print("RESULT " + json.dumps({
    "devices": len(jax.devices()),
    "shape": list(np.asarray(four.outputs["x"]).shape),
    "equal": bool(np.array_equal(np.asarray(one.outputs["x"]), np.asarray(four.outputs["x"]))),
    "seeds": four.seeds == one.seeds,
    "alone": bool(np.array_equal(np.asarray(alone.outputs["x"]), np.asarray(four.outputs["x"])[i])),
    "replay": bool(np.array_equal(np.asarray(four.replay(i).outputs["x"]), np.asarray(four.outputs["x"])[i])),
    "price": price.wall_time, "method": price.method, "too_many": too_many,
}))
"""


def _run(script):
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        timeout=600, cwd=REPO_ROOT,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT "):])


def test_a_batch_sharded_over_devices_has_the_rows_of_one_device():
    """Each member's row is the same on 4 devices as on one, a batch size
    the devices do not divide included, and still replays alone from its
    seed; the price is given for that path, and asking for more devices
    than JAX has says how to get them."""
    out = _run(_ROWS)
    assert out["devices"] == 4
    assert out["shape"][0] == 10
    assert out["equal"] and out["seeds"] and out["alone"] and out["replay"]
    assert out["price"] > 0 and "over 4 devices" in out["method"]
    assert "jax_num_cpu_devices" in out["too_many"]
    assert "JAX_NUM_CPU_DEVICES=64" in out["too_many"]


def test_asking_for_more_devices_than_jax_has_names_how_to_get_them():
    """Refused before anything runs, naming the two settings JAX reads when it
    starts: the ``jax_num_cpu_devices`` option and the environment variable
    ``JAX_NUM_CPU_DEVICES``."""
    import jax
    import jax.numpy as jnp

    import jaxonomy
    from jaxonomy import library as lib
    from jaxonomy.simulation import SimulatorOptions, simulate_batch

    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Constant(1.0, name="g"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(g.output_ports[0], x.input_ports[0])
    d = b.build()
    k = len(jax.devices()) + 1
    with pytest.raises(ValueError) as info:
        simulate_batch(d, (0.0, 1.0), {"g.value": jnp.ones(2)},
                       options=SimulatorOptions(max_major_steps=10),
                       recorded_signals={"x": x.output_ports[0]}, use_vmap=True, devices=k)
    message = str(info.value)
    assert f"devices={k}" in message
    assert f"jax.config.update('jax_num_cpu_devices', {k})" in message
    assert f"JAX_NUM_CPU_DEVICES={k}" in message


_SPEED = _PRELUDE + r"""
N = 64
k = jnp.asarray(4.0 + 0.5 * np.random.default_rng(1).standard_normal(N))
batches = {"k0.gain": k}

def med(f, n=7):
    f(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

def serial():
    for v in k:
        dv = d.with_parameters({"k0.gain": v})
        jaxonomy.simulate(dv, dv.create_context(), (0.0, 20.0), options=opts,
                          recorded_signals={"x": dv[x.name].output_ports[0]}, results_options=grid)

t_serial = med(serial, 3)
t_four = med(lambda: simulate_batch(d, (0.0, 20.0), batches, options=opts, recorded_signals=rec,
                                    results_options=grid, use_vmap=True, devices=4))
print("RESULT " + json.dumps({"serial": t_serial, "four": t_four}))
"""


@pytest.mark.slow
def test_a_batch_over_four_devices_takes_under_its_share_of_the_serial_time():
    """64 members over 4 devices in at most 1.5/4 of a warm serial loop."""
    out = _run(_SPEED)
    assert out["four"] <= 1.5 / 4 * out["serial"], out
