# SPDX-License-Identifier: MIT

"""The step loop records into a small stage, not into the results buffers.

XLA:CPU runs a loop body on one thread when its buffers are all small, and
may split a body that writes large buffers over its intra-op thread pool:
once a body's work is not done when the runtime checks, the loop continues
asynchronously and every step moves between threads, several times the work
of the step on a small model. The simulator's step loop records each save
point into a stage of a few rows, written to the results buffers when it
fills, so the loop that runs every step touches only small arrays; the rows
recorded are the ones the step loop wrote before, bit for bit.
"""

import importlib
import warnings

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

simulator = importlib.import_module("jaxonomy.simulation.simulator")

pytestmark = pytest.mark.minimal

BUFFER_ROWS = 777  # no other array in the kernel has this many rows


def _bouncing_abs():
    """``x' = |sin t|`` and ``sin t`` itself: a guard crossing zero at k pi."""
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(frequency=1.0, phase=np.pi / 2, name="src"))
    sine = b.add(lib.Integrator(0.0, name="sine"))
    ab = b.add(lib.Abs(name="abs"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(src.output_ports[0], sine.input_ports[0])
    b.connect(sine.output_ports[0], ab.input_ports[0])
    b.connect(ab.output_ports[0], x.input_ports[0])
    return b.build(name="bouncing_abs")


def _stiff_chain():
    """Three lags, the fastest a thousand times the slowest."""
    b = jaxonomy.DiagramBuilder()
    for i, k in enumerate((1.0, 30.0, 1000.0)):
        x = b.add(lib.Integrator(1.0, name=f"x{i}"))
        g = b.add(lib.Gain(-k, name=f"k{i}"))
        b.connect(x.output_ports[0], g.input_ports[0])
        b.connect(g.output_ports[0], x.input_ports[0])
    return b.build(name="chain")


def _loops(jaxpr, depth=0, out=None):
    """``(depth, carried avals)`` of every while loop, nested ones included."""
    out = [] if out is None else out
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "while":
            out.append((depth, [v.aval for v in eqn.outvars]))
            _loops(eqn.params["body_jaxpr"].jaxpr, depth + 1, out)
            _loops(eqn.params["cond_jaxpr"].jaxpr, depth + 1, out)
        elif name == "cond":
            for branch in eqn.params["branches"]:
                _loops(branch.jaxpr, depth, out)
        else:
            for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
                inner = eqn.params.get(key)
                if inner is not None:
                    _loops(getattr(inner, "jaxpr", inner), depth, out)
    return out


@pytest.mark.parametrize("method", ["bdf", "dopri5"])
def test_the_step_loop_carries_only_small_arrays(method):
    d = _bouncing_abs()
    ctx = d.create_context()
    options = SimulatorOptions(
        ode_solver_method=method, buffer_length=BUFFER_ROWS, max_major_steps=200,
        save_time_series=True,
        recorded_signals={"x": d["x"].output_ports[0], "sine": d["sine"].output_ports[0]},
    )
    sim = simulator.Simulator(d, options=options)
    loops = _loops(jax.make_jaxpr(lambda c: sim.advance_to(10.0, c))(ctx).jaxpr)
    rows = simulator._STAGE_MAX_ROWS  # scalar signals fill a full stage
    assert any(a.shape[:1] == (BUFFER_ROWS,) for _, avals in loops for a in avals)
    staged = [avals for _, avals in loops if any(a.shape[:1] == (rows,) for a in avals)]
    assert staged, "no loop records into a stage"
    for avals in staged:
        assert not any(a.shape[:1] == (BUFFER_ROWS,) for a in avals)
        assert max(a.size * a.dtype.itemsize for a in avals) <= simulator._STAGE_BYTES


@pytest.mark.parametrize("method", ["bdf", "dopri5"])
@pytest.mark.parametrize("model", [_bouncing_abs, _stiff_chain], ids=["crossings", "stiff"])
@pytest.mark.parametrize("buffer_length", [None, 40, 12], ids=["fits", "decimated", "shorter_than_a_stage"])
def test_staged_rows_are_the_rows_each_step_wrote(method, model, buffer_length):
    """Against the per-step path (kept when the solver's states are on the
    record): the same times and values, a buffer that fills and decimates
    included."""
    d = model()
    signals = {f"{p.system.name}": p for p in (blk.output_ports[0] for blk in d.nodes if isinstance(blk, lib.Integrator))}
    runs = []
    for keep_states in (False, True):
        opts = SimulatorOptions(
            ode_solver_method=method, rtol=1e-10, atol=1e-12, max_major_steps=400,
            buffer_length=buffer_length, record_solver_states=keep_states,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = jaxonomy.simulate(d, d.create_context(), (0.0, 10.0), options=opts, recorded_signals=signals)
        runs.append(res)
    staged, per_step = runs
    np.testing.assert_array_equal(np.asarray(staged.time), np.asarray(per_step.time))
    for key in signals:
        np.testing.assert_array_equal(np.asarray(staged.outputs[key]), np.asarray(per_step.outputs[key]))
