# SPDX-License-Identifier: MIT

"""``FastRestartSimulator`` says when a run recompiles, and only then.

A value change, given as a Python float, an ``np.float64``, a 0-d NumPy
array or a JAX scalar, re-runs the compiled program; a structural edit (a
new diagram, a reset onto one) recompiles and raises ``RecompileWarning``;
``SimulationResults.compiled`` reports each run.
"""

import contextlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import FastRestartSimulator, RecompileWarning, SimulatorOptions

pytestmark = pytest.mark.minimal


def motor_loop(extra_block=False):
    """A PI speed loop (gains ``kp``, ``ki``) around a DC motor; with
    ``extra_block`` a unit gain more in the feedback path."""
    R, L, KT, KE, J, B = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(40.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp, ki = b.add(lib.Gain(0.2, name="kp")), b.add(lib.Gain(2.0, name="ki"))
    integ = b.add(lib.Integrator(0.0, name="err_int"))
    v = b.add(lib.Adder(2, operators="++", name="v"))
    volt = b.add(lib.Adder(3, operators="+--", name="volt"))
    i, w = b.add(lib.Integrator(0.0, name="i")), b.add(lib.Integrator(0.0, name="w"))
    inv_l, r, ke, kt = (b.add(lib.Gain(g, name=n)) for n, g in (("inv_L", 1 / L), ("R", R), ("Ke", KE), ("Kt", KT)))
    fb, inv_j = b.add(lib.Gain(B, name="b")), b.add(lib.Gain(1 / J, name="inv_J"))
    torque = b.add(lib.Adder(2, operators="+-", name="torque"))
    for src, (dst, k) in (
        (ref, (err, 0)), (err, (kp, 0)), (err, (integ, 0)), (integ, (ki, 0)), (kp, (v, 0)), (ki, (v, 1)),
        (v, (volt, 0)), (r, (volt, 1)), (ke, (volt, 2)), (volt, (inv_l, 0)), (inv_l, (i, 0)), (i, (r, 0)),
        (i, (kt, 0)), (w, (ke, 0)), (w, (fb, 0)), (kt, (torque, 0)), (fb, (torque, 1)), (torque, (inv_j, 0)),
        (inv_j, (w, 0)),
    ):
        b.connect(src.output_ports[0], dst.input_ports[k])
    speed = w.output_ports[0]
    if extra_block:
        sensor = b.add(lib.Gain(1.0, name="sensor"))
        b.connect(speed, sensor.input_ports[0])
        speed = sensor.output_ports[0]
    b.connect(speed, err.input_ports[1])
    return b.build(name="loop"), w.output_ports[0]


@contextlib.contextmanager
def counting_compiles():
    count = [0]

    def on_span(event, *_args, **_kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            count[0] += 1

    jax.monitoring.register_event_time_span_listener(on_span)
    try:
        yield count
    finally:
        jax.monitoring.unregister_event_time_span_listener(on_span)


def _sim():
    diagram, omega = motor_loop()
    return FastRestartSimulator(diagram, t_span=(0.0, 1.0), options=SimulatorOptions(max_major_steps=400),
                                recorded_signals={"omega": omega})


def test_a_value_change_in_any_numeric_form_reuses_the_program():
    sim = _sim()
    first = sim.run()
    assert first.compiled is True
    values = [0.3, np.float64(0.35), np.array(0.4), jnp.asarray(0.45), jnp.float64(0.5), 1]
    finals = []
    with counting_compiles() as compiles, warnings.catch_warnings():
        warnings.simplefilter("error", RecompileWarning)
        for kp in values:
            res = sim.run(parameters={"kp.gain": kp})
            assert res.compiled is False
            finals.append(float(res.outputs["omega"][-1]))
    assert compiles[0] == 0
    assert np.ptp(finals) > 1e-3   # the gain did change the run


def test_a_structural_edit_says_it_recompiles():
    sim = _sim()
    sim.run(parameters={"kp.gain": 0.3})
    edited, omega = motor_loop(extra_block=True)
    with pytest.warns(RecompileWarning, match="recompiles, because it is a diagram"):
        res = sim.run_with_diagram(edited, parameters={"kp.gain": 0.3}, recorded_signals={"omega": omega})
    assert res.compiled is True
    with warnings.catch_warnings():
        warnings.simplefilter("error", RecompileWarning)
        again = sim.run_with_diagram(edited, parameters={"kp.gain": np.float64(0.6)})
    assert again.compiled is False


def test_a_reset_onto_a_new_diagram_says_it_recompiles():
    sim = _sim()
    sim.run()
    edited, omega = motor_loop(extra_block=True)
    sim.reset(diagram=edited)
    sim.recorded_signals = {"omega": omega}
    with pytest.warns(RecompileWarning, match="given a new diagram"):
        assert sim.run().compiled is True
