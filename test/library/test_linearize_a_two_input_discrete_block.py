# SPDX-License-Identifier: MIT

"""A loop through a 2-DOF PID, linearized with its discrete blocks carried.

``linearize(..., discrete_blocks="tustin")`` carries a single-rate discrete
block through its Tustin equivalent. A block with several inputs, such as
``PIDController2DOF`` (setpoint and measurement), is carried too: its inputs
are taken together, so a loop opened at the controller's output reads the
controller's gain from the measurement. With ``b = c = 1`` that gain is a
1-DOF discrete PID's on the error, so the two loops read the same margins.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

DT, KP, KI, KD = 1e-3, 2.0, 6.0, 0.01


def _plant(b):
    # A DC motor's speed: J w' = -B w + Kt u.
    return b.add(lib.LTISystem(np.array([[-2.0]]), np.array([[4.0]]),
                               np.array([[1.0]]), np.zeros((1, 1)), name="motor"))


def _two_dof_loop():
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(1.0, name="r"))
    pid = b.add(lib.PIDController2DOF(dt=DT, kp=KP, ki=KI, kd=KD, name="pid"))
    motor = _plant(b)
    b.connect(r.output_ports[0], pid.input_ports[0])
    b.connect(motor.output_ports[0], pid.input_ports[1])
    b.connect(pid.output_ports[0], motor.input_ports[0])
    return b.build(name="loop"), pid


def _one_dof_loop():
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(1.0, name="r"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PIDDiscrete(dt=DT, kp=KP, ki=KI, kd=KD, name="pid"))
    motor = _plant(b)
    b.connect(r.output_ports[0], err.input_ports[0])
    b.connect(motor.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], motor.input_ports[0])
    return b.build(name="loop"), pid


def _loop_at_pid_output(make):
    loop, pid = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lin = jaxonomy.linearize(loop, loop.create_context(), open_at=pid.output_ports[0],
                                 discrete_blocks="tustin")
    return lin, [str(w.message) for w in caught]


def test_a_loop_through_a_two_dof_pid_reads_its_gain_and_margins():
    lin2, said = _loop_at_pid_output(_two_dof_loop)
    assert not any("held at their operating-point output" in m for m in said), said
    assert any("pid (PIDController2DOF, dt=0.001 s" in m for m in said), said
    lin1, _ = _loop_at_pid_output(_one_dof_loop)
    w = np.logspace(-1, 2.5, 9)
    g2 = np.asarray(lib.frequency_response(lin2, w).response).ravel()
    g1 = np.asarray(lib.frequency_response(lin1, w).response).ravel()
    assert np.all(np.abs(g2) > 1e-3)
    np.testing.assert_allclose(g2, g1, rtol=1e-9, atol=1e-12)
    m2, m1 = lib.loop_margins(lin2), lib.loop_margins(lin1)
    assert np.isfinite(m2.phase_margin)
    assert m2.phase_margin == pytest.approx(m1.phase_margin, rel=1e-9)
