# SPDX-License-Identifier: MIT
"""``findop(..., discrete=True)`` trims a sampled block to its update's fixed point.

Without it the continuous state alone is solved: a discrete PID keeps the state its
context holds and its held output, so a speed loop is trimmed with the motor at rest
and, where the PID's untrimmed output passes its limit, linearised through a
saturated controller that carries no gain. With it the PID's state and held output
are solved along with the motor's speed, the loop sits at its reference, and a 2-DOF
PID's loop, opened at its output, reads the margins of the 1-DOF PID with the same
gains (the setpoint weights are not on the feedback path).
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

J, KT, BV, REF, DT = 0.01, 0.05, 0.001, 40.0, 1e-3
GAINS = dict(kp=0.4, ki=2.0, kd=0.0)  # with the motor at rest, past the 12 V limit: kp * b * REF = 12.8 V, kp * REF = 16 V
V_STEADY = BV * REF / KT  # 0.8 V holds the motor at REF


def _loop(two_dof=True, limited=True):
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(REF, name="ref"))
    limits = dict(output_min=-12.0, output_max=12.0) if limited else {}
    if two_dof:
        pid = b.add(lib.PIDController2DOF(dt=DT, b=0.8, **GAINS, **limits, name="pid"))
        measured = pid.input_ports[1]
        b.connect(ref.output_ports[0], pid.input_ports[0])
    else:
        pid = b.add(lib.PIDDiscrete(dt=DT, **GAINS, **limits, name="pid"))
        err = b.add(lib.Adder(2, operators="+-", name="err"))
        b.connect(ref.output_ports[0], err.input_ports[0])
        b.connect(err.output_ports[0], pid.input_ports[0])
        measured = err.input_ports[1]
    drive = b.add(lib.Gain(KT / J, name="drive"))
    drag = b.add(lib.Gain(BV / J, name="drag"))
    acc = b.add(lib.Adder(2, operators="+-", name="acc"))
    w = b.add(lib.Integrator(0.0, name="w"))
    b.connect(pid.output_ports[0], drive.input_ports[0])
    b.connect(drive.output_ports[0], acc.input_ports[0])
    b.connect(drag.output_ports[0], acc.input_ports[1])
    b.connect(acc.output_ports[0], w.input_ports[0])
    b.connect(w.output_ports[0], drag.input_ports[0])
    b.connect(w.output_ports[0], measured)
    return b.build(), pid


def _margins(loop, pid, ctx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the hold warning names blocks Tustin does not carry
        lin = jaxonomy.linearize(loop, ctx, open_at=pid.output_ports[0], discrete_blocks="tustin")
    return lib.loop_margins(lin)


@pytest.mark.parametrize("two_dof", [True, False], ids=["2dof", "1dof"])
def test_the_trim_holds_the_reference_with_the_pid_at_its_fixed_point(two_dof):
    loop, pid = _loop(two_dof)
    ctx = loop.create_context()
    op = lib.findop(loop, ctx, discrete=True)
    assert op.converged
    np.testing.assert_allclose(np.ravel(op.x), [REF], rtol=1e-9)
    at = op.apply(ctx)
    np.testing.assert_allclose(np.asarray(pid.output_ports[0].eval(at)), V_STEADY, rtol=1e-9)
    assert pid.system_id in op.discrete


def test_a_saturated_2dof_loop_reads_the_1dof_margins_once_trimmed():
    loop2, pid2 = _loop(two_dof=True)
    ctx2 = loop2.create_context()
    m2 = _margins(loop2, pid2, lib.findop(loop2, ctx2, discrete=True).apply(ctx2))
    loop1, pid1 = _loop(two_dof=False, limited=False)
    ctx1 = loop1.create_context()
    m1 = _margins(loop1, pid1, lib.findop(loop1, ctx1, discrete=True).apply(ctx1))
    assert np.isfinite(m2.phase_margin) and np.isfinite(m2.gain_crossover_frequency)
    np.testing.assert_allclose(m2.phase_margin, m1.phase_margin, rtol=1e-6)
    np.testing.assert_allclose(m2.gain_crossover_frequency, m1.gain_crossover_frequency, rtol=1e-6)


def test_without_discrete_the_continuous_state_alone_is_solved():
    loop, pid = _loop(two_dof=True)
    ctx = loop.create_context()
    op = lib.findop(loop, ctx)
    np.testing.assert_allclose(np.ravel(op.x), [0.0], atol=1e-12)  # the held output is 0 V: the motor at rest
    assert op.discrete == {}
    # Linearised there, the PID's untrimmed output (kp * b * REF = 12.8 V) is past its limit: no gain.
    m = _margins(loop, pid, ctx.with_continuous_state(op.x))
    assert not np.isfinite(m.gain_crossover_frequency)


def test_a_hold_is_trimmed_at_its_input():
    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Constant(2.0, name="u"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    hold = b.add(lib.ZeroOrderHold(DT, name="hold"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(u.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], x.input_ports[0])
    loop = b.build()
    ctx = loop.create_context()
    op = lib.findop(loop, ctx, discrete=True)
    assert op.converged
    np.testing.assert_allclose(np.ravel(op.x), [2.0], rtol=1e-9)  # x' = hold(u - x) = 0 at x = u
    np.testing.assert_allclose(np.asarray(hold.output_ports[0].eval(op.apply(ctx))), 0.0, atol=1e-9)
