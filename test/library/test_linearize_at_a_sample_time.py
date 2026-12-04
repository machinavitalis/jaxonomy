# SPDX-License-Identifier: MIT

"""A loop through a sampled block, linearized at the block's rate.

``linearize(..., sample_time=dt)`` returns a discrete-time model, as
Simulink Control Design's ``SampleTime`` option does: each sampled block on
the path at that rate is carried by its own update with its output held
between ticks, and the continuous part is discretized by zero-order hold.
A loop opened at a sampled controller then reads the controller times the
zero-order-hold equivalent of the plant, ``D(z) G(z)``, whose margins are
known in closed form for a first-order lag.
"""

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

GAIN, TAU, DT = 2.0, 0.5, 0.1
POLE = np.exp(-DT / TAU)  # the lag's pole, sampled


def _loop(kp, ki=0.0, *, dt=DT, hold=False, **pid):
    """A first-order lag ``GAIN / (TAU s + 1)`` under a discrete PI at ``dt``,
    or, with ``hold``, under a continuous gain through a ZeroOrderHold."""
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(0.0, name="r"))
    e = b.add(lib.Adder(2, operators="+-", name="e"))
    if hold:
        gain = b.add(lib.Gain(kp, name="kp"))
        zoh = b.add(lib.ZeroOrderHold(dt, name="zoh"))
        b.connect(gain.output_ports[0], zoh.input_ports[0])
        first, controller = gain, zoh
    else:
        first = controller = b.add(lib.PIDDiscrete(dt=dt, kp=kp, ki=ki, kd=0.0, name="pid", **pid))
    plant = b.add(lib.TransferFunction(num=[GAIN], den=[TAU, 1.0], name="plant"))
    b.connect(r.output_ports[0], e.input_ports[0])
    b.connect(plant.output_ports[0], e.input_ports[1])
    b.connect(e.output_ports[0], first.input_ports[0])
    b.connect(controller.output_ports[0], plant.input_ports[0])
    diagram = b.build()
    return diagram, controller, plant


def _response(lin, w):
    """``L(e^{jωΔt})`` of a discrete SISO model."""
    A, B, C, D = (np.asarray(M) for M in (lin.A, lin.B, lin.C, lin.D))
    z = np.exp(1j * w * lin.dt)
    return (C @ np.linalg.solve(z * np.eye(A.shape[0]) - A, B) + D)[0, 0]


def _held_plant(z):
    """The zero-order-hold equivalent of the lag."""
    return GAIN * (1.0 - POLE) / (z - POLE)


def test_a_loop_through_a_discrete_p_controller_reads_the_gain_margin_its_hold_gives():
    kp = 1.5
    diagram, pid, _ = _loop(kp)
    context = diagram.create_context()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the PID held: no gain through it
        continuous = jaxonomy.linearize(diagram, context, open_at=pid.output_ports[0])
    sampled = jaxonomy.linearize(diagram, context, open_at=pid.output_ports[0], sample_time=DT)

    assert continuous.dt is None and not np.any(np.asarray(continuous.C))
    assert sampled.is_discrete and sampled.dt == DT
    # L(z) = kp GAIN (1 - a) / (z - a) crosses -1 at z = -1 (Nyquist).
    margins = lib.loop_margins(sampled)
    assert margins.gain_margin == pytest.approx((1 + POLE) / (kp * GAIN * (1 - POLE)), rel=1e-12)
    assert margins.closed_loop_stable


@pytest.mark.parametrize("integrator_output", [False, True], ids=["one output", "two outputs"])
@pytest.mark.parametrize("side", ["controller", "plant"])
def test_a_discrete_pi_loop_is_the_controller_times_the_plants_held_equivalent(side, integrator_output):
    """Opened at either side, and with the PID's integrator out as a second
    held output too."""
    kp, ki = 0.8, 3.0
    diagram, pid, plant = _loop(kp, ki, enable_output_integrator=integrator_output)
    context = diagram.create_context()
    signal = (pid if side == "controller" else plant).output_ports[0]
    lin = jaxonomy.linearize(diagram, context, open_at=signal, sample_time=DT)
    for w in (0.1, 1.0, 10.0, 0.99 * np.pi / DT):
        z = np.exp(1j * w * DT)
        controller = kp + ki * DT / (z - 1.0)  # its forward-Euler integral
        assert _response(lin, w) == pytest.approx(controller * _held_plant(z), rel=1e-10)


def test_a_zero_order_hold_at_the_rate_is_carried_exactly():
    kp = 1.5
    diagram, zoh, _ = _loop(kp, hold=True)
    context = diagram.create_context()
    lin = jaxonomy.linearize(diagram, context, open_at=zoh.output_ports[0], sample_time=DT)
    assert lin.delays == {} and lin.delay == 0.0
    for w in (0.3, 3.0, 20.0):
        z = np.exp(1j * w * DT)
        assert _response(lin, w) == pytest.approx(kp * _held_plant(z), rel=1e-10)


def test_a_continuous_model_at_a_sample_time_is_its_zero_order_hold():
    b = jaxonomy.DiagramBuilder()
    plant = b.add(lib.TransferFunction(num=[GAIN, 1.0], den=[TAU, 3.0, 1.0], name="plant"))
    b.export_input(plant.input_ports[0], "u")
    b.export_output(plant.output_ports[0], "y")
    diagram = b.build()
    diagram.input_ports[0].fix_value(0.0)
    context = diagram.create_context()
    sampled = jaxonomy.linearize(diagram, context, sample_time=DT)
    held = lib.discretize(jaxonomy.linearize(diagram, context), DT, method="zoh")
    for got, want in zip((sampled.A, sampled.B, sampled.C, sampled.D), (held.A, held.B, held.C, held.D)):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=1e-14)
    assert sampled.dt == held.dt == DT


def test_a_sampled_block_at_another_rate_is_refused_by_name():
    diagram, pid, _ = _loop(1.5, dt=0.02)
    context = diagram.create_context()
    with pytest.raises(ValueError, match=r"pid \(PIDDiscrete, every 0\.02 s\)"):
        jaxonomy.linearize(diagram, context, open_at=pid.output_ports[0], sample_time=DT)


@pytest.mark.parametrize(
    "options, says",
    [
        ({"sample_time": DT, "rate_conversion": "tustin"}, "rate_conversion must be 'zoh'"),
        ({"sample_time": 0.0}, "sample_time must be a positive number"),
        ({"sample_time": DT, "pade_order": 2}, "pade_order applies to a continuous-time model"),
        ({"sample_time": DT, "discrete_blocks": "tustin"}, "carried at its own rate"),
    ],
)
def test_the_options_that_do_not_go_with_a_sample_time_are_refused(options, says):
    diagram, pid, _ = _loop(1.5)
    context = diagram.create_context()
    with pytest.raises(ValueError, match=says):
        jaxonomy.linearize(diagram, context, open_at=pid.output_ports[0], **options)
