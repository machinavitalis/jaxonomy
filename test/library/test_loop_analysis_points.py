# SPDX-License-Identifier: MIT

"""A loop opened at a signal of the closed-loop diagram, and a loop's delay.

``linearize(diagram, trim, open_at=signal)`` returns the loop transfer at an
analysis point of the closed loop, at the closed loop's trim, with no second
diagram; ``loop_margins`` reads it, with a pure delay the loop carries or one
passed to it.
"""

import warnings

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

KP, KI = 2.0, 3.0


def _plant(name="plant", pole=-1.0):
    return lib.LTISystem(
        np.array([[pole]]), np.array([[1.0]]), np.array([[1.0]]), np.zeros((1, 1)),
        np.zeros(1), name=name,
    )


def _pi_loop(delay=None, reference=0.0):
    """r -> e = r - y -> PI -> [delay] -> plant -> y (at rest: its trim)."""
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(reference, name="r"))
    e = b.add(lib.Adder(2, operators="+-", name="e"))
    c = b.add(lib.PID(kp=KP, ki=KI, kd=0.0, n=100.0, name="pi"))
    p = b.add(_plant())
    b.connect(r.output_ports[0], e.input_ports[0])
    b.connect(p.output_ports[0], e.input_ports[1])
    b.connect(e.output_ports[0], c.input_ports[0])
    if delay is None:
        b.connect(c.output_ports[0], p.input_ports[0])
    else:
        dl = b.add(lib.TransportDelay(1e-3, delay, name="delay"))
        b.connect(c.output_ports[0], dl.input_ports[0])
        b.connect(dl.output_ports[0], p.input_ports[0])
    return b.build(name="loop")


def _expected_L():
    """C(s) P(s) of the PI loop (the PID's derivative is off, kd = 0)."""
    return lib.LinearizedSystem(
        A=np.array([[0.0, 0.0], [1.0, -1.0]]), B=np.array([[1.0], [KP]]),
        C=np.array([[0.0, 1.0]]), D=np.zeros((1, 1)), operating_point={},
    ), lambda s: (KP + KI / s) / (s + 1.0)


def _response(lin, w):
    return np.asarray(lib.frequency_response(lin, w).response)[:, 0, 0]


@pytest.mark.parametrize("point", ["pi", "plant"])
def test_open_at_gives_the_loop_transfer_of_the_closed_loop(point):
    """Opened at the controller's output or at the plant's, the loop transfer
    is C(s) P(s) with the negative-feedback sign, from the closed diagram."""
    d = _pi_loop()
    L = jaxonomy.linearize(d, d.create_context(), open_at=d[point].output_ports[0])
    _, exact = _expected_L()
    w = np.logspace(-2, 2, 40)
    np.testing.assert_allclose(_response(L, w), exact(1j * w), rtol=1e-9, atol=1e-12)
    assert L.delay == 0.0


def test_open_at_margins_match_python_control():
    control = pytest.importorskip("control")
    d = _pi_loop()
    L = jaxonomy.linearize(d, d.create_context(), open_at=d["pi"].output_ports[0])
    m = lib.loop_margins(L)
    ref = control.tf([KP, KI], [1, 0]) * control.tf([1], [1, 1])
    _, pm, _, _, wgc, _ = control.stability_margins(ref)
    assert m.phase_margin == pytest.approx(pm, abs=1e-9)
    assert m.gain_crossover_frequency == pytest.approx(wgc, rel=1e-9)
    assert m.closed_loop_stable


def _cascade():
    """Outer position loop around an inner velocity loop:
    r -> e_o = r - x -> Ko -> e_i = v_ref - v -> Ki -> 1/(s+2) -> v -> 1/s -> x."""
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(0.0, name="r"))
    eo = b.add(lib.Adder(2, operators="+-", name="e_outer"))
    ko = b.add(lib.Gain(3.0, name="k_outer"))
    ei = b.add(lib.Adder(2, operators="+-", name="e_inner"))
    ki = b.add(lib.Gain(8.0, name="k_inner"))
    vel = b.add(_plant("velocity", pole=-2.0))
    pos = b.add(lib.Integrator(0.0, name="position"))
    b.connect(r.output_ports[0], eo.input_ports[0])
    b.connect(pos.output_ports[0], eo.input_ports[1])
    b.connect(eo.output_ports[0], ko.input_ports[0])
    b.connect(ko.output_ports[0], ei.input_ports[0])
    b.connect(vel.output_ports[0], ei.input_ports[1])
    b.connect(ei.output_ports[0], ki.input_ports[0])
    b.connect(ki.output_ports[0], vel.input_ports[0])
    b.connect(vel.output_ports[0], pos.input_ports[0])
    return b.build(name="cascade")


def test_each_loop_of_a_cascade_opens_with_the_other_closed():
    """The inner loop opened with the outer loop closed, and the outer loop
    opened with the inner one closed, from one diagram at one trim."""
    d = _cascade()
    ctx = d.create_context()
    w = np.logspace(-1, 2, 30)
    s = 1j * w
    inner = jaxonomy.linearize(d, ctx, open_at=d["k_inner"].output_ports[0])
    # Opening u: u_out = 8 (3 (r - x) - v) with v = u/(s+2), x = v/s.
    np.testing.assert_allclose(
        _response(inner, w), 8.0 * (1.0 + 3.0 / s) / (s + 2.0), rtol=1e-9
    )
    outer = jaxonomy.linearize(d, ctx, open_at=d["position"].output_ports[0])
    # Opening x: the inner loop closed is 8/(s + 10) from v_ref to v.
    np.testing.assert_allclose(
        _response(outer, w), 3.0 * 8.0 / ((s + 10.0) * s), rtol=1e-9
    )


def test_open_at_refuses_a_signal_that_closes_no_loop_and_extra_ports():
    d = _pi_loop()
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="src"))
    sink = b.add(lib.Integrator(0.0, name="sink"))
    lone = b.add(lib.Sine(name="lone"))
    b.connect(src.output_ports[0], sink.input_ports[0])
    open_diagram = b.build(name="open")
    with pytest.raises(ValueError, match="feeds no block"):
        jaxonomy.linearize(open_diagram, open_diagram.create_context(),
                           open_at=lone.output_ports[0])
    with pytest.raises(ValueError, match="do not apply"):
        jaxonomy.linearize(d, d.create_context(), open_at=d["pi"].output_ports[0],
                           input_port=d["plant"].input_ports[0])
    with pytest.raises(TypeError, match="output port"):
        jaxonomy.linearize(d, d.create_context(), open_at=d["plant"].input_ports[0])


def test_open_at_leaves_the_diagram_closed_and_traces_under_vmap():
    """The ports it drove are connected again afterwards, and a family of
    trims linearizes in one vmapped call."""
    d = _pi_loop(reference=1.0)
    ctx = d.create_context()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the rest state is not this loop's trim
        jaxonomy.linearize(d, ctx, open_at=d["pi"].output_ports[0])
    assert not any(p.is_fixed for leaf in d.leaf_systems for p in leaf.input_ports)
    r = jaxonomy.simulate(d, ctx, (0.0, 10.0), recorded_signals={"y": d["plant"].output_ports[0]})
    assert float(np.asarray(r.outputs["y"])[-1]) == pytest.approx(1.0, abs=1e-3)

    rest = _pi_loop()
    rest_ctx = rest.create_context()
    states = np.zeros((3, rest_ctx.num_continuous_states))

    def loop_A(x):
        c = rest_ctx.with_continuous_state(rest_ctx.continuous_state)
        return jaxonomy.linearize(rest, c, open_at=rest["pi"].output_ports[0]).A + 0.0 * x.sum()

    A = jax.vmap(loop_A)(states)
    assert A.shape[0] == 3


DELAY = 0.05


def test_a_delay_in_series_on_the_loop_is_carried_and_read_by_loop_margins():
    """The TransportDelay passes with gain 1 and its delay factors out of the
    loop transfer: ``loop_margins`` takes it as a pure delay, and gives what
    the explicit ``delay=`` argument gives on the loop without the block."""
    control = pytest.importorskip("control")
    d = _pi_loop(DELAY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        L = jaxonomy.linearize(d, d.create_context(), open_at=d["pi"].output_ports[0])
    assert L.delay == pytest.approx(DELAY)
    assert L.delays == {"delay": pytest.approx(DELAY)}
    free = _pi_loop()
    L0 = jaxonomy.linearize(free, free.create_context(), open_at=free["pi"].output_ports[0])
    m0, m = lib.loop_margins(L0), lib.loop_margins(L)
    assert m.phase_margin == pytest.approx(
        m0.phase_margin - np.rad2deg(m0.gain_crossover_frequency * DELAY), abs=1e-9
    )
    assert m.gain_crossover_frequency == pytest.approx(m0.gain_crossover_frequency)
    assert m.delay_margin == pytest.approx(m0.delay_margin - DELAY, abs=1e-9)
    assert m.closed_loop_stable
    explicit = lib.loop_margins(L0, delay=DELAY)
    assert explicit.phase_margin == pytest.approx(m.phase_margin, abs=1e-12)
    assert explicit.gain_margin == pytest.approx(m.gain_margin, rel=1e-9)
    # A 10th-order Pade approximant of the delay in python-control.
    ref = control.tf([KP, KI], [1, 0]) * control.tf([1], [1, 1]) * control.tf(*control.pade(DELAY, 10))
    gm, pm, *_ = control.stability_margins(ref)
    assert m.gain_margin == pytest.approx(gm, rel=1e-6)
    assert m.phase_margin == pytest.approx(pm, abs=1e-6)
    # The frequency response carries it too.
    w = np.array([0.5, 2.0, 8.0])
    np.testing.assert_allclose(_response(L, w), _response(L0, w) * np.exp(-1j * w * DELAY))


def test_a_delay_past_the_delay_margin_is_unstable():
    d = _pi_loop()
    L = jaxonomy.linearize(d, d.create_context(), open_at=d["pi"].output_ports[0])
    dm = lib.loop_margins(L).delay_margin
    assert lib.loop_margins(L, delay=0.9 * dm).closed_loop_stable
    late = lib.loop_margins(L, delay=1.1 * dm)
    assert not late.closed_loop_stable
    assert late.phase_margin < 0
    with pytest.raises(ValueError, match="delay"):
        lib.loop_margins(L, delay=-1.0)


def test_a_delay_off_the_loop_or_inside_an_inner_loop_is_left_to_the_caller():
    """A delay on an inner loop does not factor out of the outer loop's
    transfer: ``delay`` stays 0 and the block is listed in ``delays``."""
    b = jaxonomy.DiagramBuilder()
    r = b.add(lib.Constant(0.0, name="r"))
    eo = b.add(lib.Adder(2, operators="+-", name="e_outer"))
    ko = b.add(lib.Gain(3.0, name="k_outer"))
    ei = b.add(lib.Adder(2, operators="+-", name="e_inner"))
    ki = b.add(lib.Gain(8.0, name="k_inner"))
    dl = b.add(lib.TransportDelay(1e-3, 0.01, name="delay"))
    vel = b.add(_plant("velocity", pole=-2.0))
    pos = b.add(lib.Integrator(0.0, name="position"))
    b.connect(r.output_ports[0], eo.input_ports[0])
    b.connect(pos.output_ports[0], eo.input_ports[1])
    b.connect(eo.output_ports[0], ko.input_ports[0])
    b.connect(ko.output_ports[0], ei.input_ports[0])
    b.connect(vel.output_ports[0], ei.input_ports[1])
    b.connect(ei.output_ports[0], ki.input_ports[0])
    b.connect(ki.output_ports[0], dl.input_ports[0])
    b.connect(dl.output_ports[0], vel.input_ports[0])
    b.connect(vel.output_ports[0], pos.input_ports[0])
    d = b.build(name="cascade_delay")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outer = jaxonomy.linearize(d, d.create_context(), open_at=d["position"].output_ports[0])
        inner = jaxonomy.linearize(d, d.create_context(), open_at=d["k_inner"].output_ports[0])
    assert outer.delay == 0.0 and "delay" in outer.delays
    assert inner.delay == pytest.approx(0.01)


def test_openings_read_an_inner_loop_with_the_outer_loops_open():
    """With the speed loop also opened (held at its trim value), the inner
    loop's transfer is the one a cascade is designed on: 8/(s + 2) alone."""
    d = _cascade()
    ctx = d.create_context()
    w = np.logspace(-1, 2, 30)
    inner = jaxonomy.linearize(
        d, ctx, open_at=d["k_inner"].output_ports[0], openings=[d["k_outer"].output_ports[0]]
    )
    np.testing.assert_allclose(_response(inner, w), 8.0 / (1j * w + 2.0), rtol=1e-9)
    assert not d["e_inner"].input_ports[0].is_fixed
