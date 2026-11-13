# SPDX-License-Identifier: MIT

"""Model-based feedforward: a plant model's inverse fed by a smooth reference
and its derivatives, outside the feedback loop."""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.library import ModelInverseFeedforward, SmoothTrajectory, loop_margins
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

TIGHT = SimulatorOptions(rtol=1e-10, atol=1e-12, max_major_step_length=1e-3, buffer_length=20000)


def test_a_smooth_trajectory_and_its_derivatives():
    traj = SmoothTrajectory(start=1.0, end=3.0, duration=2.0, t_start=0.5, n_derivatives=3)
    ctx = traj.create_context()
    for t in (0.0, 0.5, 1.0, 1.5, 2.5, 3.0):
        z = np.asarray(traj.output_ports[0].eval(ctx.with_time(t)))
        tau = np.clip((t - 0.5) / 2.0, 0, 1)
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / 2.0
        dds = (60 * tau - 180 * tau**2 + 120 * tau**3) / 4.0
        inside = 0.5 <= t <= 2.5
        np.testing.assert_allclose(z[:3], [1.0 + 2.0 * s, 2.0 * ds * inside, 2.0 * dds * inside], atol=1e-12)


def _open_loop(plant_tf, model, t_end=2.5, **ff_kwargs):
    """The plant driven by the feedforward alone, on a minimum-jerk move."""
    b = jaxonomy.DiagramBuilder()
    traj = b.add(SmoothTrajectory(0.0, 1.0, 1.5, 0.2, n_derivatives=3, name="traj"))
    ff = b.add(ModelInverseFeedforward(model, name="ff", **ff_kwargs))
    plant = b.add(lib.TransferFunction(*plant_tf, name="plant"))
    if ff_kwargs.get("filter_time_constant"):
        pick = b.add(lib.FeedthroughBlock(lambda z: z[0], name="r"))
        b.connect(traj.output_ports[0], pick.input_ports[0])
        b.connect(pick.output_ports[0], ff.input_ports[0])
    else:
        d = ff.relative_degree
        pick = b.add(lib.FeedthroughBlock(lambda z: z[: d + 1], name="r"))
        b.connect(traj.output_ports[0], pick.input_ports[0])
        b.connect(pick.output_ports[0], ff.input_ports[0])
    b.connect(ff.output_ports[0], plant.input_ports[0])
    r0 = b.add(lib.FeedthroughBlock(lambda z: z[0], name="r0"))
    b.connect(traj.output_ports[0], r0.input_ports[0])
    diagram = b.build()
    res = jaxonomy.simulate(diagram, diagram.create_context(), (0.0, t_end), options=TIGHT,
                            recorded_signals={"y": plant.output_ports[0], "r": r0.output_ports[0]})
    return np.asarray(res.outputs["y"]) - np.asarray(res.outputs["r"])


@pytest.mark.parametrize(
    "tf",
    [([2.0], [1.0, 3.0, 2.0]),            # no zeros: a polynomial in r, r', r''
     ([1.0, 2.0], [1.0, 4.0, 3.0])],      # a stable zero at -2: plus a filter
)
def test_the_inverse_of_an_exact_model_tracks_without_feedback(tf):
    err = _open_loop(tf, tf)
    assert np.max(np.abs(err)) < 1e-6


def test_the_filtered_inverse_needs_the_reference_alone():
    tf = ([2.0], [1.0, 3.0, 2.0])
    err = _open_loop(tf, tf, filter_time_constant=0.01, t_end=3.0)
    assert np.max(np.abs(err)) < 0.05  # a 10 ms lag on a 1.5 s move
    assert abs(err[-1]) < 1e-6  # the lag's DC gain is 1


def test_a_non_minimum_phase_plant_is_refused_with_its_zero():
    with pytest.raises(ValueError, match=r"zero at 1\b.*non-minimum"):
        ModelInverseFeedforward(([-1.0, 1.0], [1.0, 2.0, 1.0]), name="ff")
    with pytest.raises(ValueError, match="zero at 0"):
        ModelInverseFeedforward(([1.0, 0.0], [1.0, 2.0, 1.0]))


# A DC motor's PI speed loop following a 40 rad/s move in 1 s. The motor has a
# quadratic drag the linear model leaves out, and the model's inertia is 10 %
# too large.
R, L, KT, KE, J, B, DRAG = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001, 5e-5
KP, KI, TAU = 2.0, 6.0, 0.002
AMP, DUR = 40.0, 1.0
W0 = AMP / 2  # the model is the motor linearized at the move's mean speed


def _motor_model():
    b_eff = B + 2 * DRAG * W0
    num, den = [KT], [L * 1.1 * J, R * 1.1 * J + L * b_eff, R * b_eff + KT * KE]
    u0 = R * (B * W0 + DRAG * W0**2) / KT + KE * W0  # the voltage holding W0
    return ModelInverseFeedforward((num, den), operating_point=(W0, u0), name="ff")


def _motor_loop(with_ff, closed=True):
    b = jaxonomy.DiagramBuilder()
    e = b.add(lib.Adder(2, operators="+-", name="e"))
    kp = b.add(lib.Gain(KP, name="kp"))
    ii = b.add(lib.Integrator(0.0, name="ii"))
    ki = b.add(lib.Gain(KI, name="ki"))
    cmd = b.add(lib.Adder(3, operators="+++", name="cmd"))
    b.connect(e.output_ports[0], kp.input_ports[0])
    b.connect(e.output_ports[0], ii.input_ports[0])
    b.connect(ii.output_ports[0], ki.input_ports[0])
    b.connect(kp.output_ports[0], cmd.input_ports[0])
    b.connect(ki.output_ports[0], cmd.input_ports[1])
    traj = b.add(SmoothTrajectory(0.0, AMP, DUR, 0.0, n_derivatives=2, name="traj"))
    r = b.add(lib.FeedthroughBlock(lambda z: z[0], name="r"))
    b.connect(traj.output_ports[0], r.input_ports[0])
    if with_ff:
        ff = b.add(_motor_model())
        b.connect(traj.output_ports[0], ff.input_ports[0])
        b.connect(ff.output_ports[0], cmd.input_ports[2])
    else:
        z = b.add(lib.Constant(0.0, name="no_ff"))
        b.connect(z.output_ports[0], cmd.input_ports[2])
    vn = b.add(lib.Adder(3, operators="+--", name="vn"))
    i = b.add(lib.Integrator(0.0, name="i"))
    il = b.add(lib.Gain(1 / L, name="il"))
    rr = b.add(lib.Gain(R, name="R"))
    emf = b.add(lib.Gain(KE, name="Ke"))
    kt = b.add(lib.Gain(KT, name="Kt"))
    w = b.add(lib.Integrator(0.0, name="w"))
    fr = b.add(lib.Gain(B, name="b"))
    drag = b.add(lib.FeedthroughBlock(lambda x: DRAG * x * jnp.abs(x), name="drag"))
    tq = b.add(lib.Adder(3, operators="+--", name="tq"))
    ij = b.add(lib.Gain(1 / J, name="iJ"))
    se = b.add(lib.Adder(2, operators="+-", name="se"))
    sg = b.add(lib.Gain(1 / TAU, name="sg"))
    y = b.add(lib.Integrator(0.0, name="y"))
    for src, dst in [(cmd, (vn, 0)), (rr, (vn, 1)), (emf, (vn, 2)), (vn, (il, 0)), (il, (i, 0)),
                     (i, (rr, 0)), (i, (kt, 0)), (kt, (tq, 0)), (fr, (tq, 1)), (drag, (tq, 2)),
                     (tq, (ij, 0)), (ij, (w, 0)), (w, (fr, 0)), (w, (drag, 0)), (w, (emf, 0)),
                     (w, (se, 0)), (y, (se, 1)), (se, (sg, 0)), (sg, (y, 0))]:
        b.connect(src.output_ports[0], dst[0].input_ports[dst[1]])
    if closed:
        b.connect(r.output_ports[0], e.input_ports[0])
        b.connect(y.output_ports[0], e.input_ports[1])
        return b.build(), w, r
    zero = b.add(lib.Constant(0.0, name="zero"))
    b.connect(zero.output_ports[0], e.input_ports[1])
    b.export_input(e.input_ports[0], "e")
    b.export_output(y.output_ports[0], "y")
    return b.build(), w, r


def _rms_error(with_ff):
    d, w, r = _motor_loop(with_ff)
    res = jaxonomy.simulate(d, d.create_context(), (0.0, DUR + 0.5), options=TIGHT,
                            recorded_signals={"w": w.output_ports[0], "r": r.output_ports[0]})
    err = np.asarray(res.outputs["w"]) - np.asarray(res.outputs["r"])
    return float(np.sqrt(np.mean(err**2)))


def test_feedforward_cuts_the_tracking_error_of_a_speed_loop():
    factor = _rms_error(False) / _rms_error(True)
    # The linear model reaches 5.6x here; the quadratic drag it leaves out
    # is two thirds of the friction at full speed.
    assert factor >= 5.0, factor


def test_feedforward_leaves_the_loop_margins_unchanged():
    def margins(with_ff):
        d, _, _ = _motor_loop(with_ff, closed=False)
        d.input_ports[0].fix_value(0.0)
        lin = jaxonomy.linearize(d, d.create_context())
        return loop_margins(lin)

    with_ff, without = margins(True), margins(False)
    assert abs(with_ff.phase_margin - without.phase_margin) <= 1e-9
    assert abs(with_ff.gain_margin_db - without.gain_margin_db) <= 1e-9
    assert with_ff.phase_margin > 30.0
