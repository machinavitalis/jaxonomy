# SPDX-License-Identifier: MIT

"""``AutoTuner`` tunes the PID with its limits and anti-windup, checks the
step on the plant it will run as well as the peaks on the linear loop, and
starts from a PID with no derivative gain.

The plant is the DC motor speed loop of ``test_pid_anti_windup``: a 12 V
supply, quadratic drag, a shaft mode at 141 rad/s and a 2 ms speed sensor,
stepped from rest to 40 rad/s.
"""

import importlib.util
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import AutoTuner, StepTarget

if importlib.util.find_spec("control") is None:
    pytest.skip("python-control not installed", allow_module_level=True)

from test.library.test_pid_anti_windup import N, V_MAX, W_REF, motor, trim_state  # noqa: E402

pytestmark = pytest.mark.minimal

PM_DEG = 45.0
MS_45_DEG = 1.0 / (2.0 * np.sin(np.radians(PM_DEG) / 2.0))   # 1.307
OVERSHOOT_PCT, SETTLING_S = 10.0, 0.5
START = [0.05, 0.5, 0.0]          # the block's own gains, no derivative gain
UPPER = [2.0, 20.0, 0.01]


def _operating_point():
    x0, v0 = trim_state()
    return np.concatenate([np.ravel(np.asarray(v)) for v in x0]), v0


def _linear_plant():
    """The motor linearised at 40 rad/s, voltage to measured speed."""
    x_op, v0 = _operating_point()
    m = motor()
    m.input_ports[0].fix_value(jnp.array(v0))
    ctx = m.create_context()
    for name, value in zip(("i", "w", "w_load", "twist", "sensor"), trim_state()[0]):
        ctx = ctx.with_subcontext(m[name].system_id, ctx[m[name].system_id].with_continuous_state(value))
    lin = jaxonomy.linearize(m, ctx, output_port=m.output_ports[0])
    return lib.LTISystem(lin.A, lin.B, lin.C, lin.D, name="plant")


def _tune(tuner):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tuner.tune()


@pytest.mark.parametrize("structure", ["PID", "PI"])
def test_the_tuner_converges_from_a_pid_with_no_derivative_gain(structure):
    tuner = AutoTuner(_linear_plant(), n=N, sim_time=2.0, pid_gains_0=START, Ms=MS_45_DEG,
                      Mt=MS_45_DEG, structure=structure)
    gains, res = _tune(tuner)
    assert res.success, res.message
    assert res.Ms_realized <= MS_45_DEG
    assert gains[0] > 0 and gains[1] > 0
    if structure == "PI":
        assert gains[2] == 0.0


def _golden_tuner(structure, Ms, method):
    x_op, v0 = _operating_point()
    return AutoTuner(
        motor(), n=N, sim_time=1.5, x_op=x_op, u_op=v0, pid_gains_0=START,
        pid_gains_upper_bounds=UPPER, Ms=Ms, Mt=Ms, phase_margin=PM_DEG, structure=structure,
        output_min=-V_MAX, output_max=V_MAX, anti_windup_method=method,
        step=StepTarget(final_value=W_REF, initial_value=0.0, x0=np.zeros(5),
                        overshoot=OVERSHOOT_PCT, settling_time=SETTLING_S),
    )


def test_the_tuner_meets_the_step_on_the_plant_with_its_limit():
    """A PI tuned with its 12 V limit and back-calculation: on the plant,
    overshoot at most 10 % and settling within 0.5 s, a phase margin of at
    least 45 degrees on the linear loop, and no windup overshoot."""
    tuner = _golden_tuner("PI", 100.0, "back_calc")
    gains, res = _tune(tuner)
    assert res.success, res.message
    check = res.check
    assert check.step.overshoot <= OVERSHOOT_PCT
    assert check.step.settling_time <= SETTLING_S
    assert check.margins.phase_margin >= PM_DEG
    assert check.windup_overshoot == 0.0
    # its own run, read back: the integral term stays within the supply
    t, y, u, integral = tuner.step_response(gains)
    assert np.all(np.abs(u) <= V_MAX * (1 + 1e-12)) and np.all(np.abs(integral) <= V_MAX)
    # A phase margin is all it was asked: this loop's sensitivity peak is
    # 4.1 and its gain margin 1.43 (3 dB). The next test asks for the peak.
    assert check.margins.sensitivity_peak > 3.0


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_with_the_peak_of_45_degrees_no_pid_the_search_finds_settles_in_half_a_second():
    """Asked for Ms = Mt = 1.307 (which implies 45 degrees and a gain margin
    of 4.2), the tuner fails the settling target and shows the fastest step
    its search over the feasible gains reaches: 0.88 s, as hand tuning did."""
    tuner = _golden_tuner("PID", MS_45_DEG, "back_calc")
    gains, res = _tune(tuner)
    assert not res.success
    assert "settling time" in res.message and "AutoTuner.search" in res.message
    best = res.search.best
    assert res.search.feasible > 100 and not res.search.met
    assert best.margins.sensitivity_peak <= MS_45_DEG and best.margins.phase_margin >= PM_DEG
    assert best.step.overshoot <= OVERSHOOT_PCT
    assert 0.8 < best.step.settling_time
    assert np.min(res.search.settling_times[res.search.overshoots <= OVERSHOOT_PCT]) > SETTLING_S


def test_a_step_target_missed_on_the_plant_fails_the_design():
    """The linear design meets its peak; on the plant it overshoots 15.9 %
    with clamping. Without bounds to search, the tuner says so and fails."""
    x_op, v0 = _operating_point()
    tuner = AutoTuner(
        motor(), n=N, sim_time=1.5, x_op=x_op, u_op=v0, pid_gains_0=[0.1, 1.0, 0.001],
        Ms=1.307, Mt=1.307, output_min=-V_MAX, output_max=V_MAX,
        anti_windup_method="clamping",
        step=StepTarget(final_value=W_REF, initial_value=0.0, x0=np.zeros(5), overshoot=OVERSHOOT_PCT),
    )
    check = tuner.check([0.185137211, 2.04561187, 0.0])
    assert check.margins.sensitivity_peak <= 1.307
    assert check.step.overshoot > OVERSHOOT_PCT
    assert check.windup_overshoot == 0.0            # the linear loop overshoots 21 % itself
    assert check.problems == [f"step overshoot {check.step.overshoot:.4g} % > 10 % on the plant"]


# --- the robustness floor: Ms <= 2 and a gain margin of 6 dB, reported whatever was asked -------------------------------
FLOOR_MS, FLOOR_GM_DB = 2.0, 6.0
SHAFT_MODE, SHAFT_DAMPING = 141.7, 0.022     # rad/s, of the motor's linearisation at 40 rad/s


def test_a_design_under_the_robustness_floor_is_called_out_though_it_meets_its_targets():
    """Asked for Ms = 3 and a phase margin of 45 degrees, the PI meets both
    (Ms 3, 46.6 degrees), and its 4.6 dB of gain margin and its peak above 2
    are reported and warned about."""
    tuner = AutoTuner(_linear_plant(), n=N, sim_time=2.0, pid_gains_0=START, Ms=3.0, Mt=100.0,
                      phase_margin=PM_DEG, structure="PI")
    with pytest.warns(UserWarning, match="under the robustness floor") as caught:
        gains, res = tuner.tune()
    assert res.success
    check = res.check
    assert check.met and check.phase_margin >= PM_DEG
    assert check.sensitivity_peak == check.margins.sensitivity_peak > FLOOR_MS
    assert check.gain_margin_db == check.margins.gain_margin_db < FLOOR_GM_DB
    assert check.robustness == [
        f"sensitivity peak {check.sensitivity_peak:.4g} > 2", f"gain margin {check.gain_margin_db:.3g} dB < 6 dB",
    ]
    assert "under the robustness floor" in res.message
    assert [str(w.message) for w in caught if "misses" in str(w.message)] == []


NOTCH = ([1.0, 2 * SHAFT_DAMPING * SHAFT_MODE, SHAFT_MODE**2], [1.0, 1.4 * SHAFT_MODE, SHAFT_MODE**2])
LOW_PASS = ([SHAFT_MODE**2], [1.0, 1.4 * SHAFT_MODE, SHAFT_MODE**2])


def _floor_tuner(plant, x_op, v0, **kwargs):
    return AutoTuner(
        plant, n=N, sim_time=1.5, x_op=x_op, u_op=v0, pid_gains_0=START, pid_gains_upper_bounds=UPPER,
        Ms=FLOOR_MS, Mt=100.0, phase_margin=PM_DEG, structure="PI", output_min=-V_MAX, output_max=V_MAX,
        anti_windup_method="back_calc",
        step=StepTarget(final_value=W_REF, initial_value=0.0, x0=np.zeros(5), overshoot=OVERSHOOT_PCT,
                        settling_time=SETTLING_S),
        **kwargs,
    )


def test_the_linear_plant_names_its_shaft_mode():
    tuner = AutoTuner(_linear_plant(), n=N, pid_gains_0=START)
    (mode,) = tuner.lightly_damped_modes()
    assert mode.frequency == pytest.approx(SHAFT_MODE, rel=1e-3)
    assert mode.damping == pytest.approx(SHAFT_DAMPING, rel=0.05)


def test_an_output_filter_sits_between_the_pid_and_the_plant():
    """The tuner's plant is the filter then the plant, and its blocks are
    the PID and the filter as a TransferFunction."""
    plant = _linear_plant()
    P = (np.asarray(plant.A), np.asarray(plant.B), np.asarray(plant.C), np.asarray(plant.D))
    tuner = AutoTuner(plant, n=N, pid_gains_0=START, output_filter=NOTCH, output_min=-V_MAX, output_max=V_MAX)
    assert np.shape(tuner.A) == (P[0].shape[0] + 2,) * 2

    def response(A, B, C, D, w):
        return (C @ np.linalg.solve(1j * w * np.eye(A.shape[0]) - A, B) + D)[0, 0]

    for w in (1.0, 50.0, SHAFT_MODE, 1e3):
        s = 1j * w
        notch = np.polyval(NOTCH[0], s) / np.polyval(NOTCH[1], s)
        got = response(*(np.asarray(m) for m in (tuner.A, tuner.B, tuner.C, tuner.D)), w)
        assert got == pytest.approx(notch * response(*P, w), rel=1e-9)
    pid, filt = tuner.blocks([0.4, 1.1, 0.0])
    assert isinstance(pid, lib.PID) and pid.parameters["output_max"].get() == V_MAX
    assert isinstance(filt, lib.TransferFunction) and filt.name == "output_filter"
    assert list(np.asarray(filt.parameters["num"].get())) == pytest.approx(NOTCH[0])
    assert list(np.asarray(filt.parameters["den"].get())) == pytest.approx(NOTCH[1])


def test_the_check_of_a_stiff_loop_has_a_finite_linear_step():
    """Behind a second-order low-pass at the shaft mode the closed loop is
    stable but stiff and strongly coupled (a state matrix of norm 2e6): its
    linear step stays finite and the check completes."""
    x_op, v0 = _operating_point()
    check = _floor_tuner(motor(), x_op, v0, output_filter=LOW_PASS).check([2.0, 6.19206869, 0.0])
    assert check.margins.closed_loop_stable
    assert np.isfinite(check.linear_step.overshoot) and np.isfinite(check.linear_step.settling_time)
    assert check.robustness == []


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_under_the_robustness_floor_no_pi_settles_the_motor_in_half_a_second():
    """With Ms <= 2 and a phase margin of 45 degrees, the fastest PI the
    search finds settles in 0.56 s; the shaft mode caps the bandwidth."""
    x_op, v0 = _operating_point()
    s = _floor_tuner(motor(), x_op, v0).search(points=12)
    best = s.best
    assert not s.met and s.feasible > 50
    assert best.robustness == [] and best.gain_margin_db >= FLOOR_GM_DB and best.phase_margin >= PM_DEG
    assert best.step.overshoot <= OVERSHOOT_PCT
    assert 0.5 < best.step.settling_time < 0.6


def _settled(t, y, band=0.02):
    """2 % settling time and overshoot (%) of a step from 0 to W_REF."""
    outside = np.flatnonzero(np.abs(y - W_REF) > band * W_REF)
    return (t[outside[-1] + 1] if outside.size else 0.0), max(0.0, (np.max(y) - W_REF) / W_REF * 100.0)


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_a_missed_floor_suggests_a_notch_at_the_shaft_mode_that_meets_every_target():
    """Under the floor no PI settles in 0.5 s; the tuner names the 141.7 rad/s
    shaft mode, suggests a notch there without adding it, and the design
    behind the notch, placed as its blocks, settles in 0.38 s."""
    x_op, v0 = _operating_point()
    tuner = _floor_tuner(motor(), x_op, v0)
    gains, res = _tune(tuner)
    assert not res.success and "res.search.notch" in res.message
    notch = res.search.notch
    assert notch.mode.frequency == pytest.approx(SHAFT_MODE, rel=1e-3)
    assert notch.mode.damping == pytest.approx(SHAFT_DAMPING, rel=0.05)
    w, z = notch.mode.frequency, notch.mode.damping
    assert notch.numerator == pytest.approx((1.0, 2 * z * w, w * w))
    assert notch.denominator == pytest.approx((1.0, 1.4 * w, w * w))
    assert tuner.output_filter is None and not np.allclose(gains, notch.gains)   # not added
    assert notch.met, notch.check.problems
    c = notch.check
    assert c.step.settling_time <= SETTLING_S and c.step.overshoot <= OVERSHOOT_PCT
    assert c.phase_margin >= PM_DEG and c.gain_margin_db >= FLOOR_GM_DB and c.sensitivity_peak <= FLOOR_MS
    assert c.robustness == [] and c.windup_overshoot == 0.0

    # The suggestion as the blocks a model places: ref -> err -> PID -> notch -> motor, from rest.
    pid, filt = notch.blocks()
    b = jaxonomy.DiagramBuilder()
    m, p, f = b.add(motor()), b.add(pid), b.add(filt)
    ref = b.add(lib.Step(0.0, W_REF, 0.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    for src, (dst, k) in ((ref, (err, 0)), (m, (err, 1)), (err, (p, 0)), (p, (f, 0)), (f, (m, 0))):
        b.connect(src.output_ports[0], dst.input_ports[k])
    loop = b.build()
    run = jaxonomy.simulate(loop, loop.create_context(), (0.0, 1.5), recorded_signals={"y": m.output_ports[0]},
                            options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10, max_major_step_length=1e-3))
    grid = np.linspace(0.0, 1.5, 1501)
    settle, over = _settled(grid, np.interp(grid, np.asarray(run.time), np.asarray(run.outputs["y"]).ravel()))
    assert settle <= SETTLING_S and over <= OVERSHOOT_PCT
    assert settle == pytest.approx(c.step.settling_time, abs=2e-3)


# --- the derivative filter against measurement noise, and the 2-DOF PID ------------------------------------------------
NOISE_STD = 1e-3**0.5           # rad/s RMS on the speed sensor (0.032)
EFFORT_RMS_MAX = 0.05 * V_MAX   # noise-driven command within 5 % of the supply
PM_LOSS_MAX = 6.0               # degrees the filter may cost against an unfiltered derivative
GAINS_PID = (2.0, 10.0, 0.02)


def _rigid_motor():
    """The motor without the flexible load or sensor, with its drag:
    voltage (through the supply limit) to speed."""
    from test.library.test_pid_anti_windup import B, DRAG, J, KE, KT, L, R

    b = jaxonomy.DiagramBuilder()
    v = b.add(lib.Saturate(upper_limit=V_MAX, lower_limit=-V_MAX, name="v_limit"))
    volt = b.add(lib.Adder(3, operators="+--", name="volt_net"))
    i, w = b.add(lib.Integrator(0.0, name="i")), b.add(lib.Integrator(0.0, name="w"))
    inv_l, r, ke, kt = (b.add(lib.Gain(g, name=k)) for k, g in (("inv_L", 1 / L), ("R", R), ("Ke", KE), ("Kt", KT)))
    fb, drag, inv_j = (b.add(lib.Gain(g, name=k)) for k, g in (("b", B), ("drag", DRAG), ("inv_J", 1 / J)))
    absw, ww = b.add(lib.Abs(name="abs_w")), b.add(lib.Product(2, name="w_abs_w"))
    torque = b.add(lib.Adder(3, operators="+--", name="torque"))
    for src, (dst, k) in (
        (v, (volt, 0)), (r, (volt, 1)), (ke, (volt, 2)), (volt, (inv_l, 0)), (inv_l, (i, 0)), (i, (r, 0)),
        (i, (kt, 0)), (w, (ke, 0)), (w, (fb, 0)), (w, (absw, 0)), (w, (ww, 0)), (absw, (ww, 1)),
        (ww, (drag, 0)), (kt, (torque, 0)), (fb, (torque, 1)), (drag, (torque, 2)), (torque, (inv_j, 0)),
        (inv_j, (w, 0)),
    ):
        b.connect(src.output_ports[0], dst.input_ports[k])
    b.export_input(v.input_ports[0], "v")
    b.export_output(w.output_ports[0], "omega")
    i0 = (B * W_REF + DRAG * W_REF**2) / KT
    return b.build(name="motor"), np.array([i0, W_REF]), R * i0 + KE * W_REF


def test_the_tuner_chooses_the_derivative_filter_against_the_stated_noise():
    """With 0.032 rad/s RMS of sensor noise, the filter the tuner chooses keeps the
    noise-driven command within 0.6 V and costs at most 6 degrees of phase
    margin; the largest filter coefficient tried would not."""
    plant, x_op, v_op = _rigid_motor()
    tuner = AutoTuner(plant, n=100.0, x_op=x_op, u_op=v_op, pid_gains_0=list(GAINS_PID),
                      output_min=-V_MAX, output_max=V_MAX, anti_windup_method="back_calc")
    choice = tuner.filter_for_noise(GAINS_PID, NOISE_STD, EFFORT_RMS_MAX, phase_margin_loss_max=PM_LOSS_MAX)
    assert choice.met
    assert choice.effort_rms[choice.n] <= EFFORT_RMS_MAX
    assert choice.phase_margin_loss <= PM_LOSS_MAX
    assert choice.effort_rms[max(choice.effort_rms)] > EFFORT_RMS_MAX   # the choice matters
    # the effort falls as the filter tightens, and the phase lost grows
    ns = sorted(choice.effort_rms)
    assert all(choice.effort_rms[a] < choice.effort_rms[b] for a, b in zip(ns, ns[1:]))
    assert all(choice.phase_margin[a] < choice.phase_margin[b] for a, b in zip(ns, ns[1:]))

    # The design as a 2-DOF PID, with setpoint weights, its limit and anti-windup.
    pid = tuner.block(GAINS_PID, "PIDController2DOF", dt=1e-3, n=choice.n, b=0.5, c=0.0)
    assert isinstance(pid, lib.PIDController2DOF)
    params = {k: pid.parameters[k].get() for k in ("kp", "ki", "kd", "b", "c", "output_min", "output_max",
                                                   "anti_windup_gain", "filter_coefficient")}
    assert params["kp"] == GAINS_PID[0] and params["b"] == 0.5 and params["c"] == 0.0
    assert params["output_max"] == V_MAX and params["filter_coefficient"] == choice.n
    assert params["anti_windup_gain"] == pytest.approx(GAINS_PID[0] / GAINS_PID[1])
    assert pid._anti_windup_method == "back_calc"
