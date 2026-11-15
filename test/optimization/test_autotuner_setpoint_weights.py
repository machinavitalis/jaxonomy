# SPDX-License-Identifier: MIT

"""``AutoTuner.tune_setpoint_weights`` tunes a 2-DOF PID's setpoint weights
for the step, its feedback gains kept, and ``AutoTuner.blocks`` returns them.

The plants are the DC motor speed loops of ``test_autotuner_on_the_plant``
(a 12 V supply, back-calculation anti-windup), stepped from rest to
40 rad/s, with the 2-DOF PID at a 1 ms sample period.
"""

import importlib.util
import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import AutoTuner, SetpointWeights, StepTarget

if importlib.util.find_spec("control") is None:
    pytest.skip("python-control not installed", allow_module_level=True)

from test.library.test_pid_anti_windup import N, V_MAX, W_REF, motor  # noqa: E402
from test.optimization.test_autotuner_on_the_plant import (  # noqa: E402
    GAINS_PID,
    OVERSHOOT_PCT,
    START,
    _operating_point,
    _rigid_motor,
)

DT = 1e-3
# A PI under the robustness floor on the flexible motor: Ms 1.96, a gain
# margin of 7.3 dB and a phase margin of 86 degrees.
FLOOR_PI = [0.39, 1.101]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _motor_tuner(settling_time, overshoot=OVERSHOOT_PCT):
    x_op, v0 = _operating_point()
    return AutoTuner(
        motor(), n=N, sim_time=1.5, x_op=x_op, u_op=v0, pid_gains_0=START, structure="PI",
        output_min=-V_MAX, output_max=V_MAX, anti_windup_method="back_calc",
        step=StepTarget(final_value=W_REF, initial_value=0.0, x0=np.zeros(5),
                        overshoot=overshoot, settling_time=settling_time),
    )


def _command_to_a_measurement(pid):
    """The block's command with the setpoint held at 0 and a sine measured."""
    b = jaxonomy.DiagramBuilder()
    p = b.add(pid)
    r = b.add(lib.Constant(0.0, name="r"))
    y = b.add(lib.Sine(amplitude=5.0, frequency=20.0, name="y"))
    b.connect(r.output_ports[0], p.input_ports[0])
    b.connect(y.output_ports[0], p.input_ports[1])
    d = b.build()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 0.5), recorded_signals={"u": p.output_ports[0]})
    return np.asarray(res.outputs["u"])


def test_setpoint_weights_cut_the_floor_designs_overshoot_and_keep_its_margins():
    tuner = _motor_tuner(settling_time=0.75)

    w = tuner.tune_setpoint_weights(FLOOR_PI, dt=DT)

    assert isinstance(w, SetpointWeights) and w.met, w.problems
    assert w.c == 1.0 and 0.0 < w.b < 1.0          # a PI: only b is tuned
    assert w.step.overshoot < 0.5 * w.baseline.overshoot
    assert w.step.settling_time <= 0.75 < w.step.settling_time + 0.25
    # The margins are the gains': under the floor, as checked on their own.
    check = tuner.check(FLOOR_PI)
    assert w.margins.sensitivity_peak == check.margins.sensitivity_peak <= 2.0
    assert w.margins.gain_margin_db == check.margins.gain_margin_db >= 6.0
    assert check.robustness == []
    # The weights do not enter the feedback path: with the setpoint held,
    # the tuned block commands the same as b = c = 1 to the same measurement.
    tuned, = tuner.blocks(FLOOR_PI, "PIDController2DOF", dt=DT)
    one = tuner.block(FLOOR_PI, "PIDController2DOF", dt=DT, b=1.0, c=1.0, name="one")
    assert tuned.parameters["b"].get() == w.b and tuned.parameters["c"].get() == w.c
    np.testing.assert_allclose(_command_to_a_measurement(tuned), _command_to_a_measurement(one),
                               rtol=0.0, atol=1e-12)
    # other gains do not take these weights
    assert tuner.block([0.3, 1.0], "PIDController2DOF", dt=DT).parameters["b"].get() == 1.0


def test_setpoint_weights_bring_a_windup_overshoot_within_its_target():
    """A slower PI overshoots 12.9 % with b = 1, over its 10 % target; the
    weights keep the gains and meet it within the stated settling time."""
    tuner = _motor_tuner(settling_time=1.3)
    w = tuner.tune_setpoint_weights([0.25, 1.5], dt=DT)
    assert w.baseline.overshoot > OVERSHOOT_PCT
    assert w.met, w.problems
    assert w.step.overshoot <= OVERSHOOT_PCT and w.step.settling_time <= 1.3
    assert len(w.weights) == 21 and np.all(w.weights[:, 1] == 1.0)


def test_setpoint_weights_tune_the_derivative_weight_with_a_derivative_gain():
    plant, x_op, v_op = _rigid_motor()
    tuner = AutoTuner(
        plant, n=100.0, x_op=x_op, u_op=v_op, pid_gains_0=list(GAINS_PID),
        output_min=-V_MAX, output_max=V_MAX, anti_windup_method="back_calc",
        step=StepTarget(final_value=W_REF, initial_value=0.0, x0=np.zeros(2),
                        overshoot=OVERSHOOT_PCT, settling_time=0.5),
    )
    w = tuner.tune_setpoint_weights(GAINS_PID, dt=DT, n=20.0)
    assert w.met, w.problems
    assert len(w.weights) == 21 * 5 and set(np.unique(w.weights[:, 1])) == {0.0, 0.25, 0.5, 0.75, 1.0}
    assert w.c < 1.0 and w.b < 1.0
    assert w.step.overshoot < w.baseline.overshoot
    pid, = tuner.blocks(GAINS_PID, "PIDController2DOF", dt=DT, n=20.0)
    assert (pid.parameters["b"].get(), pid.parameters["c"].get()) == (w.b, w.c)
    assert tuner.block(GAINS_PID, "PIDController2DOF", dt=DT, n=20.0, c=0.0).parameters["c"].get() == 0.0


def test_setpoint_weights_need_a_step_target():
    plant, x_op, v_op = _rigid_motor()
    tuner = AutoTuner(plant, n=100.0, x_op=x_op, u_op=v_op, pid_gains_0=list(GAINS_PID))
    with pytest.raises(ValueError, match="needs a StepTarget"):
        tuner.tune_setpoint_weights(GAINS_PID, dt=DT)
