"""SecondOrderIntegrator against closed-form motion under constant acceleration."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError


def _run(block, accel, tf):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    a = b.add(library.Constant(accel, name="a"))
    b.connect(a.output_ports[0], blk.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, tf),
        options=jaxonomy.SimulatorOptions(rtol=1e-9, atol=1e-11),
        recorded_signals={"x": blk.output_ports[0], "v": blk.output_ports[1]},
    )
    return np.asarray(res.time), np.asarray(res.outputs["x"]), np.asarray(res.outputs["v"])


def test_free_motion_is_the_constant_acceleration_solution():
    t, x, v = _run(
        library.SecondOrderIntegrator(1.0, 2.0, name="s"), accel=3.0, tf=2.0
    )
    assert np.allclose(x, 1.0 + 2.0 * t + 1.5 * t**2, atol=1e-6)
    assert np.allclose(v, 2.0 + 3.0 * t, atol=1e-6)


def test_velocity_limit_holds_while_the_acceleration_pushes():
    # v = min(t, 2); x = t^2/2 up to t = 2, then 2 + 2 (t - 2)
    t, x, v = _run(
        library.SecondOrderIntegrator(velocity_upper=2.0, name="s"),
        accel=1.0,
        tf=4.0,
    )
    assert np.allclose(v, np.minimum(t, 2.0), atol=1e-6)
    expect = np.where(t <= 2.0, t**2 / 2, 2.0 + 2.0 * (t - 2.0))
    assert np.allclose(x, expect, atol=1e-5)


def test_lower_velocity_limit():
    t, _, v = _run(
        library.SecondOrderIntegrator(velocity_lower=-1.0, name="s"),
        accel=-1.0,
        tf=3.0,
    )
    assert np.allclose(v, np.maximum(-t, -1.0), atol=1e-6)


def test_position_limit_stops_the_mass_and_loses_its_velocity():
    # reaches x = 1 at t = sqrt(2) with v = sqrt(2), and stays with v = 0
    t, x, v = _run(
        library.SecondOrderIntegrator(position_upper=1.0, name="s"),
        accel=1.0,
        tf=3.0,
    )
    hit = np.sqrt(2.0)
    before, after = t < hit - 1e-3, t > hit + 1e-3
    assert np.allclose(x[before], t[before] ** 2 / 2, atol=1e-6)
    assert np.allclose(x[after], 1.0, atol=1e-6)
    assert np.allclose(v[after], 0.0, atol=1e-6)


def test_position_limit_lets_the_mass_leave_when_the_acceleration_reverses():
    b = jaxonomy.DiagramBuilder()
    s = b.add(library.SecondOrderIntegrator(position_lower=0.0, name="s"))
    # accelerate downward for 1 s from x = 0.5 (v: 0 -> -1; x: 0.5 -> 0, hit at
    # t = 1), then upward
    step = b.add(library.Step(start_value=-1.0, end_value=2.0, step_time=2.0, name="a"))
    b.connect(step.output_ports[0], s.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 3.0),
        options=jaxonomy.SimulatorOptions(rtol=1e-9, atol=1e-11),
        recorded_signals={"x": s.output_ports[0], "v": s.output_ports[1]},
    )
    t, x, v = np.asarray(res.time), np.asarray(res.outputs["x"]), np.asarray(res.outputs["v"])
    # held at 0 with zero velocity from t = 1 to 2, then x = (t - 2)^2
    mid = (t > 1.05) & (t < 1.95)
    assert np.allclose(x[mid], 0.0, atol=1e-6) and np.allclose(v[mid], 0.0, atol=1e-6)
    late = t > 2.05
    assert np.allclose(x[late], (t[late] - 2.0) ** 2, atol=1e-5)


def test_vector_states():
    t, x, v = _run(
        library.SecondOrderIntegrator(
            np.array([0.0, 1.0]), np.array([1.0, 0.0]), name="s"
        ),
        accel=np.array([0.0, 2.0]),
        tf=1.0,
    )
    assert np.allclose(x[-1], [1.0, 2.0], atol=1e-6)
    assert np.allclose(v[-1], [1.0, 2.0], atol=1e-6)


def test_inverted_limits_are_rejected():
    with pytest.raises(BlockParameterError):
        library.SecondOrderIntegrator(velocity_lower=1.0, velocity_upper=0.0)
