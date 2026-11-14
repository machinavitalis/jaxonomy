# SPDX-License-Identifier: MIT

"""A PID tuned at every point of a gain schedule in one call: trims and
linearizations vmapped over the points, a design per point, each checked,
and the gain tables."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem
from jaxonomy.optimization import tune_gain_schedule

pytestmark = pytest.mark.minimal

R, L_M, KT, J, B, C = 1.0, 0.5e-3, 0.05, 2e-5, 1e-5, 2e-6


class Motor(LeafSystem):
    """DC motor with quadratic drag: state (current, speed), input voltage,
    output speed."""

    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.declare_input_port()
        self.declare_continuous_state(shape=(2,), ode=self._ode)
        self.declare_continuous_state_output()

    def _ode(self, _time, state, v, **_params):
        i, w = state.continuous_state[0], state.continuous_state[1]
        di = (v - R * i - KT * w) / L_M
        dw = (KT * i - B * w - C * w * jnp.abs(w)) / J
        return jnp.stack([di, dw])


def _speed():
    class Speed(LeafSystem):
        def __init__(self, name=None, **kwargs):
            super().__init__(name=name, **kwargs)
            self.declare_input_port()
            self.declare_output_port(lambda t, s, x, **p: x[1], requires_inputs=True)

    b = jaxonomy.DiagramBuilder()
    m = b.add(Motor(name="motor"))
    w = b.add(Speed(name="speed"))
    b.connect(m.output_ports[0], w.input_ports[0])
    b.export_input(m.input_ports[0], name="v")
    b.export_output(w.output_ports[0], name="w")
    d = b.build(name="plant")
    d.input_ports[0].fix_value(jnp.array(0.0))  # free in the trims
    return d


POINTS = np.array([10.0, 20.0, 30.0, 40.0, 50.0])


def test_a_schedule_tunes_and_checks_every_point_in_one_call():
    plant = _speed()
    ctx = plant.create_context().with_continuous_state([jnp.array([0.1, 10.0])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sched = tune_gain_schedule(
            plant, ctx, plant.output_ports[0], POINTS, Ms=1.4, Mt=1.4,
            n=100, sim_time=0.5, pid_gains_0=[0.05, 1.0, 0.0],
            pid_gains_upper_bounds=[1.0, 50.0, 0.01],
        )
    assert sched.gains.shape == (5, 3)
    assert np.all(np.asarray(sched.trims.converged))
    # Each trim holds its speed; each linearization is the plant's there.
    for k, p in enumerate(POINTS):
        assert float(np.asarray(sched.trims.x[0])[k, 1]) == pytest.approx(p, rel=1e-6)
        op = lib.findop(plant, ctx, output_targets={plant.output_ports[0]: p},
                        free_inputs=plant.input_ports[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = jaxonomy.linearize(plant, ctx.with_continuous_state(op.x), input_value=op.u)
        np.testing.assert_allclose(np.asarray(sched.plants.A)[k], np.asarray(alone.A), rtol=1e-9)
    # Every point is checked on its own loop and meets the peaks.
    assert sched.passed.all(), [(r.Ms_realized, r.Mt_realized) for r in sched.results]
    for r, m in zip(sched.results, sched.margins):
        assert m.sensitivity_peak <= 1.4 and m.complementary_sensitivity_peak <= 1.4
        assert r.Ms_realized == pytest.approx(m.sensitivity_peak, rel=1e-9)
    # The tables give each point's gains back.
    tables = sched.tables()
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(30.0, name="w"))
    t = b.add(tables["ki"])
    b.connect(src.output_ports[0], t.input_ports[0])
    d = b.build()
    assert float(t.output_ports[0].eval(d.create_context())) == pytest.approx(sched.gains[2, 1])


def test_a_schedule_needs_increasing_points():
    plant = _speed()
    with pytest.raises(ValueError, match="increasing"):
        tune_gain_schedule(plant, plant.create_context(), plant.output_ports[0],
                           [10.0, 5.0], Ms=1.4, Mt=1.4)
