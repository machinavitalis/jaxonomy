# SPDX-License-Identifier: MIT

"""Studies that report each step and stop when asked (``scipy.optimize``'s
callback norm), and compute no more than they need: a co-design's two designs
side by side, a front's jacobian once a point, a trainer's update in its
compiled step with an opt-in early stop (Keras' ``EarlyStopping``)."""

from __future__ import annotations

import logging
import threading
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import CoDesignStep, ParetoStep, co_design, pareto_front
from jaxonomy.optimization.rl_env import train_policy
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

OPTIONS = SimulatorOptions(enable_autodiff=True, rtol=1e-8, atol=1e-10)


@pytest.fixture(autouse=True)
def _quiet():
    logger = logging.getLogger("jaxonomy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logger.setLevel(level)


def _ramp():
    """x' = a b from 0 to t = 1: a the hardware, b the control."""
    bld = jaxonomy.DiagramBuilder()
    one = bld.add(lib.Constant(1.0, name="one"))
    a = bld.add(lib.Gain(1.0, name="a"))
    b = bld.add(lib.Gain(1.0, name="b"))
    x = bld.add(lib.Integrator(0.0, name="x"))
    bld.connect(one.output_ports[0], a.input_ports[0])
    bld.connect(a.output_ports[0], b.input_ports[0])
    bld.connect(b.output_ports[0], x.input_ports[0])
    d = bld.build(name="ramp")

    def set_params(c, p):
        for name in ("a", "b"):
            sid = d[name].system_id
            c = c.with_subcontext(sid, c[sid].with_parameter("gain", p[name]))
        return c

    def miss(c):
        return (d["x"].output_ports[0].eval(c) - 2.0) ** 2

    return d, set_params, miss


def _co_design(**kw):
    d, set_params, miss = _ramp()
    return co_design(
        d, d.create_context(), (0.0, 1.0), {"a": 1.0}, {"b": 0.5}, set_params, miss,
        hardware_cost=lambda p: 0.1 * (p["a"] - 1.5) ** 2, bounds={"a": (0.1, 3.0), "b": (0.1, 3.0)},
        sim_options=OPTIONS, n_iter=50, **kw,
    )


def _same(r1, r2):
    for part in ("joint", "sequential"):
        p1, p2 = getattr(r1, part).params, getattr(r2, part).params
        assert set(p1) == set(p2)
        for k in p1:
            assert np.asarray(p1[k]).tobytes() == np.asarray(p2[k]).tobytes(), (part, k)
    assert r1.joint_objective == r2.joint_objective and r1.sequential_objective == r2.sequential_objective


def test_a_co_designs_two_designs_side_by_side_give_what_each_gives_alone():
    _same(_co_design(), _co_design(side_by_side=False))


def test_a_co_design_reports_each_iteration_of_both_designs_one_call_at_a_time():
    steps, inside, overlapped = [], threading.Lock(), []

    def callback(step):
        if not inside.acquire(blocking=False):
            overlapped.append(step)
            return
        try:
            steps.append(step)
        finally:
            inside.release()

    res = _co_design(callback=callback)
    assert not overlapped and not res.stopped
    assert all(isinstance(s, CoDesignStep) for s in steps)
    for design, result in (("joint", res.joint), ("sequential", res.sequential)):
        mine = [s for s in steps if s.design == design]
        assert [s.iteration for s in mine] == list(range(1, len(mine) + 1)) and mine
        assert [s.objective for s in mine] == [float(h) for h in result.history]
    _same(res, _co_design())  # reporting changes nothing


@pytest.mark.parametrize("side_by_side", [True, False])
def test_a_co_design_stops_both_designs_when_its_callback_asks(side_by_side):
    seen = []

    def callback(step):
        seen.append(step)
        if len(seen) == 2:
            raise StopIteration

    res = _co_design(callback=callback, side_by_side=side_by_side)
    whole = _co_design()
    assert res.stopped and not whole.stopped
    assert len(res.joint.history) + len(res.sequential.history) < len(whole.joint.history) + len(whole.sequential.history)
    assert len(res.joint.history) <= 2 and len(res.sequential.history) <= 2


def _two_integrators():
    b = jaxonomy.DiagramBuilder()
    outs = []
    for i in (1, 2):
        c = b.add(lib.Constant(0.0, name=f"p{i}"))
        x = b.add(lib.Integrator(0.0, name=f"x{i}"))
        b.connect(c.output_ports[0], x.input_ports[0])
        outs.append(x)
    return b.build(name="design"), outs


def _front(**kw):
    d, (x1, x2) = _two_integrators()

    def f1(run):
        return run.outputs["x1"][-1] ** 2 + run.outputs["x2"][-1] ** 2

    def f2(run):
        return (run.outputs["x1"][-1] - 1.0) ** 2 + (run.outputs["x2"][-1] - 1.0) ** 2

    return pareto_front(
        {"f1": f1, "f2": f2}, {"p1.value": (-0.5, 1.5), "p2.value": (-0.5, 1.5)},
        diagram=d, t_span=(0.0, 1.0), recorded_signals={"x1": x1.output_ports[0], "x2": x2.output_ports[0]},
        record_interval=0.1, options=SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12),
        n_points=5, start={"p1.value": 1.2, "p2.value": -0.3}, **kw,
    )


def test_a_front_computes_each_points_jacobian_once(monkeypatch):
    import scipy.optimize as so

    asked = {"fun": [], "jac": []}
    original = so.minimize

    def counting(fun, x0, *, jac=None, constraints=(), **kw):
        def note(kind, f):
            def g(u):
                asked[kind].append(np.asarray(u, dtype=float).tobytes())
                return f(u)

            return g

        cons = [dict(c, fun=note("fun", c["fun"]), jac=note("jac", c["jac"])) for c in constraints]
        return original(note("fun", fun), x0, jac=note("jac", jac), constraints=cons, **kw)

    monkeypatch.setattr(so, "minimize", counting)
    front = _front()
    # SLSQP asks for the objective's and the constraints' rows at the same point; each is computed once there.
    assert len(asked["jac"]) > front.gradients
    runs = lambda seq: sum(1 for i, u in enumerate(seq) if i == 0 or u != seq[i - 1])  # noqa: E731
    assert front.gradients == runs(asked["jac"])
    assert front.evaluations <= runs(asked["fun"]) + 2  # the two anchors' values, read once more


def test_a_front_reports_each_iteration_and_stops_when_asked():
    steps = []
    whole = _front(callback=steps.append)
    assert steps and all(isinstance(s, ParetoStep) for s in steps) and not whole.stopped
    assert [s.point for s in steps] == sorted(s.point for s in steps)
    assert steps[0].point == 0 and steps[0].of == "f1" and steps[0].levels == {}
    assert {s.of for s in steps if s.point == 1} == {"f2"}
    assert all(set(s.levels) == {"f2"} for s in steps if s.point >= 2)
    assert set(steps[0].params) == {"p1.value", "p2.value"}
    np.testing.assert_array_equal(whole.values, _front().values)  # reporting changes nothing

    def stop_at_the_third_point(step):
        if step.point == 3:
            raise StopIteration

    part = _front(callback=stop_at_the_third_point)
    members = lambda f: f.batch.outputs["x1"].shape[0]  # noqa: E731
    assert part.stopped and members(part) == 4 < members(whole)
    assert np.all(jaxonomy.optimization.non_dominated(part.values))


def _quadratic():
    target = jnp.array([1.0, -2.0, 0.5])

    def loss(p):
        return jnp.sum((p["w"] - target) ** 2) + 0.3

    return loss, {"w": jnp.zeros(3)}


def test_a_training_runs_every_iteration_by_default():
    loss, params = _quadratic()
    result = train_policy(loss, params, iterations=120, learning_rate=0.05)
    assert result.losses.shape == (120,) and result.stopped_at is None


def test_an_early_stop_ends_the_training_when_the_loss_has_plateaued():
    loss, params = _quadratic()
    whole = train_policy(loss, params, iterations=400, learning_rate=0.05)
    early = train_policy(loss, params, iterations=400, learning_rate=0.05, patience=10, min_delta=1e-4)
    assert early.stopped_at is not None and early.stopped_at < 400 and len(early.losses) == early.stopped_at
    # Keras' rule replayed on the losses: the first iteration ``patience`` past the last one that beat the best by
    # more than ``min_delta``.
    best, waited, expected = np.inf, 0, None
    for i, value in enumerate(whole.losses):
        if value < best - 1e-4:
            best, waited = value, 0
        else:
            waited += 1
        if waited >= 10:
            expected = i + 1
            break
    assert early.stopped_at == expected
    np.testing.assert_array_equal(early.losses, whole.losses[: early.stopped_at])
    with pytest.raises(ValueError, match="patience"):
        train_policy(loss, params, iterations=3, patience=0)
