# SPDX-License-Identifier: MIT

"""``co_design`` runs the joint design and the size-then-tune design on one
objective and reports both; ``tune_parameters(params_cost=)`` adds a cost
of the variables themselves.

The loop is a PI speed loop on a motor with a flywheel (inertia ``J0 +
fly``), stepped to 10 rad/s and loaded with 0.5 N m at 1 s. The objective
is the integrated squared speed error, plus effort, plus a mass cost of
the flywheel. Sizing the flywheel from an open-loop rule (the load must not
drop the speed by more than 0.5 rad/s in 0.1 s) asks for 0.09 kg m^2; with
the gains tuned, the flywheel only slows the response.
"""

import logging
import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import CoDesignResult, co_design, tune_parameters

J0, B, TAU, W_REF, T_END = 0.01, 0.01, 0.5, 10.0, 2.0
EFFORT, MASS = 0.05, 5.0
SIZED = TAU * 0.1 / 0.5 - J0          # open loop: J0 + fly >= tau * dwell / droop
OPTIONS = jaxonomy.SimulatorOptions(enable_autodiff=True, rtol=1e-8, atol=1e-10)


@pytest.fixture(autouse=True)
def _quiet():
    logger = logging.getLogger("jaxonomy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logger.setLevel(level)


def _loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Step(0.0, W_REF, 0.0, name="ref"))
    load = b.add(lib.Step(0.0, TAU, 1.0, name="load"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp, ki = b.add(lib.Gain(1.0, name="kp")), b.add(lib.Gain(5.0, name="ki"))
    ie, w = b.add(lib.Integrator(0.0, name="ie")), b.add(lib.Integrator(0.0, name="w"))
    u = b.add(lib.Adder(2, name="u"))
    net = b.add(lib.Adder(3, operators="+--", name="net"))
    fric, inv_j = b.add(lib.Gain(B, name="friction")), b.add(lib.Gain(1.0 / J0, name="inv_j"))
    e2, u2 = b.add(lib.Product(2, name="e2")), b.add(lib.Product(2, name="u2"))
    ise, effort = b.add(lib.Integrator(0.0, name="ise")), b.add(lib.Integrator(0.0, name="effort"))
    for src, dst, k in (
        (ref, err, 0), (w, err, 1), (err, kp, 0), (err, ie, 0), (ie, ki, 0), (kp, u, 0), (ki, u, 1),
        (u, net, 0), (w, fric, 0), (fric, net, 1), (load, net, 2), (net, inv_j, 0), (inv_j, w, 0),
        (err, e2, 0), (err, e2, 1), (e2, ise, 0), (u, u2, 0), (u, u2, 1), (u2, effort, 0),
    ):
        b.connect(src.output_ports[0], dst.input_ports[k])
    return b.build(name="flywheel_loop")


def _problem():
    d = _loop()

    def set_params(c, p):
        for name, value in (("kp", p["kp"]), ("ki", p["ki"]), ("inv_j", 1.0 / (J0 + p["fly"]))):
            sid = d[name].system_id
            c = c.with_subcontext(sid, c[sid].with_parameter("gain", value))
        return c

    def loop_cost(c):
        return d["ise"].output_ports[0].eval(c) + EFFORT * d["effort"].output_ports[0].eval(c)

    return d, set_params, loop_cost


def test_the_joint_design_beats_size_then_tune_on_the_objective():
    d, set_params, loop_cost = _problem()

    res = co_design(
        d, d.create_context(), (0.0, T_END), {"fly": SIZED}, {"kp": 1.0, "ki": 5.0}, set_params, loop_cost,
        hardware_cost=lambda p: MASS * p["fly"], bounds={"kp": (0.0, 5.0), "ki": (0.0, 50.0), "fly": (0.0, 0.2)},
        sim_options=OPTIONS, n_iter=100,
    )

    assert isinstance(res, CoDesignResult)
    assert res.sequential.success and res.joint.success
    assert res.sized == {"fly": SIZED} and set(res.sequential.params) == {"kp", "ki"}
    assert set(res.joint.params) == {"fly", "kp", "ki"}
    assert res.joint_wins and res.improvement > 0.5
    assert float(res.joint.params["fly"]) < SIZED          # the joint design drops most of the flywheel
    # Both objectives by one function, the mass cost included: the
    # sequential one is its loop's cost plus the sized flywheel's.
    np.testing.assert_allclose(res.sequential_objective, res.sequential.objective, rtol=1e-6)
    np.testing.assert_allclose(res.joint_objective, res.joint.objective, rtol=1e-6)
    seq = set_params(d.create_context(), {"fly": SIZED, **res.sequential.params})
    run = jaxonomy.simulate(d, seq, (0.0, T_END), options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10))
    np.testing.assert_allclose(res.sequential_objective, float(loop_cost(run.context)) + MASS * SIZED, rtol=1e-5)
    assert "size-then-tune" in res.table() and "objective" in res.table()


def test_a_cost_of_the_parameters_moves_the_optimum():
    """x' = k from 0 to t = 1: minimising (x(1) - 2)^2 + 0.1 k^2 gives k = 2 / 1.1."""
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    k = b.add(lib.Gain(1.0, name="k"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(one.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    d = b.build(name="ramp")

    def set_params(c, p):
        return c.with_subcontext(d["k"].system_id, c[d["k"].system_id].with_parameter("gain", p["k"]))

    def miss(c):
        return (d["x"].output_ports[0].eval(c) - 2.0) ** 2

    plain = tune_parameters(d, d.create_context(), (0.0, 1.0), {"k": 1.0}, set_params, miss, verbose=False)
    costed = tune_parameters(d, d.create_context(), (0.0, 1.0), {"k": 1.0}, set_params, miss, verbose=False,
                             params_cost=lambda p: 0.1 * p["k"] ** 2)
    np.testing.assert_allclose(float(plain.params["k"]), 2.0, rtol=1e-5)
    np.testing.assert_allclose(float(costed.params["k"]), 2.0 / 1.1, rtol=1e-5)
    np.testing.assert_allclose(costed.objective, (2.0 / 1.1 - 2.0) ** 2 + 0.1 * (2.0 / 1.1) ** 2, rtol=1e-6)


def test_co_design_refuses_a_variable_that_is_both_hardware_and_control():
    d, set_params, loop_cost = _problem()
    with pytest.raises(ValueError, match="both hardware and control"):
        co_design(d, d.create_context(), (0.0, T_END), {"fly": SIZED}, {"fly": 0.0, "kp": 1.0}, set_params, loop_cost)
