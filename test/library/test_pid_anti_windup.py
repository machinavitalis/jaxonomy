# SPDX-License-Identifier: MIT

"""``PID`` and ``PIDDiscrete`` keep their output limits without winding up.

The plant is a DC motor speed loop with a 12 V supply, quadratic drag, a
flexible load (a shaft mode at 141 rad/s) and a 2 ms speed sensor. The
gains are a linear design (sensitivity peak 1.307 on the plant linearised at
40 rad/s), run from rest to 40 rad/s, where the supply saturates for the
first ~0.1 s.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import StaticError

pytestmark = pytest.mark.minimal

R, L, KT, KE, J, B = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001
JL, KS, CS, BL, DRAG, TAU_SENSOR, V_MAX = 0.002, 20.0, 0.004, 0.0005, 5e-5, 0.002, 12.0
W_REF = 40.0
# The linear design: AutoTuner(Ms=Mt=1.307) on the motor linearised at 40 rad/s.
KP, KI, N = 0.185137211, 2.04561187, 100.0
DT = 1e-3


def motor():
    """Voltage ``v`` in (through the 12 V supply limit); the measured speed
    ``omega_meas`` (port 0) and the load speed ``omega`` (port 1) out."""
    b = jaxonomy.DiagramBuilder()
    add, c = b.add, b.connect
    v = add(lib.Saturate(upper_limit=V_MAX, lower_limit=-V_MAX, name="v_limit"))
    volt = add(lib.Adder(3, operators="+--", name="volt_net"))
    i = add(lib.Integrator(0.0, name="i"))
    inv_l, r, ke, kt = (add(lib.Gain(g, name=k)) for k, g in (("inv_L", 1 / L), ("R", R), ("Ke", KE), ("Kt", KT)))
    w, wl, twist = (add(lib.Integrator(0.0, name=k)) for k in ("w", "w_load", "twist"))
    fb, drag, ks, cs = (add(lib.Gain(g, name=k)) for k, g in (("b", B), ("drag", DRAG), ("ks", KS), ("cs", CS)))
    absw, ww = add(lib.Abs(name="abs_w")), add(lib.Product(2, name="w_abs_w"))
    rate = add(lib.Adder(2, operators="+-", name="twist_rate"))
    torque = add(lib.Adder(5, operators="+----", name="motor_torque"))
    load = add(lib.Adder(3, operators="++-", name="load_torque"))
    inv_j, bl, inv_jl = (add(lib.Gain(g, name=k)) for k, g in (("inv_J", 1 / J), ("bL", BL), ("inv_JL", 1 / JL)))
    sensor = add(lib.TransferFunction([1.0], [TAU_SENSOR, 1.0], name="sensor"))
    for src, dst in (
        (v, (volt, 0)), (r, (volt, 1)), (ke, (volt, 2)), (volt, (inv_l, 0)), (inv_l, (i, 0)),
        (i, (r, 0)), (i, (kt, 0)), (w, (ke, 0)), (w, (fb, 0)), (w, (absw, 0)), (w, (ww, 0)),
        (absw, (ww, 1)), (ww, (drag, 0)), (w, (rate, 0)), (wl, (rate, 1)), (rate, (twist, 0)),
        (rate, (cs, 0)), (twist, (ks, 0)), (kt, (torque, 0)), (fb, (torque, 1)), (drag, (torque, 2)),
        (ks, (torque, 3)), (cs, (torque, 4)), (torque, (inv_j, 0)), (inv_j, (w, 0)), (ks, (load, 0)),
        (cs, (load, 1)), (bl, (load, 2)), (wl, (bl, 0)), (load, (inv_jl, 0)), (inv_jl, (wl, 0)),
        (wl, (sensor, 0)),
    ):
        c(src.output_ports[0], dst[0].input_ports[dst[1]])
    b.export_input(v.input_ports[0], "v")
    b.export_output(sensor.output_ports[0], "omega_meas")
    b.export_output(wl.output_ports[0], "omega")
    return b.build(name="motor")


def trim_state(w0=W_REF):
    """The motor's steady state at load speed ``w0``, and its voltage."""
    i0 = (B * w0 + DRAG * w0 * w0 + BL * w0) / KT
    x = [jnp.array(i0), jnp.array(w0), jnp.array(w0), jnp.array(BL * w0 / KS), jnp.array([w0 * TAU_SENSOR])]
    return x, R * i0 + KE * w0


def speed_loop(pid, ref):
    b = jaxonomy.DiagramBuilder()
    m, p, r = b.add(motor()), b.add(pid), b.add(ref)
    e = b.add(lib.Adder(2, operators="+-", name="err"))
    b.connect(r.output_ports[0], e.input_ports[0])
    b.connect(m.output_ports[0], e.input_ports[1])
    b.connect(e.output_ports[0], p.input_ports[0])
    b.connect(p.output_ports[0], m.input_ports[0])
    return b.build(name="loop"), m, p


def run(loop, motor_block, pid_block, t_end, context=None):
    context = loop.create_context() if context is None else context
    res = jaxonomy.simulate(
        loop, context, (0.0, t_end),
        recorded_signals={
            "omega": motor_block.output_ports[1],
            "u": pid_block.output_ports[0],
            "integrator": pid_block.get_output_port("integrator"),
        },
        options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10, max_major_step_length=DT, buffer_length=50_000),
    )
    return np.asarray(res.time), {k: np.asarray(v) for k, v in res.outputs.items()}


def make_pid(discrete, **kwargs):
    if discrete:
        return lib.PIDDiscrete(DT, kp=KP, ki=KI, kd=0.0, enable_output_integrator=True, name="pid", **kwargs)
    return lib.PID(KP, KI, 0.0, N, enable_output_integrator=True, name="pid", **kwargs)


def linear_overshoot(discrete):
    """The loop's own overshoot: the same gains from the trim at 40 rad/s on a
    0.4 rad/s step, which never reaches the limit."""
    x0, v0 = trim_state()
    pid = make_pid(discrete)
    loop, m, p = speed_loop(pid, lib.Step(W_REF, W_REF + 0.4, 0.0, name="ref"))
    # the motor at its trim, the integral term holding the trim voltage
    motor_ctx = loop.create_context()
    for leaf, value in zip([m[k] for k in ("i", "w", "w_load", "twist", "sensor")], x0):
        motor_ctx = motor_ctx.with_subcontext(leaf.system_id, motor_ctx[leaf.system_id].with_continuous_state(value))
    if discrete:
        sub = motor_ctx[p.system_id]
        motor_ctx = motor_ctx.with_subcontext(
            p.system_id, sub.with_discrete_state(sub.discrete_state._replace(integral=jnp.array(v0 / KI)))
        )
    else:
        motor_ctx = motor_ctx.with_subcontext(
            p.system_id, motor_ctx[p.system_id].with_continuous_state(jnp.array([v0 / (KI * N), 0.0]))
        )
    t, out = run(loop, m, p, 3.0, motor_ctx)
    assert np.all(np.abs(out["u"]) < V_MAX)  # linear: the limit is never reached
    return lib.step_metrics(t, out["omega"], initial_value=W_REF, final_value=W_REF + 0.4).overshoot


def from_rest(discrete, **kwargs):
    loop, m, p = speed_loop(make_pid(discrete, **kwargs), lib.Constant(W_REF, name="ref"))
    t, out = run(loop, m, p, 3.0)
    metrics = lib.step_metrics(t, out["omega"], initial_value=0.0, final_value=W_REF, settling_band=0.02)
    return metrics, out


@pytest.mark.parametrize("discrete", [False, True], ids=["PID", "PIDDiscrete"])
def test_without_anti_windup_the_motor_loop_winds_up(discrete):
    """The repro: the integral term passes the supply and overshoot grows by half."""
    own = linear_overshoot(discrete)
    metrics, out = from_rest(discrete)
    assert metrics.overshoot > own + 5.0
    assert np.max(KI * out["integrator"]) > V_MAX * 1.2


@pytest.mark.parametrize("method", ["back_calc", "clamping"])
@pytest.mark.parametrize("discrete", [False, True], ids=["PID", "PIDDiscrete"])
def test_anti_windup_on_the_motor_leaves_no_windup_overshoot(discrete, method):
    """The same gains with limits and anti-windup: the overshoot after
    saturation is no larger than the loop's own, and the integral term stays
    within the supply for the whole run."""
    own = linear_overshoot(discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=jaxonomy.simulation.EarlyStopWarning)
        metrics, out = from_rest(
            discrete, output_min=-V_MAX, output_max=V_MAX, anti_windup_method=method,
            anti_windup_gain=KP / KI,
        )
    assert metrics.overshoot <= own + 0.5, (metrics.overshoot, own)
    assert np.all(np.abs(out["u"]) <= V_MAX * (1 + 1e-12))
    assert np.all(np.abs(KI * out["integrator"]) <= V_MAX)
    assert metrics.settled


def _saturated(block, e, t_end):
    b = jaxonomy.DiagramBuilder()
    pid = b.add(block)
    src = b.add(lib.Constant(e, name="e"))
    b.connect(src.output_ports[0], pid.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        recorded_signals={"u": pid.output_ports[0], "i": pid.get_output_port("integrator")},
        options=jaxonomy.SimulatorOptions(rtol=1e-10, atol=1e-12, max_major_step_length=DT),
    )
    return np.asarray(r.time), np.asarray(r.outputs["u"]), np.asarray(r.outputs["i"])


@pytest.mark.parametrize("ki", [6.0, 0.5])
def test_continuous_back_calculation_unwinds_with_the_stated_time_constant(ki):
    """Saturated with no error, the integral term's excess over the limit
    decays as exp(-t / Tt), whatever ki."""
    tt, u_max, excess0, n = 0.1, 1.0, 5.0, 50.0
    block = lib.PID(
        0.0, ki, 0.0, n, initial_state=(u_max + excess0) / (ki * n), output_max=u_max,
        anti_windup_method="back_calc", anti_windup_gain=tt, enable_output_integrator=True,
        name="pid",
    )
    t, u, i = _saturated(block, 0.0, 0.3)
    np.testing.assert_allclose(ki * i - u_max, excess0 * np.exp(-t / tt), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(u, u_max)


def test_continuous_clamping_holds_the_integrator_while_the_error_pushes():
    block = lib.PID(
        2.0, 3.0, 0.1, 50.0, output_min=-1.0, output_max=1.0, anti_windup_method="clamping",
        enable_output_integrator=True, name="pid",
    )
    t, u, i = _saturated(block, 1.0, 0.5)
    # kp e alone is past the limit: the integral never moves past the fade
    # layer (0.1 % of the limit) and the output stays at the limit.
    assert np.max(np.abs(i)) < 2e-3
    np.testing.assert_allclose(u[t > 0.05], 1.0)


def test_defaults_add_no_parameter_and_keep_the_document():
    from jaxonomy.dashboard.serialization.to_model_json import _jaxonomy_to_model_parameters

    plain = lib.PID(1.0, 2.0, 0.1, 100.0, name="pid")
    assert set(plain.parameters) == {"A", "B", "C", "D", "initialize_states", "kp", "ki", "kd", "n", "initial_state"}
    assert set(_jaxonomy_to_model_parameters(plain)) == {"Kp", "Ki", "Kd", "N", "initial_state"}
    disc = lib.PIDDiscrete(DT, kp=1.0, ki=2.0, kd=0.0, name="pid")
    assert set(disc.parameters) == {"dt", "filter_type", "filter_coefficient", "kp", "ki", "kd", "initial_state"}


@pytest.mark.parametrize("discrete", [False, True], ids=["PID", "PIDDiscrete"])
def test_limits_and_anti_windup_survive_the_model_document(discrete):
    import json

    from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    def dumps(diagram):
        return json.dumps(convert(diagram)[0].to_dict())

    kwargs = dict(output_min=-V_MAX, output_max=V_MAX, anti_windup_method="clamping", anti_windup_gain=0.05)
    pid = (lib.PIDDiscrete(DT, kp=KP, ki=KI, kd=0.0, name="pid", **kwargs) if discrete
           else lib.PID(KP, KI, 0.0, N, name="pid", **kwargs))
    b = jaxonomy.DiagramBuilder()
    b.add(pid)
    err = b.add(lib.Constant(1.0, name="e"))
    b.connect(err.output_ports[0], pid.input_ports[0])
    first = dumps(b.build(name="root"))
    for load in (load_model, load_model_strict):
        loaded = load(json.loads(first)).diagram
        pid = loaded["pid"]
        assert pid._anti_windup_method == "clamping"
        for name, value in kwargs.items():
            got = pid.parameters[name].get()
            assert (got == value) if isinstance(value, str) else float(got) == value
        assert dumps(loaded) == first


@pytest.mark.parametrize("discrete", [False, True], ids=["PID", "PIDDiscrete"])
def test_a_method_set_on_a_built_pid_runs_from_its_next_context(discrete):
    """``anti_windup_method`` set on the built block (``Parameter.set``) is
    the method the next context runs, as a block built with it runs, bit for
    bit; an unknown one is refused when that context is made."""
    def output(loop, plant):
        res = jaxonomy.simulate(loop, loop.create_context(), (0.0, 1.0),
                                recorded_signals={"y": plant.output_ports[0]})
        return np.asarray(res.outputs["y"])

    loop, pid, plant = _clamped_loop(discrete, 8.0)
    clamped = output(loop, plant)
    pid.parameters["anti_windup_method"].set("back_calc")
    after = output(loop, plant)
    fresh_loop, _, fresh_plant = _clamped_loop(discrete, 8.0, method="back_calc")
    np.testing.assert_array_equal(after, output(fresh_loop, fresh_plant))
    assert not np.array_equal(after, clamped)

    pid.parameters["anti_windup_method"].set("clamp")
    with pytest.raises(StaticError, match="pid: .*anti_windup_method must be one of"):
        loop.create_context()


def test_an_unknown_method_or_a_too_short_time_constant_is_refused():
    with pytest.raises(ValueError, match="anti_windup_method"):
        lib.PID(1.0, 1.0, 0.0, 100.0, output_max=1.0, anti_windup_method="clamp")
    with pytest.raises(ValueError, match="anti_windup_gain"):
        lib.PIDDiscrete(DT, output_max=1.0, anti_windup_method="back_calc", anti_windup_gain=DT / 4)


def _clamped_loop(discrete, limit, method="clamping"):
    """A step of 5 into a clamped PID (or one of another ``method``) and a
    first-order plant: the output limits ``limit`` cut the step's first
    command (8) or never bind (1000)."""
    b = jaxonomy.DiagramBuilder()
    step = b.add(lib.Step(start_value=0.0, end_value=5.0, step_time=0.1, name="step"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kwargs = dict(output_min=-limit, output_max=limit, anti_windup_method=method, name="pid")
    pid = b.add(lib.PIDDiscrete(kp=2.0, ki=1.0, kd=0.05, dt=0.01, **kwargs) if discrete
                else lib.PID(kp=2.0, ki=1.0, kd=0.05, n=50.0, **kwargs))
    plant = b.add(lib.TransferFunction([1.0], [0.5, 1.0], name="plant"))
    b.connect(step.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="loop"), pid, plant


@pytest.mark.parametrize("discrete", [False, True], ids=["PID", "PIDDiscrete"])
@pytest.mark.parametrize("limit", [8.0, 1000.0], ids=["saturated", "unsaturated"])
def test_a_clamped_loops_gradient_by_ki_and_kd_matches_finite_differences_after_its_context_is_made_again(discrete, limit):
    """By JAX's norm for ``custom_vjp`` (``fwd`` returns the function's
    output, of the same structure, and its residuals): an optimiser's gradient
    of a clamped PID loop's cost, by ``Ki`` and ``Kd``, taken after the model
    ran forward and its context was created again (as an optimiser does with
    a model it ran before). The blocks are configured again at each ``create_context``,
    their event callbacks made anew; the ``fwd`` rule traced after that was
    refused against the function traced before ("must produce a pair"). The
    gradient matches central differences, saturated and not."""
    import jax

    from jaxonomy.simulation import record_trajectory

    loop, pid, plant = _clamped_loop(discrete, limit)
    opts = jaxonomy.SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12)
    signals = {"u": pid.output_ports[0], "y": plant.output_ports[0]}

    def run(name, value, base):
        ctx = base.with_subcontext(pid.system_id, base[pid.system_id].with_parameter(name, value))
        return record_trajectory(loop, ctx, (0.0, 2.0), signals, 0.01, options=opts)

    def cost(name, value, base):
        return jnp.sum(jnp.square(run(name, value, base).outputs["y"] - 5.0)) * 0.01

    u = run("ki", 1.0, loop.create_context()).outputs["u"]
    assert (float(jnp.max(jnp.abs(u))) == limit) == (limit == 8.0)  # the limit binds, or never does
    base = loop.create_context()  # configured again: its events' callbacks are new objects
    for name, value in (("ki", 1.0), ("kd", 0.05)):
        grad = float(jax.grad(lambda v: cost(name, v, base))(value))
        h = 1e-5 * value
        fd = float((cost(name, value + h, base) - cost(name, value - h, base)) / (2 * h))
        # The continuous clamp fades over 0.1 % of the limits beyond them: a kink central differences straddle.
        rtol = ({"ki": 1e-5, "kd": 1e-2}[name] if not discrete and limit == 8.0 else 1e-6)
        assert grad == pytest.approx(fd, rel=rtol), (name, grad, fd)


def _clamping_with_where(e, u_unsat, u_sat, ki, layer=None):
    """The clamping as 3.6.0 wrote it, with ``sign``, a comparison, ``and``
    and ``where``: the reference the comparison-free form keeps, bit for bit."""
    excess = u_unsat - u_sat
    aligned = jnp.sign(ki * e) == jnp.sign(excess)
    if layer is None:
        return jnp.where(jnp.logical_and(excess != 0, aligned), jnp.zeros_like(e), e)
    fade = jnp.clip(1.0 - jnp.abs(excess) / layer, 0.0, 1.0)
    return e * jnp.where(aligned, fade, jnp.ones_like(fade))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_clamping_selects_what_its_comparisons_selected_bit_for_bit(dtype):
    """The clamping without ``sign``, ``and`` or ``where`` (the operations
    jaxility's lowering to C does not take) gives the rate the comparisons gave, bit
    for bit, over every sign of the error, the gain and the excess, zeros,
    tiny and huge magnitudes, switching and fading."""
    from jaxonomy.library.linear_system import _integral_rate

    values = np.array([0.0, 1e-30, -1e-30, 1e-6, -1e-6, 0.5, -0.5, 3.0, -3.0, 1e20, -1e20], dtype=dtype)
    e, ki, excess = (a.ravel() for a in np.meshgrid(values, values, values, indexing="ij"))
    u_sat = np.full_like(e, dtype(10.0))
    u_unsat = u_sat + excess
    for layer in (None, dtype(0.01)):
        got = np.asarray(_integral_rate("clamping", jnp.asarray(e), jnp.asarray(u_unsat), jnp.asarray(u_sat), jnp.asarray(ki), 1.0, layer=layer))
        want = np.asarray(_clamping_with_where(jnp.asarray(e), jnp.asarray(u_unsat), jnp.asarray(u_sat), jnp.asarray(ki), layer))
        assert got.dtype == want.dtype
        assert np.array_equal(got.view(np.uint8), want.view(np.uint8)) or np.array_equal(got, want), (layer, np.flatnonzero(got != want)[:5])


def _update_with_where(self, time, state, *inputs, **params):
    """``PIDDiscrete``'s update as 3.6.0 wrote it, its clamping with ``where``."""
    from jaxonomy.library.linear_system import _clip, _integral_rate

    e = inputs[self.input_index]
    e_int = state.discrete_state.integral
    if self.filter_type != "none":
        e_dot = self._eval_derivative(time, state, *inputs, **params)
    else:
        e_dot = state.discrete_state.e_dot_prev
    rate = e
    if self._anti_windup_method != "none":
        u_unsat = self._eval_control(e, e_int, self._eval_derivative(time, state, *inputs, **params), **params)
        u_sat = _clip(u_unsat, params.get("output_min"), params.get("output_max"))
        if self._anti_windup_method == "clamping":
            rate = _clamping_with_where(e, u_unsat, u_sat, params["ki"])
        else:
            rate = _integral_rate(self._anti_windup_method, e, u_unsat, u_sat, params["ki"], params["anti_windup_gain"])
    return self.DiscreteStateType(integral=e_int + rate * self.dt, e_prev=e, e_dot_prev=e_dot)


def test_the_discrete_clamped_pid_on_the_dc_motor_runs_bit_for_bit_as_before(monkeypatch):
    """This module's DC motor from rest to 40 rad/s under the
    discrete PID with clamping, whose 12 V limit binds for the first ~0.1 s:
    every recorded sample the same, bit for bit, as 3.6.0's update with its
    clamping written with ``where``."""

    def recorded():
        loop, m, p = speed_loop(make_pid(True, output_min=-V_MAX, output_max=V_MAX, anti_windup_method="clamping"), lib.Constant(W_REF, name="ref"))
        return run(loop, m, p, 1.0)

    t, now = recorded()
    assert np.max(np.abs(now["u"])) == V_MAX  # the limit binds
    monkeypatch.setattr(lib.PIDDiscrete, "_update", _update_with_where)
    t_before, before = recorded()
    assert np.array_equal(t, t_before)
    for name in now:
        assert np.array_equal(now[name].view(np.uint64), before[name].view(np.uint64)), name


def test_the_discrete_clamped_pids_update_holds_no_comparison_sign_or_select():
    """The discrete PID's update with clamping, traced, holds only the
    operations jaxility's lowering of a step takes: no ``sign``, comparison, logical
    op or traced ``select_n`` (3.6.0's held two ``sign``, an ``and`` and a
    ``where``, and its build was refused)."""
    import jax

    pid = lib.PIDDiscrete(DT, kp=KP, ki=KI, kd=0.01, output_min=-V_MAX, output_max=V_MAX, anti_windup_method="clamping", name="pid")
    b = jaxonomy.DiagramBuilder()
    b.add(pid)
    err = b.add(lib.Constant(1.0, name="e"))
    b.connect(err.output_ports[0], pid.input_ports[0])
    root = b.build(name="root")
    ctx = root.create_context()
    event = pid.state_update_events.events[0]

    def update(e_int):
        sub = ctx[pid.system_id]
        state = sub.discrete_state._replace(integral=e_int)
        c = ctx.with_subcontext(pid.system_id, sub.with_discrete_state(state))
        return event.callback(c).discrete_state.integral

    seen = set()

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            seen.add(eqn.primitive.name)
            for sub in jax.core.jaxprs_in_params(eqn.params):
                walk(sub)

    walk(jax.make_jaxpr(update)(jnp.asarray(0.5)).jaxpr)
    refused = {"sign", "and", "or", "not", "eq", "ne", "lt", "le", "gt", "ge", "select_n"}
    assert not (seen & refused), sorted(seen & refused)


def _clamped_integral_with_where(e_int, integral_next, e_i, excess):
    """``PIDController2DOF``'s clamping as it was written, with ``sign`` and ``where``."""
    pushing = jnp.logical_and(excess != 0, jnp.sign(e_i) == jnp.sign(excess))
    return jnp.where(pushing, e_int, integral_next)


@pytest.mark.parametrize("integrator_method", ["forward_euler", "backward_euler", "trapezoidal"])
def test_the_2dof_clamped_pid_on_the_dc_motor_runs_bit_for_bit_as_before(monkeypatch, integrator_method):
    """The 2-DOF PID with clamping, setpoint and measurement wired, on this
    module's DC motor from rest to 40 rad/s against its 12 V limit: every
    recorded sample the same, bit for bit, as with its clamping written with
    ``sign`` and ``where``."""

    def recorded():
        b = jaxonomy.DiagramBuilder()
        m = b.add(motor())
        p = b.add(lib.PIDController2DOF(
            DT, kp=KP, ki=KI, kd=0.0, output_min=-V_MAX, output_max=V_MAX, anti_windup_method="clamping",
            integrator_method=integrator_method, enable_output_integrator=True, name="pid"))
        r = b.add(lib.Constant(W_REF, name="ref"))
        b.connect(r.output_ports[0], p.input_ports[0])
        b.connect(m.output_ports[0], p.input_ports[1])
        b.connect(p.output_ports[0], m.input_ports[0])
        return run(b.build(name="loop"), m, p, 1.0)

    t, now = recorded()
    assert np.max(np.abs(now["u"])) == V_MAX  # the limit binds
    monkeypatch.setattr(lib.PIDController2DOF, "_clamped_integral", staticmethod(_clamped_integral_with_where))
    t_before, before = recorded()
    assert np.array_equal(t, t_before)
    for name in now:
        assert np.array_equal(now[name].view(np.uint64), before[name].view(np.uint64)), name


def test_the_2dof_pids_clamping_holds_no_comparison_sign_or_select():
    """The 2-DOF PID's clamping, traced, holds only operations code
    generators take, and selects what its comparisons selected."""
    import jax

    clamp = lib.PIDController2DOF._clamped_integral
    seen = {e.primitive.name for e in jax.make_jaxpr(clamp)(0.5, 0.1, 1.0, 2.0).jaxpr.eqns}
    refused = {"sign", "and", "or", "not", "eq", "ne", "lt", "le", "gt", "ge", "select_n"}
    assert not (seen & refused), sorted(seen & refused)
    for e_i in (-1.0, 0.0, 2.0):
        for excess in (-3.0, 0.0, 4.0):
            assert float(clamp(0.5, 0.6, e_i, excess)) == float(_clamped_integral_with_where(0.5, 0.6, e_i, excess))


def test_a_gradient_through_simulate_after_the_context_is_made_again():
    """Through ``simulate``: the clamped loop run forward, its context
    created again, then ``jax.grad`` of a final-state cost by ``ki``, which
    matches central differences."""
    import jax

    loop, pid, plant = _clamped_loop(False, 8.0)
    opts = jaxonomy.SimulatorOptions(enable_autodiff=True, rtol=1e-10, atol=1e-12)

    def cost(ki, base):
        ctx = base.with_subcontext(pid.system_id, base[pid.system_id].with_parameter("ki", ki))
        final = jaxonomy.simulate(loop, ctx, (0.0, 2.0), options=opts).context
        return jnp.sum(jnp.square(final[plant.system_id].continuous_state))

    cost(1.0, loop.create_context())
    base = loop.create_context()
    grad = float(jax.grad(cost)(1.0, base))
    fd = float((cost(1.0 + 1e-5, base) - cost(1.0 - 1e-5, base)) / 2e-5)
    assert grad == pytest.approx(fd, rel=1e-4)
