# SPDX-License-Identifier: MIT

"""``ResultsMode.fixed_interval``: rows at ``t0 + k * dt`` from the solver's
own continuous extension.

The oracle is a mass-spring-damper with a closed form (m = 2 kg, c = 0.4
N*s/m, k = 2 N/m, a constant 1 N force, x0 = 0.1 m, v0 = 0, 10 s at 10 ms) and
a bouncing ball (h0 = 1 m, g = 9.81 m/s^2, e = 0.8) with a piecewise closed
form.  It checks that the instants are exact integer nanoseconds, that the
rows are as accurate as the solver, that no row is interpolated across an
event, and that the solver takes exactly the steps it takes in auto mode.
"""

from __future__ import annotations

import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import translational as trans
from jaxonomy.backend._jax.bdf import BDFSolver
from jaxonomy.backend._jax.dopri5 import Dopri5Solver
from jaxonomy.backend._jax.rk4_solver import RK4Solver
from jaxonomy.framework import LeafSystem
from jaxonomy.library import (
    Adder,
    Clock,
    Constant,
    Gain,
    Integrator,
    ZeroOrderHold,
)
from jaxonomy.models import BouncingBall
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()
pytestmark = pytest.mark.minimal

M, C, K, F, X0 = 2.0, 0.4, 2.0, 1.0, 0.1
T_END = 10.0
DT = 0.01
DT_NS = 10_000_000
TIGHT = dict(rtol=1e-10, atol=1e-13)
BOUND = 1e-8  # m and m/s, at every instant


def _fixed(dt=DT, **kw):
    return ResultsOptions(
        mode=ResultsMode.fixed_interval, fixed_results_interval=dt, **kw
    )


def _ns(t):
    return np.round(np.asarray(t) * 1e9).astype(np.int64)


def _msd_exact(t):
    t = np.asarray(t)
    wn = np.sqrt(K / M)
    zeta = C / (2.0 * np.sqrt(K * M))
    wd = wn * np.sqrt(1.0 - zeta**2)
    xs = F / K
    a = X0 - xs
    b = zeta * wn * a / wd
    decay = np.exp(-zeta * wn * t)
    cos, sin = np.cos(wd * t), np.sin(wd * t)
    x = xs + decay * (a * cos + b * sin)
    v = decay * (-zeta * wn * (a * cos + b * sin) + wd * (-a * sin + b * cos))
    return x, v


def _causal_msd():
    """m x'' + c x' + k x = F from integrators and gains."""
    builder = jaxonomy.DiagramBuilder()
    v = builder.add(Integrator(0.0, name="v"))
    x = builder.add(Integrator(X0, name="x"))
    kx = builder.add(Gain(-K / M, name="kx"))
    cv = builder.add(Gain(-C / M, name="cv"))
    f = builder.add(Constant(F / M, name="f"))
    acc = builder.add(Adder(3, name="acc"))
    builder.connect(v.output_ports[0], x.input_ports[0])
    builder.connect(x.output_ports[0], kx.input_ports[0])
    builder.connect(v.output_ports[0], cv.input_ports[0])
    builder.connect(kx.output_ports[0], acc.input_ports[0])
    builder.connect(cv.output_ports[0], acc.input_ports[1])
    builder.connect(f.output_ports[0], acc.input_ports[2])
    builder.connect(acc.output_ports[0], v.input_ports[0])
    diagram = builder.build()
    signals = {"x": diagram["x"].output_ports[0], "v": diagram["v"].output_ports[0]}
    return diagram, signals


def _acausal_msd():
    """The same system in the acausal translational library (a mass matrix)."""
    ev = EqnEnv()
    ad = AcausalDiagram()
    mass = trans.Mass(
        ev, name="mass", M=M,
        initial_position=X0, initial_position_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    spring = trans.Spring(ev, name="spring", K=K)
    damper = trans.Damper(ev, name="damper", D=C)
    wall = trans.FixedPosition(ev, name="wall", initial_position=0.0)
    force = trans.ForceSource(ev, name="force", f=F, enable_flange_b=False)
    sensor = trans.MotionSensor(
        ev, name="sensor", enable_flange_b=True, enable_position_port=True
    )
    ad.connect(mass, "flange", spring, "flange_a")
    ad.connect(spring, "flange_b", wall, "flange")
    ad.connect(mass, "flange", damper, "flange_a")
    ad.connect(damper, "flange_b", wall, "flange")
    ad.connect(force, "flange_a", mass, "flange")
    ad.connect(mass, "flange", sensor, "flange_a")
    ad.connect(wall, "flange", sensor, "flange_b")
    system = AcausalCompiler(ev, ad)()
    builder = jaxonomy.DiagramBuilder()
    block = builder.add(system)
    diagram = builder.build()
    port = lambda name: block.output_ports[  # noqa: E731
        block.outsym_to_portid[sensor.get_sym_by_port_name(name)]
    ]
    return diagram, {"x": port("x_rel"), "v": port("v_rel")}


G, E, H0 = 9.81, 0.8, 1.0
BALL_END = 3.0  # five impacts, well before the Zeno point at ~4.06 s


def _ball():
    ball = BouncingBall(g=G, e=E, name="ball")
    context = ball.create_context().with_continuous_state(jnp.array([H0, 0.0]))
    return ball, context, {"y": ball.output_ports[0]}


def _ball_exact(t):
    """Height and velocity of the ball, with the post-impact state at impacts."""
    t1 = np.sqrt(2.0 * H0 / G)
    impacts, speeds = [t1], [G * t1]
    while impacts[-1] <= BALL_END:
        speeds.append(E * speeds[-1])
        impacts.append(impacts[-1] + 2.0 * speeds[-1] / G)
    h, v = np.empty_like(t), np.empty_like(t)
    for i, ti in enumerate(t):
        if ti < t1:
            h[i], v[i] = H0 - 0.5 * G * ti**2, -G * ti
        else:
            j = np.searchsorted(impacts, ti, side="right") - 1
            tau, u = ti - impacts[j], speeds[j + 1]
            h[i], v[i] = u * tau - 0.5 * G * tau**2, u - G * tau
    return h, v, np.asarray(impacts)


def _run(diagram, context, t_span, options, signals, results_options=None,
         quiet=True, **kw):
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore")
        return jaxonomy.simulate(
            diagram, context, t_span, options=options,
            results_options=results_options, recorded_signals=signals, **kw,
        )


def _final_state(results):
    return [np.asarray(x) for x in jax.tree.leaves(results.context.continuous_state)]


# (a) fixed instants -------------------------------------------------------


def test_instants_are_exact_integer_nanoseconds_for_any_step_sequence():
    diagram, signals = _causal_msd()
    rows, auto_rows = [], []
    for tol in (TIGHT, dict(rtol=1e-6, atol=1e-8)):
        options = SimulatorOptions(**tol)
        fixed = _run(diagram, diagram.create_context(), (0.0, T_END), options,
                     signals, _fixed())
        auto = _run(diagram, diagram.create_context(), (0.0, T_END), options,
                    signals)
        np.testing.assert_array_equal(_ns(fixed.time), np.arange(1001) * DT_NS)
        rows.append(np.asarray(fixed.time))
        auto_rows.append(np.asarray(auto.time))
    # The two solver settings step differently ...
    assert auto_rows[0].shape != auto_rows[1].shape
    # ... and still record the identical time vector.
    assert rows[0].tobytes() == rows[1].tobytes()


def test_grid_from_nonzero_start_excludes_an_off_grid_end():
    diagram, signals = _causal_msd()
    r = _run(diagram, diagram.create_context(time=0.25), (0.25, 0.995),
             SimulatorOptions(), signals, _fixed())
    # 0.25 + k * 0.01 for k = 0..74; 0.995 is not on the grid.
    np.testing.assert_array_equal(
        _ns(r.time), 250_000_000 + np.arange(75) * DT_NS
    )


# (b) accuracy --------------------------------------------------------------


@pytest.mark.parametrize(
    "build, method",
    [(_causal_msd, "auto"), (_acausal_msd, "bdf")],
    ids=["causal-dopri5", "acausal-bdf-mass-matrix"],
)
def test_rows_match_the_closed_form(build, method):
    diagram, signals = build()
    if build is _acausal_msd:
        assert diagram.has_mass_matrix
    options = SimulatorOptions(ode_solver_method=method, **TIGHT)
    r = _run(diagram, diagram.create_context(), (0.0, T_END), options, signals,
             _fixed())
    x_exact, v_exact = _msd_exact(r.time)
    assert np.max(np.abs(np.ravel(r.outputs["x"]) - x_exact)) <= BOUND
    assert np.max(np.abs(np.ravel(r.outputs["v"]) - v_exact)) <= BOUND


def test_scipy_backend_and_rk4_fallback_accuracy():
    diagram, signals = _causal_msd()
    # scipy RK45's own dense output.
    r = _run(diagram, diagram.create_context(), (0.0, T_END),
             SimulatorOptions(math_backend="numpy", **TIGHT), signals, _fixed())
    np.testing.assert_array_equal(_ns(r.time), np.arange(1001) * DT_NS)
    assert np.max(np.abs(np.ravel(r.outputs["x"]) - _msd_exact(r.time)[0])) <= BOUND
    # RK4 steps (3 ms) that do not line up with the grid: the cubic Hermite
    # fallback is as accurate as RK4 is at its own steps.
    options = SimulatorOptions(math_backend="jax", ode_solver_method="rk4",
                               max_minor_step_size=0.003)
    r = _run(diagram, diagram.create_context(), (0.0, T_END), options, signals,
             _fixed())
    assert np.max(np.abs(np.ravel(r.outputs["x"]) - _msd_exact(r.time)[0])) <= 1e-11


# (c) events -----------------------------------------------------------------


@pytest.mark.parametrize("method", ["dopri5", "bdf"])
def test_bouncing_ball_matches_its_piecewise_closed_form(method):
    ball, context, signals = _ball()
    options = SimulatorOptions(ode_solver_method=method, **TIGHT)
    r = _run(ball, context, (0.0, BALL_END), options, signals, _fixed())
    t = np.asarray(r.time)
    np.testing.assert_array_equal(_ns(t), np.arange(301) * DT_NS)
    h, v = np.asarray(r.outputs["y"]).T
    h_exact, v_exact, impacts = _ball_exact(t)
    assert np.max(np.abs(h - h_exact)) <= BOUND
    assert np.max(np.abs(v - v_exact)) <= BOUND
    # Nothing is interpolated across an impact: the ball never dips below the
    # floor, and the first instant after each impact is already rising.
    assert h.min() >= 0.0
    for t_imp in impacts[impacts < BALL_END]:
        after = np.searchsorted(t, t_imp, side="right")
        assert v[after - 1] < 0 < v[after]


class _Kick(LeafSystem):
    """x' = 1, with x += 10 when time reaches ``t_kick``."""

    def __init__(self, t_kick, **kwargs):
        super().__init__(**kwargs)
        self.declare_continuous_state(1, ode=lambda time, state, **p: jnp.ones(1))
        self.declare_continuous_state_output()
        self.declare_zero_crossing(
            guard=lambda time, state, **p: time - t_kick,
            reset_map=lambda time, state, **p: state.with_continuous_state(
                state.continuous_state + 10.0
            ),
            direction="negative_then_non_negative",
        )


@pytest.mark.parametrize("method", ["dopri5", "bdf", "rk4"])
@pytest.mark.parametrize("t_kick", [0.3, 0.5, 0.37])
def test_instant_on_a_reset_takes_the_reset_state(method, t_kick):
    system = _Kick(t_kick, name="kick")
    context = system.create_context().with_continuous_state(jnp.zeros(1))
    options = SimulatorOptions(
        ode_solver_method=method,
        max_minor_step_size=0.1 if method == "rk4" else None,
    )
    r = _run(system, context, (0.0, 1.0), options,
             {"x": system.output_ports[0]}, _fixed())
    t = np.asarray(r.time)
    kicked = _ns(t) >= round(t_kick * 1e9)
    np.testing.assert_allclose(
        np.ravel(r.outputs["x"]), t + 10.0 * kicked, rtol=0, atol=1e-12
    )


def _zoh_diagram(with_continuous_state):
    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(Clock(name="clk"))
    zoh = builder.add(ZeroOrderHold(dt=0.1, name="zoh"))
    builder.connect(clock.output_ports[0], zoh.input_ports[0])
    if with_continuous_state:
        one = builder.add(Constant(1.0, name="one"))
        integ = builder.add(Integrator(0.0, name="it"))
        builder.connect(one.output_ports[0], integ.input_ports[0])
    diagram = builder.build()
    signals = {"zoh": diagram["zoh"].output_ports[0], "clk": diagram["clk"].output_ports[0]}
    return diagram, signals


@pytest.mark.parametrize("backend", ["jax", "numpy"])
@pytest.mark.parametrize("with_continuous_state", [True, False])
def test_instant_on_a_discrete_update_takes_the_updated_state(
    backend, with_continuous_state
):
    diagram, signals = _zoh_diagram(with_continuous_state)
    options = SimulatorOptions(math_backend=backend)
    r = _run(diagram, diagram.create_context(), (0.0, 1.0), options, signals,
             _fixed(0.05))
    auto = _run(diagram, diagram.create_context(), (0.0, 1.0), options, signals)
    t = np.asarray(r.time)
    np.testing.assert_array_equal(_ns(t), np.arange(21) * 50_000_000)
    # Held between updates, updated at the instants that coincide with one;
    # time-dependent signals are evaluated at each instant.
    np.testing.assert_allclose(r.outputs["zoh"], np.floor(_ns(t) / 1e8) * 0.1,
                               atol=1e-15)
    np.testing.assert_array_equal(r.outputs["clk"], t)
    # At an instant auto mode also records, the row is auto mode's last row
    # there (the state after the event).
    ta, za = np.asarray(auto.time), np.asarray(auto.outputs["zoh"])
    for ti, zi in zip(t, np.asarray(r.outputs["zoh"])):
        same = np.flatnonzero(ta == ti)
        if same.size:
            assert za[same[-1]] == zi


class _Stop(LeafSystem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_continuous_state(1, ode=lambda time, state, **p: jnp.ones(1))
        self.declare_continuous_state_output()
        self.declare_zero_crossing(
            guard=lambda time, state, **p: state.continuous_state[0] - 0.555,
            direction="negative_then_non_negative",
            terminal=True,
        )


def test_a_terminal_event_ends_the_grid():
    system = _Stop(name="stop")
    context = system.create_context().with_continuous_state(jnp.zeros(1))
    signals = {"x": system.output_ports[0]}
    r = _run(system, context, (0.0, 1.0), SimulatorOptions(), signals, _fixed())
    np.testing.assert_array_equal(_ns(r.time), np.arange(56) * DT_NS)
    raw = _run(system, context, (0.0, 1.0), SimulatorOptions(), signals,
               _fixed(), postprocess=False)
    assert raw.time.shape == (101,)
    assert np.isinf(np.asarray(raw.time)[56:]).all()


# (d) no step capping ---------------------------------------------------------


@pytest.fixture
def count_steps(monkeypatch):
    """Count the solver steps a simulation executes (each accepted step)."""
    counter = {"n": 0}

    def bump():
        counter["n"] += 1

    for cls in (Dopri5Solver, BDFSolver, RK4Solver):
        original = cls.step

        def step(self, func, boundary_time, solver_state, _original=original):
            jax.debug.callback(bump)
            return _original(self, func, boundary_time, solver_state)

        monkeypatch.setattr(cls, "step", step)

    def run(*args, **kwargs):
        counter["n"] = 0
        results = _run(*args, **kwargs)
        jax.effects_barrier()
        return results, counter["n"]

    return run


def _step_cases():
    diagram, signals = _causal_msd()
    yield "causal-dopri5", diagram, diagram.create_context, (0.0, T_END), "auto", signals
    diagram, signals = _acausal_msd()
    yield "acausal-bdf", diagram, diagram.create_context, (0.0, T_END), "bdf", signals
    for method in ("dopri5", "bdf"):
        ball, context, signals = _ball()
        yield f"ball-{method}", ball, lambda c=context: c, (0.0, BALL_END), method, signals
    diagram, signals = _causal_msd()
    yield "causal-rk4", diagram, diagram.create_context, (0.0, 1.0), "rk4", signals


@pytest.mark.parametrize("case", list(_step_cases()), ids=lambda c: c[0])
def test_the_solver_takes_the_same_steps_as_in_auto_mode(case, count_steps):
    _, system, make_context, t_span, method, signals = case
    options = SimulatorOptions(
        ode_solver_method=method, reuse_compiled_kernel=False,
        max_minor_step_size=0.003 if method == "rk4" else None,
        buffer_length=20_000, **TIGHT,
    )
    auto, n_auto = count_steps(system, make_context(), t_span, options, signals)
    fixed, n_fixed = count_steps(system, make_context(), t_span, options, signals,
                                 _fixed())
    assert n_auto > 0 and n_fixed == n_auto
    for a, b in zip(_final_state(auto), _final_state(fixed)):
        assert a.tobytes() == b.tobytes()


def test_max_results_interval_is_ignored_and_does_not_cap_steps(count_steps):
    diagram, signals = _causal_msd()
    options = SimulatorOptions(reuse_compiled_kernel=False, **TIGHT)
    _, n_auto = count_steps(diagram, diagram.create_context(), (0.0, T_END),
                            options, signals)
    with pytest.warns(UserWarning, match="max_results_interval is ignored"):
        r, n_fixed = count_steps(
            diagram, diagram.create_context(), (0.0, T_END), options, signals,
            _fixed(max_results_interval=0.001), quiet=False,
        )
    assert n_fixed == n_auto
    np.testing.assert_array_equal(_ns(r.time), np.arange(1001) * DT_NS)


@pytest.mark.parametrize(
    "interval", [None, 0.0, -0.01, float("nan"), 1.0 / 3.0, 1e-10]
)
def test_an_interval_that_is_not_whole_positive_nanoseconds_raises(interval):
    diagram, signals = _causal_msd()
    with pytest.raises(ValueError, match="fixed_results_interval|nanosecond"):
        jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 1.0),
                          results_options=_fixed(interval),
                          recorded_signals=signals)


# Transformations ---------------------------------------------------------------


def _x0_runner(**kwargs):
    diagram, signals = _causal_msd()
    signals = {"x": signals["x"]}
    xid = diagram["x"].system_id
    base = diagram.create_context()

    def run(x0):
        leaf = base[xid].with_continuous_state(jnp.atleast_1d(x0))
        r = jaxonomy.simulate(
            diagram, base.with_subcontext(xid, leaf), (0.0, T_END),
            options=SimulatorOptions(**TIGHT), results_options=_fixed(),
            recorded_signals=signals, postprocess=False, **kwargs,
        )
        return r.time, jnp.ravel(r.outputs["x"])

    return run


def test_jit_and_vmap_over_initial_conditions():
    run = _x0_runner()
    t, x = jax.jit(run)(X0)
    assert t.shape == x.shape == (1001,)
    np.testing.assert_array_equal(_ns(t), np.arange(1001) * DT_NS)
    x0s = jnp.array([0.1, 0.3, -0.2])
    tb, xb = jax.vmap(run)(x0s)
    assert tb.shape == xb.shape == (3, 1001)
    for i, x0 in enumerate(x0s):
        ti, xi = run(x0)
        assert np.asarray(tb[i]).tobytes() == np.asarray(ti).tobytes()
        # The grid is shared exactly; a vectorised member's values may differ
        # in the last bits on some platforms (see KNOWN_GAPS.md).
        np.testing.assert_allclose(np.asarray(xb[i]), np.asarray(xi), rtol=1e-9, atol=1e-12)


def test_forward_mode_derivative_of_the_rows():
    run = _x0_runner()
    t, _ = run(X0)
    dx_dx0 = jax.jacfwd(lambda x0: run(x0)[1])(X0)
    # d x(t) / d x0 is the free response from x0 = 1, v0 = 0.
    zeta, wd = 0.1, np.sqrt(0.99)
    t = np.asarray(t)
    expected = np.exp(-zeta * t) * (np.cos(wd * t) + zeta / wd * np.sin(wd * t))
    np.testing.assert_allclose(np.ravel(dx_dx0), expected, rtol=0, atol=1e-6)


def test_reverse_mode_gradient_of_the_final_state_is_unchanged():
    diagram, _ = _causal_msd()
    xid = diagram["x"].system_id
    base = diagram.create_context()

    def final_x(x0, results_options):
        leaf = base[xid].with_continuous_state(jnp.atleast_1d(x0))
        r = jaxonomy.simulate(
            diagram, base.with_subcontext(xid, leaf), (0.0, 1.0),
            options=SimulatorOptions(diff_mode="reverse"),
            results_options=results_options,
        )
        return jnp.ravel(r.context[xid].continuous_state)[0]

    g_auto = jax.grad(final_x)(X0, None)
    g_fixed = jax.grad(final_x)(X0, _fixed())
    assert np.asarray(g_auto) == np.asarray(g_fixed)


def test_simulate_batch_paths_share_one_grid():
    diagram, signals = _causal_msd()
    options = SimulatorOptions(math_backend="jax", max_major_steps=100, **TIGHT)
    batches = {"kx.gain": jnp.linspace(-1.5, -0.5, 4)}
    results = {}
    for name, kwargs in [("vmap", dict(use_vmap=True)), ("kernel", {}),
                         ("loop", dict(_force_loop=True))]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = jaxonomy.simulate_batch(
                diagram, (0.0, 5.0), batches, options=options,
                recorded_signals={"x": signals["x"]}, results_options=_fixed(),
                **kwargs,
            )
        np.testing.assert_array_equal(_ns(r.time), np.arange(501) * DT_NS)
        results[name] = np.asarray(r.outputs["x"])
    np.testing.assert_allclose(results["vmap"], results["loop"], rtol=1e-9, atol=1e-12)
    assert results["kernel"].tobytes() == results["loop"].tobytes()


# Existing result paths -------------------------------------------------------


def test_lazy_results_duckdb_and_parquet_keep_the_grid(tmp_path):
    pytest.importorskip("duckdb")
    from jaxonomy.simulation import LazyResults

    diagram, signals = _causal_msd()
    r = _run(diagram, diagram.create_context(), (0.0, T_END),
             SimulatorOptions(**TIGHT), signals, _fixed())
    eager = r.lazy().collect()
    np.testing.assert_array_equal(_ns(eager["time"]), np.arange(1001) * DT_NS)
    duck = r.lazy().with_duckdb_backend().select("x").collect()
    assert duck["time"].tobytes() == eager["time"].tobytes()
    path = tmp_path / "fixed.parquet"
    r.lazy().with_duckdb_backend().to_parquet(path)
    loaded = LazyResults.from_parquet(path, backend="duckdb").collect()
    assert np.asarray(loaded["time"]).tobytes() == eager["time"].tobytes()
    np.testing.assert_array_equal(np.ravel(loaded["x"]), np.ravel(eager["x"]))


def test_model_json_round_trip_with_fixed_interval():
    from jaxonomy.dashboard.serialization.from_model_json import load_model
    from jaxonomy.dashboard.serialization.model_json import Configuration
    from jaxonomy.dashboard.serialization.to_model_json import convert

    diagram, signals = _causal_msd()
    options = SimulatorOptions(**TIGHT)
    config = Configuration.from_jaxonomy_config(
        options, _fixed(), stop_time=T_END, sample_time=0.1
    )
    model, _ = convert(diagram, configuration=config)
    document = json.loads(json.dumps(model.to_dict()))
    assert document["configuration"]["sim_output_mode"] == "fixed_interval"
    assert document["configuration"]["fixed_results_interval"] == DT

    loaded = load_model(document)
    assert loaded.results_options.mode == ResultsMode.fixed_interval
    assert loaded.results_options.fixed_results_interval == DT
    again = Configuration.from_jaxonomy_config(
        loaded.simulator_options, loaded.results_options, stop_time=T_END
    )
    assert again.sim_output_mode == "fixed_interval"
    assert again.fixed_results_interval == DT

    x_name = next(k for k in loaded.recorded_signals if k.endswith("x.out_0"))
    r = _run(loaded.diagram, loaded.diagram.create_context(),
             (loaded.start_time, loaded.stop_time), loaded.simulator_options,
             {"x": loaded.recorded_signals[x_name]}, loaded.results_options)
    np.testing.assert_array_equal(_ns(r.time), np.arange(1001) * DT_NS)
    reference = _run(diagram, diagram.create_context(), (0.0, T_END),
                     loaded.simulator_options, {"x": signals["x"]}, _fixed())
    assert np.asarray(r.outputs["x"]).tobytes() == np.asarray(
        reference.outputs["x"]
    ).tobytes()


def test_the_grid_is_part_of_the_provenance_config_hash():
    diagram, signals = _causal_msd()
    options = SimulatorOptions(record_provenance=True)
    auto = _run(diagram, diagram.create_context(), (0.0, 1.0), options, signals)
    fixed = _run(diagram, diagram.create_context(), (0.0, 1.0), options, signals,
                 _fixed())
    assert "fixed_results_grid" not in auto.provenance.options
    assert fixed.provenance.options["fixed_results_grid"] == [0, DT_NS, 100]
    assert fixed.provenance.config_hash != auto.provenance.config_hash
