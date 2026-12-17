# SPDX-License-Identifier: MIT

"""``DiagramBuilder(auto_insert_rate_transitions=True)`` bridges every
discrete-rate crossing, including blocks that set their period in
``initialize()`` and crossings through a memoryless block, so the built
diagram passes the strict ``check_rate_transitions="error"`` check.
"""

from __future__ import annotations

import inspect

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework import LeafSystem, build_recorder
from jaxonomy.library import (
    Adder,
    Constant,
    Decimator,
    FilterDiscrete,
    PIDDiscrete,
    UnitDelay,
    ZeroOrderHold,
)
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.rate_groups import detect_rate_mismatches


pytestmark = pytest.mark.minimal

SLOW, FAST = 0.01, 0.001


def _bridges(diagram):
    return [
        leaf
        for leaf in diagram.leaf_systems
        if getattr(leaf, "_jaxonomy_rate_transition", False)
    ]


def _source_of(diagram, input_port):
    system, index = diagram.connection_map[input_port.locator]
    return system, index


def _assert_bridged(diagram, src_port, dst_port, bridge_type):
    """``src_port -> bridge -> dst_port`` with exactly one bridge."""
    (bridge,) = _bridges(diagram)
    assert isinstance(bridge, bridge_type)
    assert _source_of(diagram, dst_port) == (bridge, 0)
    assert diagram.connection_map[bridge.input_ports[0].locator] == src_port.locator
    return bridge


def _pid(dt, name):
    return PIDDiscrete(dt=dt, kp=1.0, ki=0.0, kd=0.0, name=name)


def _strict_run(diagram, t_final=0.02, **recorded):
    return jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_final),
        options=SimulatorOptions(check_rate_transitions="error"),
        recorded_signals=recorded or None,
    )


# --------------------------------------------------------------------- #
# Blocks whose period is set in initialize().
# --------------------------------------------------------------------- #


def test_auto_insert_bridges_blocks_that_set_their_period_in_initialize():
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    slow = builder.add(_pid(SLOW, "slow"))
    fast = builder.add(_pid(FAST, "fast"))
    src = builder.add(Constant(1.0, name="src"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], fast.input_ports[0])
    diagram = builder.build()
    diagram.create_context()

    assert detect_rate_mismatches(diagram, on_mismatch="collect") == []
    bridge = _assert_bridged(
        diagram, slow.output_ports[0], fast.input_ports[0], ZeroOrderHold
    )
    assert bridge.dt == FAST


def test_auto_inserted_bridge_passes_strict_check_and_runs():
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    slow = builder.add(_pid(SLOW, "slow"))
    fast = builder.add(_pid(FAST, "fast"))
    src = builder.add(Constant(1.0, name="src"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], fast.input_ports[0])
    diagram = builder.build()

    results = _strict_run(diagram, fast=fast.output_ports[0])
    # kp=1 on both: the fast block passes the slow block's 1.0 through.
    np.testing.assert_allclose(np.asarray(results.outputs["fast"])[-1], 1.0)


def test_auto_insert_bridges_zero_order_hold_into_pid():
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    src = builder.add(library.Sine(name="src"))
    zoh = builder.add(ZeroOrderHold(dt=SLOW, name="zoh"))
    pid = builder.add(_pid(FAST, "pid"))
    builder.connect(src.output_ports[0], zoh.input_ports[0])
    builder.connect(zoh.output_ports[0], pid.input_ports[0])
    diagram = builder.build()

    bridge = _assert_bridged(
        diagram, zoh.output_ports[0], pid.input_ports[0], ZeroOrderHold
    )
    assert bridge.dt == FAST
    _strict_run(diagram)


@pytest.mark.parametrize(
    "src_dt, dst_dt, bridge_type",
    [(SLOW, FAST, ZeroOrderHold), (FAST, SLOW, Decimator)],
    ids=["slow_to_fast", "fast_to_slow"],
)
def test_auto_insert_bridges_filter_discrete_at_two_rates(src_dt, dst_dt, bridge_type):
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    src = builder.add(Constant(1.0, name="src"))
    a = builder.add(FilterDiscrete(dt=src_dt, b_coefficients=[0.5, 0.5], name="a"))
    b = builder.add(FilterDiscrete(dt=dst_dt, b_coefficients=[0.5, 0.5], name="b"))
    builder.connect(src.output_ports[0], a.input_ports[0])
    builder.connect(a.output_ports[0], b.input_ports[0])
    diagram = builder.build()

    _assert_bridged(diagram, a.output_ports[0], b.input_ports[0], bridge_type)
    _strict_run(diagram)


# --------------------------------------------------------------------- #
# Crossings through a memoryless block.
# --------------------------------------------------------------------- #


def test_auto_insert_bridges_crossing_through_memoryless_block():
    """``slow -> Adder -> fast``: the Adder runs at the slow rate."""
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    src = builder.add(Constant(1.0, name="src"))
    one = builder.add(Constant(1.0, name="one"))
    slow = builder.add(_pid(SLOW, "slow"))
    add = builder.add(Adder(2, name="add"))
    fast = builder.add(_pid(FAST, "fast"))
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], add.input_ports[0])
    builder.connect(one.output_ports[0], add.input_ports[1])
    builder.connect(add.output_ports[0], fast.input_ports[0])
    diagram = builder.build()

    bridge = _assert_bridged(
        diagram, add.output_ports[0], fast.input_ports[0], ZeroOrderHold
    )
    assert bridge.dt == FAST
    results = _strict_run(diagram, fast=fast.output_ports[0])
    np.testing.assert_allclose(np.asarray(results.outputs["fast"])[-1], 2.0)


def test_auto_insert_bridges_slow_input_of_a_fast_junction():
    """``err = slow_ref - fast_meas`` feeding a fast loop: the slow input
    crosses into the fast junction and is the one bridged."""
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    src = builder.add(Constant(1.0, name="src"))
    ref = builder.add(_pid(SLOW, "ref"))
    err = builder.add(Adder(2, operators="+-", name="err"))
    ctrl = builder.add(_pid(FAST, "ctrl"))
    meas = builder.add(UnitDelay(dt=FAST, initial_state=0.0, name="meas"))
    builder.connect(src.output_ports[0], ref.input_ports[0])
    builder.connect(ref.output_ports[0], err.input_ports[0])
    builder.connect(meas.output_ports[0], err.input_ports[1])
    builder.connect(err.output_ports[0], ctrl.input_ports[0])
    builder.connect(ctrl.output_ports[0], meas.input_ports[0])
    diagram = builder.build()

    _assert_bridged(diagram, ref.output_ports[0], err.input_ports[0], ZeroOrderHold)
    _strict_run(diagram)


# --------------------------------------------------------------------- #
# Diagrams that need no bridge are unchanged.
# --------------------------------------------------------------------- #


def _single_rate(auto_insert):
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=auto_insert)
    src = builder.add(library.Sine(name="src"))
    a = builder.add(_pid(SLOW, "a"))
    gain = builder.add(library.Gain(2.0, name="gain"))
    b = builder.add(UnitDelay(dt=SLOW, initial_state=0.0, name="b"))
    builder.connect(src.output_ports[0], a.input_ports[0])
    builder.connect(a.output_ports[0], gain.input_ports[0])
    builder.connect(gain.output_ports[0], b.input_ports[0])
    return builder.build(), b


def test_auto_insert_leaves_single_rate_diagram_unchanged():
    plain, b_plain = _single_rate(False)
    auto, b_auto = _single_rate(True)

    def wiring(diagram):
        return sorted(
            (s.name, si, d.name, di)
            for (d, di), (s, si) in diagram.connection_map.items()
        )

    assert [leaf.name for leaf in auto.leaf_systems] == [
        leaf.name for leaf in plain.leaf_systems
    ]
    assert wiring(auto) == wiring(plain)

    def run(diagram, port):
        res = jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, 0.1),
            recorded_signals={"y": port},
        )
        return np.asarray(res.time), np.asarray(res.outputs["y"])

    t_plain, y_plain = run(plain, b_plain.output_ports[0])
    t_auto, y_auto = run(auto, b_auto.output_ports[0])
    np.testing.assert_array_equal(t_auto, t_plain)
    np.testing.assert_array_equal(y_auto, y_plain)


def test_auto_insert_rewires_recorded_build_script():
    """A recorded script replays the bridged wiring, not the direct one."""
    build_recorder.start()
    try:
        builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
        src = builder.add(Constant(1.0, name="src"))
        slow = builder.add(_pid(SLOW, "slow"))
        fast = builder.add(_pid(FAST, "fast"))
        builder.connect(src.output_ports[0], slow.input_ports[0])
        builder.connect(slow.output_ports[0], fast.input_ports[0])
        builder.build("root")
        code = build_recorder.generate_code()
    finally:
        build_recorder.stop()

    namespace = {}
    exec(code, namespace)  # raised "already connected" before the rewire
    replayed = namespace["root"]
    (hold,) = [l for l in replayed.leaf_systems if isinstance(l, ZeroOrderHold)]
    pids = [l for l in replayed.leaf_systems if isinstance(l, PIDDiscrete)]
    (slow_r,) = [p for p in pids if p.dt == SLOW]
    (fast_r,) = [p for p in pids if p.dt == FAST]
    assert replayed.connection_map[hold.input_ports[0].locator] == (slow_r, 0)
    assert replayed.connection_map[fast_r.input_ports[0].locator] == (hold, 0)


# --------------------------------------------------------------------- #
# Every library block with a period.
# --------------------------------------------------------------------- #

# Constructor arguments that set a block's sample period.  A library
# block taking one of these is a block "with a period"; the completeness
# test below fails when a new one is neither built nor excluded here.
_PERIOD_ARGUMENTS = (
    "dt",
    "sample_time",
    "period",
    "correlation_time",
    "hold_period",
    "input_dt",
    "output_dt",
    "discrete_time_update_interval",
)

_I1 = np.eye(1)


def _fwd(x, u, *_args, **_kwargs):
    return 0.9 * x + 0.1 * u


def _obs(x, u, *_args, **_kwargs):
    return x


def _submodel():
    builder = jaxonomy.DiagramBuilder()
    gain = builder.add(library.Gain(2.0, name="g"))
    builder.export_input(gain.input_ports[0])
    builder.export_output(gain.output_ports[0])
    return builder.build()


def _state_machine(dt):
    from jaxonomy.library.state_machine import (
        StateMachineData,
        StateMachineRegistry,
        StateMachineState,
    )

    registry = StateMachineRegistry()
    on = registry.make_transition(lambda in_0, out_0: in_0 > 0.5, dst=1)
    off = registry.make_transition(lambda in_0, out_0: in_0 <= 0.5, dst=0)
    action = registry.register_action(lambda in_0, out_0: {"out_0": 0.0})
    data = StateMachineData(
        registry=registry,
        states={
            0: StateMachineState(name="off", transitions=[on]),
            1: StateMachineState(name="on", transitions=[off]),
        },
        initial_state=0,
        initial_actions=[action],
    )
    return library.StateMachine(
        sm_data=data, dt=dt, inputs=["in_0"], outputs=["out_0"], time_mode="discrete"
    )


A1, B1, C1, D1 = _I1 * 0.9, _I1 * 0.1, _I1, _I1 * 0.0
_BUILDERS = {
    "AugmentedStateEKF": lambda dt: library.AugmentedStateEKF(
        dt=dt, nx=1, n_params=1,
        forward=lambda x, u, th: x, observation=lambda x, u, th: x,
        G_x_func=lambda t: _I1, Q_x_func=lambda t: _I1, Q_theta=_I1,
        R_func=lambda t: _I1, x_hat_0=jnp.zeros(1), P_hat_0_x=_I1,
        theta_hat_0=jnp.zeros(1), P_hat_0_theta=_I1,
    ),
    "Backlash": lambda dt: library.Backlash(dt=dt),
    "Conditional": lambda dt: library.Conditional(
        lambda u: 2.0 * u, when_disabled="hold", hold_period=dt
    ),
    "Counter": lambda dt: library.Counter(dt=dt),
    "CustomJaxBlock": lambda dt: library.CustomJaxBlock(
        dt=dt, inputs=["u"], outputs=["y"], init_script="y = 0.0", user_statements="y = u"
    ),
    "CustomPythonBlock": lambda dt: library.CustomPythonBlock(
        dt=dt, inputs=["u"], outputs=["y"], init_script="y = 0.0", user_statements="y = u"
    ),
    "DMDForecaster": lambda dt: library.DMDForecaster(A=A1, B=B1, C=C1, dt=dt),
    "DerivativeDiscrete": lambda dt: library.DerivativeDiscrete(dt=dt),
    "DiscreteClock": lambda dt: library.DiscreteClock(dt=dt),
    "DiscreteTimeLinearQuadraticRegulator": lambda dt: library.DiscreteTimeLinearQuadraticRegulator(
        A=A1, B=B1, Q=_I1, R=_I1, dt=dt
    ),
    "DrydenTurbulence": lambda dt: library.DrydenTurbulence(
        sample_time=dt, airspeed=50.0, sigma_u=1.0, sigma_v=1.0, sigma_w=1.0
    ),
    "VonKarmanTurbulence": lambda dt: library.VonKarmanTurbulence(
        sample_time=dt, airspeed=50.0, sigma_u=1.0, sigma_v=1.0, sigma_w=1.0
    ),
    "Buffer": lambda dt: library.Buffer(4, dt=dt),
    "EdgeDetection": lambda dt: library.EdgeDetection(dt=dt, edge_detection="rising"),
    "EnabledSubsystem": lambda dt: library.EnabledSubsystem(
        _submodel, mode="hold", hold_period=dt
    ),
    "ExtendedKalmanFilter": lambda dt: library.ExtendedKalmanFilter(
        dt=dt, forward=_fwd, observation=_obs, G_func=lambda t: _I1,
        Q_func=lambda t: _I1, R_func=lambda t: _I1, x_hat_0=jnp.zeros(1), P_hat_0=_I1,
    ),
    "Fault": lambda dt: library.Fault("noise", value=0.1, t_start=0.0, dt=dt, seed=0),
    "Sensor": lambda dt: library.Sensor(dt, noise_density=0.01, seed=0),
    "FilterDiscrete": lambda dt: library.FilterDiscrete(dt=dt, b_coefficients=[0.5, 0.5]),
    "InfiniteHorizonKalmanFilter": lambda dt: library.InfiniteHorizonKalmanFilter(
        dt=dt, A=A1, B=B1, C=C1, D=D1, G=_I1, Q=_I1, R=_I1
    ),
    "IntegratorDiscrete": lambda dt: library.IntegratorDiscrete(dt=dt, initial_state=0.0),
    "KalmanFilter": lambda dt: library.KalmanFilter(
        dt=dt, A=A1, B=B1, C=C1, D=D1, G=_I1, Q=_I1, R=_I1
    ),
    "KoopmanPredictor": lambda dt: library.KoopmanPredictor(
        K=_I1, C=_I1, dictionary=lambda x: x, B=_I1, dt=dt
    ),
    "LTISystemDiscrete": lambda dt: library.LTISystemDiscrete(A=A1, B=B1, C=C1, D=D1, dt=dt),
    "LeadLag": lambda dt: library.LeadLag(dt=dt),
    "LinearDiscreteTimeMPC": lambda dt: library.LinearDiscreteTimeMPC(
        library.LTISystem(A=-_I1, B=_I1, C=_I1, D=D1), Q=_I1, R=_I1, N=3, dt=dt,
        x_ref=np.zeros(1),
    ),
    "LowPassDiscrete": lambda dt: library.LowPassDiscrete(dt=dt),
    "Luenberger": lambda dt: library.Luenberger(dt=dt, A=A1, B=B1, C=C1, L=_I1 * 0.5),
    "MaskedDelayBuffer": lambda dt: library.MaskedDelayBuffer(max_steps=3, dt=dt),
    "Notch": lambda dt: library.Notch(dt=dt),
    "PIDController2DOF": lambda dt: library.PIDController2DOF(dt=dt),
    "PIDDiscrete": lambda dt: library.PIDDiscrete(dt=dt),
    "PRBS": lambda dt: library.PRBS(sample_time=dt),
    "PRBSLFSR": lambda dt: library.PRBSLFSR(sample_time=dt),
    "Pulse": lambda dt: library.Pulse(period=dt),
    "RandomNumber": lambda dt: library.RandomNumber(dt=dt),
    "RandomSource": lambda dt: library.RandomSource(
        sample_time=dt, params={"low": 0.0, "high": 1.0}
    ),
    "RateLimiter": lambda dt: library.RateLimiter(dt=dt, upper_limit=1.0, lower_limit=-1.0),
    "RecursiveLeastSquares": lambda dt: library.RecursiveLeastSquares(dt=dt, n_params=1),
    "ShiftRegister": lambda dt: library.ShiftRegister(n_steps=3, dt=dt),
    "SoftRateLimiter": lambda dt: library.SoftRateLimiter(
        dt=dt, upper_limit=1.0, lower_limit=-1.0
    ),
    "StateMachine": _state_machine,
    "TransferFunctionDiscrete": lambda dt: library.TransferFunctionDiscrete(
        dt=dt, num=[0.5], den=[1.0, -0.5]
    ),
    "TransportDelay": lambda dt: library.TransportDelay(dt=dt, delay_seconds=3 * dt),
    "UniformRandomNumber": lambda dt: library.UniformRandomNumber(sample_time=dt),
    "Unbuffer": lambda dt: library.Unbuffer(4, dt=dt),
    "UnitDelay": lambda dt: library.UnitDelay(dt=dt, initial_state=0.0),
    "UnscentedKalmanFilter": lambda dt: library.UnscentedKalmanFilter(
        dt=dt, forward=_fwd, observation=_obs, G_func=lambda t: _I1,
        Q_func=lambda t: _I1, R_func=lambda t: _I1, x_hat_0=jnp.zeros(1), P_hat_0=_I1,
    ),
    "VariableTransportDelay": lambda dt: library.VariableTransportDelay(
        dt=dt, max_delay_seconds=3 * dt
    ),
    "WhiteNoise": lambda dt: library.WhiteNoise(correlation_time=dt),
    "ZeroOrderHold": lambda dt: library.ZeroOrderHold(dt=dt),
}

_EXCLUDED = {
    "Decimator": "a rate-transition bridge itself",
    "FirstOrderHold": "a rate-transition bridge itself",
    "DiscreteInitializer": "fires once (period inf); it has no sample rate",
    "DirectShootingNMPC": "needs a plant model and an IPOPT problem",
    "DirectTranscriptionNMPC": "needs a plant model and an IPOPT problem",
    "HermiteSimpsonNMPC": "needs a plant model and an IPOPT problem",
    "MJX": "needs a MuJoCo model file",
    "MuJoCo": "needs a MuJoCo model file",
    "ModelicaFMU": "needs an FMU file",
    "PyTwin": "needs the Ansys runtime",
    "QuanserHAL": "needs the Quanser hardware drivers",
    "Ros2Publisher": "needs a ROS 2 runtime",
    "Ros2Subscriber": "needs a ROS 2 runtime",
    "Sindy": "needs a fitted model",
    "VideoSink": "writes a video file",
}


def _library_blocks_with_a_period_argument():
    names = set()
    for name in set(library.__all__):
        obj = getattr(library, name, None)
        if inspect.isclass(obj) and issubclass(obj, LeafSystem):
            params = inspect.signature(obj.__init__).parameters
            if any(arg in params for arg in _PERIOD_ARGUMENTS):
                names.add(name)
    return names


def test_library_blocks_with_a_period_are_all_covered():
    found = _library_blocks_with_a_period_argument()
    assert found - set(_BUILDERS) - set(_EXCLUDED) == set()
    assert set(_BUILDERS) | set(_EXCLUDED) <= found


@pytest.mark.parametrize("name", sorted(_BUILDERS))
@pytest.mark.parametrize("direction", ["from_block", "into_block"])
def test_library_block_with_a_period_is_bridged_to_another_rate(name, direction):
    """The block at 10 ms against a ``UnitDelay`` at 1 ms, either way."""
    if name == "LinearDiscreteTimeMPC":
        pytest.importorskip("osqp")
    builder = jaxonomy.DiagramBuilder(auto_insert_rate_transitions=True)
    block = builder.add(_BUILDERS[name](SLOW))
    other = builder.add(UnitDelay(dt=FAST, initial_state=0.0, name="other"))
    if direction == "from_block":
        src, dst, bridge_type = block.output_ports[0], other.input_ports[0], ZeroOrderHold
    else:
        if block.num_input_ports == 0:
            pytest.skip(f"{name} has no input port")
        src, dst, bridge_type = other.output_ports[0], block.input_ports[0], Decimator
    builder.connect(src, dst)
    diagram = builder.build()

    _assert_bridged(diagram, src, dst, bridge_type)
    assert detect_rate_mismatches(diagram, on_mismatch="collect") == []
