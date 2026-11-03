# SPDX-License-Identifier: MIT
"""Every block kind the JSON loader registers round-trips through the exporter.

The loader's registry (``block_interface._fcn_map``) is the one source of truth
for ``kind <-> class``. For each registered kind this builds a diagram with a
block of that kind, exports it, loads the document back and exports again:
the node must carry the kind, the reloaded block must have the original class
and equal parameter values, and ``load -> save`` must reach a fixed point in
one step. (The permissive loader promotes integer literals to floats, so the
first export can spell ``2`` where the re-export spells ``2.0``; byte equality
of a fresh export against its re-export is covered in
``test_deterministic_export``.) Kinds that cannot round-trip are listed in
``CANNOT_ROUND_TRIP`` with the reason, and the last test prints the share.
"""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import DiagramBuilder, Parameter, library
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal


_ACAUSAL_REASON = (
    "acausal components compile into one AcausalSystem before export; "
    "exporting the component graph is open (KNOWN_GAPS)"
)

CANNOT_ROUND_TRIP: dict[str, str] = {
    "core.CustomLeafSystem": (
        "export fallback for unregistered classes; the loader imports or "
        "execs user code, so there is no canonical class to build"
    ),
    "core.CosineWave": (
        "load-only alias: loads as a phase-shifted Sine, which exports as "
        "core.SineWave"
    ),
    "core.StateMachine": (
        "the exporter does not emit the state-machine diagram "
        "(`state_machines` is always empty)"
    ),
    "core.ExtendedKalmanFilter": (
        "built from Python callables (forward/observation); the JSON form "
        "needs a registered plant submodel"
    ),
    "core.UnscentedKalmanFilter": (
        "built from Python callables (forward/observation); the JSON form "
        "needs a registered plant submodel"
    ),
    "core.ModelicaFMU": "needs an FMU binary built for the host",
    "core.PyTorch": "needs a saved TorchScript model file",
    "core.TensorFlow": "needs a TensorFlow SavedModel directory",
    "core.PyTwin": "needs pytwin and a .twin file",
    "core.VideoSink": "needs OpenCV and writes a video file",
    "core.VideoSource": "needs OpenCV and a video file",
    "core.Ros2Publisher": "needs rclpy and a ROS 2 message type",
    "core.Ros2Subscriber": "needs rclpy and a ROS 2 message type",
    "core.SINDy": "needs a training data file or a pretrained model",
    "quanser.QuanserHAL": "hardware I/O (Quanser QLabs or a physical Qube)",
}
CANNOT_ROUND_TRIP.update(
    {k: _ACAUSAL_REASON for k in block_interface._fcn_map if k.startswith("acausal.")}
)


# ---------------------------------------------------------------------------
# Factories: kind -> callable(tmp_path) returning (diagram, {block_path: kind})
# ---------------------------------------------------------------------------


def _wire(block, kind, *, name="d"):
    """Build a diagram with ``block`` and a Constant feeding every input port."""
    b = DiagramBuilder()
    b.add(block)
    for i, port in enumerate(block.input_ports):
        src = b.add(library.Constant(value=jnp.array(0.0), name=f"src_{i}"))
        b.connect(src.output_ports[0], port)
    return b.build(name=name), {block.name: kind}


def _single(kind, factory):
    return lambda tmp_path: _wire(factory(), kind)


_A = np.array([[-1.0, 0.0], [0.0, -2.0]])
_B = np.array([[1.0], [0.0]])
_C = np.array([[1.0, 0.0]])
_D = np.array([[0.0]])
_I2 = np.eye(2)


def _ioports(tmp_path):
    inner = DiagramBuilder()
    iport = inner.add(library.IOPort(name="in_port"))
    oport = inner.add(library.IOPort(name="out_port"))
    gain = inner.add(library.Gain(gain=2.0, name="gain"))
    inner.connect(iport.output_ports[0], gain.input_ports[0])
    inner.connect(gain.output_ports[0], oport.input_ports[0])
    inner.export_input(iport.input_ports[0], name="in_port")
    inner.export_output(oport.output_ports[0], name="out_port")
    inner_diag = inner.build(name="inner")
    outer = DiagramBuilder()
    src = outer.add(library.Constant(value=jnp.array(1.0), name="src"))
    outer.add(inner_diag)
    outer.connect(src.output_ports[0], inner_diag.input_ports[0])
    return outer.build(name="d"), {
        "inner.in_port": "core.Inport",
        "inner.out_port": "core.Outport",
    }


def _data_source(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("t,x\n0.0,0.0\n1.0,1.0\n2.0,4.0\n")
    return _wire(
        library.DataSource(
            file_name=str(csv), data_columns="1", header_as_first_row=True, name="ds"
        ),
        "core.DataSource",
    )


_MJCF = """
<mujoco model="pendulum">
  <option timestep="0.01"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _mujoco(tmp_path):
    # MJX and MuJoCo share the kind; the loader tells them apart by `use_mjx`.
    # Only the MuJoCo (non-MJX) block is built here: MJX construction fails
    # against mujoco 3.10 (`mj_fullM` signature), which is a library issue
    # outside serialization.
    pytest.importorskip("mujoco")
    xml = tmp_path / "pendulum.xml"
    xml.write_text(_MJCF)
    return _wire(
        library.MuJoCo(file_name=str(xml), dt=0.01, name="mj"), "core.MuJoCo"
    )


def _onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.DOUBLE, [1])
    y = helper.make_tensor_value_info("y", TensorProto.DOUBLE, [1])
    node = helper.make_node("Neg", ["x"], ["y"])
    graph = helper.make_graph([node], "neg", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "neg.onnx"
    onnx.save(model, str(path))
    return _wire(library.ONNX(file_name=str(path), name="onnx"), "core.ONNX")


def _python_script(tmp_path):
    blk = library.CustomPythonBlock(
        dt=0.1,
        init_script="y_0 = 0.0",
        user_statements="y_0 = u_0 * 2.0",
        inputs=["u_0"],
        outputs=["y_0"],
        name="script",
    )
    return _wire(blk, "core.PythonScript")


def _single_kinds(table):
    return {kind: _single(kind, factory) for kind, factory in table.items()}


FACTORIES = _single_kinds({
    "core.Abs": (lambda: library.Abs(name="blk")),
    "core.Adder": (lambda: library.Adder(2, operators="+-", name="blk")),
    "core.Arithmetic": (lambda: library.Arithmetic(2, operators="+-", name="blk")),
    "core.BatteryCell": (lambda: library.BatteryCell(name="blk")),
    "core.Chirp": (lambda: library.Chirp(f0=1.0, f1=2.0, stop_time=5.0, name="blk")),
    "core.Clock": (lambda: library.Clock(name="blk")),
    "core.Comparator": (lambda: library.Comparator(operator=">", name="blk")),
    "core.Constant": (lambda: library.Constant(value=jnp.array([1.0, 2.0]), name="blk")),
    "core.CoordinateRotation": (
        lambda: library.CoordinateRotation(
            rotation_type="quaternion",
            enable_external_rotation_definition=False,
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            name="blk",
        )
    ),
    "core.CoordinateRotationConversion": (
        lambda: library.CoordinateRotationConversion(
            conversion_type="quaternion_to_euler", name="blk"
        )
    ),
    "core.CrossProduct": (lambda: library.CrossProduct(name="blk")),
    "core.DeadZone": (lambda: library.DeadZone(half_range=0.5, name="blk")),
    "core.Demux": (lambda: library.Demultiplexer(2, name="blk")),
    "core.Derivative": (lambda: library.Derivative(filter_coefficient=50.0, name="blk")),
    "core.DerivativeDiscrete": (
        lambda: library.DerivativeDiscrete(dt=0.05, name="blk")
    ),
    "core.DiscreteClock": (lambda: library.DiscreteClock(dt=0.05, name="blk")),
    "core.DiscreteInitializer": (
        lambda: library.DiscreteInitializer(dt=0.05, initial_state=True, name="blk")
    ),
    "core.DotProduct": (lambda: library.DotProduct(name="blk")),
    "core.EdgeDetection": (
        lambda: library.EdgeDetection(dt=0.05, edge_detection="rising", name="blk")
    ),
    "core.Exponent": (lambda: library.Exponent(base="exp", name="blk")),
    "core.FilterDiscrete": (
        lambda: library.FilterDiscrete(dt=0.05, b_coefficients=[0.5, 0.5], name="blk")
    ),
    "core.Gain": (lambda: library.Gain(gain=2.5, name="blk")),
    "core.IfThenElse": (lambda: library.IfThenElse(name="blk")),
    "core.InfiniteHorizonKalmanFilter": (
        lambda: library.InfiniteHorizonKalmanFilter(
            dt=0.1, A=_A, B=_B, C=_C, D=_D, G=_I2, Q=_I2, R=np.eye(1),
            x_hat_0=np.zeros(2), name="blk",
        )
    ),
    "core.Integrator": (lambda: library.Integrator(initial_state=0.5, name="blk")),
    "core.IntegratorDiscrete": (
        lambda: library.IntegratorDiscrete(dt=0.05, initial_state=0.5, name="blk")
    ),
    "core.KalmanFilter": (
        lambda: library.KalmanFilter(
            dt=0.1, A=_A, B=_B, C=_C, D=_D, G=_I2, Q=_I2, R=np.eye(1),
            x_hat_0=np.zeros(2), P_hat_0=_I2, name="blk",
        )
    ),
    "core.Log": (lambda: library.Logarithm(base="10", name="blk")),
    "core.LogicalOperator": (lambda: library.LogicalOperator(function="and", name="blk")),
    "core.LogicalReduce": (lambda: library.LogicalReduce(function="any", name="blk")),
    "core.LookupTable1d": (
        lambda: library.LookupTable1d(
            input_array=np.array([0.0, 1.0]), output_array=np.array([0.0, 2.0]),
            interpolation="linear", name="blk",
        )
    ),
    "core.LookupTable2d": (
        lambda: library.LookupTable2d(
            input_x_array=np.array([0.0, 1.0]), input_y_array=np.array([0.0, 1.0]),
            output_table_array=np.array([[0.0, 1.0], [2.0, 3.0]]), name="blk",
        )
    ),
    "core.MLP": (
        lambda: library.MLP(in_size=2, out_size=1, width_size=4, depth=1, seed=0, name="blk")
    ),
    "core.MatrixConcatenation": (lambda: library.MatrixConcatenation(n_in=2, name="blk")),
    "core.MatrixInversion": (lambda: library.MatrixInversion(name="blk")),
    "core.MatrixMultiplication": (lambda: library.MatrixMultiplication(n_in=2, name="blk")),
    "core.MatrixTransposition": (lambda: library.MatrixTransposition(name="blk")),
    "core.MinMax": (lambda: library.MinMax(2, operator="max", name="blk")),
    "core.Mux": (lambda: library.Multiplexer(2, name="blk")),
    "core.Offset": (lambda: library.Offset(offset=1.5, name="blk")),
    "core.PID": (lambda: library.PID(kp=1.0, ki=0.5, kd=0.1, n=10.0, name="blk")),
    "core.PID_Discrete": (
        lambda: library.PIDDiscrete(dt=0.05, kp=1.0, ki=0.5, kd=0.1, name="blk")
    ),
    "core.Power": (lambda: library.Power(exponent=2.0, name="blk")),
    "core.Product": (lambda: library.Product(2, operators="*/", name="blk")),
    "core.ProductOfElements": (lambda: library.ProductOfElements(name="blk")),
    "core.Pulse": (lambda: library.Pulse(period=2.0, name="blk")),
    "core.Quantizer": (lambda: library.Quantizer(interval=0.5, name="blk")),
    "core.Ramp": (lambda: library.Ramp(slope=2.0, name="blk")),
    "core.RandomNumber": (
        lambda: library.RandomNumber(dt=0.05, distribution="normal", seed=3, name="blk")
    ),
    "core.RateLimiter": (
        lambda: library.RateLimiter(dt=0.05, upper_limit=1.0, lower_limit=-1.0, name="blk")
    ),
    "core.Reciprocal": (lambda: library.Reciprocal(name="blk")),
    "core.Relay": (
        lambda: library.Relay(
            on_threshold=1.0, off_threshold=0.0, on_value=1.0, off_value=0.0,
            initial_state=0.0, name="blk",
        )
    ),
    "core.RigidBody": (
        lambda: library.RigidBody(
            initial_position=np.zeros(3), initial_orientation=np.zeros(3),
            initial_velocity=np.zeros(3), initial_angular_velocity=np.zeros(3),
            name="blk",
        )
    ),
    "core.Saturate": (
        lambda: library.Saturate(upper_limit=1.0, lower_limit=-1.0, name="blk")
    ),
    "core.Sawtooth": (lambda: library.Sawtooth(frequency=2.0, name="blk")),
    "core.ScalarBroadcast": (lambda: library.ScalarBroadcast(m=2, n=3, name="blk")),
    "core.SignalDatatypeConversion": (
        lambda: library.SignalDatatypeConversion(convert_to_type="float32", name="blk")
    ),
    "core.SineWave": (lambda: library.Sine(amplitude=2.0, frequency=1.5, name="blk")),
    "core.Slice": (lambda: library.Slice(slice_="[0:1]", name="blk")),
    "core.SquareRoot": (lambda: library.SquareRoot(name="blk")),
    "core.Stack": (lambda: library.Stack(2, axis=0, name="blk")),
    "core.StateSpace": (lambda: library.LTISystem(_A, _B, _C, _D, name="blk")),
    "core.Step": (lambda: library.Step(step_time=0.5, name="blk")),
    "core.Stop": (lambda: library.Stop(name="blk")),
    "core.SumOfElements": (lambda: library.SumOfElements(name="blk")),
    "core.TransferFunction": (
        lambda: library.TransferFunction(num=[1.0], den=[1.0, 1.0], name="blk")
    ),
    "core.TransferFunctionDiscrete": (
        lambda: library.TransferFunctionDiscrete(dt=0.05, num=[1.0], den=[1.0, -0.5], name="blk")
    ),
    "core.Trigonometric": (lambda: library.Trigonometric(function="sin", name="blk")),
    "core.UnitDelay": (lambda: library.UnitDelay(dt=0.05, initial_state=0.0, name="blk")),
    "core.WhiteNoise": (
        lambda: library.WhiteNoise(correlation_time=0.05, seed=3, name="blk")
    ),
    "core.ZeroOrderHold": (lambda: library.ZeroOrderHold(dt=0.05, name="blk")),
    "quanser.QubeServoModel": (lambda: library.QubeServoModel(name="blk")),
})
FACTORIES.update({
    "core.DataSource": _data_source,
    "core.Inport": _ioports,
    "core.MuJoCo": _mujoco,
    "core.ONNX": _onnx,
    "core.Outport": _ioports,
    "core.PythonScript": _python_script,
})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_KINDS = sorted(block_interface._fcn_map)
_RESULTS: dict[str, bool] = {}


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _block_at(diagram, path: str):
    node = diagram
    for part in path.split("."):
        node = node[part]
    return node


def test_every_kind_is_classified():
    """A kind is either covered by a factory or excused with a reason."""
    unclassified = sorted(set(_KINDS) - set(FACTORIES) - set(CANNOT_ROUND_TRIP))
    both = sorted(set(FACTORIES) & set(CANNOT_ROUND_TRIP))
    unknown = sorted((set(FACTORIES) | set(CANNOT_ROUND_TRIP)) - set(_KINDS))
    assert not unclassified, f"kinds without a factory or a reason: {unclassified}"
    assert not both, f"kinds both covered and excused: {both}"
    assert not unknown, f"entries that are not registered kinds: {unknown}"


def _exported_kinds(document: dict) -> dict[str, str]:
    kinds = {n["name"]: n["type"] for n in document["diagram"]["nodes"]}
    for sub in document["submodels"]["diagrams"].values():
        kinds.update({n["name"]: n["type"] for n in sub["nodes"]})
    return kinds


def _parameter_values(block) -> dict:
    params = {**block.dynamic_parameters, **block.static_parameters}
    return {name: Parameter.unwrap(p) for name, p in params.items()}


def _same_value(a, b) -> bool:
    try:
        return np.asarray(a).tolist() == np.asarray(b).tolist()
    except (TypeError, ValueError):
        return a == b


@pytest.mark.parametrize("kind", _KINDS)
def test_kind_round_trips(kind, tmp_path):
    if kind in CANNOT_ROUND_TRIP:
        pytest.skip(CANNOT_ROUND_TRIP[kind])
    diagram, expected = FACTORIES[kind](tmp_path)
    assert kind in expected.values()
    originals = {path: _block_at(diagram, path) for path in expected}
    first = _dumps(diagram)
    exported = _exported_kinds(json.loads(first))
    try:
        for path, want in expected.items():
            leaf = path.split(".")[-1]
            assert exported[leaf] == want, f"{leaf} exported as {exported[leaf]}"
        reloaded = load_model(json.loads(first)).diagram
        for path, blk in originals.items():
            again = _block_at(reloaded, path)
            assert type(again) is type(blk), (
                f"{path} reloaded as {type(again).__name__}, "
                f"not {type(blk).__name__}"
            )
            before, after = _parameter_values(blk), _parameter_values(again)
            assert set(before) == set(after), f"{path}: parameters {before} vs {after}"
            for name in before:
                assert _same_value(before[name], after[name]), (
                    f"{path}.{name}: {before[name]!r} reloaded as {after[name]!r}"
                )
        second = _dumps(reloaded)
        third = _dumps(load_model(json.loads(second)).diagram)
        assert third == second, f"{kind}: load -> save is not a fixed point"
    except AssertionError:
        _RESULTS[kind] = False
        raise
    _RESULTS[kind] = True


def test_round_trip_share():
    """Runs last: reports which share of registered kinds round-trips."""
    total = len(_KINDS)
    excused = len(CANNOT_ROUND_TRIP)
    passed = sum(_RESULTS.values())
    failed = sorted(k for k, ok in _RESULTS.items() if not ok)
    share = passed / total
    print(
        f"\nround-trip share: {passed}/{total} registered kinds "
        f"({100 * share:.0f}%), {excused} excused, {len(failed)} failed"
    )
    assert not failed, f"kinds that failed to round-trip: {failed}"
    assert passed + excused == total
