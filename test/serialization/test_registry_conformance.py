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

An acausal component exists only inside a compiled network, so an
``acausal.*`` kind is checked on a network that holds it (a document from
``test/app/Acausal`` or one built here): the exporter writes the components
back as nodes, and the network compiled from the reloaded document must have
the original's class and parameter values.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import sys
import types
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import DiagramBuilder, Parameter, StateMachineBuilder, library
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.acausal_compiler import AcausalSystem
from jaxonomy.acausal.component_library import (
    electrical as elec,
    hydraulic as hd,
    propulsion,
    rotational as rot,
    thermal as ht,
    translational as trans,
)
from jaxonomy.acausal.component_library.equation_component import EquationComponent
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.framework import ZeroCrossingTriggeredSubsystem
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.models import Battery

pytestmark = pytest.mark.minimal


CANNOT_ROUND_TRIP: dict[str, str] = {
    "core.CustomLeafSystem": (
        "export fallback for unregistered classes; the loader imports or "
        "execs user code, so there is no canonical class to build"
    ),
    "core.CosineWave": (
        "load-only alias: loads as a phase-shifted Sine, which exports as "
        "core.SineWave"
    ),
    "acausal.electrical.BLDC": (
        "load-only alias: loads as an IntegratedMotor, which exports as "
        "acausal.electrical.IntegratedMotor"
    ),
    "core.ModelicaFMU": (
        "an FMU built with pythonfmu allows one instance per process, and the "
        "round trip holds three; no other FMU is shipped to test with"
    ),
    "core.PyTwin": "needs pytwin and a .twin file",
    "quanser.QuanserHAL": "hardware I/O (Quanser QLabs or a physical Qube)",
}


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


def _mpc(tmp_path):
    pytest.importorskip("osqp")
    model = library.LTISystem(_A, _B, _C, _D, name="model")
    return _wire(
        library.LinearDiscreteTimeMPC(
            model, _I2, np.eye(1), 5, 0.1, np.zeros(2), lbu=-1.0, name="blk"
        ),
        "core.LinearDiscreteTimeMPC",
    )


def _stateless_submodel():
    """A container's submodel: a sub-diagram of stateless blocks."""
    b = DiagramBuilder()
    gain = b.add(library.Gain(gain=2.0, name="gain"))
    b.export_input(gain.input_ports[0], name="u_0")
    b.export_output(gain.output_ports[0], name="y")
    return b.build(name="sub")


def _pendulum(name="pendulum"):
    """``θ'' = -9.81 sin θ - 0.2 θ' + u`` in library blocks, one vector
    state ``[θ, θ']``; the output is ``[θ]``. Its ports are IOPort blocks,
    so a group of it keeps their names through a document."""
    b = DiagramBuilder()
    u = b.add(library.IOPort(name="u"))
    out = b.add(library.IOPort(name="y"))
    x = b.add(library.Integrator(np.array([0.5, 0.0]), name="x"))
    angle = b.add(library.Demultiplexer(2, name="angle"))
    sin = b.add(library.Trigonometric(function="sin", name="sin"))
    gravity = b.add(library.Gain(9.81, name="gravity"))
    damping = b.add(library.Gain(0.2, name="damping"))
    accel = b.add(library.Adder(3, operators="--+", name="accel"))
    xdot = b.add(library.Multiplexer(2, name="xdot"))
    y = b.add(library.Slice(slice_="[0:1]", name="theta"))
    b.connect(x.output_ports[0], angle.input_ports[0])
    b.connect(angle.output_ports[0], sin.input_ports[0])
    b.connect(sin.output_ports[0], gravity.input_ports[0])
    b.connect(angle.output_ports[1], damping.input_ports[0])
    b.connect(gravity.output_ports[0], accel.input_ports[0])
    b.connect(damping.output_ports[0], accel.input_ports[1])
    b.connect(angle.output_ports[1], xdot.input_ports[0])
    b.connect(accel.output_ports[0], xdot.input_ports[1])
    b.connect(xdot.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], y.input_ports[0])
    b.connect(u.output_ports[0], accel.input_ports[2])
    b.connect(y.output_ports[0], out.input_ports[0])
    b.export_input(u.input_ports[0], name="u")
    b.export_output(out.output_ports[0], name="y")
    return b.build(name=name)


def _pendulum_filter(cls, **kwargs):
    """A nonlinear Kalman filter on the pendulum, its noise given as arrays."""
    return cls.for_continuous_plant(
        _pendulum(),
        dt=0.05,
        G_func=np.array([[0.0], [1.0]]),
        Q_func=np.array([[0.1]]),
        R_func=np.array([[0.01]]),
        x_hat_0=np.array([0.3, 0.0]),
        P_hat_0=0.5 * np.eye(2),
        name="blk",
        **kwargs,
    )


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


def _state_machine():
    smb = StateMachineBuilder()
    a = smb.add_state("a")
    b = smb.add_state("b")
    smb.set_initial_state(a)
    smb.add_transition(a, b, guard="x > 0.5", actions=["y = 1.0"])
    smb.add_transition(b, a, guard="x < -0.5", actions=["y = 0.0"])
    return smb.build(name="blk")


# --- acausal networks -------------------------------------------------------

_NETWORK = "<acausal network>"
_APP_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "Acausal")


def _acausal_system(diagram) -> AcausalSystem:
    systems = [n for n in diagram.nodes if isinstance(n, AcausalSystem)]
    assert len(systems) == 1, [n.name for n in diagram.nodes]
    return systems[0]


def _component_kinds(diagram) -> dict[str, str]:
    """name -> kind of every component the network was compiled from."""
    system = _acausal_system(diagram)
    return {
        c.name: block_interface.kind_for_class(type(c)) for c in system.dp.diagram.comps
    }


@functools.lru_cache(maxsize=None)
def _fixture_diagram(file_name):
    with open(os.path.join(_APP_DIR, file_name)) as f:
        return load_model(json.load(f)).diagram


def _fixture(file_name):
    """A network loaded from a document under test/app/Acausal."""
    return lambda tmp_path: (
        _fixture_diagram(file_name),
        _component_kinds(_fixture_diagram(file_name)),
    )


@functools.lru_cache(maxsize=None)
def _compiled_diagram(build):
    """``build(ev)`` returns an AcausalDiagram; a Constant drives every causal
    input of the compiled system."""
    ev = EqnEnv()
    system = AcausalCompiler(ev, build(ev))(name="net")
    b = DiagramBuilder()
    b.add(system)
    for i, port in enumerate(system.input_ports):
        src = b.add(library.Constant(value=jnp.array(1.0), name=f"src_{i}"))
        b.connect(src.output_ports[0], port)
    return b.build(name="d")


def _network(build):
    return lambda tmp_path: (
        _compiled_diagram(build),
        _component_kinds(_compiled_diagram(build)),
    )


def _elec_current_source(ev):
    cs = elec.CurrentSource(ev, name="cs", i=1.0)
    r1 = elec.Resistor(ev, name="r1", R=3.0)
    c1 = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=0.0, initial_voltage_fixed=True)
    gnd = elec.Ground(ev, name="gnd")
    ad = AcausalDiagram()
    ad.connect(cs, "p", r1, "p")
    ad.connect(r1, "p", c1, "p")
    ad.connect(cs, "n", gnd, "p")
    ad.connect(r1, "n", gnd, "p")
    ad.connect(c1, "n", gnd, "p")
    return ad


def _elec_diode(ev):
    v1 = elec.VoltageSource(ev, name="v1", enable_voltage_port=True)
    d1 = elec.IdealDiode(ev, name="d1")
    r1 = elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", initial_voltage=0.0, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(v1, "p", d1, "p")
    ad.connect(d1, "n", r1, "p")
    ad.connect(r1, "n", c1, "p")
    ad.connect(c1, "n", v1, "n")
    ad.connect(v1, "n", ref, "p")
    return ad


def _rot_engine(ev):
    ice = rot.Engine(ev, name="ice")
    jj = rot.Inertia(
        ev, name="jj", I=0.1, initial_angle=0.0, initial_angle_fixed=True,
        initial_velocity=200.0, initial_velocity_fixed=True,
    )
    d1 = rot.Damper(ev, name="d1", D=0.05)
    ref = rot.FixedAngle(ev, name="ref")
    sens = rot.TorqueSensor(ev, name="sens")
    ad = AcausalDiagram()
    ad.connect(ice, "flange", sens, "flange_a")
    ad.connect(sens, "flange_b", jj, "flange")
    ad.connect(jj, "flange", d1, "flange_a")
    ad.connect(d1, "flange_b", ref, "flange")
    return ad


def _propulsion_unit(ev):
    # duty, held at 1 by the harness, on a battery-fed motor and propeller
    ad = AcausalDiagram()
    propulsion.electric_propulsion_unit(
        ev,
        ad,
        battery=elec.Battery(ev, name="battery", R=0.06, initial_soc_fixed=True),
        motor=elec.IdealMotor(
            ev, name="motor", R=0.14, K=0.0104, L=2e-5, J=1e-5,
            initial_velocity=0.0, initial_velocity_fixed=True,
        ),
        propeller=rot.Propeller(
            ev, name="propeller", D=0.254, J_table=[0.0, 0.4, 0.8],
            CT_table=[0.12, 0.06, 0.0], CQ_table=[0.008, 0.006, 0.002],
            airspeed=3.0, enable_density_port=True,
        ),
        supply_resistance=0.02,
        propeller_inertia=2.5e-5,
    )
    return ad


def _rot_gear(ev):
    trq = rot.TorqueSource(ev, name="trq", tau=1.0, enable_flange_b=False)
    j1 = rot.Inertia(
        ev, name="j1", initial_angle=0.0, initial_angle_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    gear = rot.Gear(ev, name="gear", r=2.0)
    j2 = rot.Inertia(ev, name="j2", initial_angle=0.0, initial_angle_fixed=True)
    ad = AcausalDiagram()
    ad.connect(trq, "flange_a", j1, "flange")
    ad.connect(j1, "flange", gear, "flange_a")
    ad.connect(gear, "flange_b", j2, "flange")
    return ad


def _rot_planetary(ev):
    trq = rot.TorqueSource(ev, name="trq", tau=1.0, enable_flange_b=False)
    j1 = rot.Inertia(
        ev, name="j1", initial_angle=0.0, initial_angle_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    pl = rot.IdealPlanetary(ev, name="pl", r=2.0)
    j2 = rot.Inertia(ev, name="j2", initial_angle=0.0, initial_angle_fixed=True)
    j3 = rot.Inertia(ev, name="j3", initial_angle=0.0, initial_angle_fixed=True)
    ad = AcausalDiagram()
    ad.connect(trq, "flange_a", j1, "flange")
    ad.connect(j1, "flange", pl, "carrier")
    ad.connect(pl, "sun", j2, "flange")
    ad.connect(pl, "ring", j3, "flange")
    return ad


def _rot_wheel(ev):
    trq = rot.TorqueSource(ev, name="trq", tau=1.0, enable_flange_b=False)
    j1 = rot.Inertia(ev, name="j1", initial_angle=0.0, initial_angle_fixed=True)
    whl = rot.IdealWheel(ev, name="whl", r=0.1)
    mass = trans.Mass(
        ev, name="mass", initial_position=0.0, initial_position_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    td = trans.Damper(ev, name="td")
    ref = trans.FixedPosition(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(trq, "flange_a", j1, "flange")
    ad.connect(trq, "flange_a", whl, "shaft")
    ad.connect(whl, "flange", mass, "flange")
    ad.connect(mass, "flange", td, "flange_a")
    ad.connect(td, "flange_b", ref, "flange")
    return ad


def _rot_speed(ev):
    # a relative speed source between a reference and an inertia
    src = rot.SpeedSource(ev, name="src", w_ref=1.0, enable_flange_b=True)
    j1 = rot.Inertia(ev, name="j1", initial_angle=0.0, initial_angle_fixed=True)
    ref = rot.FixedAngle(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(ref, "flange", src, "flange_a")
    ad.connect(src, "flange_b", j1, "flange")
    return ad


def _thermal(ev):
    t1 = ht.TemperatureSource(ev, name="t1", temperature=300.0)
    r1 = ht.Insulator(ev, name="r1", R=1.0)
    q1 = ht.HeatflowSensor(ev, name="q1")
    c1 = ht.HeatCapacitor(
        ev, name="c1", C=1.0, initial_temperature=250.0, initial_temperature_fixed=True
    )
    hf = ht.HeatflowSource(ev, name="hf", Q_flow=-10.0, enable_port_b=False)
    gr = ht.Radiation(ev, name="gr", Gr=1e-3)
    t2 = ht.TemperatureSource(ev, name="t2", temperature=250.0)
    ad = AcausalDiagram()
    ad.connect(t1, "port", r1, "port_a")
    ad.connect(r1, "port_b", q1, "port_a")
    ad.connect(q1, "port_b", c1, "port")
    ad.connect(hf, "port_a", c1, "port")
    ad.connect(gr, "port_a", c1, "port")
    ad.connect(gr, "port_b", t2, "port")
    return ad


def _trans_force_sensor(ev):
    f = trans.ForceSource(ev, name="f", f=1.0, enable_flange_b=False)
    m1 = trans.Mass(
        ev, name="m1", initial_position=0.0, initial_position_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    fs = trans.ForceSensor(ev, name="fs")
    sp = trans.Spring(ev, name="sp", K=2.0)
    ref = trans.FixedPosition(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(f, "flange_a", m1, "flange")
    ad.connect(m1, "flange", fs, "flange_a")
    ad.connect(fs, "flange_b", sp, "flange_a")
    ad.connect(sp, "flange_b", ref, "flange")
    return ad


def _trans_speed(ev):
    # see _rot_speed
    src = trans.SpeedSource(ev, name="src", v_ref=1.0, enable_flange_b=True)
    m1 = trans.Mass(ev, name="m1", initial_position=0.0, initial_position_fixed=True)
    ref = trans.FixedPosition(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(ref, "flange", src, "flange_a")
    ad.connect(src, "flange_b", m1, "flange")
    return ad


def _equation_component(ev):
    # a mass on a cubic spring written as data, against a wall
    spring = EquationComponent(
        ev,
        name="spring",
        ports=[
            {"name": "flange_a", "domain": "translational"},
            {"name": "flange_b", "domain": "translational", "side": "outputs"},
        ],
        parameters=[{"name": "k", "value": 2.0, "units": "N/m"}, {"name": "k3", "value": 5.0}],
        variables=[{"name": "x", "units": "m"}],
        equations=[
            "x = flange_a.x - flange_b.x",
            "flange_a.f = k * x + k3 * x**3",
            "0 = flange_a.f + flange_b.f",
        ],
    )
    m1 = trans.Mass(ev, name="m1", initial_position=0.5, initial_position_fixed=True)
    ref = trans.FixedPosition(ev, name="ref")
    ad = AcausalDiagram()
    ad.connect(m1, "flange", spring, "flange_a")
    ad.connect(spring, "flange_b", ref, "flange")
    return ad


def _hyd_pump(ev):
    fp = hd.HydraulicProperties(ev, name="fp", fluid_name="HydraulicFluid")
    ps1 = hd.PressureSource(ev, name="ps1", pressure=0.01)
    pmp = hd.Pump(ev, name="pmp")
    mf = hd.MassflowSensor(ev, name="mf")
    acc = hd.Accumulator(ev, name="acc", initial_pressure_fixed=True)
    ad = AcausalDiagram()
    ad.connect(ps1, "port", pmp, "port_a")
    ad.connect(pmp, "port_b", mf, "port_a")
    ad.connect(mf, "port_b", acc, "port")
    ad.connect(fp, "prop", acc, "port")
    return ad


def _hyd_actuator(ev):
    fp = hd.HydraulicProperties(ev, name="fp", fluid_name="HydraulicFluid")
    ps1 = hd.PressureSource(ev, name="ps1", pressure=1.0)
    ps2 = hd.PressureSource(ev, name="ps2", pressure=0.1)
    act = hd.HydraulicActuatorLinear(ev, name="act")
    ref1 = trans.FixedPosition(ev, name="ref1")
    mass = trans.Mass(
        ev, name="mass", initial_position=0.0, initial_position_fixed=True,
        initial_velocity=0.0, initial_velocity_fixed=True,
    )
    sprg = trans.Spring(ev, name="sprg")
    ref2 = trans.FixedPosition(ev, name="ref2")
    ad = AcausalDiagram()
    ad.connect(ps1, "port", fp, "prop")
    ad.connect(ps1, "port", act, "port_a")
    ad.connect(ps2, "port", act, "port_b")
    ad.connect(act, "flange_a", ref1, "flange")
    ad.connect(act, "flange_b", sprg, "flange_a")
    ad.connect(sprg, "flange_a", mass, "flange")
    ad.connect(sprg, "flange_b", ref2, "flange")
    return ad


_ACAUSAL_FACTORIES = {
    "acausal.Component": _network(_equation_component),
    "acausal.electrical.AveragedChopper": _network(_propulsion_unit),
    "acausal.electrical.Battery": _fixture("battery.json"),
    "acausal.electrical.Capacitor": _fixture("lowpass_filter.json"),
    "acausal.electrical.CurrentSensor": _fixture("mimo.json"),
    "acausal.electrical.CurrentSource": _network(_elec_current_source),
    "acausal.electrical.Ground": _fixture("lowpass_filter.json"),
    "acausal.electrical.IdealDiode": _network(_elec_diode),
    "acausal.electrical.IdealMotor": _fixture("ideal_motor.json"),
    "acausal.electrical.Inductor": _fixture("battery.json"),
    "acausal.electrical.IntegratedMotor": _fixture("bldc.json"),
    "acausal.electrical.Resistor": _fixture("lowpass_filter.json"),
    "acausal.electrical.VoltageSensor": _fixture("lowpass_filter.json"),
    "acausal.electrical.VoltageSource": _fixture("lowpass_filter.json"),
    "acausal.hydraulic.Accumulator": _fixture("hydraulic.json"),
    "acausal.hydraulic.HydraulicActuatorLinear": _network(_hyd_actuator),
    "acausal.hydraulic.HydraulicProperties": _fixture("hydraulic.json"),
    "acausal.hydraulic.MassflowSensor": _network(_hyd_pump),
    "acausal.hydraulic.Pipe": _fixture("hydraulic.json"),
    "acausal.hydraulic.PressureSensor": _fixture("hydraulic.json"),
    "acausal.hydraulic.PressureSource": _fixture("hydraulic.json"),
    "acausal.hydraulic.Pump": _network(_hyd_pump),
    "acausal.rotational.Damper": _fixture("uniport_sensors.json"),
    "acausal.rotational.Engine": _network(_rot_engine),
    "acausal.rotational.FixedAngle": _fixture("uniport_sensors.json"),
    "acausal.rotational.Friction": _fixture("friction.json"),
    "acausal.rotational.Gear": _network(_rot_gear),
    "acausal.rotational.IdealPlanetary": _network(_rot_planetary),
    "acausal.rotational.IdealWheel": _network(_rot_wheel),
    "acausal.rotational.Inertia": _fixture("uniport_sensors.json"),
    "acausal.rotational.MotionSensor": _fixture("uniport_sensors.json"),
    "acausal.rotational.Propeller": _network(_propulsion_unit),
    "acausal.rotational.SpeedSource": _network(_rot_speed),
    "acausal.rotational.Spring": _fixture("uniport_sensors.json"),
    "acausal.rotational.TorqueSensor": _fixture("bldc.json"),
    "acausal.rotational.TorqueSource": _fixture("friction.json"),
    "acausal.thermal.HeatCapacitor": _network(_thermal),
    "acausal.thermal.HeatflowSensor": _network(_thermal),
    "acausal.thermal.HeatflowSource": _network(_thermal),
    "acausal.thermal.Insulator": _network(_thermal),
    "acausal.thermal.Radiation": _network(_thermal),
    "acausal.thermal.TemperatureSensor": _fixture("bldc.json"),
    "acausal.thermal.TemperatureSource": _network(_thermal),
    "acausal.translational.Damper": _fixture("wc415_ok.json"),
    "acausal.translational.FixedPosition": _fixture("friction.json"),
    "acausal.translational.ForceSensor": _network(_trans_force_sensor),
    "acausal.translational.ForceSource": _fixture("friction.json"),
    "acausal.translational.Friction": _fixture("friction.json"),
    "acausal.translational.Mass": _fixture("friction.json"),
    "acausal.translational.MotionSensor": _fixture("wc415_ok.json"),
    "acausal.translational.SpeedSource": _network(_trans_speed),
    "acausal.translational.Spring": _fixture("wc415_ok.json"),
}


def _single_kinds(table):
    return {kind: _single(kind, factory) for kind, factory in table.items()}


FACTORIES = _single_kinds({
    "core.Abs": (lambda: library.Abs(name="blk")),
    "core.Adder": (lambda: library.Adder(2, operators="+-", name="blk")),
    "core.Arithmetic": (lambda: library.Arithmetic(2, operators="+-", name="blk")),
    "core.BandLimitedNoise": (
        lambda: library.BandLimitedNoise(sample_time=0.05, tau=0.3, seed=3, name="blk")
    ),
    "core.Battery": (
        lambda: Battery(
            soc_0=0.8,
            Q=2.5,
            soc_points=np.array([0.0, 0.5, 1.0]),
            v0_points=np.array([3.2, 3.7, 4.1]),
            Rs_points=np.array([0.02, 0.015, 0.016]),
            R1_points=np.array([0.03, 0.025, 0.026]),
            C1_points=np.array([1800.0, 2000.0, 1900.0]),
            name="blk",
        )
    ),
    "core.BatteryCell": (lambda: library.BatteryCell(name="blk")),
    "core.BatteryPack": (
        lambda: library.BatteryPack(
            4, 2, capacity_spread=0.05, resistance_spread=0.1, seed=3, name="blk"
        )
    ),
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
    "core.DiscreteTimeLinearQuadraticRegulator": (
        lambda: library.DiscreteTimeLinearQuadraticRegulator(
            _I2 + 0.1 * _A, 0.1 * _B, _I2, np.eye(1), 0.1, name="blk"
        )
    ),
    "core.DotProduct": (lambda: library.DotProduct(name="blk")),
    "core.EdgeDetection": (
        lambda: library.EdgeDetection(dt=0.05, edge_detection="rising", name="blk")
    ),
    "core.EnabledSubsystem": (
        lambda: library.EnabledSubsystem(
            _stateless_submodel(), n_inputs=1, mode="hold", hold_period=0.1, name="blk"
        )
    ),
    "core.Exponent": (lambda: library.Exponent(base="exp", name="blk")),
    "core.Expression": (
        lambda: library.Expression(
            "k * a if a > b else max(a, b) - sqrt(abs(b))",
            input_names=("a", "b"), parameters={"k": 2.5}, name="blk",
        )
    ),
    "core.ExtendedKalmanFilter": (
        lambda: _pendulum_filter(
            library.ExtendedKalmanFilter, discretization_method="zoh"
        )
    ),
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
    "core.LinearQuadraticGaussian": (
        lambda: library.LinearQuadraticGaussian(
            _A, _B, _C, _D, Qn=_I2, Rn=np.eye(1), Qc=_I2, Rc=np.eye(1), name="blk"
        )
    ),
    "core.LinearQuadraticRegulator": (
        lambda: library.LinearQuadraticRegulator(_A, _B, _I2, np.eye(1), name="blk")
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
    "core.Luenberger": (
        lambda: library.Luenberger(
            0.1, _I2 + 0.1 * _A, 0.1 * _B, _C, L=np.array([[0.5], [0.1]]),
            x_hat_0=np.array([1.0, 0.0]), name="blk",
        )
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
    "core.PIDController2DOF": (
        lambda: library.PIDController2DOF(
            dt=0.05, kp=1.0, ki=0.5, kd=0.1, b=0.5, c=0.0, output_max=2.0, name="blk"
        )
    ),
    "core.Power": (lambda: library.Power(exponent=2.0, name="blk")),
    "core.Product": (lambda: library.Product(2, operators="*/", name="blk")),
    "core.ProductOfElements": (lambda: library.ProductOfElements(axis=1, name="blk")),
    "core.Pulse": (lambda: library.Pulse(period=2.0, name="blk")),
    "core.Quantizer": (lambda: library.Quantizer(interval=0.5, name="blk")),
    "core.Ramp": (lambda: library.Ramp(slope=2.0, name="blk")),
    "core.RandomNumber": (
        lambda: library.RandomNumber(dt=0.05, distribution="normal", seed=3, name="blk")
    ),
    "core.RateLimiter": (
        lambda: library.RateLimiter(dt=0.05, upper_limit=1.0, lower_limit=-1.0, name="blk")
    ),
    "core.RateTransition": (
        lambda: library.RateTransition(0.2, 0.05, hold="foh", initial_state=1.0, name="blk")
    ),
    "core.Reciprocal": (lambda: library.Reciprocal(name="blk")),
    "core.RuntimeAssurance": (
        lambda: library.RuntimeAssurance(
            lower=-1.0, upper=2.0, margin=0.1, hysteresis=0.2, name="blk"
        )
    ),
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
    "core.Reshape": (lambda: library.Reshape(shape=(1, -1), name="blk")),
    "core.Slice": (lambda: library.Slice(slice_="[0:1]", name="blk")),
    "core.SquareRoot": (lambda: library.SquareRoot(name="blk")),
    "core.Atan2": (lambda: library.Atan2(name="blk")),
    "core.ComplexConjugate": (lambda: library.ComplexConjugate(name="blk")),
    "core.Hypotenuse": (lambda: library.Hypotenuse(name="blk")),
    "core.Modulus": (lambda: library.Modulus(name="blk")),
    "core.Remainder": (lambda: library.Remainder(name="blk")),
    "core.Sign": (lambda: library.Sign(name="blk")),
    "core.SineCosine": (lambda: library.SineCosine(name="blk")),
    "core.Buffer": (lambda: library.Buffer(4, overlap=1, dt=0.1, name="blk")),
    "core.ComplexToMagnitudeAngle": (lambda: library.ComplexToMagnitudeAngle(name="blk")),
    "core.ComplexToRealImag": (lambda: library.ComplexToRealImag(name="blk")),
    "core.CrossingDetector": (lambda: library.CrossingDetector(offset=0.5, direction="rising", name="blk")),
    "core.DirectLookupTable": (lambda: library.DirectLookupTable(np.arange(6.0).reshape(2, 3), n_indices=2, out_of_range="error", name="blk")),
    "core.IndexAssignment": (lambda: library.IndexAssignment(indices=[0, 2], name="blk")),
    "core.Memory": (lambda: library.Memory(np.array([1.0, 2.0]), name="blk")),
    "core.Merge": (lambda: library.Merge(2, 3.0, name="blk")),
    "core.Selector": (
        lambda: library.Selector(select="column", out_of_range="error", name="blk")
    ),
    "core.MagnitudeAngleToComplex": (lambda: library.MagnitudeAngleToComplex(name="blk")),
    "core.RealImagToComplex": (lambda: library.RealImagToComplex(name="blk")),
    "core.SecondOrderIntegrator": (lambda: library.SecondOrderIntegrator(0.5, 0.1, position_upper=2.0, velocity_lower=-1.0, name="blk")),
    "core.Unbuffer": (lambda: library.Unbuffer(4, dt=0.1, name="blk")),
    "core.Stack": (lambda: library.Stack(2, axis=0, name="blk")),
    "core.StackDemux": (lambda: library.Demux(3, name="blk")),
    "core.StackMux": (lambda: library.Mux(3, name="blk")),
    "core.StateMachine": _state_machine,
    "core.StateSpace": (lambda: library.LTISystem(_A, _B, _C, _D, name="blk")),
    "core.StateSpaceDiscrete": (
        lambda: library.LTISystemDiscrete(
            0.5 * _I2, _B, _C, _D, dt=0.05, initialize_states=np.array([1.0, 2.0]),
            name="blk",
        )
    ),
    "core.ShiftRegister": (
        lambda: library.ShiftRegister(
            3, signal_shape=(2,), initial_value=[1.0, 2.0], dt=0.05,
            enable_reset=True, enable_enable=True, name="blk",
        )
    ),
    "core.MaskedDelayBuffer": (
        lambda: library.MaskedDelayBuffer(
            4, signal_shape=(), initial_value=0.5, dt=0.05,
            enable_reset=True, enable_enable=True, name="blk",
        )
    ),
    "core.VariableTransportDelay": (
        lambda: library.VariableTransportDelay(
            0.05, 0.4, initial_output=1.5, history_length=14, name="blk"
        )
    ),
    "core.Step": (lambda: library.Step(step_time=0.5, name="blk")),
    "core.Stop": (lambda: library.Stop(name="blk")),
    "core.SumOfElements": (lambda: library.SumOfElements(axis=0, name="blk")),
    "core.TransferFunction": (
        lambda: library.TransferFunction(num=[1.0], den=[1.0, 1.0], name="blk")
    ),
    "core.TransferFunctionDiscrete": (
        lambda: library.TransferFunctionDiscrete(dt=0.05, num=[1.0], den=[1.0, -0.5], name="blk")
    ),
    "core.TransportDelay": (
        lambda: library.TransportDelay(
            0.05, delay_seconds=0.2, initial_output=1.5, history_length=12, name="blk"
        )
    ),
    "core.TriggeredSubsystem": (
        lambda: library.TriggeredSubsystem(
            _stateless_submodel(), n_inputs=1, edge="falling", sample_period=0.1,
            initial_value=-1.0, name="blk",
        )
    ),
    "core.DiscreteGust": (
        lambda: library.DiscreteGust(amplitude=3.0, length=40.0, airspeed=20.0, start_time=0.5, name="blk")
    ),
    "core.DrydenTurbulence": (
        lambda: library.DrydenTurbulence(0.05, 30.0, 1.5, 1.2, 0.9, length_u=300.0, seed=7, name="blk")
    ),
    "core.VonKarmanTurbulence": (
        lambda: library.VonKarmanTurbulence(0.05, 30.0, 1.5, 1.2, 0.9, length_u=300.0, seed=7, name="blk")
    ),
    "core.StandardAtmosphere": (
        lambda: library.StandardAtmosphere(delta_temperature=12.0, name="blk")
    ),
    "core.WindShear": (
        lambda: library.WindShear(
            7.5, reference_height=6.096, from_direction=2.5, law="log",
            roughness_length=0.05, name="blk",
        )
    ),
    "core.Fault": (
        lambda: library.Fault("offset", value=0.5, t_start=1.0, duration=2.0, name="blk")
    ),
    "core.Sensor": (
        lambda: library.Sensor(0.05, noise_density=0.01, bias_instability=0.002, quantization_step=0.001, latency=0.1, dropout_probability=0.05, seed=3, name="blk")
    ),
    "core.Trigonometric": (lambda: library.Trigonometric(function="sin", name="blk")),
    "core.TruthTable": (
        lambda: library.TruthTable(
            rows=[((True, "X"), 1.0), ((False, True), 2.0)],
            n_inputs=2, default_output=0.0, input_names=("a", "b"), name="blk",
        )
    ),
    "core.UnitDelay": (lambda: library.UnitDelay(dt=0.05, initial_state=0.0, name="blk")),
    "core.UnscentedKalmanFilter": (
        lambda: _pendulum_filter(library.UnscentedKalmanFilter, alpha=0.5, beta=2.0)
    ),
    "core.WhiteNoise": (
        lambda: library.WhiteNoise(correlation_time=0.05, seed=3, name="blk")
    ),
    "core.ZeroCrossingTriggeredSubsystem": (
        lambda: ZeroCrossingTriggeredSubsystem(
            _stateless_submodel(), n_inputs=1, edge="either", name="blk"
        )
    ),
    "core.ZeroOrderHold": (lambda: library.ZeroOrderHold(dt=0.05, name="blk")),
    "quanser.QubeServoModel": (lambda: library.QubeServoModel(name="blk")),
})
# ROS 2 is not installed here, and the blocks only touch `rclpy` when a node is
# made. A stand-in `rclpy` and a message package in the shape ROS 2 generates
# (`<package>.msg._<name>.<Type>`, re-exported from `<package>.msg`) let the
# exporter and the loader run against the real block classes.


class _Pose:
    pass


_Pose.__module__ = "fake_ros_msgs.msg._pose"
_Pose.__name__ = "Pose"


@pytest.fixture(scope="module", autouse=True)
def _fake_ros2():
    from jaxonomy.library import ros2

    package = types.ModuleType("fake_ros_msgs")
    messages = types.ModuleType("fake_ros_msgs.msg")
    messages.Pose = _Pose
    package.msg = messages
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "fake_ros_msgs", package)
        patch.setitem(sys.modules, "fake_ros_msgs.msg", messages)
        patch.setattr(ros2, "rclpy", mock.MagicMock())
        patch.setattr(block_interface, "try_import", lambda name: object())
        yield


def _ros2_publisher(tmp_path):
    return _wire(
        library.Ros2Publisher(
            dt=0.05,
            topic="/cmd_vel",
            msg_type=_Pose,
            # numpy type names, the form a document holds
            fields={"linear.x": "float64", "angular.z": "float64", "count": "int64"},
            name="blk",
        ),
        "core.Ros2Publisher",
    )


def _ros2_subscriber(tmp_path):
    return _wire(
        library.Ros2Subscriber(
            dt=0.05,
            topic="/pose",
            msg_type=_Pose,
            fields={"x": "float64", "theta": "float64", "moving": "bool"},
            read_before_start=False,
            name="blk",
        ),
        "core.Ros2Subscriber",
    )


def _pytorch(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "linear.pt"
    torch.jit.script(torch.nn.Linear(2, 1)).save(str(path))
    return _wire(library.PyTorch(file_name=str(path), name="torch"), "core.PyTorch")


def _tensorflow(tmp_path):
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input(shape=(2,))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(1)(inputs))
    model.export(str(tmp_path / "saved_model"))
    archive = shutil.make_archive(
        str(tmp_path / "saved_model"), "zip", str(tmp_path / "saved_model")
    )
    return _wire(library.TensorFlow(file_name=archive, name="tf"), "core.TensorFlow")


def _video_sink(tmp_path):
    pytest.importorskip("cv2")
    # The loader puts a sink's file under artifacts/; build it the way a load does.
    return _wire(
        library.VideoSink(dt=0.1, file_name="artifacts/out", name="sink"),
        "core.VideoSink",
    )


def _video_source(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (8, 8)
    )
    for _ in range(3):
        writer.write(np.zeros((8, 8, 3), dtype=np.uint8))
    writer.release()
    return _wire(library.VideoSource(file_name=str(path), name="src"), "core.VideoSource")


def _sindy(tmp_path):
    # The model it holds, as a document does: literal coefficients and the
    # feature names pysindy writes (a fit from a CSV is test_sindy's).
    return _wire(
        library.Sindy(
            coefficients=[[0.0, 1.0, 0.0], [-9.8, 0.0, 1.0]],
            feature_names=["x1", "sin(1 x0)", "u0"],
            base_feature_names=["x0", "x1", "u0"],
            initial_state=[0.5, 0.0],
            name="sindy",
        ),
        "core.SINDy",
    )


FACTORIES.update({
    "core.DataSource": _data_source,
    "core.Inport": _ioports,
    "core.LinearDiscreteTimeMPC": _mpc,
    "core.MuJoCo": _mujoco,
    "core.ONNX": _onnx,
    "core.Outport": _ioports,
    "core.PythonScript": _python_script,
    "core.Ros2Publisher": _ros2_publisher,
    "core.Ros2Subscriber": _ros2_subscriber,
    "core.PyTorch": _pytorch,
    "core.SINDy": _sindy,
    "core.TensorFlow": _tensorflow,
    "core.VideoSink": _video_sink,
    "core.VideoSource": _video_source,
})
FACTORIES.update(_ACAUSAL_FACTORIES)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_KINDS = sorted(block_interface._fcn_map)
_RESULTS: dict[str, bool] = {}
_UNVERIFIED: dict[str, str] = {}


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _block_at(diagram, path: str):
    if path == _NETWORK:
        return _acausal_system(diagram)
    node = diagram
    for part in path.split("."):
        node = node[part]
    return node


def _compared(diagram, expected: dict[str, str]) -> dict:
    """The blocks whose class and parameter values the reload must keep: the
    named blocks, or the one compiled system behind a set of component nodes."""
    if all(kind.startswith("acausal.") for kind in expected.values()):
        return {_NETWORK: _acausal_system(diagram)}
    return {path: _block_at(diagram, path) for path in expected}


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
    """The block's parameters; for a filter built on a plant sub-diagram or
    a rate transition, the literal arguments it was built from (its
    parameters are the functions derived from them, or the block it chose)."""
    params = getattr(block, "plant_arguments", None)
    if params is None:
        params = getattr(block, "rate_transition_arguments", None)
    if params is None:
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
    try:
        diagram, expected = FACTORIES[kind](tmp_path)
    except pytest.skip.Exception as skipped:
        _UNVERIFIED[kind] = str(skipped)
        raise
    assert kind in expected.values()
    originals = _compared(diagram, expected)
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
    """Runs last: reports which share of registered kinds round-trips.

    A kind whose factory needs a package that is not installed is counted as
    unverified, not as passed: the share of an environment that lacks an
    optional extra is lower than the share of one that has it, and says so.
    """
    total = len(_KINDS)
    excused = len(CANNOT_ROUND_TRIP)
    unverified = len(_UNVERIFIED)
    passed = sum(_RESULTS.values())
    failed = sorted(k for k, ok in _RESULTS.items() if not ok)
    seen = len(_RESULTS) + excused + unverified
    if os.environ.get("PYTEST_XDIST_WORKER") and seen < total:
        assert not failed, f"kinds that failed to round-trip: {failed}"
        pytest.skip("the share is counted in one process; this pytest-xdist "
                    f"worker saw {seen} of {total} kinds")
    share = passed / total
    print(
        f"\nround-trip share: {passed}/{total} registered kinds "
        f"({100 * share:.0f}%), {excused} excused, {unverified} unverified "
        f"(package not installed), {len(failed)} failed"
    )
    assert not failed, f"kinds that failed to round-trip: {failed}"
    assert passed + excused + unverified == total
