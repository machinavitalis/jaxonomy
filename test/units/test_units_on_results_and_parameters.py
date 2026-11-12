# SPDX-License-Identifier: MIT

"""Units declared on parameters and ports reach every signal they determine,
the recorded signals of a simulation, and a table of the model's parameters.
A signal whose unit nothing determines stays undeclared."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem, Parameter
from jaxonomy.framework import unit_propagation
from jaxonomy.framework.parameter import parameter_units
from jaxonomy.framework.unit_propagation import propagate_diagram_units
from jaxonomy.framework.units import (
    UnitMismatchError,
    kilogram,
    meter,
    newton,
    parse_unit,
    second,
)

pytestmark = pytest.mark.minimal

MPS = meter / second
MPS2 = meter / second**2
PER_SECOND = parse_unit("1/s")


def _decay_loop(x0):
    """x' = -x: an Integrator fed back through a Gain."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(x0, name="x"))
    g = b.add(lib.Gain(-1.0, name="g"))
    b.connect(x.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], x.input_ports[0])
    return b.build(), x, g


def _mass_spring_damper(*, mass, k, c, x0, force=False):
    """m x'' = F - k x - c x', built from Integrators, Gains and an Adder."""
    b = jaxonomy.DiagramBuilder()
    blk = {
        "x": b.add(lib.Integrator(x0, name="x")),
        "v": b.add(lib.Integrator(0.0, name="v")),
        "spring": b.add(lib.Gain(k, name="spring")),
        "damper": b.add(lib.Gain(c, name="damper")),
        "net": b.add(lib.Adder(3 if force else 2, operators="+--" if force else "--", name="net")),
        "accel": b.add(lib.Gain(1.0 / mass, name="accel")),
    }
    b.connect(blk["x"].output_ports[0], blk["spring"].input_ports[0])
    b.connect(blk["v"].output_ports[0], blk["damper"].input_ports[0])
    b.connect(blk["v"].output_ports[0], blk["x"].input_ports[0])
    first = 0
    if force:
        blk["F"] = b.add(lib.Constant(1.0, units=newton, name="F"))
        b.connect(blk["F"].output_ports[0], blk["net"].input_ports[0])
        first = 1
    b.connect(blk["spring"].output_ports[0], blk["net"].input_ports[first])
    b.connect(blk["damper"].output_ports[0], blk["net"].input_ports[first + 1])
    b.connect(blk["net"].output_ports[0], blk["accel"].input_ports[0])
    b.connect(blk["accel"].output_ports[0], blk["v"].input_ports[0])
    return b, blk


def _declared_msd_parameters():
    return dict(
        mass=Parameter(2.0, units=kilogram),
        k=Parameter(8.0, units="N/m"),
        c=Parameter(0.4, units="N*s/m"),
        x0=Parameter(0.1, units=meter),
    )


class _Sensor(LeafSystem):
    """Emits a reading whose output port declares metres."""

    def __init__(self, name=None):
        super().__init__(name=name)
        self.declare_output_port(
            lambda t, s, *u, **p: np.array(0.25),
            name="reading",
            units=meter,
            requires_inputs=False,
        )


def test_initial_state_unit_reaches_integrator_gain_and_results():
    d, x, g = _decay_loop(Parameter(1.0, units=meter))
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 1.0),
        recorded_signals={"x": x.output_ports[0], "xdot": g.output_ports[0]},
    )
    assert x.output_ports[0].units == meter
    # The loop fixes what the undeclared gain does: m -> m/s, so g is in 1/s.
    assert g.output_ports[0].units == MPS
    assert res.units == {"x": meter, "xdot": MPS}
    np.testing.assert_allclose(float(res.outputs["x"][-1]), np.exp(-1.0), rtol=1e-5)


def test_signal_nothing_determines_stays_undeclared():
    d, x, g = _decay_loop(1.0)
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"x": x.output_ports[0]}
    )
    assert x.output_ports[0].units is None
    assert g.output_ports[0].units is None
    assert res.units == {"x": None}


def test_mass_spring_damper_declared_parameters_give_every_signal_a_unit():
    b, blk = _mass_spring_damper(**_declared_msd_parameters())
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 1.0),
        recorded_signals={
            "position": blk["x"].output_ports[0],
            "velocity": blk["v"].output_ports[0],
            "spring_force": blk["spring"].output_ports[0],
            "damping_force": blk["damper"].output_ports[0],
            "net_force": blk["net"].output_ports[0],
            "acceleration": blk["accel"].output_ports[0],
        },
    )
    assert res.units == {
        "position": meter,
        "velocity": MPS,
        "spring_force": newton,
        "damping_force": newton,
        "net_force": newton,
        "acceleration": MPS2,
    }


def test_force_source_through_plain_gains_in_a_loop_raises_no_false_mismatch():
    # Taking every undeclared gain as a pure number made this raise
    # "N against kg*m/s": inside the loop each gain is free instead.
    b, blk = _mass_spring_damper(mass=2.0, k=8.0, c=0.4, x0=0.0, force=True)
    d = b.build()
    propagate_diagram_units(d)
    for name in ("net", "spring", "damper"):
        assert blk[name].output_ports[0].units == newton, name
    # Nothing declares what the mass, spring and damper gains are in, so
    # position, velocity and acceleration are not determined.
    for name in ("x", "v", "accel"):
        assert blk[name].output_ports[0].units is None, name


def test_sensor_unit_flows_through_plain_gains():
    b = jaxonomy.DiagramBuilder()
    sensor = b.add(_Sensor(name="sensor"))
    g1 = b.add(lib.Gain(2.0, name="g1"))
    g2 = b.add(lib.Gain(0.5, name="g2"))
    c = b.add(lib.Constant(3.0, units=meter, name="c"))
    g3 = b.add(lib.Gain(4.0, name="g3"))
    b.connect(sensor.output_ports[0], g1.input_ports[0])
    b.connect(g1.output_ports[0], g2.input_ports[0])
    b.connect(c.output_ports[0], g3.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 0.1),
        recorded_signals={"scaled": g2.output_ports[0], "c_scaled": g3.output_ports[0]},
    )
    assert res.units == {"scaled": meter, "c_scaled": meter}


def _mismatch_through_plain_gains():
    b = jaxonomy.DiagramBuilder()
    sensor = b.add(_Sensor(name="sensor"))
    g1 = b.add(lib.Gain(2.0, name="g1"))
    g2 = b.add(lib.Gain(0.5, name="g2"))
    f = b.add(lib.Constant(1.0, units=newton, name="F"))
    total = b.add(lib.Adder(2, name="sum"))
    b.connect(sensor.output_ports[0], g1.input_ports[0])
    b.connect(g1.output_ports[0], g2.input_ports[0])
    b.connect(g2.output_ports[0], total.input_ports[0])
    b.connect(f.output_ports[0], total.input_ports[1])
    return b.build(), sensor, total


def test_mismatch_through_plain_gains_names_both_ports():
    d, _, total = _mismatch_through_plain_gains()
    with pytest.raises(UnitMismatchError) as e:
        propagate_diagram_units(d)
    msg = str(e.value)
    assert "sum.in_0" in msg and "sum.in_1" in msg
    assert "g2.out_0" in msg and "F.out_0" in msg
    assert "declared at sensor.reading" in msg
    assert e.value.system_id == total.system_id


def test_mismatch_warns_at_simulate_and_keeps_declared_units():
    d, sensor, total = _mismatch_through_plain_gains()
    with pytest.warns(UserWarning, match="Unit mismatch at Adder 'sum'"):
        res = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, 0.1),
            recorded_signals={"reading": sensor.output_ports[0], "sum": total.output_ports[0]},
        )
    assert res.units == {"reading": meter, "sum": None}


def test_newton_and_kilogram_metre_per_second_squared_are_one_unit():
    b = jaxonomy.DiagramBuilder()
    m = b.add(lib.Constant(2.0, units=kilogram, name="m"))
    a = b.add(lib.Constant(3.0, units=MPS2, name="a"))
    ma = b.add(lib.Product(2, name="ma"))
    f = b.add(lib.Constant(1.0, units=newton, name="F"))
    w = b.add(lib.Constant(1.0, units=parse_unit("kg*m/s^2"), name="W"))
    total = b.add(lib.Adder(3, name="sum"))
    b.connect(m.output_ports[0], ma.input_ports[0])
    b.connect(a.output_ports[0], ma.input_ports[1])
    b.connect(ma.output_ports[0], total.input_ports[0])
    b.connect(f.output_ports[0], total.input_ports[1])
    b.connect(w.output_ports[0], total.input_ports[2])
    d = b.build()
    propagate_diagram_units(d)
    assert ma.output_ports[0].units == newton
    assert total.output_ports[0].units == newton


def test_product_divides_by_inputs_marked_divide():
    b = jaxonomy.DiagramBuilder()
    dist = b.add(lib.Constant(6.0, units=meter, name="dist"))
    dur = b.add(lib.Constant(2.0, units=second, name="dur"))
    speed = b.add(lib.Product(2, operators="*/", name="speed"))
    b.connect(dist.output_ports[0], speed.input_ports[0])
    b.connect(dur.output_ports[0], speed.input_ports[1])
    d = b.build()
    propagate_diagram_units(d)
    assert speed.output_ports[0].units == MPS


def test_declared_gain_parameter_unit_is_used():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Constant(0.1, units=meter, name="x"))
    spring = b.add(lib.Gain(Parameter(8.0, units="N/m"), name="spring"))
    b.connect(x.output_ports[0], spring.input_ports[0])
    d = b.build()
    propagate_diagram_units(d)
    assert spring.output_ports[0].units == newton


def test_parameter_units_follow_expressions_of_declared_parameters():
    mass = Parameter(2.0, units=kilogram)
    x0 = Parameter(1.0, units=meter)
    assert Parameter(1.0, units="m").units == meter
    assert parameter_units(1.0 / mass) == kilogram**-1
    assert parameter_units(x0 + 0.5) == meter
    assert parameter_units(-x0) == meter
    assert parameter_units(x0**2) == meter**2
    assert parameter_units(Parameter(2.0) * 3.0) is None


def test_parameter_table_lists_value_units_and_owner():
    b, blk = _mass_spring_damper(**_declared_msd_parameters())
    inner = b.build(name="plant")
    outer = jaxonomy.DiagramBuilder()
    outer.add(inner)
    d = outer.build()
    rows = {row.path: row for row in d.parameter_table()}

    k = rows["plant.spring.gain"]
    assert (k.owner, k.name, float(k.value)) == ("plant.spring", "gain", 8.0)
    assert k.units == parse_unit("N/m") and not k.units_inferred and not k.static
    assert rows["plant.x.initial_state"].units == meter
    # The expression 1/m carries the mass's unit.
    assert rows["plant.accel.gain"].units == kilogram**-1
    # Undeclared, but the diagram determines it.
    v0 = rows["plant.v.initial_state"]
    assert v0.units == MPS and v0.units_inferred
    assert rows["plant.net.operators"].static
    assert rows["plant.net.operators"].value == "--"


def test_parameter_table_reports_gain_unit_a_loop_fixes():
    d, _, _ = _decay_loop(Parameter(1.0, units=meter))
    rows = {row.path: row for row in d.parameter_table()}
    assert rows["g.gain"].units == PER_SECOND and rows["g.gain"].units_inferred
    undeclared, _, _ = _decay_loop(1.0)
    rows = {row.path: row for row in undeclared.parameter_table()}
    assert rows["g.gain"].units is None
    assert rows["x.initial_state"].units is None


def test_with_parameters_keeps_parameter_units():
    d, _, _ = _decay_loop(Parameter(1.0, units=meter))
    d2 = d.with_parameters({"x.initial_state": 2.0})
    row = {row.path: row for row in d2.parameter_table()}["x.initial_state"]
    assert float(row.value) == 2.0
    assert row.units == meter and not row.units_inferred


def test_recorded_subsystem_port_carries_its_unit():
    inner = jaxonomy.DiagramBuilder()
    x = inner.add(lib.Integrator(Parameter(0.0, units=meter), name="x"))
    inner.export_input(x.input_ports[0], "xdot")
    inner.export_output(x.output_ports[0], "x")
    sub = inner.build(name="sub")
    b = jaxonomy.DiagramBuilder()
    s = b.add(sub)
    v = b.add(lib.Constant(1.0, name="v"))
    b.connect(v.output_ports[0], s.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 0.5),
        recorded_signals={"x": s.output_ports[0], "v": v.output_ports[0]},
    )
    assert res.units == {"x": meter, "v": MPS}


def test_fast_restart_results_carry_units():
    from jaxonomy.simulation.fast_restart import FastRestartSimulator

    d, x, g = _decay_loop(Parameter(1.0, units=meter))
    d.create_context()
    sim = FastRestartSimulator(
        d, (0.0, 0.2), recorded_signals={"x": x.output_ports[0], "xdot": g.output_ports[0]}
    )
    assert sim.run(parameters={"g.gain": -2.0}).units == {"x": meter, "xdot": MPS}


def test_simulate_propagates_units_once_per_diagram(monkeypatch):
    d, x, _ = _decay_loop(Parameter(1.0, units=meter))
    calls = []
    solve = unit_propagation._solve_units
    monkeypatch.setattr(
        unit_propagation, "_solve_units", lambda *a, **k: calls.append(1) or solve(*a, **k)
    )
    for _ in range(3):
        res = jaxonomy.simulate(
            d, d.create_context(), (0.0, 0.2), recorded_signals={"x": x.output_ports[0]}
        )
        assert res.units == {"x": meter}
    assert len(calls) == 1
