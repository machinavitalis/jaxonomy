# SPDX-License-Identifier: MIT

"""An acausal model reduces to the same equations in every process.

The same input gives the same output, whatever the process: where the
reduction iterates over a set or picks among equal candidates (which of two
parallel capacitors' voltages becomes the state, which equation defines a
derivative), it orders them by something stable. A set of SymPy symbols
iterates in their names' hash order, which ``PYTHONHASHSEED`` changes, and a
set of objects hashed by identity in their addresses' order, which changes
from one process to the next under any seed.

Each child process builds the models below, runs the compiler's diagram
processing and index reduction, and hashes the reduced system: each equation
in its order, the alias map (what each alias is replaced by), the zero
crossings, and the semi-explicit form's variables, equations, knowns and
initial conditions, all written with ``sympy.srepr``. The models are those
whose reduced form depended on the hash seed (parallel capacitors, both
T-junctions, the planetary gear, the wheel and both gears), and two that
never did, as controls.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

# Seeds 0 to 7, and 0 again: two processes under one seed differ where a set
# is ordered by addresses.
_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 0)

_CHILD = r'''
import hashlib, json, sys
import sympy as sp
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal import fluid as fld
from jaxonomy.acausal import fluid_media as fm
from jaxonomy.acausal import rotational as rot
from jaxonomy.acausal import translational as trans


def parallel_caps():
    ev, ad = EqnEnv(), AcausalDiagram()
    v1 = elec.VoltageSource(ev, name="v1", v=1.0)
    r1 = elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True)
    c2 = elec.Capacitor(ev, name="c2", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True)
    ref1, sens_v, sens_i = elec.Ground(ev, name="ref1"), elec.VoltageSensor(ev, name="sensV"), elec.CurrentSensor(ev, name="sensI")
    for a, pa, b, pb in [(v1, "p", r1, "n"), (r1, "p", sens_i, "n"), (sens_i, "p", c1, "p"), (c1, "n", v1, "n"),
                         (v1, "n", ref1, "p"), (c1, "p", sens_v, "p"), (c1, "n", sens_v, "n"), (c1, "p", c2, "p"),
                         (c1, "n", c2, "n")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def parallel_caps_and_resistors():
    ev, ad = EqnEnv(), AcausalDiagram()
    v1 = elec.VoltageSource(ev, name="v1", v=1.0)
    r1, r2 = elec.Resistor(ev, name="r1", R=2.0), elec.Resistor(ev, name="r2", R=2.0)
    c1 = elec.Capacitor(ev, name="c1", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True)
    c2 = elec.Capacitor(ev, name="c2", C=0.5, initial_voltage=0.0, initial_voltage_fixed=True)
    ref1, sens_v, sens_i = elec.Ground(ev, name="ref1"), elec.VoltageSensor(ev, name="sensV"), elec.CurrentSensor(ev, name="sensI")
    for a, pa, b, pb in [(v1, "p", r1, "n"), (r1, "p", sens_i, "n"), (sens_i, "p", c1, "p"), (c1, "n", v1, "n"),
                         (v1, "n", ref1, "p"), (c1, "p", sens_v, "p"), (c1, "n", sens_v, "n"), (r1, "p", r2, "p"),
                         (r1, "n", r2, "n"), (c1, "p", c2, "p"), (c1, "n", c2, "n")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def agreeing_fixed_capacitors():
    ev, ad = EqnEnv(), AcausalDiagram()
    r1 = elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=1.0, initial_voltage_fixed=True)
    c2 = elec.Capacitor(ev, name="c2", C=1.0, initial_voltage=1.0, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    for a, pa, b, pb in [(c1, "p", c2, "p"), (c1, "p", r1, "p"), (r1, "n", ref, "p"), (c1, "n", ref, "p"),
                         (c2, "n", ref, "p")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def _t_junction(splitting):
    p_ic = 101325.0
    ev = EqnEnv()
    fp = fld.FluidProperties(ev, fluid=fm.IdealGasAir(ev))
    ad = AcausalDiagram()
    if splitting:
        cv1 = fld.ClosedVolume(ev, name="cv1", enable_enthalpy_sensor=True)
        cv2 = fld.ClosedVolume(ev, name="cv2", enable_enthalpy_sensor=True)
        pipe1 = fld.SimplePipe(ev, name="pipe1", R=20000.0, enable_sensors=True)
        pipe2 = fld.SimplePipe(ev, name="pipe2", R=10000.0, enable_sensors=True)
        pipe0 = fld.SimplePipe(ev, name="pipeAmb")
        source = fld.Boundary_pT(ev, name="amb", p_ambient=p_ic + 100)
    else:
        source = fld.ClosedVolume(ev, name="cv0", pressure_ic=p_ic, enable_enthalpy_sensor=True)
        cv1 = fld.ClosedVolume(ev, name="cv1", pressure_ic=p_ic + 300, enable_enthalpy_sensor=True)
        cv2 = fld.ClosedVolume(ev, name="cv2", pressure_ic=p_ic + 100, enable_enthalpy_sensor=True)
        pipe0 = fld.SimplePipe(ev, name="pipe0", R=50000.0, enable_sensors=True)
        pipe1 = fld.SimplePipe(ev, name="pipe1", R=10000.0, enable_sensors=True)
        pipe2 = fld.SimplePipe(ev, name="pipe2", R=10000.0, enable_sensors=True)
    for a, pa, b, pb in [(cv1, "port", pipe1, "port_a"), (cv2, "port", pipe2, "port_a"), (source, "port", pipe0, "port_a"),
                         (pipe0, "port_b", pipe1, "port_b"), (pipe0, "port_b", pipe2, "port_b"), (fp, "prop", source, "port")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def t_junction_merging():
    return _t_junction(splitting=False)


def t_junction_splitting():
    return _t_junction(splitting=True)


def _inertia(ev, name, velocity_fixed=True):
    kw = dict(initial_velocity=0.0, initial_velocity_fixed=True) if velocity_fixed else {}
    return rot.Inertia(ev, name=name, initial_angle=0.0, initial_angle_fixed=True, **kw)


def ideal_gear():
    ev, ad = EqnEnv(), AcausalDiagram()
    trq = rot.TorqueSource(ev, name="trq", tau=1, enable_flange_b=False)
    i1, i2 = _inertia(ev, "inertia1"), _inertia(ev, "inertia2", velocity_fixed=False)
    gr = rot.Gear(ev, r=2.0)
    s1 = rot.MotionSensor(ev, name="rspd1", enable_flange_b=False)
    s2 = rot.MotionSensor(ev, name="rspd2", enable_flange_b=False)
    for a, pa, b, pb in [(trq, "flange_a", i1, "flange"), (i1, "flange", gr, "flange_a"), (i1, "flange", s1, "flange_a"),
                         (gr, "flange_b", i2, "flange"), (i2, "flange", s2, "flange_a")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def gear_with_efficiency():
    ev, ad = EqnEnv(), AcausalDiagram()
    trq = rot.TorqueSource(ev, name="trq", tau=1, enable_flange_b=False)
    i1, i2 = _inertia(ev, "inertia1"), _inertia(ev, "inertia2", velocity_fixed=False)
    gr = rot.Gear(ev, r=1.0, spd_pts=[-1e6, 1e6], trq_pts=[-1e6, 1e6], eff=[[0.98, 0.98], [0.98, 0.98]])
    s1 = rot.MotionSensor(ev, name="rspd1", enable_flange_b=False)
    s2 = rot.MotionSensor(ev, name="rspd2", enable_flange_b=False)
    t1, t2 = rot.TorqueSensor(ev, "rtrq1"), rot.TorqueSensor(ev, "rtrq2")
    for a, pa, b, pb in [(trq, "flange_a", i1, "flange"), (i1, "flange", t1, "flange_a"), (t1, "flange_b", gr, "flange_a"),
                         (i1, "flange", s1, "flange_a"), (gr, "flange_b", t2, "flange_a"), (t2, "flange_b", i2, "flange"),
                         (i2, "flange", s2, "flange_a")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {"scale": True}


def ideal_planetary():
    ev, ad = EqnEnv(), AcausalDiagram()
    trq = rot.TorqueSource(ev, name="trq", tau=1, enable_flange_b=False)
    i1, i2, i3 = _inertia(ev, "inertia1"), _inertia(ev, "inertia2"), _inertia(ev, "inertia3", velocity_fixed=False)
    pl = rot.IdealPlanetary(ev, r=2.0)
    s1, s2, s3 = (rot.MotionSensor(ev, name=f"rspd{k}", enable_flange_b=False) for k in (1, 2, 3))
    for a, pa, b, pb in [(trq, "flange_a", i1, "flange"), (i1, "flange", pl, "carrier"), (i1, "flange", s1, "flange_a"),
                         (pl, "sun", i2, "flange"), (i2, "flange", s2, "flange_a"), (pl, "ring", i3, "flange"),
                         (i3, "flange", s3, "flange_a")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def ideal_wheel():
    ev, ad = EqnEnv(), AcausalDiagram()
    trq = rot.TorqueSource(ev, name="trq", tau=1, enable_flange_b=False)
    inertia = _inertia(ev, "inertia", velocity_fixed=False)
    whl = rot.IdealWheel(ev, name="whl")
    mass = trans.Mass(ev, name="mass", initial_position=0.0, initial_position_fixed=True, initial_velocity=0.0,
                      initial_velocity_fixed=True)
    td, ref = trans.Damper(ev, name="td"), trans.FixedPosition(ev, name="transRef")
    rspd = rot.MotionSensor(ev, name="rspd", enable_flange_b=False)
    tspd = trans.MotionSensor(ev, name="tspd", enable_flange_b=False)
    for a, pa, b, pb in [(trq, "flange_a", inertia, "flange"), (trq, "flange_a", whl, "shaft"), (whl, "flange", mass, "flange"),
                         (mass, "flange", td, "flange_a"), (td, "flange_b", ref, "flange"), (trq, "flange_a", rspd, "flange_a"),
                         (mass, "flange", tspd, "flange_a")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def rc_series():  # a control: never depended on the seed
    ev, ad = EqnEnv(), AcausalDiagram()
    v1, r1 = elec.VoltageSource(ev, name="v1", v=1.0), elec.Resistor(ev, name="r1", R=1.0)
    c1 = elec.Capacitor(ev, name="c1", C=1.0, initial_voltage=0.0, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    for a, pa, b, pb in [(v1, "p", r1, "p"), (r1, "n", c1, "p"), (c1, "n", v1, "n"), (v1, "n", ref, "p")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def mass_spring_damper():  # a control: never depended on the seed
    ev, ad = EqnEnv(), AcausalDiagram()
    m = trans.Mass(ev, name="m", M=1.0, initial_position=1.0, initial_position_fixed=True, initial_velocity=0.0,
                   initial_velocity_fixed=True)
    k, d, wall = trans.Spring(ev, name="k", K=1.0), trans.Damper(ev, name="d", D=0.3), trans.FixedPosition(ev, name="wall")
    for a, pa, b, pb in [(m, "flange", k, "flange_a"), (k, "flange_b", wall, "flange"), (m, "flange", d, "flange_a"),
                         (d, "flange_b", wall, "flange")]:
        ad.connect(a, pa, b, pb)
    return ev, ad, {}


def _s(x):
    try:
        return sp.srepr(x)
    except Exception:
        return repr(x)


def digest(compiler):
    dp, sed = compiler.dp, compiler.sed
    parts = [f"eq {k} {eq.kind} {_s(eq.e)}" for k, eq in dp.eqs.items()]
    parts += sorted(f"alias {_s(a)} {_s(b)}" for a, b in dp.alias_map.items())
    parts += [f"zc {k} {_s(z)}" for k, z in getattr(dp, "zcs", {}).items()]
    for name in ("x", "x_dot", "y", "f", "g", "X"):
        parts.append(f"{name} " + "|".join(_s(v) for v in getattr(sed, name, []) or []))
    for name in ("knowns", "ics", "ics_weak", "dae_X_to_X_mapping"):
        d = getattr(sed, name, None) or {}
        items = d.items() if hasattr(d, "items") else enumerate(d)
        parts.append(f"{name} " + "|".join(f"{_s(k)}={_s(v)}" for k, v in items))
    parts.append("sed_eqs " + "|".join(_s(e) for e in (getattr(sed, "eqs", None) or [])))
    return hashlib.blake2b("\n".join(parts).encode(), digest_size=16).hexdigest()


out = {}
for name in sys.argv[1:]:
    ev, ad, kw = globals()[name]()
    compiler = AcausalCompiler(ev, ad, **kw)
    compiler.diagram_processing()
    compiler.index_reduction()
    out[name] = digest(compiler)
print(json.dumps(out))
'''

_MODELS = (
    "parallel_caps",
    "parallel_caps_and_resistors",
    "agreeing_fixed_capacitors",
    "t_junction_merging",
    "t_junction_splitting",
    "ideal_gear",
    "gear_with_efficiency",
    "ideal_planetary",
    "ideal_wheel",
    "rc_series",
    "mass_spring_damper",
)


def _reduced_forms(hash_seed):
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONWARNINGS"] = "ignore"
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, *_MODELS],
        capture_output=True, text=True, timeout=170, env=env, cwd=str(_REPO),
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.timeout(400)
def test_each_model_reduces_to_one_form_whatever_the_process():
    with ThreadPoolExecutor(max_workers=len(_SEEDS)) as pool:
        runs = list(pool.map(_reduced_forms, _SEEDS))
    forms = {name: {run[name] for run in runs} for name in _MODELS}
    varying = {name: len(seen) for name, seen in forms.items() if len(seen) > 1}
    assert not varying, f"reduced forms per model over {len(_SEEDS)} processes (hash seeds {_SEEDS}): {varying}"
