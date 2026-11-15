# SPDX-License-Identifier: MIT

"""An algebraic loop's error ranks its fixes, and the loop can be solved
implicitly, matching the restructured model.

The model is a mass-spring-damper with an added-mass drag ``ma * a`` taken
from the acceleration the model computes, so ``net_force -> inv_mass ->
added_mass_drag -> net_force`` is a loop of direct feedthrough. Solved by
hand, it is the oscillator of mass ``m + ma``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import AlgebraicLoopError, ImplicitLoopSolve

pytestmark = pytest.mark.minimal

M, C, K, X0, MA = 1.0, 0.4, 4.0, 1.0, 0.5
DELAY = 0.05
ON_THE_LOOP = {"net_force", "inv_mass", "added_mass_drag"}
TIGHT = jaxonomy.SimulatorOptions(rtol=1e-10, atol=1e-12)


def build(fix=None, implicit_loops=None):
    b = jaxonomy.DiagramBuilder()
    drag_terms = fix in (None, "delay")
    f = b.add(lib.Constant(0.0, name="force"))
    net = b.add(lib.Adder(4 if drag_terms else 3, operators="+---" if drag_terms else "+--", name="net_force"))
    inv_m = b.add(lib.Gain(1.0 / (M if drag_terms else M + MA), name="inv_mass"))
    v, x = b.add(lib.Integrator(0.0, name="v")), b.add(lib.Integrator(X0, name="x"))
    damp, spring = b.add(lib.Gain(C, name="damper")), b.add(lib.Gain(K, name="spring"))
    for src, dst, k in ((f, net, 0), (damp, net, 1), (spring, net, 2), (net, inv_m, 0), (inv_m, v, 0),
                        (v, x, 0), (v, damp, 0), (x, spring, 0)):
        b.connect(src.output_ports[0], dst.input_ports[k])
    if drag_terms:
        drag = b.add(lib.Gain(MA, name="added_mass_drag"))
        accel = inv_m.output_ports[0]
        if fix == "delay":
            late = b.add(lib.UnitDelay(DELAY, initial_state=0.0, name="accel_delay"))
            b.connect(accel, late.input_ports[0])
            accel = late.output_ports[0]
        b.connect(accel, drag.input_ports[0])
        b.connect(drag.output_ports[0], net.input_ports[3])
    return b.build(name="msd", implicit_loops=implicit_loops), x


def run(diagram, x, t_end=10.0):
    """``x`` on a 10 ms grid, read from the solver's continuous extension."""
    from jaxonomy.simulation import ResultsMode, ResultsOptions

    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, t_end), options=TIGHT,
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01),
        recorded_signals={"x": x.output_ports[0]},
    )
    return np.asarray(res.time), np.asarray(res.outputs["x"])


def closed_form(t, m):
    wn, zeta = np.sqrt(K / m), C / (2.0 * np.sqrt(K * m))
    wd = wn * np.sqrt(1.0 - zeta**2)
    return X0 * np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta * wn / wd * np.sin(wd * t))


def test_the_loop_error_carries_its_cycle_and_three_fixes_ranked():
    diagram, _ = build()
    with pytest.raises(AlgebraicLoopError) as info:
        diagram.create_context()
    err = info.value
    assert {item.name_path[-1] for item in err.loop} == ON_THE_LOOP
    assert err.loop[0] == err.loop[-1]
    assert [f.kind for f in err.fixes] == ["implicit", "restructure", "delay"]
    assert [f.rank for f in err.fixes] == [1, 2, 3]
    assert [f.changes_answer for f in err.fixes] == [False, False, True]
    implicit, restructure, delay = err.fixes
    # the implicit solve and the delay go at the loop's first input port
    assert implicit.ports[0].name_path == ["added_mass_drag"] and implicit.ports[0].port_direction == "in"
    assert delay.ports == implicit.ports
    # the restructure names each direct feedthrough on the loop
    assert {(a.name_path[-1], b.name_path[-1]) for a, b in restructure.ports} == {(n, n) for n in ON_THE_LOOP}
    text = str(err)
    assert "Fixes, best first: 1. solve the loop implicitly" in text
    assert "2. restructure: remove one of the loop's direct feedthroughs (" in text
    assert "3. add a delay or a state at added_mass_drag.in[0]" in text and "changes the answer" in text


def test_the_implicit_solve_runs_the_loop_and_matches_the_restructured_model():
    solved, x_solved = build(implicit_loops=ImplicitLoopSolve(tolerance=1e-12))
    restructured, x_restructured = build("restructure")
    t, x = run(solved, x_solved)
    t_r, x_r = run(restructured, x_restructured)
    np.testing.assert_array_equal(t, t_r)
    np.testing.assert_allclose(x, x_r, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(x, closed_form(t, M + MA), rtol=0.0, atol=1e-8)


def test_the_delay_fix_runs_and_changes_the_answer():
    """A 50 ms delay on the drag's acceleration breaks the loop and moves
    the answer by 0.09 m of the 1 m amplitude."""
    delayed, x_delayed = build("delay")
    restructured, x_restructured = build("restructure")
    t, x = run(delayed, x_delayed)
    t_r, x_r = run(restructured, x_restructured)
    change = np.max(np.abs(x - x_r))
    assert 0.05 < change < 0.15, change


def _final_x(diagram, x, block, value):
    base = diagram.create_context()
    sub = base[block.system_id].with_parameters({"gain": value})
    res = jaxonomy.simulate(diagram, base.with_subcontext(block.system_id, sub), (0.0, 2.0),
                            options=jaxonomy.SimulatorOptions(rtol=1e-10, atol=1e-12, enable_autodiff=True,
                                                              max_major_steps=400))
    return res.context[x.system_id].continuous_state


def test_the_implicit_solve_differentiates_through_the_loop():
    """d x(T) / d ma through the solve equals the restructured model's
    derivative with respect to its mass."""
    solved, x_solved = build(implicit_loops=True)
    restructured, x_r = build("restructure")
    g = jax.grad(lambda ma: _final_x(solved, x_solved, solved["added_mass_drag"], ma))(jnp.asarray(MA))
    g_r = jax.grad(lambda ma: _final_x(restructured, x_r, restructured["inv_mass"], 1.0 / (M + ma)))(jnp.asarray(MA))
    assert np.isfinite(g) and abs(g) > 1e-3
    np.testing.assert_allclose(g, g_r, rtol=1e-6)


def test_the_run_records_the_loops_it_solved_implicitly():
    solved, _ = build(implicit_loops=ImplicitLoopSolve(tolerance=1e-11, max_iterations=20))
    res = jaxonomy.simulate(solved, solved.create_context(), (0.0, 1.0),
                            options=jaxonomy.SimulatorOptions(record_provenance=True))
    record = res.provenance.implicit_loops["msd"]
    assert record["tolerance"] == 1e-11 and record["max_iterations"] == 20
    assert record["tears"] == ["added_mass_drag.in[0]"]
    assert {p.split(".")[0] for p in record["loops"][0]} == ON_THE_LOOP
    plain, _ = build("restructure")
    other = jaxonomy.simulate(plain, plain.create_context(), (0.0, 1.0),
                              options=jaxonomy.SimulatorOptions(record_provenance=True))
    assert other.provenance.implicit_loops == {}
    assert other.provenance.config_hash != res.provenance.config_hash


def test_a_loop_the_solve_does_not_close_gives_nan():
    """With one Newton step allowed, a cubic loop does not converge and its
    value is NaN, which a run reports as non-finite."""
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="u"))
    add = b.add(lib.Adder(2, operators="+-", name="sum"))
    cube = b.add(lib.Power(3.0, name="cube"))
    integ = b.add(lib.Integrator(0.0, name="x"))
    b.connect(src.output_ports[0], add.input_ports[0])
    b.connect(add.output_ports[0], cube.input_ports[0])
    b.connect(cube.output_ports[0], add.input_ports[1])
    b.connect(add.output_ports[0], integ.input_ports[0])
    loose = b.build(name="cubic", implicit_loops=ImplicitLoopSolve(max_iterations=1))
    assert np.isnan(loose["x"].input_ports[0].eval(loose.create_context()))
    tight = jaxonomy.DiagramBuilder()
    # the same loop with room to converge: z + z^3 = 1 at z = 0.6823
    for blk in (lib.Constant(1.0, name="u"), lib.Adder(2, operators="+-", name="sum"),
                lib.Power(3.0, name="cube"), lib.Integrator(0.0, name="x")):
        tight.add(blk)
    d = tight
    u, s_, c_, i_ = (d._registered_systems[k] for k in range(4))
    d.connect(u.output_ports[0], s_.input_ports[0])
    d.connect(s_.output_ports[0], c_.input_ports[0])
    d.connect(c_.output_ports[0], s_.input_ports[1])
    d.connect(s_.output_ports[0], i_.input_ports[0])
    ok = d.build(name="cubic", implicit_loops=True)
    z = float(ok["x"].input_ports[0].eval(ok.create_context()))
    assert z + z**3 == pytest.approx(1.0, abs=1e-10)


def test_a_built_or_loaded_diagram_opts_in_before_its_context_is_created():
    """A loaded model has no builder call: setting ``implicit_loops`` on the
    built diagram before its context is created solves its loop the same."""
    import json

    from jaxonomy.dashboard.serialization.from_model_json import load_model
    from jaxonomy.dashboard.serialization.to_model_json import convert

    broken, _ = build()
    loaded = load_model(json.loads(json.dumps(convert(broken)[0].to_dict()))).diagram
    with pytest.raises(AlgebraicLoopError):
        loaded.create_context()
    loaded.implicit_loops = ImplicitLoopSolve(tolerance=1e-12)
    t, x = run(loaded, loaded["x"])
    restructured, x_r = build("restructure")
    _, x_ref = run(restructured, x_r)
    np.testing.assert_allclose(x, x_ref, rtol=0.0, atol=1e-9)
