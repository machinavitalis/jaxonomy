# SPDX-License-Identifier: MIT

"""A zero-crossing StateMachine tests a state's exit guards when the state is
entered (the initial state at the start, every state a transition enters), as
Stateflow does, and chains through the states whose guards already hold."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.backend import numpy_api as npa
from jaxonomy.framework.error import BlockRuntimeError
from jaxonomy.library.state_machine import (
    MAX_TRANSITIONS_PER_INSTANT,
    StateMachine,
    StateMachineData,
    StateMachineRegistry,
    StateMachineState,
)
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal


def _mode_port(sm):
    return [p for p in sm.output_ports if p.name == "mode"][0]


def _off_standby_active_chart(**build_kwargs):
    smb = jaxonomy.StateMachineBuilder()
    off, standby, active = (smb.add_state(n) for n in ("off", "standby", "active"))
    for k, s in enumerate((off, standby, active)):
        s.on_entry = [f"mode = {float(k)}"]
    smb.set_initial_state(off)
    smb.add_transition(off, standby, guard="cmd >= 1")
    smb.add_transition(standby, active, guard="cmd >= 2")
    return smb.build(name="chart", **build_kwargs)


def _step_diagram(chart, end_value=2.0):
    b = jaxonomy.DiagramBuilder()
    cmd = b.add(
        library.Step(start_value=0.0, end_value=end_value, step_time=1.0, name="cmd")
    )
    b.add(chart)
    b.connect(cmd.output_ports[0], chart.input_ports[0])
    return b.build()


def _run_with_step(chart, end_value=2.0, options=None):
    d = _step_diagram(chart, end_value)
    r = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 5.0),
        options=options,
        recorded_signals={"mode": _mode_port(chart)},
    )
    return np.asarray(r.time), np.asarray(r.outputs["mode"])


@pytest.mark.parametrize("enable_tracing", [True, False])
def test_guard_true_on_entry_fires_at_entry(enable_tracing):
    # cmd jumps 0 -> 2 at 1 s: off -> standby, and `cmd >= 2` already holds
    # when standby is entered, so standby -> active in the same instant.
    t, mode = _run_with_step(
        _off_standby_active_chart(),
        options=SimulatorOptions(enable_tracing=enable_tracing),
    )
    assert mode[-1] == 2.0
    first = np.argmax(mode > 0.5)
    assert t[first] == pytest.approx(1.0)
    assert mode[first] == 2.0  # standby is passed through, not dwelt in


def test_guard_false_on_entry_waits_for_its_crossing():
    t, mode = _run_with_step(_off_standby_active_chart(), end_value=1.5)
    assert mode[-1] == 1.0


def test_discrete_mode_tests_guards_at_the_next_update():
    # Periodic charts take one transition per update (Stateflow's default for
    # sampled charts): standby is entered at the 1.0 s update and left at the
    # next one.
    t, mode = _run_with_step(_off_standby_active_chart(time_mode="discrete", dt=0.1))
    assert mode[-1] == 2.0
    assert t[np.argmax(mode == 1.0)] == pytest.approx(1.0)
    assert t[np.argmax(mode == 2.0)] == pytest.approx(1.1)


def test_guard_true_on_entry_fires_at_entry_in_a_vmapped_batch():
    d = _step_diagram(_off_standby_active_chart())
    chart = d["chart"]
    r = jaxonomy.simulate_batch(
        d,
        t_span=(0.0, 5.0),
        param_batches={"cmd.end_value": jnp.array([0.5, 1.5, 2.0])},
        options=SimulatorOptions(math_backend="jax", max_major_steps=20),
        recorded_signals={"mode": _mode_port(chart)},
    )
    final = np.asarray(r.outputs["mode"])[:, -1]
    np.testing.assert_array_equal(final, [0.0, 1.0, 2.0])


def _registry_chart(n_states, edges, accelerate_with_jax=False):
    """Chart over states s0..s{n-1} starting in s0, with exits
    ``(source, destination, guard)`` in priority order.  Each transition
    increments the output ``n`` and sets ``y`` to the state it enters."""
    registry = StateMachineRegistry()
    exits = {i: [] for i in range(n_states)}
    for src, dst, guard in edges:
        exits[src].append(
            registry.make_transition(
                guard,
                dst=dst,
                actions=[lambda u, n, y, dst=dst: {"n": n + 1.0, "y": float(dst)}],
            )
        )
    init = registry.register_action(lambda u, n, y: {"n": 0.0, "y": 0.0})
    sm_data = StateMachineData(
        registry=registry,
        states={
            i: StateMachineState(name=f"s{i}", transitions=exits[i])
            for i in range(n_states)
        },
        initial_state=0,
        initial_actions=[init],
    )
    return StateMachine(
        sm_data=sm_data,
        inputs=["u"],
        outputs=["n", "y"],
        name="chart",
        accelerate_with_jax=accelerate_with_jax,
    )


def _run_registry_chart(sm, u_source, with_state=False, options=None):
    b = jaxonomy.DiagramBuilder()
    src = b.add(u_source)
    b.add(sm)
    b.connect(src.output_ports[0], sm.input_ports[0])
    if with_state:
        one = b.add(library.Constant(1.0, name="one"))
        x = b.add(library.Integrator(0.0, name="x"))
        b.connect(one.output_ports[0], x.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, 2.0),
        options=options,
        recorded_signals={
            "n": sm.output_ports[0],
            "y": sm.output_ports[1],
            "mode": sm.output_ports[-1],  # the chart's state index
        },
    )
    return (
        np.asarray(r.time),
        np.asarray(r.outputs["n"]),
        np.asarray(r.outputs["y"]),
        np.asarray(r.outputs["mode"]),
    )


def _skip_without_jax(accelerate_with_jax):
    if accelerate_with_jax and npa.active_backend == "numpy":
        pytest.skip("accelerate_with_jax needs the JAX backend")


def _u_high(u, n, y):
    return u > 0.5


def _always(u, n, y):
    return True


@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_chain_through_several_states_in_one_instant(accelerate_with_jax):
    _skip_without_jax(accelerate_with_jax)
    # Every guard of s0 -> s1 -> s2 -> s3 -> s4 holds once u steps to 1 at
    # 1 s (s2's exit is unguarded), so all four transitions run at 1 s.
    edges = [(0, 1, _u_high), (1, 2, _u_high), (2, 3, lambda u, n, y: True)]
    edges.append((3, 4, _u_high))
    sm = _registry_chart(5, edges, accelerate_with_jax)
    step = library.Step(start_value=0.0, end_value=1.0, step_time=1.0, name="u")
    t, n, y, mode = _run_registry_chart(sm, step)
    assert mode[-1] == 4 and y[-1] == 4.0
    assert n[-1] == 4.0  # each transition ran its action once
    first = np.argmax(mode > 0)
    assert t[first] == pytest.approx(1.0)
    assert mode[first] == 4


@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_chain_respects_exit_priority(accelerate_with_jax):
    _skip_without_jax(accelerate_with_jax)
    # s1 is entered with both of its exits true: the first added (to s3) wins.
    edges = [(0, 1, _u_high), (1, 3, _u_high), (1, 2, _u_high)]
    sm = _registry_chart(4, edges, accelerate_with_jax)
    step = library.Step(start_value=0.0, end_value=1.0, step_time=1.0, name="u")
    t, n, y, mode = _run_registry_chart(sm, step)
    assert mode[-1] == 3 and n[-1] == 2.0


@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_initial_state_guard_true_at_t0_fires_at_t0(accelerate_with_jax, with_state):
    _skip_without_jax(accelerate_with_jax)
    edges = [(0, 1, _u_high), (1, 2, lambda u, n, y: u > 1.5)]
    sm = _registry_chart(3, edges, accelerate_with_jax)
    t, n, y, mode = _run_registry_chart(
        sm, library.Constant(1.0, name="u"), with_state=with_state
    )
    # s0's guard holds from the start: s1 is entered at t0, and s1's guard
    # never holds.
    assert t[0] == 0.0
    assert mode[0] == 1 and y[0] == 1.0 and n[0] == 1.0
    assert np.all(mode == 1) and np.all(n == 1.0)


def test_unguarded_exit_of_initial_state_fires_at_t0():
    sm = _registry_chart(2, [(0, 1, _always)])
    t, n, y, mode = _run_registry_chart(sm, library.Constant(0.0, name="u"))
    assert np.all(mode == 1) and np.all(n == 1.0)


@pytest.mark.parametrize("enable_tracing", [True, False])
@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_guard_loop_raises_naming_its_states(accelerate_with_jax, enable_tracing):
    _skip_without_jax(accelerate_with_jax)
    if accelerate_with_jax and not enable_tracing:
        pytest.skip("enable_tracing=False runs on NumPy, which JAX-accelerated actions need")
    # Once u steps to 1 at 1 s the guards hold all around s1 -> s2 -> s1,
    # and the actions do not change that.
    edges = [(0, 1, _u_high), (1, 2, _u_high), (2, 1, _u_high)]
    sm = _registry_chart(3, edges, accelerate_with_jax)
    step = library.Step(start_value=0.0, end_value=1.0, step_time=1.0, name="u")
    with pytest.raises((BlockRuntimeError, RuntimeError)) as e:
        _run_registry_chart(
            sm, step, options=SimulatorOptions(enable_tracing=enable_tracing)
        )
    message = str(e.value)
    assert "StateMachine 'chart'" in message
    assert "loop 's1' -> 's2' -> 's1'" in message or "loop 's2' -> 's1' -> 's2'" in message
    assert "t=1 " in message
    assert f"took {MAX_TRANSITIONS_PER_INSTANT} transitions" in message


def test_loop_of_unguarded_exits_raises():
    edges = [(0, 1, _u_high), (1, 0, _always)]
    sm = _registry_chart(2, edges)
    with pytest.raises((BlockRuntimeError, RuntimeError), match="'s0' -> 's1' -> 's0'|'s1' -> 's0' -> 's1'"):
        _run_registry_chart(sm, library.Constant(1.0, name="u"))


def test_chain_that_settles_through_an_output_is_not_a_loop():
    # s0 <-> s1 while n < 100: the actions increment n, so the chain ends
    # after a hundred transitions in one instant, in s0.
    below = lambda u, n, y: n < 100.0  # noqa: E731
    sm = _registry_chart(2, [(0, 1, below), (1, 0, below)])
    t, n, y, mode = _run_registry_chart(sm, library.Constant(0.0, name="u"))
    assert np.all(n == 100.0) and np.all(mode == 0)


def test_discrete_mode_loop_steps_once_per_update():
    # The same always-true loop is legal in a periodic chart: it toggles at
    # every update.
    edges = [(0, 1, _always), (1, 0, _always)]
    registry_chart = _registry_chart(2, edges)
    sm = StateMachine(
        sm_data=registry_chart._sm,
        inputs=["u"],
        outputs=["n", "y"],
        dt=0.25,
        time_mode="discrete",
        name="chart",
    )
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Constant(0.0, name="u"))
    b.add(sm)
    b.connect(u.output_ports[0], sm.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"n": sm.output_ports[0]}
    )
    assert float(np.asarray(r.outputs["n"])[-1]) == 4.0


def test_chained_action_is_differentiable():
    # y = k on s0 -> s1 and y = 3 k on the chained s1 -> s2: dy/dk = 3.
    jax_only = pytest.importorskip("jax")
    del jax_only

    def final_y(k):
        smb = jaxonomy.StateMachineBuilder()
        s0, s1, s2 = (smb.add_state(n) for n in ("s0", "s1", "s2"))
        smb.set_initial_state(s0)
        smb.add_transition(s0, s1, guard="u > 0.5", actions=["y = k"])
        smb.add_transition(s1, s2, guard="u > 0.5", actions=["y = 3.0 * k"])
        chart = smb.build(name="chart")
        b = jaxonomy.DiagramBuilder()
        u = b.add(library.Step(0.0, 1.0, 1.0, name="u"))
        kb = b.add(library.Constant(k, name="k"))
        b.add(chart)
        b.connect(kb.output_ports[0], chart.input_ports[0])
        b.connect(u.output_ports[0], chart.input_ports[1])
        d = b.build()
        r = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, 2.0),
            options=SimulatorOptions(enable_autodiff=True, max_major_steps=20),
        )
        return r.context[chart.system_id].discrete_state.y

    assert float(final_y(2.0)) == pytest.approx(6.0)
    assert float(jax.grad(final_y)(jnp.array(2.0))) == pytest.approx(3.0)


@pytest.mark.parametrize("accelerate_with_jax", [False, True])
def test_periodic_chart_in_a_vmapped_batch_matches_single_runs(accelerate_with_jax):
    edges = [(0, 1, _u_high), (1, 2, lambda u, n, y: u > 1.5)]
    chart = StateMachine(
        sm_data=_registry_chart(3, edges)._sm,
        inputs=["u"],
        outputs=["n", "y"],
        dt=0.1,
        time_mode="discrete",
        name="chart",
        accelerate_with_jax=accelerate_with_jax,
    )
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Step(start_value=0.0, end_value=2.0, step_time=1.0, name="u"))
    b.add(chart)
    b.connect(u.output_ports[0], chart.input_ports[0])
    d = b.build()
    values = [0.5, 1.0, 2.0]
    batch = jaxonomy.simulate_batch(
        d,
        t_span=(0.0, 2.0),
        param_batches={"u.end_value": jnp.array(values)},
        options=SimulatorOptions(math_backend="jax", max_major_steps=100),
        recorded_signals={"y": chart.output_ports[1]},
        use_vmap=True,
    )
    assert batch.used_vmap
    for i, value in enumerate(values):
        copy = d.with_parameters({"u.end_value": value})
        single = jaxonomy.simulate(
            copy,
            copy.create_context(),
            (0.0, 2.0),
            recorded_signals={"y": copy["chart"].output_ports[1]},
        )
        np.testing.assert_array_equal(np.asarray(batch.time), np.asarray(single.time))
        np.testing.assert_array_equal(
            np.asarray(batch.outputs["y"])[i], np.asarray(single.outputs["y"])
        )
    assert list(np.asarray(batch.outputs["y"])[:, -1]) == [0.0, 1.0, 2.0]


def _chart_with_gain():
    b = jaxonomy.DiagramBuilder()
    ramp = b.add(library.Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="u"))
    g = b.add(library.Gain(1.0, name="g"))
    chart = b.add(_off_standby_active_chart())
    b.connect(ramp.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], chart.input_ports[0])
    return b.build(name="root")


def test_with_parameters_copies_of_a_chart_share_one_kernel():
    # The loop check is part of the traced program, so a copy that differs
    # only in a dynamic parameter runs on the kernel compiled for the first.
    from jaxonomy.simulation.simulator import clear_simulate_cache, simulate_cache_info

    diagram = _chart_with_gain()
    diagram.create_context()
    clear_simulate_cache()
    first_standby = []
    for gain in (1.0, 2.0, 4.0):
        copy = diagram.with_parameters({"g.gain": gain})
        r = jaxonomy.simulate(
            copy,
            copy.create_context(),
            (0.0, 3.0),
            recorded_signals={"mode": _mode_port(copy["chart"])},
        )
        t, mode = np.asarray(r.time), np.asarray(r.outputs["mode"])
        first_standby.append(t[np.argmax(mode > 0.5)])
    assert first_standby == pytest.approx([1.0, 0.5, 0.25])
    assert simulate_cache_info()["misses"] == 1
    clear_simulate_cache()


def _loop_diagram():
    edges = [(0, 1, _u_high), (1, 2, _u_high), (2, 1, _u_high)]
    sm = _registry_chart(3, edges)
    b = jaxonomy.DiagramBuilder()
    step = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=1.0, name="u"))
    b.add(sm)
    b.connect(step.output_ports[0], sm.input_ports[0])
    return b.build(), sm


def _assert_names_the_loop(error):
    message = str(error)
    assert "StateMachine 'chart'" in message
    assert "loop 's1' -> 's2' -> 's1'" in message or "loop 's2' -> 's1' -> 's2'" in message
    assert "t=1 " in message


@pytest.mark.parametrize("use_vmap", [False, True])
def test_guard_loop_raises_in_a_batch(use_vmap):
    d, sm = _loop_diagram()
    with pytest.raises((BlockRuntimeError, RuntimeError)) as e:
        jaxonomy.simulate_batch(
            d,
            t_span=(0.0, 2.0),
            param_batches={"u.end_value": jnp.array([0.0, 1.0])},
            options=SimulatorOptions(max_major_steps=50),
            recorded_signals={"n": sm.output_ports[0]},
            use_vmap=use_vmap,
        )
    _assert_names_the_loop(e.value)


def test_guard_loop_raises_in_a_fast_restart():
    from jaxonomy.simulation.fast_restart import FastRestartSimulator

    d, sm = _loop_diagram()
    sim = FastRestartSimulator(
        d,
        t_span=(0.0, 2.0),
        options=SimulatorOptions(max_major_steps=50),
        recorded_signals={"n": sm.output_ports[0]},
    )
    with pytest.raises((BlockRuntimeError, RuntimeError)) as e:
        sim.run()
    _assert_names_the_loop(e.value)


def test_guard_loop_raises_under_an_outer_jit():
    d, _ = _loop_diagram()
    options = SimulatorOptions(max_major_steps=50)

    @jax.jit
    def final_time(context):
        return jaxonomy.simulate(d, context, (0.0, 2.0), options=options).context.time

    with pytest.raises((BlockRuntimeError, RuntimeError)) as e:
        jax.block_until_ready(final_time(d.create_context()))
    _assert_names_the_loop(e.value)


def test_guard_loop_raises_in_a_parameter_tuning():
    """The optimizer's runs raise as ``simulate`` does, under its jit and
    grad, rather than going on with a frozen chart."""
    from jaxonomy.optimization import tune_parameters

    d, sm = _loop_diagram()
    step = d["u"]
    with pytest.raises((BlockRuntimeError, RuntimeError)) as e:
        tune_parameters(
            d, d.create_context(), (0.0, 2.0), {"e": jnp.array(1.0)},
            set_params=lambda ctx, p: ctx.with_subcontext(
                step.system_id, ctx[step.system_id].with_parameter("end_value", p["e"])
            ),
            objective_fn=lambda ctx: (ctx.time - 2.0) ** 2,
            n_iter=1, sim_options=SimulatorOptions(max_major_steps=50), verbose=False,
        )
    _assert_names_the_loop(e.value)


_DISTRIBUTED_LOOP = r"""
import json, jax
jax.config.update("jax_num_cpu_devices", 2)
import jax.numpy as jnp
import test.library.test_state_machine_guards_on_entry as t
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.simulation.simulate_distributed import simulate_distributed
d, sm = t._loop_diagram()
try:
    simulate_distributed(d, (0.0, 2.0), {"u.end_value": jnp.array([0.0, 1.0])},
                         options=SimulatorOptions(max_major_steps=50),
                         recorded_signals={"n": sm.output_ports[0]})
    print("RESULT " + json.dumps({"raised": None}))
except Exception as e:
    print("RESULT " + json.dumps({"raised": str(e)}))
"""


def test_guard_loop_raises_in_a_distributed_run():
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", _DISTRIBUTED_LOOP], capture_output=True,
                          text=True, timeout=600, cwd=root)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    raised = json.loads(lines[-1][len("RESULT "):])["raised"]
    assert raised is not None
    _assert_names_the_loop(raised)
