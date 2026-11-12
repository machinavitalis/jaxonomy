# SPDX-License-Identifier: MIT

"""A context is a carrier of values: making one never changes a block.

Setting a parameter on a context returns a new context.  The block keeps its
declared value, so the next ``create_context`` starts from it, and a value
traced under ``jax.grad`` or ``jax.jit`` never ends up stored in the block,
where it would leak out of the transformation on the next use of the diagram.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions
from jaxonomy.testing.markers import requires_jax, skip_if_not_jax

skip_if_not_jax()


def _source_into_integrator(src):
    b = jaxonomy.DiagramBuilder()
    src = b.add(src)
    acc = b.add(lib.Integrator(0.0, name="acc"))
    b.connect(src.output_ports[0], acc.input_ports[0])
    return b.build(name="m"), src, acc


def test_leaf_context_with_parameter_keeps_the_declared_value():
    d, src, acc = _source_into_integrator(lib.Constant(1.0, name="src"))
    base = d.create_context()
    changed = base.with_subcontext(
        src.system_id, base[src.system_id].with_parameter("value", 5.0)
    )
    assert float(changed[src.system_id].parameters["value"]) == 5.0
    assert float(base[src.system_id].parameters["value"]) == 1.0

    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"y": acc.output_ports[0]}
    )
    assert float(res.outputs["y"][-1]) == pytest.approx(1.0, abs=1e-9)


def test_diagram_context_with_parameters_keeps_the_declared_value():
    params = {"k": jaxonomy.Parameter(2.0)}
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    g = b.add(lib.Gain(params["k"] * 3.0, name="g"))
    b.connect(c.output_ports[0], g.input_ports[0])
    d = b.build(name="d", parameters=params)
    base = d.create_context()

    changed = base.with_parameters({"k": 5.0})
    assert float(changed[g.system_id].parameters["gain"]) == 15.0
    assert float(base[g.system_id].parameters["gain"]) == 6.0
    fresh = d.create_context()
    assert float(fresh.parameters["k"]) == 2.0
    assert float(fresh[g.system_id].parameters["gain"]) == 6.0


@requires_jax()
def test_diagram_is_reusable_after_grad_through_scalar_cost_simulate():
    d, src, acc = _source_into_integrator(
        lib.Sine(amplitude=1.0, frequency=2.0, name="src")
    )
    base = d.create_context()

    def make(a):
        return base.with_subcontext(
            src.system_id, base[src.system_id].with_parameter("amplitude", a)
        )

    opts = SimulatorOptions(max_major_steps=100)

    def cost(a):
        return jaxonomy.scalar_cost_simulate(
            d,
            make,
            (0.0, 3.0),
            a,
            lambda c: c[acc.system_id].continuous_state,
            options=opts,
        )

    jax.grad(cost)(jnp.array(1.0))
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 3.0), options=opts,
        recorded_signals={"y": acc.output_ports[0]},
    )
    expected = (1.0 - jnp.cos(2.0 * 3.0)) / 2.0
    assert float(res.outputs["y"][-1]) == pytest.approx(float(expected), abs=1e-5)


def _pid_loop():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    pid = b.add(lib.PID(1.0, 1.0, 0.0, 100.0, name="pid"))
    plant = b.add(lib.TransferFunction([1.0], [1.0, 1.0], name="plant"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], plant.input_ports[0])
    return b.build(name="loop"), pid, plant


@requires_jax()
def test_diagram_is_reusable_after_jit_through_pid_gains():
    d, pid, plant = _pid_loop()
    ctx = d.create_context()

    @jax.jit
    def final_state(kp):
        trial = ctx.with_subcontext(
            pid.system_id, ctx[pid.system_id].with_parameters({"kp": kp})
        )
        r = jaxonomy.simulate(
            d, trial, (0.0, 1.0), options=SimulatorOptions(enable_autodiff=True)
        )
        return r.context[plant.system_id].continuous_state

    final_state(jnp.array(2.0))
    fresh = d.create_context()
    assert float(fresh[pid.system_id].parameters["kp"]) == 1.0
    jaxonomy.simulate(d, fresh, (0.0, 1.0))


@requires_jax()
def test_diagram_is_reusable_after_grad_through_a_cached_block():
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Constant(1.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    kp = b.add(lib.Gain(0.5, name="kp"))
    plant = b.add(lib.Integrator(0.0, name="plant"))
    cost = b.add(lib.Integrator(0.0, name="cost"))
    mag = b.add(lib.Abs(name="mag"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(plant.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], kp.input_ports[0])
    b.connect(kp.output_ports[0], plant.input_ports[0])
    b.connect(err.output_ports[0], mag.input_ports[0])
    b.connect(mag.output_ports[0], cost.input_ports[0])
    d = b.build(name="loop")
    ctx = d.create_context()
    opts = SimulatorOptions(enable_autodiff=True, max_major_steps=200)

    def iae(gain):
        c = ctx.with_subcontext(
            kp.system_id, ctx[kp.system_id].with_parameter("gain", gain)
        )
        r = jaxonomy.simulate(d, c, (0.0, 3.0), options=opts)
        return cost.output_ports[0].eval(r.context)

    jax.grad(iae)(0.5)
    fresh = d.create_context()
    assert float(fresh[kp.system_id].parameters["gain"]) == 0.5
    r = jaxonomy.simulate(d, fresh, (0.0, 3.0), options=opts)
    # IAE of e' = -0.5 e from e(0) = 1 over 3 s
    assert float(cost.output_ports[0].eval(r.context)) == pytest.approx(
        2.0 * (1.0 - float(jnp.exp(-1.5))), rel=1e-5
    )


def _declared_values(diagram):
    return {
        (leaf.name, name): np.asarray(param.get())
        for leaf in diagram.leaf_systems
        for name, param in leaf.dynamic_parameters.items()
    }


def test_new_state_follows_the_context_parameters_and_leaves_the_block():
    c = jaxonomy.Parameter(0.0, name="c")
    b = jaxonomy.DiagramBuilder()
    one = b.add(lib.Constant(1.0, name="one"))
    x = b.add(lib.Integrator(c, name="x"))
    b.connect(one.output_ports[0], x.input_ports[0])
    d = b.build(name="m", parameters={"c": c})
    ctx = d.create_context().with_parameters({"c": 5.0}).with_new_state()
    assert float(ctx[x.system_id].continuous_state) == 5.0
    assert float(d.create_context()[x.system_id].continuous_state) == 0.0

    def final(c0):
        trial = d.create_context().with_parameters({"c": c0}).with_new_state()
        r = jaxonomy.simulate(
            d, trial, (0.0, 1.0),
            options=SimulatorOptions(enable_autodiff=True, max_major_steps=10),
        )
        return r.context[x.system_id].continuous_state

    assert float(jax.grad(final)(jnp.array(2.0))) == pytest.approx(1.0)
    assert float(d.create_context()[x.system_id].continuous_state) == 0.0


@requires_jax()
def test_event_gradient_matches_finite_difference_and_keeps_declared_values():
    # |A sin 2t| integrated over 3 s: the Abs block's zero crossings fire, and
    # the event-time terms of the backward pass reach the Sine's amplitude.
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(amplitude=1.0, frequency=2.0, name="src"))
    mag = b.add(lib.Abs(name="mag"))
    acc = b.add(lib.Integrator(0.0, name="acc"))
    b.connect(src.output_ports[0], mag.input_ports[0])
    b.connect(mag.output_ports[0], acc.input_ports[0])
    d = b.build(name="m")
    ctx = d.create_context()
    declared = _declared_values(d)
    opts = SimulatorOptions(
        enable_autodiff=True, max_major_steps=100, rtol=1e-10, atol=1e-12
    )

    def integral(a):
        c = ctx.with_subcontext(
            src.system_id, ctx[src.system_id].with_parameter("amplitude", a)
        )
        r = jaxonomy.simulate(d, c, (0.0, 3.0), options=opts)
        return r.context[acc.system_id].continuous_state

    h = 1e-4
    fd = float((integral(1.0 + h) - integral(1.0 - h)) / (2 * h))
    ad = float(jax.grad(integral)(jnp.array(1.0)))
    exact = 1.0 + (1.0 + np.cos(6.0)) / 2.0  # |sin 2t| over 3 s: one crossing, at pi/2
    assert ad == pytest.approx(fd, rel=1e-6)
    assert ad == pytest.approx(exact, rel=1e-6)
    after = _declared_values(d)
    assert after.keys() == declared.keys()
    for key, value in declared.items():
        np.testing.assert_array_equal(after[key], value, err_msg=str(key))
