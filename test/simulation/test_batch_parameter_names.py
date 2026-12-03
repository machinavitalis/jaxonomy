# SPDX-License-Identifier: MIT

"""One name per parameter across ``simulate_batch``, ``FastRestartSimulator``
and ``Diagram.with_parameters``: its dot path from the diagram given.

A name that matches no parameter raises ``KeyError`` naming it and the
closest names; the leaf-only spelling (``"g.gain"`` for a block ``g`` inside a
sub-diagram) is still accepted when exactly one leaf has that name, and raises
when more than one does.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem
from jaxonomy.simulation import SimulatorOptions, simulate_batch
from jaxonomy.simulation.fast_restart import FastRestartSimulator
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()

OPTS = SimulatorOptions(math_backend="jax", max_major_steps=100)


class Decay(LeafSystem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_dynamic_parameter("k", 1.0)
        self.declare_continuous_state(default_value=jnp.array(1.0), ode=self._ode)
        self.declare_continuous_state_output(name="x")

    def _ode(self, t, state, **p):
        return -p["k"] * state.continuous_state


def _decay_diagram():
    b = jaxonomy.DiagramBuilder()
    leaf = b.add(Decay(name="leaf"))
    d = b.build(name="root")
    d.create_context()
    return d, leaf


def _gain_subsystem(name, gain=2.0, parameters=None):
    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Gain(gain, name="g"))
    b.export_input(g.input_ports[0], "u")
    b.export_output(g.output_ports[0], "y")
    return b.build(name=name, parameters=parameters)


def _integrated(*subsystems):
    b = jaxonomy.DiagramBuilder()
    c = b.add(lib.Constant(1.0, name="c"))
    integrators = []
    for i, sub in enumerate(subsystems):
        b.add(sub)
        integ = b.add(lib.Integrator(0.0, name=f"i{i + 1}"))
        b.connect(c.output_ports[0], sub.input_ports[0])
        b.connect(sub.output_ports[0], integ.input_ports[0])
        integrators.append(integ)
    d = b.build(name="outer")
    d.create_context()
    return d, integrators


@pytest.mark.parametrize("use_vmap", [False, True])
def test_unknown_parameter_name_raises_with_closest_matches(use_vmap):
    d, leaf = _decay_diagram()
    with pytest.raises(KeyError, match=r"leaf\.kk.*leaf\.k"):
        simulate_batch(
            d, (0.0, 1.0), {"leaf.kk": jnp.asarray([0.5, 4.0])}, options=OPTS,
            recorded_signals={"x": leaf.output_ports[0]}, use_vmap=use_vmap,
        )


def test_known_parameter_name_varies_the_members():
    d, leaf = _decay_diagram()
    res = simulate_batch(
        d, (0.0, 1.0), {"leaf.k": jnp.asarray([0.5, 4.0])}, options=OPTS,
        recorded_signals={"x": leaf.output_ports[0]},
    )
    x = np.asarray(res.outputs["x"])[:, -1]
    np.testing.assert_allclose(x, np.exp([-0.5, -4.0]), rtol=1e-5)


@pytest.mark.parametrize("use_vmap", [False, True])
def test_nested_path_patches_only_the_block_it_names(use_vmap):
    d, (i1, i2) = _integrated(_gain_subsystem("a"), _gain_subsystem("b"))
    r = simulate_batch(
        d, (0.0, 1.0), {"b.g.gain": jnp.asarray([1.0, 3.0])}, options=OPTS,
        recorded_signals={"y1": i1.output_ports[0], "y2": i2.output_ports[0]},
        use_vmap=use_vmap,
    )
    np.testing.assert_allclose(np.asarray(r.outputs["y1"])[:, -1], [2.0, 2.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(r.outputs["y2"])[:, -1], [1.0, 3.0], rtol=1e-6)


def test_leaf_only_name_shared_by_two_blocks_is_ambiguous():
    d, (i1, i2) = _integrated(_gain_subsystem("a"), _gain_subsystem("b"))
    with pytest.raises(KeyError, match=r"a\.g\.gain.*b\.g\.gain"):
        simulate_batch(
            d, (0.0, 1.0), {"g.gain": jnp.asarray([1.0, 3.0])}, options=OPTS,
            recorded_signals={"y1": i1.output_ports[0], "y2": i2.output_ports[0]},
        )


def test_simulate_batch_takes_the_name_with_parameters_takes():
    d, (i,) = _integrated(_gain_subsystem("inner"))
    d.with_parameters({"inner.g.gain": jnp.asarray(3.0)})
    r = simulate_batch(
        d, (0.0, 1.0), {"inner.g.gain": jnp.asarray([1.0, 2.0])}, options=OPTS,
        recorded_signals={"y": i.output_ports[0]},
    )
    np.testing.assert_allclose(np.asarray(r.outputs["y"])[:, -1], [1.0, 2.0], rtol=1e-6)


def test_leaf_only_name_of_a_unique_block_is_still_accepted():
    d, (i,) = _integrated(_gain_subsystem("inner"))
    r = simulate_batch(
        d, (0.0, 1.0), {"g.gain": jnp.asarray([1.0, 2.0])}, options=OPTS,
        recorded_signals={"y": i.output_ports[0]},
    )
    np.testing.assert_allclose(np.asarray(r.outputs["y"])[:, -1], [1.0, 2.0], rtol=1e-6)


@pytest.mark.parametrize("use_vmap", [False, True])
def test_a_subsystem_parameter_reaches_the_blocks_computed_from_it(use_vmap):
    k = jaxonomy.Parameter(2.0, name="k")
    d, (i,) = _integrated(_gain_subsystem("inner", gain=k * 1.5, parameters={"k": k}))
    r = simulate_batch(
        d, (0.0, 1.0), {"inner.k": jnp.asarray([1.0, 4.0])}, options=OPTS,
        recorded_signals={"y": i.output_ports[0]}, use_vmap=use_vmap,
    )
    np.testing.assert_allclose(np.asarray(r.outputs["y"])[:, -1], [1.5, 6.0], rtol=1e-6)


def test_fast_restart_takes_the_nested_path():
    d, (i,) = _integrated(_gain_subsystem("inner"))
    sim = FastRestartSimulator(
        d, (0.0, 1.0), options=OPTS, recorded_signals={"y": i.output_ports[0]}
    )
    r = sim.run({"inner.g.gain": jnp.asarray(3.0)})
    assert float(r.outputs["y"][-1]) == pytest.approx(3.0, rel=1e-6)
    with pytest.raises(KeyError, match="inner.g.gian"):
        sim.run({"inner.g.gian": jnp.asarray(3.0)})


def test_an_unknown_name_of_a_known_block_lists_what_that_block_takes():
    """A name the block does not take, in its own spelling or its document's:
    the error names every parameter of the block, so the right spelling is in
    the message. (A document's ``Kp`` is taken for the engine's ``kp``.)"""
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(1.0, name="c"))
    pid = b.add(lib.PID(1.0, 1.0, 0.0, 100.0, name="Speed controller"))
    out = b.add(lib.Integrator(0.0, name="i"))
    b.connect(src.output_ports[0], pid.input_ports[0])
    b.connect(pid.output_ports[0], out.input_ports[0])
    d = b.build()
    from jaxonomy.framework.error import UnknownParameterError

    with pytest.raises(UnknownParameterError) as info:
        jaxonomy.simulate_batch(
            d, (0.0, 0.1), {"Speed controller.Kq": jnp.array([1.0, 2.0])},
            recorded_signals={"y": out.output_ports[0]},
            options=jaxonomy.SimulatorOptions(max_major_steps=100),
        )
    text = str(info.value)
    assert "'Speed controller' takes: " in text
    for name in ("'kp'", "'ki'", "'kd'", "'n'", "'initial_state'"):
        assert name in text
