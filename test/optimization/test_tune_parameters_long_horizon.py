# SPDX-License-Identifier: MIT

"""``tune_parameters`` on a fit whose run takes many more solver steps than
the default adjoint checkpoints.

A first-order plant x' = -b x + u(t) is fitted over 160 s against a log
generated with b = 2, starting from b = 0.5.  The fit must reach b = 2 at
default simulator options: a gradient that degraded with the checkpoint gap
left the optimizer at its start.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, Parameter, SimulatorOptions
from jaxonomy import library as lib
from jaxonomy.optimization import tune_parameters
from jaxonomy.testing.markers import requires_jax, skip_if_not_jax

skip_if_not_jax()

T = np.linspace(0.0, 160.0, 1280)
U = np.sin(2.0 * T) + 0.5 * np.sin(5.3 * T)


def _build(x_log):
    p = {"b": Parameter(np.array(0.5))}
    bld = DiagramBuilder()
    clock = bld.add(lib.Clock(name="clock"))
    tab = bld.add(lib.LookupTable1d(T, U, "linear", name="u"))
    gb = bld.add(lib.Gain(p["b"], name="b"))
    net = bld.add(lib.Adder(2, operators="+-", name="net"))
    x = bld.add(lib.Integrator(0.0, name="x"))
    ref = bld.add(lib.LookupTable1d(T, x_log, "linear", name="x_log"))
    err = bld.add(lib.Adder(2, operators="+-", name="err"))
    sq = bld.add(lib.Power(2.0, name="sq"))
    loss = bld.add(lib.Integrator(0.0, name="loss"))
    bld.connect(clock.output_ports[0], tab.input_ports[0])
    bld.connect(clock.output_ports[0], ref.input_ports[0])
    bld.connect(tab.output_ports[0], net.input_ports[0])
    bld.connect(gb.output_ports[0], net.input_ports[1])
    bld.connect(net.output_ports[0], x.input_ports[0])
    bld.connect(x.output_ports[0], gb.input_ports[0])
    bld.connect(x.output_ports[0], err.input_ports[0])
    bld.connect(ref.output_ports[0], err.input_ports[1])
    bld.connect(err.output_ports[0], sq.input_ports[0])
    bld.connect(sq.output_ports[0], loss.input_ports[0])
    return bld.build(name="m", parameters=p)


@requires_jax()
def test_tune_parameters_fits_a_long_horizon_at_default_options():
    truth = _build(np.zeros_like(T))
    sim = jaxonomy.simulate(
        truth,
        truth.create_context().with_parameters({"b": jnp.asarray(2.0)}),
        (0.0, 160.0),
        options=SimulatorOptions(buffer_length=20000),
        recorded_signals={"x": truth["x"].output_ports[0]},
    )
    x_log = np.interp(T, np.asarray(sim.time), np.asarray(sim.outputs["x"]))
    model = _build(x_log)
    loss = model["loss"].output_ports[0]
    r = tune_parameters(
        model,
        model.create_context(),
        (0.0, 160.0),
        {"b": 0.5},
        set_params=lambda c, p: c.with_parameters({"b": p["b"]}),
        objective_fn=lambda c: loss.eval(c),
        bounds={"b": (0.0, 10.0)},
        n_iter=60,
        verbose=False,
    )
    assert float(r.params["b"]) == pytest.approx(2.0, abs=0.1), r.params
