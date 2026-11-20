# SPDX-License-Identifier: MIT

"""Reverse-mode differentiation of a run without ``enable_autodiff`` is
refused with its cause and the way out.

``jax.grad`` through ``simulate`` needs the simulation loop built for it
(``SimulatorOptions(enable_autodiff=True)``, reading the final context);
without it, and with a fixed results grid recorded in a loop of its own, it
failed inside JAX with "Reverse-mode differentiation does not work for
lax.while_loop", from inside the recorder. ``jax.jacfwd`` differentiates the
same run, its grid included.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions, SimulatorOptions

pytestmark = pytest.mark.minimal


def _decay():
    b = jaxonomy.DiagramBuilder()
    k = b.add(lib.Gain(-1.0, name="k"))
    x = b.add(lib.Integrator(1.0, name="x"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    return b.build(), k, x


def _final(fixed_grid, options=None):
    d, k, x = _decay()
    ctx = d.create_context()

    def final(g):
        c = ctx.with_subcontext(k.system_id, ctx[k.system_id].with_parameter("gain", g))
        if fixed_grid:
            res = jaxonomy.simulate(
                d, c, (0.0, 1.0), recorded_signals={"x": x.output_ports[0]},
                postprocess=False, options=options,
                results_options=ResultsOptions(
                    mode=ResultsMode.fixed_interval, fixed_results_interval=0.1),
            )
            return res.outputs["x"][-1]
        res = jaxonomy.simulate(d, c, (0.0, 1.0), options=options)
        return res.context[x.system_id].continuous_state

    return final


def test_grad_through_a_fixed_grid_names_the_mode_and_the_way_out():
    with pytest.raises(ValueError) as info:
        jax.grad(_final(fixed_grid=True))(jnp.asarray(-1.0))
    msg = str(info.value)
    for part in ("fixed_interval", "jax.jacfwd", "enable_autodiff=True"):
        assert part in msg, msg
    # The way out it names works: d x(1) / d k = 1 * e^-1 at k = -1.
    np.testing.assert_allclose(
        jax.jacfwd(_final(fixed_grid=True))(jnp.asarray(-1.0)), np.exp(-1.0), rtol=1e-5
    )


def test_grad_without_autodiff_names_the_option():
    with pytest.raises(ValueError, match="enable_autodiff=True"):
        jax.grad(_final(fixed_grid=False))(jnp.asarray(-1.0))
    with_autodiff = _final(
        fixed_grid=False, options=SimulatorOptions(enable_autodiff=True, max_major_steps=100))
    np.testing.assert_allclose(
        jax.grad(with_autodiff)(jnp.asarray(-1.0)), np.exp(-1.0), rtol=1e-5
    )
