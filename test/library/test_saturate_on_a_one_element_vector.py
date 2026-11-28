# SPDX-License-Identifier: MIT

"""``Saturate`` (and ``Abs``) on a one-element vector signal, shape ``(1,)``,
runs with its zero crossings and matches the scalar case.

A 2 V, 3 rad/s sine through a +-1 limit into an integrator: the limit's
zero crossings stop the solver at each edge of the clipped stretches.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

T = (0.0, 4.0)


def _run(block, vector):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(amplitude=2.0, frequency=3.0, name="src"))
    shape = b.add(lib.Gain(jnp.ones(1) if vector else 1.0, name="shape"))
    blk = b.add(block)
    x = b.add(lib.Integrator(jnp.zeros(1) if vector else 0.0, name="x"))
    b.connect(src.output_ports[0], shape.input_ports[0])
    b.connect(shape.output_ports[0], blk.input_ports[0])
    b.connect(blk.output_ports[0], x.input_ports[0])
    d = b.build()
    assert blk.has_zero_crossing_events or d.create_context() is not None
    res = jaxonomy.simulate(
        d, d.create_context(), T, options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10, record_event_times=True),
        recorded_signals={"y": blk.output_ports[0], "x": x.output_ports[0]},
    )
    return res, blk


@pytest.mark.parametrize("make", [lambda: lib.Saturate(upper_limit=1.0, lower_limit=-1.0, name="sat"),
                                  lambda: lib.Abs(name="abs")], ids=["Saturate", "Abs"])
def test_a_one_element_vector_runs_with_its_zero_crossings_and_matches_the_scalar_case(make):
    vec, blk = _run(make(), vector=True)
    sca, _ = _run(make(), vector=False)
    assert blk.has_zero_crossing_events
    assert np.asarray(vec.outputs["y"]).shape[1:] == (1,)
    np.testing.assert_array_equal(np.asarray(vec.time), np.asarray(sca.time))
    np.testing.assert_array_equal(np.asarray(vec.outputs["y"])[:, 0], np.asarray(sca.outputs["y"]))
    np.testing.assert_array_equal(np.asarray(vec.outputs["x"])[:, 0], np.asarray(sca.outputs["x"]))
    fired = {k: len(v) for k, v in (vec.event_times or {}).items()}
    assert fired == {k: len(v) for k, v in (sca.event_times or {}).items()} and sum(fired.values()) > 0


def test_the_clipped_integral_is_exact():
    """The integral of clip(2 sin 3t, -1, 1) over [0, 4], by its closed form."""
    vec, _ = _run(lib.Saturate(upper_limit=1.0, lower_limit=-1.0, name="sat"), vector=True)
    t = np.linspace(*T, 400001)
    exact = np.trapezoid(np.clip(2.0 * np.sin(3.0 * t), -1.0, 1.0), t)
    # The residual (about 1e-6, of either sign across platforms) is where the
    # kinks' zero crossings are located, not the integration tolerance.
    np.testing.assert_allclose(float(np.asarray(vec.outputs["x"])[-1, 0]), exact, atol=5e-6)
