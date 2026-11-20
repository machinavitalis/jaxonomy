# SPDX-License-Identifier: MIT

"""An enabled subsystem's continuous state on a port of its own.

``EnabledSubsystem(..., state_output=True)`` declares a second output,
``x``, carrying the state the block holds (``state_dynamics``'s, or a
submodel diagram's, flattened), so it can be recorded and read at every
instant, under each ``state_mode``. Without state the option is refused.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

# Enable high on [0, 0.2), [0.4, 0.6), [0.8, 1.0); x' = 1 while enabled.
PERIOD, WIDTH = 0.4, 0.5


def _gated(state_mode):
    b = jaxonomy.DiagramBuilder()
    enable = b.add(lib.Pulse(amplitude=1.0, period=PERIOD, pulse_width=WIDTH, name="enable"))
    u = b.add(lib.Constant(1.0, name="u"))
    gated = b.add(lib.EnabledSubsystem(
        lambda u: u, n_inputs=1, state_mode=state_mode, state_dynamics=lambda t, x, u: u,
        initial_state=jnp.asarray(0.0), state_output=True, name="gated",
    ))
    b.connect(enable.output_ports[0], gated.input_ports[0])
    b.connect(u.output_ports[0], gated.input_ports[1])
    return b.build(), gated


def _recorded_state(state_mode, probes):
    diagram, gated = _gated(state_mode)
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 1.0),
        options=SimulatorOptions(max_major_steps=2000, rtol=1e-9, atol=1e-12),
        recorded_signals={"x": gated.get_output_port("x")},
    )
    t, x = np.asarray(res.time), np.asarray(res.outputs["x"]).ravel()
    return {p: float(np.interp(p, t, x)) for p in probes}


def test_the_held_state_is_on_a_port():
    probes = {0.1: 0.1, 0.3: 0.2, 0.5: 0.3, 0.7: 0.4, 0.9: 0.5}
    got = _recorded_state("hold", probes)
    for t, want in probes.items():
        assert abs(got[t] - want) < 1e-6, (t, got[t], want)


def test_the_reset_state_is_on_a_port_held_while_disabled():
    probes = {0.1: 0.1, 0.3: 0.2, 0.5: 0.1, 0.9: 0.1}
    got = _recorded_state("reset", probes)
    for t, want in probes.items():
        assert abs(got[t] - want) < 1e-6, (t, got[t], want)


def test_the_state_port_follows_the_main_output():
    _, gated = _gated("hold")
    assert [p.name for p in gated.output_ports][1] == "x"
    assert gated.output_ports[0].name != "x"


def test_a_submodel_diagrams_state_is_on_the_port():
    sb = jaxonomy.DiagramBuilder()
    integral = sb.add(lib.Integrator(0.25, name="integral"))
    sb.export_input(integral.input_ports[0], name="u_0")
    sb.export_output(integral.output_ports[0], name="y")
    sub = sb.build(name="sub")
    b = jaxonomy.DiagramBuilder()
    gate = b.add(lib.Constant(1.0, name="gate"))
    u = b.add(lib.Constant(2.0, name="u"))
    blk = b.add(lib.EnabledSubsystem(sub, n_inputs=1, state_output=True, name="blk"))
    b.connect(gate.output_ports[0], blk.input_ports[0])
    b.connect(u.output_ports[0], blk.input_ports[1])
    diagram = b.build()
    res = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.5),
        recorded_signals={"x": blk.get_output_port("x"), "y": blk.output_ports[0]},
    )
    x = np.asarray(res.outputs["x"]).reshape(-1)
    assert abs(x[-1] - (0.25 + 2.0 * 0.5)) < 1e-6
    np.testing.assert_allclose(x, np.asarray(res.outputs["y"]).reshape(-1))


def test_a_state_output_without_state_is_refused():
    with pytest.raises(ValueError, match=r"state_output=True.*no continuous state"):
        lib.EnabledSubsystem(lambda u: u, n_inputs=1, state_output=True, name="gated")
