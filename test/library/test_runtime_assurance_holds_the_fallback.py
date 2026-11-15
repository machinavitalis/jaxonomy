# SPDX-License-Identifier: MIT

"""A hold after ``RuntimeAssurance`` samples the command of the controller in
charge, from the first instant.

The primary asks 7.3 V, outside a +-6 V envelope that the clamp monitors on
the primary's command itself, and the fallback gives 5 V. A run that starts
there starts on the fallback, so a ``ZeroOrderHold`` after the clamp must
hold 5 V from ``t = 0``, not the primary's 7.3 V for its first period. The
primary then comes back inside (3 V from 0.045 s) and goes out again (from
0.105 s).
"""

import numpy as np

import jaxonomy
from jaxonomy import library as lib

ENVELOPE, PRIMARY_OUT, PRIMARY_IN, FALLBACK = 6.0, 7.3, 3.0, 5.0
DT = 0.01


def _rig():
    b = jaxonomy.DiagramBuilder()
    out = b.add(lib.Step(PRIMARY_OUT, PRIMARY_IN, 0.045, name="out"))
    again = b.add(lib.Step(0.0, PRIMARY_OUT - PRIMARY_IN, 0.105, name="again"))
    primary = b.add(lib.Adder(2, name="primary"))
    fallback = b.add(lib.Constant(FALLBACK, name="fallback"))
    clamp = b.add(lib.RuntimeAssurance(lower=-ENVELOPE, upper=ENVELOPE, margin=0.0, hysteresis=0.5, name="clamp"))
    hold = b.add(lib.ZeroOrderHold(DT, name="hold"))
    energy = b.add(lib.Integrator(0.0, name="energy"))
    b.connect(out.output_ports[0], primary.input_ports[0])
    b.connect(again.output_ports[0], primary.input_ports[1])
    b.connect(primary.output_ports[0], clamp.input_ports[0])
    b.connect(fallback.output_ports[0], clamp.input_ports[1])
    b.connect(primary.output_ports[0], clamp.input_ports[2])
    b.connect(clamp.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], energy.input_ports[0])
    return b.build(name="clamped"), clamp, hold, energy, primary


def test_a_hold_after_a_clamp_that_starts_on_its_fallback_holds_the_fallback():
    d, clamp, hold, energy, primary = _rig()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 0.2),
        options=jaxonomy.SimulatorOptions(max_major_step_length=1e-3),
        recorded_signals={"held": hold.output_ports[0], "flag": clamp.output_ports[1],
                          "primary": primary.output_ports[0], "energy": energy.output_ports[0]},
    )
    t = np.asarray(res.time)
    held, flag = np.asarray(res.outputs["held"]), np.asarray(res.outputs["flag"])
    p = np.asarray(res.outputs["primary"])
    assert np.all(np.abs(held) <= ENVELOPE), (t[np.abs(held) > ENVELOPE], held[np.abs(held) > ENVELOPE])
    assert held[0] == FALLBACK and flag[0] == 1.0
    # Every recorded instant: the flag is set exactly while the primary is out.
    np.testing.assert_array_equal(flag == 1.0, np.abs(p) > ENVELOPE)
    # The held command, integrated: 5 V until the hold's first sample inside
    # (0.05 s), 3 V until its first sample outside again (0.11 s), then 5 V;
    # one period on the wrong command would be 0.02 off.
    np.testing.assert_allclose(res.outputs["energy"][-1], FALLBACK * 0.05 + PRIMARY_IN * 0.06 + FALLBACK * 0.09, atol=1e-4)
