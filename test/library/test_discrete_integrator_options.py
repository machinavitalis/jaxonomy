# SPDX-License-Identifier: MIT

"""IntegratorDiscrete: methods, gain, reset edges, start from a port.

Every expected value is worked by hand at dt = 1 and read at the sample
instants (the pulse sources add events between samples, which are dropped).
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _run(block, u, tf=4.0, trigger=None, value=None, start=None):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    if u == "ramp":
        src = b.add(library.Clock())
    else:
        src = b.add(library.Constant(u))
    b.connect(src.output_ports[0], blk.input_ports[0])
    port = 1
    for extra in (trigger, value):
        if extra is not None:
            b.connect(b.add(extra).output_ports[0], blk.input_ports[port])
            port += 1
    if start is not None:
        b.connect(b.add(start).output_ports[0], blk.input_ports[port])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf), recorded_signals={"y": blk.output_ports[0]}
    )
    t = np.asarray(r.time)
    keep = np.isclose(t, np.round(t))
    return np.asarray(r.outputs["y"])[keep]


def _pulse():
    """1.0 on [2.5, 4.5): high at the samples t = 3 and t = 4."""
    b = jaxonomy.DiagramBuilder()
    up = b.add(library.Step(0.0, 1.0, 2.5))
    dn = b.add(library.Step(0.0, -1.0, 4.5))
    add = b.add(library.Adder(2))
    b.connect(up.output_ports[0], add.input_ports[0])
    b.connect(dn.output_ports[0], add.input_ports[1])
    b.export_output(add.output_ports[0], name="y")
    return b.build(name="pulse")


I = library.IntegratorDiscrete


def test_methods_on_a_constant():
    np.testing.assert_allclose(_run(I(1.0, 0.0), 1.0), [0, 1, 2, 3, 4])
    np.testing.assert_allclose(
        _run(I(1.0, 0.0, method="backward_euler"), 1.0), [1, 2, 3, 4, 5]
    )
    np.testing.assert_allclose(
        _run(I(1.0, 0.0, method="trapezoidal"), 1.0), [0.5, 1.5, 2.5, 3.5, 4.5]
    )


def test_methods_on_a_ramp():
    # u(t) = t: forward k(k-1)/2, backward k(k+1)/2, trapezoidal k^2/2 (exact).
    np.testing.assert_allclose(_run(I(1.0, 0.0), "ramp"), [0, 0, 1, 3, 6])
    np.testing.assert_allclose(
        _run(I(1.0, 0.0, method="backward_euler"), "ramp"), [0, 1, 3, 6, 10]
    )
    np.testing.assert_allclose(
        _run(I(1.0, 0.0, method="trapezoidal"), "ramp"), [0, 0.5, 2, 4.5, 8]
    )


def test_gain_and_initial_state():
    np.testing.assert_allclose(
        _run(I(1.0, 1.0, method="backward_euler", gain=2.0), 1.0), [3, 5, 7, 9, 11]
    )


def test_limits_saturate_with_each_method():
    np.testing.assert_allclose(
        _run(I(1.0, 0.0, enable_limits=True, upper_limit=2.5), 1.0), [0, 1, 2, 2.5, 2.5]
    )
    np.testing.assert_allclose(
        _run(
            I(1.0, 0.0, method="backward_euler", enable_limits=True, upper_limit=2.5),
            1.0,
        ),
        [1, 2, 2.5, 2.5, 2.5],
    )


@pytest.mark.parametrize(
    "edge, expected",
    [
        ("level", [0, 1, 2, 0, 0, 0, 1]),
        ("rising", [0, 1, 2, 0, 0, 1, 2]),
        ("falling", [0, 1, 2, 3, 4, 0, 0]),
        ("either", [0, 1, 2, 0, 0, 0, 0]),
    ],
)
def test_reset_edges(edge, expected):
    # trigger high at the samples t = 3 and 4, low again at t = 5
    y = _run(
        I(1.0, 0.0, enable_reset=True, reset_edge=edge), 1.0, tf=6.0, trigger=_pulse()
    )
    np.testing.assert_allclose(y, expected)


def test_reset_to_a_value_from_a_port():
    y = _run(
        I(1.0, 0.0, enable_reset=True, enable_external_reset=True, reset_edge="rising"),
        1.0, tf=6.0, trigger=_pulse(), value=library.Constant(10.0),
    )
    np.testing.assert_allclose(y, [0, 1, 2, 10, 10, 11, 12])


def test_start_from_a_port():
    y = _run(
        I(1.0, 0.0, enable_external_initial_state=True), 1.0, tf=2.0,
        start=library.Constant(5.0),
    )
    np.testing.assert_allclose(y, [5, 6, 7])


def test_hold_zeroes_the_input_with_an_implicit_method():
    # hold high at t = 3 and 4: backward Euler adds nothing there.
    y = _run(
        I(1.0, 0.0, method="backward_euler", enable_hold=True), 1.0, tf=6.0,
        trigger=_pulse(),
    )
    np.testing.assert_allclose(y, [1, 2, 3, 3, 3, 4, 5])


def test_bad_method_and_edge_are_refused():
    with pytest.raises(BlockParameterError, match="method"):
        I(1.0, 0.0, method="midpoint")
    with pytest.raises(BlockParameterError, match="reset_edge"):
        I(1.0, 0.0, enable_reset=True, reset_edge="high")
