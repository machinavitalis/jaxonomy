# SPDX-License-Identifier: MIT

"""A unit delay holds its initial value for one period, then the first input."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library

pytestmark = pytest.mark.minimal


def test_output_is_x0_then_u0_then_u1():
    # u(t) = t, period 1, x0 = -1: y = x0 on [0, 1), u(0) = 0 on [1, 2),
    # u(1) = 1 on [2, 3), ...
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    ud = b.add(library.UnitDelay(1.0, -1.0))
    b.connect(clk.output_ports[0], ud.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 4.0), recorded_signals={"y": ud.output_ports[0]}
    )
    np.testing.assert_allclose(np.asarray(r.time), [0, 1, 2, 3, 4])
    np.testing.assert_allclose(np.asarray(r.outputs["y"]), [-1, 0, 1, 2, 3])
