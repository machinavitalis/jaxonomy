# SPDX-License-Identifier: MIT

"""A dead zone with separate lower and upper values."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal

U = [-2.0, -1.0, 0.0, 2.0, 3.0, 4.0]


def _out(blk, u):
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(np.asarray(u)))
    z = b.add(blk)
    b.connect(src.output_ports[0], z.input_ports[0])
    d = b.build()
    return np.asarray(d[z.name].output_ports[0].eval(d.create_context()))


def test_band_between_two_values_is_zero_strictly_inside():
    # (-1, 3): the edges themselves pass through, as at +-half_range.
    np.testing.assert_allclose(
        _out(library.DeadZone(lower_value=-1.0, upper_value=3.0), U),
        [-2.0, -1.0, 0.0, 0.0, 3.0, 4.0],
    )


def test_shifted_output_measures_from_each_edge():
    np.testing.assert_allclose(
        _out(
            library.DeadZone(lower_value=-1.0, upper_value=3.0, output_shifted=True), U
        ),
        [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )


def test_one_edge_given_the_other_follows_half_range():
    # lower -3, upper = +half_range = 2
    np.testing.assert_allclose(
        _out(library.DeadZone(half_range=2.0, lower_value=-3.0), U),
        [0.0, 0.0, 0.0, 2.0, 3.0, 4.0],
    )


def test_symmetric_use_is_unchanged():
    np.testing.assert_allclose(
        _out(library.DeadZone(half_range=1.5), U), [-2.0, 0.0, 0.0, 2.0, 3.0, 4.0]
    )


def test_bad_band_is_refused():
    with pytest.raises(BlockParameterError, match="below"):
        library.DeadZone(lower_value=2.0, upper_value=1.0)
    with pytest.raises(BlockParameterError, match="smooth"):
        library.DeadZone(mode="smooth", lower_value=-1.0)


@pytest.mark.parametrize("shifted, expected", [(True, 2.0), (False, 6.0)])
def test_the_upper_edge_is_located_ahead_of_an_integrator(shifted, expected):
    # u = t on [0, 4] through a band (-0.5, 2): the output starts at t = 2, as
    # t - 2 (shifted, area 2) or as t (area 6); the jump is found by an event.
    b = jaxonomy.DiagramBuilder()
    clk = b.add(library.Clock())
    z = b.add(
        library.DeadZone(lower_value=-0.5, upper_value=2.0, output_shifted=shifted)
    )
    integ = b.add(library.Integrator(0.0))
    b.connect(clk.output_ports[0], z.input_ports[0])
    b.connect(z.output_ports[0], integ.input_ports[0])
    d = b.build()
    r = jaxonomy.simulate(
        d, d.create_context(), (0.0, 4.0), recorded_signals={"x": integ.output_ports[0]},
        options=jaxonomy.SimulatorOptions(rtol=1e-8, atol=1e-10),
    )
    # The band is open at 2, where the unshifted output is t (the edge value).
    np.testing.assert_allclose(np.asarray(r.outputs["x"])[-1], expected, rtol=1e-5)
