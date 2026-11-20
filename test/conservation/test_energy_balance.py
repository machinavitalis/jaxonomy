# SPDX-License-Identifier: MIT

"""An energy balance closed from recorded signals, shipped in the package.

``jaxonomy.testing.energy_balance`` integrates supplied and delivered power
traces and takes the change in stored energy; the residual of a balance that
holds is the integration error alone. ``assert_conserved`` is importable from
the package, not only from this test tree.
"""

import numpy as np
import pytest

import jaxonomy
import jaxonomy.testing
from jaxonomy import library as lib
from jaxonomy.simulation import ResultsMode, ResultsOptions
from jaxonomy.testing import ConservationViolated, energy_balance

pytestmark = pytest.mark.minimal

V, R, C = 5.0, 100.0, 1e-3  # a capacitor charged through a resistor, tau = 0.1 s


def _charging(t_end=0.5, dt=1e-4):
    # v' = (V - v) / (R C); the current i = (V - v) / R.
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(V, name="V"))
    err = b.add(lib.Adder(2, operators="+-", name="drop"))
    rate = b.add(lib.Gain(1.0 / (R * C), name="rate"))
    cap = b.add(lib.Integrator(0.0, name="v"))
    amps = b.add(lib.Gain(1.0 / R, name="i"))
    b.connect(src.output_ports[0], err.input_ports[0])
    b.connect(cap.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], rate.input_ports[0])
    b.connect(rate.output_ports[0], cap.input_ports[0])
    b.connect(err.output_ports[0], amps.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, t_end),
        recorded_signals={"v": cap.output_ports[0], "i": amps.output_ports[0]},
        results_options=ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=dt),
    )
    return np.asarray(res.time), np.asarray(res.outputs["v"]).ravel(), np.asarray(res.outputs["i"]).ravel()


def test_a_balance_that_holds_closes_to_the_integration_error():
    t, v, i = _charging()
    balance = energy_balance(
        t, supplied={"source": V * i}, delivered={"resistor": R * i**2},
        stored={"capacitor": 0.5 * C * v**2},
    )
    # Half of what the source gives is stored, half burnt: C V^2 (1 - e^-5)...
    assert balance.supplied["source"] == pytest.approx(C * V**2 * (1 - np.exp(-5.0)), rel=1e-6)
    assert balance.relative < 1e-6
    assert balance.assert_closes(1e-5) is balance


def test_a_missing_term_is_the_residual_and_is_named():
    t, v, i = _charging()
    balance = energy_balance(t, supplied={"source": V * i}, delivered={"resistor": R * i**2})
    assert balance.residual == pytest.approx(0.5 * C * v[-1] ** 2, rel=1e-5)
    with pytest.raises(ConservationViolated, match=r"source .* resistor .*residual"):
        balance.assert_closes(1e-3)


def test_a_trace_off_the_time_grid_is_refused_by_name():
    t, v, i = _charging()
    with pytest.raises(ValueError, match="'source'"):
        energy_balance(t, supplied={"source": (V * i)[:-1]})


def test_the_conservation_check_ships_in_the_package():
    assert callable(jaxonomy.testing.assert_conserved)
