# SPDX-License-Identifier: MIT

"""A current source charging a capacitor, with and without a current sensor."""

import pytest

from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal.error import AcausalModelError


def _compile(source_first, sensor):
    """Wire one loop and compile it; the circuit is the same either way."""
    ev, ad = EqnEnv(), AcausalDiagram()
    source = elec.CurrentSource(ev, name="load", enable_current_port=True)
    cap = elec.Capacitor(ev, name="cap", C=1.0, initial_voltage_fixed=True)
    gnd = elec.Ground(ev, name="gnd")
    top = [(source, "p", cap, "p")]
    if sensor:
        amps = elec.CurrentSensor(ev, name="amps")
        top = [(source, "p", amps, "p"), (amps, "n", cap, "p")]
    links = top + [(cap, "n", source, "n"), (source, "n", gnd, "p")]
    if not source_first:
        links = [links[-1]] + links[:-1]
    for link in links:
        ad.connect(*link)
    return AcausalCompiler(ev, ad)(name="net")


@pytest.mark.parametrize("sensor", [False, True])
def test_the_loop_compiles_with_the_ground_connected_first(sensor):
    assert _compile(source_first=False, sensor=sensor).chosen_starts == ()


@pytest.mark.xfail(
    strict=True,
    raises=AcausalModelError,
    reason="alias elimination rejects the loop, or leaves it with no state, "
    "for some orders of connect()",
)
@pytest.mark.parametrize("sensor", [False, True])
def test_the_loop_compiles_with_the_ground_connected_last(sensor):
    _compile(source_first=True, sensor=sensor)
