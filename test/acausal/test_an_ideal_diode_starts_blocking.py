# SPDX-License-Identifier: MIT

"""An ideal diode in series with a resistor and an empty capacitor, its source
at 0 V at the first instant, starts blocking: its mode is read from its own
unknown when the starting values are solved, as the run reads it, and is not
held at a placeholder."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


@pytest.mark.parametrize("sensors", [False, True], ids=["bare", "with_voltmeters"])
def test_an_ideal_diode_starts_blocking(sensors):
    # With voltmeters the network keeps more unknowns than knowns; bare, as
    # many: the starting values do not depend on that.
    ev = EqnEnv()
    ad = AcausalDiagram()
    src = elec.VoltageSource(ev, name="src", enable_voltage_port=True)
    diode = elec.IdealDiode(ev, name="diode")
    amps = elec.CurrentSensor(ev, name="amps")
    r = elec.Resistor(ev, name="r", R=1.0)
    c = elec.Capacitor(ev, name="c", initial_voltage=0.0, initial_voltage_fixed=True)
    gnd = elec.Ground(ev, name="gnd")
    ad.connect(src, "p", diode, "p")
    ad.connect(diode, "n", amps, "n")
    ad.connect(amps, "p", r, "n")
    ad.connect(r, "p", c, "p")
    ad.connect(c, "n", src, "n")
    ad.connect(src, "n", gnd, "p")
    if sensors:
        for i, (a, pa, b, pb) in enumerate(
            [(diode, "p", diode, "n"), (c, "p", c, "n"), (r, "n", c, "n"), (diode, "p", gnd, "p")]
        ):
            v = elec.VoltageSensor(ev, name=f"v{i}")
            ad.connect(a, pa, v, "p")
            ad.connect(b, pb, v, "n")
    net = AcausalCompiler(ev, ad)(name="net")

    builder = jaxonomy.DiagramBuilder()
    net = builder.add(net)
    sine = builder.add(lib.Sine(frequency=10.0, amplitude=10.0))
    builder.connect(sine.output_ports[0], net.input_ports[0])
    diagram = builder.build()
    port = net.output_ports[net.outsym_to_portid[amps.get_sym_by_port_name("i")]]
    results = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, 0.01), recorded_signals={"i": port}
    )
    i = np.asarray(results.outputs["i"])
    assert abs(i[0]) < 1e-6
