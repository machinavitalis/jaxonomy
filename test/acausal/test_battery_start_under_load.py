# SPDX-License-Identifier: MIT

"""A battery cell under load at the first instant.

Each expected voltage is the closed form of the component's own equations with
the RC pair relaxed at ``t = 0``: ``V = OCV(soc) - R i - u`` and
``u' = i / Cp - u / (Rp Cp)``, with ``i`` the discharge current.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, SimulatorOptions, library
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv, battery
from jaxonomy.acausal import electrical as elec

R, RP, CP = 0.1, 0.2, 50.0
TAU = RP * CP
SOC0 = 0.5
VOLTS_TOL = 1e-5  # V
T_STEP, T_END = 5.0, 10.0


def _run(make_cell, load, t_end=T_END, ports=("v", "soc", "rc")):
    """Simulate one cell on a load; return the compiled network and signals.

    ``load`` is a source block of the discharge current (A), or a resistance.
    """
    ev, ad = EqnEnv(), AcausalDiagram()
    cell = make_cell(ev)
    volts = elec.VoltageSensor(ev, name="volts")
    gnd = elec.Ground(ev, name="gnd")
    if isinstance(load, float):
        part = elec.Resistor(ev, name="load", R=load)
    else:
        part = elec.CurrentSource(ev, name="load", enable_current_port=True)
    ad.connect(cell, "n", gnd, "p")
    ad.connect(volts, "p", cell, "p")
    ad.connect(volts, "n", cell, "n")
    ad.connect(cell, "p", part, "p")
    ad.connect(cell, "n", part, "n")
    network = AcausalCompiler(ev, ad)(name="pack")

    builder = DiagramBuilder()
    builder.add(network)

    def output(component, port):
        symbol = component.get_sym_by_port_name(port)
        return network.output_ports[network.outsym_to_portid[symbol]]

    if not isinstance(load, float):
        source = builder.add(load)
        symbol = part.get_sym_by_port_name("i")
        builder.connect(
            source.output_ports[0],
            network.input_ports[network.insym_to_portid[symbol]],
        )
    names = {
        "v": (volts, "v"),
        "soc": (cell, "soc"),
        "rc": (cell, "v_rc" if isinstance(cell, battery.BatteryCellECM) else "Up"),
        "ocv": (cell, "ocv"),
    }
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=SimulatorOptions(
            math_backend="jax", ode_solver_method="bdf", rtol=1e-8, atol=1e-10
        ),
        recorded_signals={key: output(*names[key]) for key in ports},
    )
    signals = {key: np.asarray(value) for key, value in results.outputs.items()}
    signals["t"] = np.asarray(results.time)
    return network, signals


def _battery(ocv, soc_fixed=True, amp_hours=100.0):
    return lambda ev: elec.Battery(
        ev,
        name="cell",
        AH=amp_hours,
        OCV_soc=[0.0, 1.0],
        OCV_volts=list(ocv),
        R=R,
        Rp=RP,
        Cp=CP,
        initial_soc=SOC0,
        initial_soc_fixed=soc_fixed,
        enable_soc_port=True,
        enable_Up_port=True,
        enable_ocv_port=True,
    )


def _two_levels(t, first, second):
    """Polarisation and charge drawn for ``first`` A, then ``second`` A."""
    after = np.maximum(t - T_STEP, 0.0)
    before = np.minimum(t, T_STEP)
    u_step = RP * first * (1.0 - np.exp(-T_STEP / TAU))
    u = np.where(
        t < T_STEP,
        RP * first * (1.0 - np.exp(-t / TAU)),
        RP * second + (u_step - RP * second) * np.exp(-after / TAU),
    )
    current = np.where(t < T_STEP, first, second)
    return current, u, first * before + second * after


def _away_from_the_step(signals):
    return np.abs(signals["t"] - T_STEP) > 1e-6


def _assert_relaxed_start(network, signals):
    assert network.chosen_starts == ()
    assert signals["soc"][0] == pytest.approx(SOC0, abs=1e-12)
    assert signals["rc"][0] == pytest.approx(0.0, abs=1e-12)


def test_a_step_load_reads_the_series_drop_from_the_start():
    network, signals = _run(
        _battery((16.0, 16.0)),
        library.Step(start_value=10.0, end_value=25.0, step_time=T_STEP),
    )
    _assert_relaxed_start(network, signals)
    assert signals["v"][0] == pytest.approx(15.0, abs=VOLTS_TOL)

    t = signals["t"]
    current, u, _ = _two_levels(t, 10.0, 25.0)
    keep = _away_from_the_step(signals)
    assert t[-1] == pytest.approx(T_END) and keep.sum() > 20
    np.testing.assert_allclose(
        signals["v"][keep], (16.0 - R * current - u)[keep], rtol=0, atol=VOLTS_TOL
    )


def test_a_load_that_changes_sign_follows_the_closed_form():
    network, signals = _run(
        _battery((10.0, 15.0), amp_hours=1.0),
        library.Step(start_value=10.0, end_value=-10.0, step_time=T_STEP),
    )
    _assert_relaxed_start(network, signals)

    t = signals["t"]
    current, u, charge = _two_levels(t, 10.0, -10.0)
    ocv = 10.0 + 5.0 * (SOC0 - charge / 3600.0)
    keep = _away_from_the_step(signals)
    assert current[0] > 0 > current[-1]
    np.testing.assert_allclose(
        signals["v"][keep], (ocv - R * current - u)[keep], rtol=0, atol=VOLTS_TOL
    )


def test_a_load_through_a_resistor_follows_the_closed_form():
    load = 1.0
    network, signals = _run(_battery((16.0, 16.0)), load)
    _assert_relaxed_start(network, signals)
    assert signals["v"][0] == pytest.approx(16.0 * load / (R + load), abs=VOLTS_TOL)

    t = signals["t"]
    rate = 1.0 / ((R + load) * CP) + 1.0 / (RP * CP)
    u = 16.0 * RP / (R + load + RP) * (1.0 - np.exp(-rate * t))
    np.testing.assert_allclose(
        signals["v"], (16.0 - u) * load / (R + load), rtol=0, atol=VOLTS_TOL
    )


def test_a_free_soc_start_stays_where_the_compiler_holds_it():
    """On this table the one start still to choose is the state of charge."""
    network, signals = _run(
        _battery((10.0, 15.0), soc_fixed=False),
        library.Constant(10.0),
        t_end=1.0,
    )
    assert [start.variable for start in network.chosen_starts] == ["cell_SOC"]
    assert signals["soc"][0] == pytest.approx(SOC0, abs=1e-12)
    assert signals["v"][0] == pytest.approx(12.5 - R * 10.0, abs=VOLTS_TOL)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="with initial_soc free the compiler may hold the terminal voltage's "
    "open-circuit guess and move the state of charge instead",
)
def test_a_free_soc_start_is_not_moved_to_hide_the_series_drop():
    _, signals = _run(
        _battery((3.0, 4.2), soc_fixed=False), library.Constant(10.0), t_end=0.01
    )
    assert signals["soc"][0] == pytest.approx(SOC0, abs=1e-6)
    assert signals["v"][0] == pytest.approx(3.6 - R * 10.0, abs=VOLTS_TOL)


def _ecm_cell(**kwargs):
    return lambda ev: battery.BatteryCellECM(
        ev,
        name="cell",
        R0=R,
        R1=RP,
        C1=CP,
        capacity_Ah=100.0,
        ocv_soc=(0.0, 1.0),
        ocv_volts=(16.0, 16.0),
        initial_soc=SOC0,
        initial_soc_fixed=True,
        enable_soc_port=True,
        enable_v_rc_port=True,
        **kwargs,
    )


def test_an_ecm_cell_with_a_fixed_rc_start_reads_the_series_drop():
    network, signals = _run(
        _ecm_cell(initial_v_rc_fixed=True), library.Constant(10.0), t_end=1.0
    )
    _assert_relaxed_start(network, signals)
    assert signals["v"][0] == pytest.approx(15.0, abs=VOLTS_TOL)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="initial_v_rc_fixed defaults to False, and the compiler then holds "
    "the terminal voltage's open-circuit guess instead",
)
def test_an_ecm_cell_with_default_starts_reads_the_series_drop():
    _, signals = _run(_ecm_cell(), library.Constant(10.0), t_end=0.01)
    assert signals["v"][0] == pytest.approx(15.0, abs=VOLTS_TOL)


@pytest.mark.parametrize("current, beyond, held", [(10.0, -1.0, 10.0), (-10.0, 1.0, 15.0)])
def test_the_state_of_charge_is_not_bounded(current, beyond, held):
    """It runs past empty or full; the open-circuit table holds its end value."""
    _, signals = _run(
        _battery((10.0, 15.0), amp_hours=0.001),
        library.Constant(current),
        t_end=1.0,
        ports=("soc", "ocv"),
    )
    expected = SOC0 - current / 3.6
    assert expected * beyond > 0 and (expected < 0.0 or expected > 1.0)
    assert signals["soc"][-1] == pytest.approx(expected, rel=1e-6)
    assert signals["ocv"][-1] == pytest.approx(held, abs=1e-9)
