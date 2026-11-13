# SPDX-License-Identifier: MIT

"""An estimated frequency response says how far to trust it.

``estimate_frequency_response`` returns the coherence at each frequency and
records on a fixed grid (no buffer to fill); ``compare_frequency_response``
flags where the estimate departs from a linear model while the coherence is
high: a nonlinearity the excitation reaches, not noise.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

# Chirp -> amplitude -> G1 -> Saturate -> G2: G1 attenuates above its corner,
# so the saturation is reached only below a frequency, where
# AMP * |G1(j 2 pi f)| > LIMIT (about 1.73 Hz here).
W1, W2 = 2 * np.pi * 1.0, 2 * np.pi * 3.0
AMP, LIMIT = 2.0, 1.0
T_END = 200.0
GRID_HZ = np.geomspace(0.4, 4.0, 10)
GAIN_TOL_DB, PHASE_TOL_DEG = 0.5, 3.0


def _rig(limit):
    b = jaxonomy.DiagramBuilder()
    chirp = b.add(lib.Chirp(f0=0.05, f1=6.0, stop_time=T_END, name="chirp"))
    amp = b.add(lib.Gain(AMP, name="amp"))
    g1 = b.add(lib.TransferFunction([W1], [1.0, W1], name="g1"))
    sat = b.add(lib.Saturate(upper_limit=limit, lower_limit=-limit, name="sat"))
    g2 = b.add(lib.TransferFunction([W2], [1.0, W2], name="g2"))
    b.connect(chirp.output_ports[0], amp.input_ports[0])
    b.connect(amp.output_ports[0], g1.input_ports[0])
    b.connect(g1.output_ports[0], sat.input_ports[0])
    b.connect(sat.output_ports[0], g2.input_ports[0])
    d = b.build(name="rig")
    return d, d.create_context(), amp.output_ports[0], g2.output_ports[0]


def _linear_model():
    """G2 G1 with the saturation taken as a unit gain."""
    return lib.LinearizedSystem(
        A=jnp.array([[-W1, 0.0], [W2, -W2]]), B=jnp.array([[W1], [0.0]]),
        C=jnp.array([[0.0, 1.0]]), D=jnp.array([[0.0]]), operating_point={},
    )


def _estimate(limit, **options):
    d, ctx, u, y = _rig(limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fre = lib.estimate_frequency_response(
            d, ctx, (0.0, T_END), u, y, GRID_HZ, n_segments=1,
            options=SimulatorOptions(max_major_step_length=0.01, **options),
        )
    return fre, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_a_linear_plant_estimate_is_coherent_and_unflagged():
    fre, warned = _estimate(limit=100.0)  # the limit is never reached
    assert not warned
    assert fre.coherence.shape == GRID_HZ.shape
    assert np.min(np.asarray(fre.coherence)) > 0.99
    cmp = lib.compare_frequency_response(
        fre, _linear_model(), gain_tol_db=GAIN_TOL_DB, phase_tol_deg=PHASE_TOL_DEG
    )
    assert not np.any(cmp.flagged), (cmp.gain_error_db, cmp.phase_error_deg)
    assert not np.any(cmp.low_coherence)


def test_a_saturation_the_excitation_reaches_is_flagged_where_it_saturates():
    fre, warned = _estimate(limit=LIMIT)
    assert not warned
    cmp = lib.compare_frequency_response(
        fre, _linear_model(), gain_tol_db=GAIN_TOL_DB, phase_tol_deg=PHASE_TOL_DEG
    )
    g1 = np.abs(W1 / (2j * np.pi * GRID_HZ + W1))
    deep = AMP * g1 > 1.5 * LIMIT  # well into the saturation
    clear = AMP * g1 < LIMIT  # never reaches it
    assert deep.sum() >= 3 and clear.sum() >= 3
    assert np.all(cmp.flagged[deep]), (GRID_HZ, cmp.gain_error_db)
    assert not np.any(cmp.flagged[clear]), (GRID_HZ, cmp.gain_error_db)
    # The output stays a consistent response to the input: nonlinearity, not noise.
    assert np.all(cmp.coherence > 0.99)


def test_a_disagreement_at_low_coherence_is_not_flagged():
    omegas = 2 * np.pi * np.array([1.0, 2.0, 3.0])
    model = lib.frequency_response(_linear_model(), omegas)
    est = lib.FrequencyResponse(
        omegas=model.omegas, response=np.asarray(model.response) * 0.5,  # -6 dB
        magnitudes=None, phases=None, coherence=np.array([0.99, 0.5, 0.2]),
    )
    cmp = lib.compare_frequency_response(est, model, min_coherence=0.9)
    np.testing.assert_allclose(cmp.gain_error_db, 20 * np.log10(0.5))
    np.testing.assert_array_equal(cmp.flagged, [True, False, False])
    np.testing.assert_array_equal(cmp.low_coherence, [False, True, True])


def test_the_record_is_not_decimated_when_the_solver_takes_many_steps():
    # Tight tolerances make the adaptive solver take several steps per major
    # step: a recording sized from the major steps used to fill and decimate.
    fre, warned = _estimate(limit=100.0, rtol=1e-10, atol=1e-12)
    assert not warned, warned
    assert np.min(np.asarray(fre.coherence)) > 0.99


# A DC motor (L di/dt = v - R i - Ke w, J dw/dt = Kt i - b w - c w|w|) behind
# a +/-12 V limit, swept by a 20 V chirp around the voltage that holds 40 rad/s.
R, L, KT, KE, J, B, DRAG, V_MAX = 2.0, 0.01, 0.1, 0.1, 0.002, 0.001, 5e-5, 12.0


def _motor(v_max):
    b = jaxonomy.DiagramBuilder()
    v_in = b.add(lib.Gain(1.0, name="v_in"))
    drive = v_in
    if v_max is not None:
        drive = b.add(lib.Saturate(upper_limit=v_max, lower_limit=-v_max, name="v_limit"))
        b.connect(v_in.output_ports[0], drive.input_ports[0])
    volts = b.add(lib.Adder(3, operators="+--", name="volts"))
    i = b.add(lib.Integrator(0.0, name="i"))
    w = b.add(lib.Integrator(0.0, name="w"))
    inv_l = b.add(lib.Gain(1.0 / L, name="inv_L"))
    r = b.add(lib.Gain(R, name="R"))
    ke = b.add(lib.Gain(KE, name="Ke"))
    kt = b.add(lib.Gain(KT, name="Kt"))
    friction = b.add(lib.Gain(B, name="b"))
    drag = b.add(lib.FeedthroughBlock(lambda x: DRAG * x * jnp.abs(x), name="drag"))
    torque = b.add(lib.Adder(3, operators="+--", name="torque"))
    inv_j = b.add(lib.Gain(1.0 / J, name="inv_J"))
    for src, dst in [
        (drive, volts.input_ports[0]), (r, volts.input_ports[1]),
        (ke, volts.input_ports[2]), (volts, inv_l.input_ports[0]),
        (inv_l, i.input_ports[0]), (i, r.input_ports[0]), (i, kt.input_ports[0]),
        (kt, torque.input_ports[0]), (friction, torque.input_ports[1]),
        (drag, torque.input_ports[2]), (torque, inv_j.input_ports[0]),
        (inv_j, w.input_ports[0]), (w, ke.input_ports[0]),
        (w, friction.input_ports[0]), (w, drag.input_ports[0]),
    ]:
        b.connect(src.output_ports[0], dst)
    b.export_input(v_in.input_ports[0], "v")
    b.export_output(w.output_ports[0], "omega")
    return b.build(name="motor")


def test_a_chirp_driving_a_motor_into_its_voltage_limit_reaches_its_horizon():
    w_star = 40.0
    i_star = (B * w_star + DRAG * w_star**2) / KT
    v_star = R * i_star + KE * w_star
    t_end, grid_hz = 120.0, np.geomspace(1.0, 6.0, 8)
    b = jaxonomy.DiagramBuilder()
    motor = b.add(_motor(V_MAX))
    chirp = b.add(lib.Chirp(f0=0.2, f1=12.0, stop_time=t_end, name="chirp"))
    amp = b.add(lib.Gain(20.0, name="amp"))
    bias = b.add(lib.Constant(v_star, name="bias"))
    total = b.add(lib.Adder(2, operators="++", name="total"))
    b.connect(chirp.output_ports[0], amp.input_ports[0])
    b.connect(amp.output_ports[0], total.input_ports[0])
    b.connect(bias.output_ports[0], total.input_ports[1])
    b.connect(total.output_ports[0], motor.input_ports[0])
    rig = b.build(name="rig")
    ctx = rig.create_context()
    ctx = ctx.with_continuous_state([jnp.asarray(i_star), jnp.asarray(w_star)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fre = lib.estimate_frequency_response(
            rig, ctx, (0.0, t_end), amp.output_ports[0], motor.output_ports[0],
            grid_hz, n_segments=1,
            options=SimulatorOptions(rtol=1e-6, atol=1e-8, max_major_step_length=0.005),
        )
    # The run reaches 120 s (no early stop) and keeps every sample.
    assert not [w for w in caught if issubclass(w.category, UserWarning)], [
        str(w.message) for w in caught
    ]
    plant = _motor(V_MAX)
    with plant.input_ports[0].fixed(jnp.asarray(v_star)):
        lin = jaxonomy.linearize(
            plant, plant.create_context().with_continuous_state(
                [jnp.asarray(i_star), jnp.asarray(w_star)]
            ),
        )
    cmp = lib.compare_frequency_response(fre, lin, gain_tol_db=0.5, phase_tol_deg=3.0)
    assert np.all(cmp.flagged), cmp.gain_error_db  # the limit is reached at every frequency
