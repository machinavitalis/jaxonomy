# SPDX-License-Identifier: MIT

"""A sensor's flag of a fresh sample, for a reader that samples faster.

``Sensor``'s ``valid`` is held between its ticks, so a 100 Hz filter reading
a 5 Hz sensor sees one measurement as valid on 20 of its ticks.
``Sensor(fresh_output=True)`` adds an output ``fresh``: True at the sensor's
own tick when that tick delivers a new measurement, False between ticks and
on a lost sample, so the faster reader fuses each measurement once.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib

pytestmark = pytest.mark.minimal


def _fast_reader(**sensor):
    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Ramp(start_time=0.0, name="u"))
    s = b.add(lib.Sensor(dt=0.2, seed=3, fresh_output=True, name="s", **sensor))
    # A 100 Hz reader of the flags and the measurement.
    reads = {k: b.add(lib.ZeroOrderHold(dt=0.01, name=f"read_{k}")) for k in ("y", "valid", "fresh")}
    b.connect(u.output_ports[0], s.input_ports[0])
    ports = {p.name: p for p in s.output_ports}
    for k, z in reads.items():
        b.connect(ports[k], z.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 2.0),
                            recorded_signals={k: z.output_ports[0] for k, z in reads.items()})
    t = np.asarray(res.time)
    # One row per reader tick: the last row recorded at each 10 ms instant.
    ticks = np.round(t / 0.01).astype(int)
    last = np.r_[ticks[1:] != ticks[:-1], True]
    return {k: np.asarray(v).ravel()[last] for k, v in res.outputs.items()}, ticks[last]


def test_a_fresh_sample_is_read_once_by_a_faster_reader():
    out, ticks = _fast_reader()
    fresh = out["fresh"].astype(bool)
    # True on the sensor's ticks (every 20th reader tick) and nowhere else.
    assert np.array_equal(np.flatnonzero(fresh), np.flatnonzero(ticks % 20 == 0))
    # Held valid reads True on every reader tick.
    assert out["valid"].astype(bool).all()
    # Each fresh read carries the measurement taken at that tick.
    np.testing.assert_allclose(out["y"][fresh], ticks[fresh] * 0.01, atol=1e-12)


def test_a_lost_sample_is_not_fresh():
    out, ticks = _fast_reader(dropout_probability=0.5)
    fresh, valid = out["fresh"].astype(bool), out["valid"].astype(bool)
    on_tick = ticks % 20 == 0
    assert np.array_equal(fresh, on_tick & valid)
    assert (on_tick & ~valid).any()  # at this seed some samples are lost


def test_without_the_option_the_sensor_keeps_two_outputs():
    assert [p.name for p in lib.Sensor(dt=0.2, seed=0).output_ports] == ["y", "valid"]


def test_the_fresh_output_round_trips_through_a_model_document():
    import json

    from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Constant(1.0, name="u"))
    s = b.add(lib.Sensor(dt=0.2, seed=3, fresh_output=True, name="s"))
    b.connect(u.output_ports[0], s.input_ports[0])
    model, _ = convert(b.build(name="root"))
    doc = model.to_dict()
    for loader in (load_model, load_model_strict):
        again = loader(json.loads(json.dumps(doc))).diagram
        assert [p.name for p in again["s"].output_ports] == ["y", "valid", "fresh"]


def test_a_faster_block_reads_the_flag_under_the_strict_rate_check():
    from jaxonomy.simulation import SimulatorOptions
    from jaxonomy.simulation.rate_groups import RateMismatchError

    def run(port):
        b = jaxonomy.DiagramBuilder()
        u = b.add(lib.Ramp(start_time=0.0, name="u"))
        s = b.add(lib.Sensor(dt=0.2, seed=3, fresh_output=True, name="s"))
        fast = b.add(lib.UnitDelay(0.01, False if port == 2 else 0.0, name="fast"))
        b.connect(u.output_ports[0], s.input_ports[0])
        b.connect(s.output_ports[port], fast.input_ports[0])
        d = b.build()
        jaxonomy.simulate(d, d.create_context(), (0.0, 0.5),
                          options=SimulatorOptions(check_rate_transitions="error"))

    run(2)  # fresh: made to be read faster
    with pytest.raises(RateMismatchError):
        run(0)  # y: a held 5 Hz signal, still a crossing to hold


def test_a_flag_passed_on_through_a_memoryless_block_is_still_read_at_any_rate():
    from jaxonomy.simulation import SimulatorOptions

    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Ramp(start_time=0.0, name="u"))
    s = b.add(lib.Sensor(dt=0.2, seed=3, fresh_output=True, name="s"))
    mux = b.add(lib.Multiplexer(2, name="valid"))
    fast = b.add(lib.UnitDelay(0.01, np.zeros(2, dtype=bool), name="fast"))
    b.connect(u.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[2], mux.input_ports[0])
    b.connect(s.output_ports[2], mux.input_ports[1])
    b.connect(mux.output_ports[0], fast.input_ports[0])
    d = b.build()
    jaxonomy.simulate(d, d.create_context(), (0.0, 0.5),
                      options=SimulatorOptions(check_rate_transitions="error"))


@pytest.mark.parametrize("shape, seed", [((), None), ((2,), 4)])
def test_a_sensor_exports_to_itself_through_both_loaders(shape, seed):
    import json

    from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    b = jaxonomy.DiagramBuilder()
    u = b.add(lib.Constant(np.ones(shape), name="u"))
    s = b.add(lib.Sensor(dt=0.2, noise_density=0.1, shape=shape, seed=seed, fresh_output=True, name="s"))
    b.connect(u.output_ports[0], s.input_ports[0])
    model, _ = convert(b.build(name="root"))
    first = json.dumps(model.to_dict())
    for loader in (load_model, load_model_strict):
        again, _ = convert(loader(json.loads(first)).diagram)
        assert json.dumps(again.to_dict()) == first


def test_a_sensor_whose_fresh_flag_a_faster_filter_reads_stays_its_sampler():
    from jaxonomy.simulation.rate_groups import _find_rate_crossings, detect_rate_mismatches

    def _continuous(b):
        one = b.add(lib.Constant(1.0, name="one"))
        x = b.add(lib.Integrator(0.0, name="position"))
        b.connect(one.output_ports[0], x.input_ports[0])
        return x.output_ports[0]

    b = jaxonomy.DiagramBuilder()
    signal = _continuous(b)
    gps = b.add(lib.Sensor(1.0, seed=0, fresh_output=True, name="gps"))
    rt = b.add(lib.RateTransition(input_dt=1.0, output_dt=1e-2, name="gps_to_100hz"))
    value = b.add(lib.UnitDelay(1e-2, 0.0, name="value"))
    flag = b.add(lib.UnitDelay(1e-2, False, name="flag"))
    b.connect(signal, gps.input_ports[0])
    b.connect(gps.output_ports[0], rt.input_ports[0])
    b.connect(rt.output_ports[0], value.input_ports[0])
    b.connect(gps.output_ports[2], flag.input_ports[0])
    d = b.build()
    d.create_context()
    assert detect_rate_mismatches(d, on_mismatch="collect") == []
    bridged = []
    _find_rate_crossings(d.connection_map, bridged=bridged)
    assert ("gps", "position") in {(dst[0].name, src[0].name) for dst, src in bridged}
    from jaxonomy.simulation import SimulatorOptions

    jaxonomy.simulate(d, d.create_context(), (0.0, 2.0),
                      options=SimulatorOptions(check_rate_transitions="error"))
