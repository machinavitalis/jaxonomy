"""CrossingDetector: crossing times of sin(2 pi t) through an offset."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError


def _run(direction, offset=0.0, tf=2.25):
    b = jaxonomy.DiagramBuilder()
    s = b.add(library.Sine(frequency=2 * np.pi, name="s"))  # sin(2 pi t)
    cd = b.add(
        library.CrossingDetector(offset=offset, direction=direction, name="cd")
    )
    b.connect(s.output_ports[0], cd.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=jaxonomy.SimulatorOptions(
            rtol=1e-9, atol=1e-11, max_major_step_length=0.05
        ),
        recorded_signals={
            "crossed": cd.output_ports[0],
            "count": cd.output_ports[1],
            "last": cd.output_ports[2],
        },
    )
    return {k: np.asarray(v) for k, v in res.outputs.items()}, np.asarray(res.time)


def test_rising_crossings_of_zero():
    # sin rises through 0 at t = 0 (start; no crossing), 1, 2
    out, t = _run("rising")
    assert out["count"][-1] == 2
    assert out["last"][-1] == pytest.approx(2.0, abs=1e-6)


def test_falling_crossings_of_zero():
    # falls through 0 at t = 0.5, 1.5
    out, t = _run("falling")
    assert out["count"][-1] == 2
    assert out["last"][-1] == pytest.approx(1.5, abs=1e-6)


def test_either_counts_both_directions():
    out, t = _run("either")
    assert out["count"][-1] == 4  # 0.5, 1, 1.5, 2


def test_crossing_an_offset_is_located_at_the_exact_time():
    # sin(2 pi t) = 0.5 rising at t = 1/12 and falling at 5/12, then +1
    out, t = _run("either", offset=0.5, tf=1.0)
    assert out["count"][-1] == 2
    assert out["last"][-1] == pytest.approx(5.0 / 12.0, abs=1e-6)
    rising, _ = _run("rising", offset=0.5, tf=1.0)
    assert rising["last"][-1] == pytest.approx(1.0 / 12.0, abs=1e-6)


def test_the_flag_is_true_only_at_the_crossing_instant():
    out, t = _run("rising", tf=1.5)
    flagged = t[out["crossed"].astype(bool)]
    assert len(flagged) >= 1
    assert np.allclose(flagged, 1.0, atol=1e-6)


def test_direction_is_validated():
    with pytest.raises(BlockParameterError):
        library.CrossingDetector(direction="up")
