"""Complex-signal conversions, against values worked by hand."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library


def _out(block, *consts):
    b = jaxonomy.DiagramBuilder()
    blk = b.add(block)
    for i, c in enumerate(consts):
        src = b.add(library.Constant(c, name=f"c{i}"))
        b.connect(src.output_ports[0], blk.input_ports[i])
    d = b.build()
    ctx = d.create_context()
    return [np.asarray(blk.output_ports[k].eval(ctx)) for k in range(len(blk.output_ports))]


def test_real_imag_to_complex():
    (z,) = _out(library.RealImagToComplex(name="b"), 3.0, 4.0)
    assert z == 3.0 + 4.0j
    assert np.iscomplexobj(z)


def test_complex_to_real_imag():
    re, im = _out(library.ComplexToRealImag(name="b"), 3.0 - 2.0j)
    assert re == 3.0 and im == -2.0


def test_magnitude_angle_to_complex():
    (z,) = _out(library.MagnitudeAngleToComplex(name="b"), 2.0, np.pi / 2)
    assert z == pytest.approx(2.0j, abs=1e-12)


def test_complex_to_magnitude_angle():
    mag, ang = _out(library.ComplexToMagnitudeAngle(name="b"), 3.0 + 4.0j)
    assert mag == pytest.approx(5.0)
    assert ang == pytest.approx(np.arctan2(4.0, 3.0))
    # second quadrant: the angle keeps its quadrant
    _, ang = _out(library.ComplexToMagnitudeAngle(name="b"), -1.0 + 1.0j)
    assert ang == pytest.approx(3 * np.pi / 4)


def test_vectors_convert_elementwise():
    (z,) = _out(
        library.RealImagToComplex(name="b"), np.array([1.0, 0.0]), np.array([0.0, 2.0])
    )
    assert np.allclose(z, [1.0, 2.0j])


def test_a_round_trip_through_both_pairs_returns_the_parts():
    b = jaxonomy.DiagramBuilder()
    re = b.add(library.Constant(np.array([1.0, -2.0]), name="re"))
    im = b.add(library.Constant(np.array([0.5, 3.0]), name="im"))
    to_c = b.add(library.RealImagToComplex(name="to_c"))
    polar = b.add(library.ComplexToMagnitudeAngle(name="polar"))
    back = b.add(library.MagnitudeAngleToComplex(name="back"))
    parts = b.add(library.ComplexToRealImag(name="parts"))
    b.connect(re.output_ports[0], to_c.input_ports[0])
    b.connect(im.output_ports[0], to_c.input_ports[1])
    b.connect(to_c.output_ports[0], polar.input_ports[0])
    b.connect(polar.output_ports[0], back.input_ports[0])
    b.connect(polar.output_ports[1], back.input_ports[1])
    b.connect(back.output_ports[0], parts.input_ports[0])
    d = b.build()
    ctx = d.create_context()
    assert np.allclose(parts.output_ports[0].eval(ctx), [1.0, -2.0])
    assert np.allclose(parts.output_ports[1].eval(ctx), [0.5, 3.0])


def test_a_complex_signal_records_through_a_simulation():
    b = jaxonomy.DiagramBuilder()
    re = b.add(library.Constant(1.0, name="re"))
    im = b.add(library.Constant(2.0, name="im"))
    z = b.add(library.RealImagToComplex(name="z"))
    b.connect(re.output_ports[0], z.input_ports[0])
    b.connect(im.output_ports[0], z.input_ports[1])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.0), recorded_signals={"z": z.output_ports[0]}
    )
    assert np.allclose(np.asarray(res.outputs["z"]), 1.0 + 2.0j)
