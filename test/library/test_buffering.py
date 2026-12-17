"""Buffer and Unbuffer on a counting signal u(k) = k + 1 sampled at dt = 0.5."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

DT = 0.5


def _counter(b):
    # u(t) = 1 + 2 t, so the k-th sample (t = k DT) is k + 1 exactly
    return b.add(library.Ramp(start_value=1.0, slope=2.0, start_time=0.0, name="u"))


def _held(res, name, when):
    """Value of a piecewise-constant recorded signal just after time `when`."""
    t = np.asarray(res.time)
    return np.asarray(res.outputs[name])[np.searchsorted(t, when, side="right") - 1]


def _buffered(frame_size, overlap, tf):
    b = jaxonomy.DiagramBuilder()
    u = _counter(b)
    buf = b.add(library.Buffer(frame_size, overlap=overlap, dt=DT, name="buf"))
    b.connect(u.output_ports[0], buf.input_ports[0])
    d = b.build()
    return jaxonomy.simulate(
        d, d.create_context(), (0.0, tf),
        options=jaxonomy.SimulatorOptions(max_major_step_length=DT / 5),
        recorded_signals={"frame": buf.output_ports[0], "valid": buf.output_ports[1]},
    )


def test_frames_of_four_with_no_overlap():
    res = _buffered(4, 0, tf=4.75)
    # first frame once 4 samples are in (tick k = 3, t = 1.5), then every 4
    assert np.allclose(_held(res, "frame", 1.25), 0.0)
    assert np.allclose(_held(res, "frame", 1.75), [1, 2, 3, 4])
    assert np.allclose(_held(res, "frame", 3.25), [1, 2, 3, 4])
    assert np.allclose(_held(res, "frame", 3.75), [5, 6, 7, 8])


def test_overlap_of_two_advances_by_two_samples():
    res = _buffered(4, 2, tf=3.75)
    assert np.allclose(_held(res, "frame", 1.75), [1, 2, 3, 4])
    assert np.allclose(_held(res, "frame", 2.25), [1, 2, 3, 4])
    assert np.allclose(_held(res, "frame", 2.75), [3, 4, 5, 6])
    assert np.allclose(_held(res, "frame", 3.75), [5, 6, 7, 8])


def test_valid_is_true_for_one_period_after_each_new_frame():
    res = _buffered(4, 2, tf=3.75)
    assert not _held(res, "valid", 1.25)
    assert _held(res, "valid", 1.75)
    assert not _held(res, "valid", 2.25)
    assert _held(res, "valid", 2.75)


def test_a_vector_signal_buffers_to_a_matrix_frame():
    b = jaxonomy.DiagramBuilder()
    u = b.add(library.Ramp(start_value=np.array([1.0, -1.0]), slope=np.array([2.0, -2.0]), start_time=0.0, name="u"))
    buf = b.add(library.Buffer(3, dt=DT, signal_shape=(2,), name="buf"))
    b.connect(u.output_ports[0], buf.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 1.75),
        options=jaxonomy.SimulatorOptions(max_major_step_length=DT / 5),
        recorded_signals={"frame": buf.output_ports[0]},
    )
    assert np.allclose(
        _held(res, "frame", 1.25), [[1, -1], [2, -2], [3, -3]]
    )


def test_unbuffer_steps_through_each_frame():
    b = jaxonomy.DiagramBuilder()
    frame = b.add(library.Constant(np.array([5.0, 6.0, 7.0]), name="f"))
    ub = b.add(library.Unbuffer(3, dt=DT, name="ub"))
    b.connect(frame.output_ports[0], ub.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 3.25),
        options=jaxonomy.SimulatorOptions(max_major_step_length=DT / 5),
        recorded_signals={"y": ub.output_ports[0]},
    )
    ticks = [0.25 + 0.5 * k for k in range(7)]
    assert [float(_held(res, "y", t)) for t in ticks] == [5, 6, 7, 5, 6, 7, 5]


def test_buffer_then_unbuffer_returns_the_signal_a_frame_later():
    # Buffer completes frame j after tick 4j + 3; Unbuffer takes it at its tick
    # 4 (j + 1), reading the value held since then.  y(k) = u(k - 4) = k - 3.
    b = jaxonomy.DiagramBuilder()
    u = _counter(b)
    buf = b.add(library.Buffer(4, dt=DT, name="buf"))
    ub = b.add(library.Unbuffer(4, dt=DT, name="ub"))
    b.connect(u.output_ports[0], buf.input_ports[0])
    b.connect(buf.output_ports[0], ub.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d, d.create_context(), (0.0, 5.25),
        options=jaxonomy.SimulatorOptions(max_major_step_length=DT / 5),
        recorded_signals={"y": ub.output_ports[0]},
    )
    for k in range(4, 10):
        assert float(_held(res, "y", DT * k + 0.25)) == k - 3


def test_bad_arguments_are_rejected():
    with pytest.raises(BlockParameterError):
        library.Buffer(4, overlap=4)
    with pytest.raises(BlockParameterError):
        library.Buffer(4, overlap=-1)
    with pytest.raises(BlockParameterError):
        library.Unbuffer(0)
