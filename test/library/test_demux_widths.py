# SPDX-License-Identifier: MIT

"""A demultiplexer with stated, possibly uneven, output widths."""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


def _outputs(blk, u):
    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(np.asarray(u)))
    d_ = b.add(blk)
    b.connect(src.output_ports[0], d_.input_ports[0])
    d = b.build()
    ctx = d.create_context()
    return [np.asarray(d[d_.name].output_ports[i].eval(ctx)) for i in range(len(d_.output_ports))]


def test_uneven_widths():
    outs = _outputs(library.Demux(widths=[1, 3, 2]), [10.0, 11, 12, 13, 14, 15])
    assert [o.shape for o in outs] == [(1,), (3,), (2,)]
    np.testing.assert_array_equal(outs[0], [10.0])
    np.testing.assert_array_equal(outs[1], [11.0, 12.0, 13.0])
    np.testing.assert_array_equal(outs[2], [14.0, 15.0])


def test_n_outputs_may_accompany_widths():
    assert len(library.Demux(2, widths=[2, 2]).output_ports) == 2


def test_default_is_one_element_per_output():
    outs = _outputs(library.Demux(3), [1.0, 2.0, 3.0])
    assert [float(o) for o in outs] == [1.0, 2.0, 3.0]


def test_bad_widths_are_refused():
    with pytest.raises(BlockParameterError, match="positive"):
        library.Demux(widths=[2, 0])
    with pytest.raises(BlockParameterError, match="n_outputs"):
        library.Demux(3, widths=[2, 2])
    with pytest.raises(BlockParameterError, match="needs"):
        library.Demux()


def test_widths_round_trip_through_the_model_format():
    from jaxonomy.dashboard.serialization.from_model_json import load_model_strict
    from jaxonomy.dashboard.serialization.to_model_json import convert

    b = jaxonomy.DiagramBuilder()
    src = b.add(library.Constant(np.arange(6.0), name="src"))
    dm = b.add(library.Demux(widths=[1, 3, 2], name="dm"))
    b.connect(src.output_ports[0], dm.input_ports[0])
    model, _ = convert(b.build(name="root"))
    loaded = load_model_strict(model.to_dict()).diagram
    blk = loaded["dm"]
    ctx = loaded.create_context()
    assert [np.asarray(p.eval(ctx)).shape for p in blk.output_ports] == [(1,), (3,), (2,)]
    np.testing.assert_array_equal(blk.output_ports[2].eval(ctx), [4.0, 5.0])
