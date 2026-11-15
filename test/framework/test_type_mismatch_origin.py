# SPDX-License-Identifier: MIT

"""A shape or dtype mismatch names the port the value starts at, the path to
the input that receives it, and that input, as fields a tool can jump to.

The model is a sensor chain: ``sensor_in`` feeds three nested subsystems of
gains (``conditioning``, ``filtering`` with an inner stage, ``scaling``), and
the result reaches ``state_integrator``, whose state has 2 float64 values.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import DtypeMismatchError, ErrorCollector, ShapeMismatchError

pytestmark = pytest.mark.minimal


def _stage(name, gain, inner=False):
    b = jaxonomy.DiagramBuilder()
    g = b.add(lib.Gain(gain, name="gain"))
    b.export_input(g.input_ports[0], "u")
    if inner:
        stage = b.add(_stage(name + "_inner", 1.0))
        b.connect(g.output_ports[0], stage.input_ports[0])
        b.export_output(stage.output_ports[0], "y")
    else:
        b.export_output(g.output_ports[0], "y")
    return b.build(name=name)


def sensor_chain(value):
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(value, name="sensor_in"))
    stages = [b.add(_stage("conditioning", 2.0)), b.add(_stage("filtering", 0.5, inner=True)),
              b.add(_stage("scaling", 3.0))]
    sink = b.add(lib.Integrator(np.zeros(2), name="state_integrator"))
    prev = src.output_ports[0]
    for s in stages:
        b.connect(prev, s.input_ports[0])
        prev = s.output_ports[0]
    b.connect(prev, sink.input_ports[0])
    return b.build(name="sensor_chain")


CASES = {
    "shape": (np.array([1.0, 2.0, 3.0]), ShapeMismatchError),
    "dtype": (np.array([1.0, 2.0], dtype=np.float32), DtypeMismatchError),
}
THROUGH = [
    ["conditioning", "gain"], ["filtering", "gain"], ["filtering", "filtering_inner", "gain"],
    ["scaling", "gain"],
]


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_mismatch_names_its_origin_path_and_receiving_port(case):
    value, error = CASES[case]
    with pytest.raises(error) as info:
        sensor_chain(value).create_context(check_types=True)
    exc = info.value
    # where it was found: the integrator's input
    assert exc.name_path == ["state_integrator"]
    assert (exc.port_direction, exc.port_index) == ("in", 0)
    # where it starts: the source's output
    assert exc.origin.name_path == ["sensor_in"]
    assert (exc.origin.port_direction, exc.origin.port_index) == ("out", 0)
    # the path between, in order, through every stage
    assert exc.path[0] == exc.origin
    assert (exc.path[-1].name_path, exc.path[-1].port_direction) == (["state_integrator"], "in")
    gains = [p.name_path for p in exc.path if p.port_direction == "out"][1:]
    assert gains == THROUGH
    text = str(exc)
    assert "in block state_integrator at input port 0" in text
    assert "the value starts at sensor_in.out[0], through conditioning.gain.out[0]" in text


def test_a_collected_mismatch_is_located_too():
    collector = ErrorCollector()
    sensor_chain(np.array([1.0, 2.0, 3.0])).create_context(check_types=True, error_collector=collector)
    shape = [e for e in collector.errors if isinstance(e, ShapeMismatchError)]
    assert shape and shape[0].origin.name_path == ["sensor_in"]


def test_a_mismatch_made_at_the_block_itself_starts_there():
    """No block upstream carries the bad shape: the receiving port's driver
    is the origin."""
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Constant(np.array([1.0, 2.0]), name="src"))
    mux = b.add(lib.Multiplexer(2, name="mux"))
    sink = b.add(lib.Integrator(np.zeros(2), name="integ"))
    b.connect(src.output_ports[0], mux.input_ports[0])
    b.connect(src.output_ports[0], mux.input_ports[1])
    b.connect(mux.output_ports[0], sink.input_ports[0])
    with pytest.raises(ShapeMismatchError) as info:
        b.build().create_context(check_types=True)
    assert info.value.origin.name_path == ["mux"] and len(info.value.path) == 2
