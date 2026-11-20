# SPDX-License-Identifier: MIT
"""A group's port names survive a save and a load.

A group's ports are named where its diagram exports them, either directly
(``export_input(port, "current")``) or through an ``IOPort`` block. The
exporter writes the names on the group's node; both loaders give the loaded
group's ports those names, so a document reloads with the ports it was saved
with and ``save -> load -> save`` returns the same bytes.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization.from_model_json import (
    load_model,
    load_model_strict,
)
from jaxonomy.dashboard.serialization.to_model_json import convert

pytestmark = pytest.mark.minimal

LOADERS = pytest.mark.parametrize(
    "loader", [load_model, load_model_strict], ids=["permissive", "strict"]
)


def _cell_exported_directly():
    """A cell whose ports are exported from the blocks that use them."""
    b = DiagramBuilder()
    gain = b.add(library.Gain(gain=3.0, name="gain"))
    integ = b.add(library.Integrator(initial_state=0.5, name="integ"))
    b.connect(gain.output_ports[0], integ.input_ports[0])
    b.export_input(gain.input_ports[0], "current")
    b.export_output(integ.output_ports[0], "charge")
    b.export_output(gain.output_ports[0], "scaled")
    return b.build(name="cell")


def _cell_with_ioports():
    """The same cell, its ports given as IOPort blocks."""
    b = DiagramBuilder()
    current = b.add(library.IOPort(name="current"))
    charge = b.add(library.IOPort(name="charge"))
    scaled = b.add(library.IOPort(name="scaled"))
    gain = b.add(library.Gain(gain=3.0, name="gain"))
    integ = b.add(library.Integrator(initial_state=0.5, name="integ"))
    b.connect(current.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], integ.input_ports[0])
    b.connect(integ.output_ports[0], charge.input_ports[0])
    b.connect(gain.output_ports[0], scaled.input_ports[0])
    b.export_input(current.input_ports[0], "current")
    b.export_output(charge.output_ports[0], "charge")
    b.export_output(scaled.output_ports[0], "scaled")
    return b.build(name="cell")


def _model(cell):
    b = DiagramBuilder()
    src = b.add(library.Sine(amplitude=1.0, frequency=2.0, name="src"))
    b.add(cell)
    b.connect(src.output_ports[0], cell.input_ports[0])
    return b.build(name="root")


CELLS = pytest.mark.parametrize(
    "make_cell", [_cell_exported_directly, _cell_with_ioports], ids=["export", "ioport"]
)


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _port_names(system):
    return (
        [port.name for port in system.input_ports],
        [port.name for port in system.output_ports],
    )


def _trajectories(diagram):
    cell = diagram["cell"]
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 2.0),
        recorded_signals={
            "charge": cell.get_output_port("charge"),
            "scaled": cell.get_output_port("scaled"),
        },
    )
    return results.time, results.outputs


@CELLS
@LOADERS
def test_group_port_names_survive_a_load(make_cell, loader):
    diagram = _model(make_cell())
    loaded = loader(json.loads(_dumps(diagram))).diagram
    assert _port_names(loaded["cell"]) == (["current"], ["charge", "scaled"])


@CELLS
@LOADERS
def test_loaded_group_simulates_the_same(make_cell, loader):
    diagram = _model(make_cell())
    loaded = loader(json.loads(_dumps(diagram))).diagram
    t0, y0 = _trajectories(diagram)
    t1, y1 = _trajectories(loaded)
    np.testing.assert_array_equal(t1, t0)
    for key in ("charge", "scaled"):
        np.testing.assert_array_equal(y1[key], y0[key])


@CELLS
@LOADERS
def test_save_load_save_is_byte_identical(make_cell, loader):
    first = _dumps(_model(make_cell()))
    second = _dumps(loader(json.loads(first)).diagram)
    assert second == first


def _mixed_cell():
    """``2 u0 - u1``: ``u0`` exported straight from the gain, ``u1`` through an
    IOPort, and one output each way round."""
    b = DiagramBuilder()
    u1 = b.add(library.IOPort(name="u1"))
    diff_out = b.add(library.IOPort(name="diff"))
    gain = b.add(library.Gain(gain=2.0, name="gain"))
    diff = b.add(library.Adder(2, operators="+-", name="sub"))
    b.connect(gain.output_ports[0], diff.input_ports[0])
    b.connect(u1.output_ports[0], diff.input_ports[1])
    b.connect(diff.output_ports[0], diff_out.input_ports[0])
    b.export_input(gain.input_ports[0], "u0")
    b.export_input(u1.input_ports[0], "u1")
    b.export_output(gain.output_ports[0], "twice")
    b.export_output(diff_out.output_ports[0], "diff")
    return b.build(name="cell")


def _fed_mixed_cell():
    b = DiagramBuilder()
    one = b.add(library.Constant(1.0, name="one"))
    ten = b.add(library.Constant(10.0, name="ten"))
    cell = b.add(_mixed_cell())
    b.connect(one.output_ports[0], cell.input_ports[0])
    b.connect(ten.output_ports[0], cell.input_ports[1])
    return b.build(name="root")


def _outputs(diagram):
    cell = diagram["cell"]
    ctx = diagram.create_context()
    return [float(port.eval(ctx)) for port in cell.output_ports]


@LOADERS
def test_ports_exported_both_ways_keep_their_indices_through_a_round_trip(loader):
    diagram = _fed_mixed_cell()
    assert _outputs(diagram) == [2.0, -8.0]
    first = _dumps(diagram)
    loaded = loader(json.loads(first)).diagram
    assert _port_names(loaded["cell"]) == (["u0", "u1"], ["twice", "diff"])
    assert _outputs(loaded) == [2.0, -8.0]
    assert _dumps(loaded) == first
