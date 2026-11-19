# SPDX-License-Identifier: MIT
"""The equivalent-circuit battery cell placed from a model document.

``jaxonomy.models.Battery`` is written under the kind ``core.Battery`` with
its initial state, capacity and SoC tables as literal parameters, and both
loaders build it back as the same class with the same parameters: the
document reloads to the same bytes and the reloaded cell discharges along the
same trajectory, bit for bit.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder, Parameter, library
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import (
    load_model,
    load_model_strict,
    parse_literal,
)
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.models import Battery

pytestmark = pytest.mark.minimal

LOADERS = pytest.mark.parametrize(
    "loader", [load_model, load_model_strict], ids=["permissive", "strict"]
)

_SOC = np.linspace(0.0, 1.0, 6)
_ARGUMENTS = dict(
    soc_0=0.9,
    vc1_0=0.01,
    Q=3.0,
    soc_points=_SOC,
    v0_points=np.array([3.0, 3.45, 3.6, 3.7, 3.9, 4.2]),
    Rs_points=np.array([0.03, 0.022, 0.02, 0.019, 0.018, 0.018]),
    R1_points=np.array([0.04, 0.03, 0.025, 0.024, 0.024, 0.026]),
    C1_points=np.array([1500.0, 1800.0, 2000.0, 2100.0, 2200.0, 2000.0]),
)


def _model():
    """The cell under a discharge profile: 1.5 A with 3 A pulses for 60 s
    every 300 s."""
    b = DiagramBuilder()
    base = b.add(library.Constant(1.5, name="base"))
    pulses = b.add(
        library.Pulse(amplitude=3.0, pulse_width=0.2, period=300.0, name="pulses")
    )
    load = b.add(library.Adder(2, name="load"))
    cell = b.add(Battery(name="blk", **_ARGUMENTS))
    b.connect(base.output_ports[0], load.input_ports[0])
    b.connect(pulses.output_ports[0], load.input_ports[1])
    b.connect(load.output_ports[0], cell.input_ports[0])
    return b.build(name="root")


def _dumps(diagram) -> str:
    model, _ = convert(diagram)
    return json.dumps(model.to_dict())


def _node(document: str) -> dict:
    nodes = {n["name"]: n for n in json.loads(document)["diagram"]["nodes"]}
    return nodes["blk"]


def _parameters(block) -> dict:
    params = {**block.dynamic_parameters, **block.static_parameters}
    return {name: np.asarray(Parameter.unwrap(p)) for name, p in params.items()}


def test_battery_has_a_kind_the_strict_loader_accepts():
    assert block_interface.kind_for_class(Battery) == "core.Battery"
    assert block_interface.class_for_kind("core.Battery") is Battery
    assert "core.Battery" in block_interface.STRICT_KINDS


def test_battery_exports_under_its_kind_with_literal_parameters():
    node = _node(_dumps(_model()))
    assert node["type"] == "core.Battery"
    assert set(node["parameters"]) == set(_ARGUMENTS)
    for name, value in _ARGUMENTS.items():
        param = node["parameters"][name]
        assert not param["is_string"], name
        np.testing.assert_array_equal(parse_literal(param["value"]), value)


@LOADERS
def test_battery_loads_back_with_the_same_parameters(loader):
    diagram = _model()
    loaded = loader(json.loads(_dumps(diagram))).diagram
    before, after = diagram["blk"], loaded["blk"]
    assert type(after) is Battery
    want, got = _parameters(before), _parameters(after)
    assert set(got) == set(want) == set(_ARGUMENTS)
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@LOADERS
def test_battery_save_load_save_is_byte_identical(loader):
    first = _dumps(_model())
    assert _dumps(loader(json.loads(first)).diagram) == first


def _discharge(diagram):
    cell = diagram["blk"]
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1800.0),
        recorded_signals={"soc": cell.output_ports[0], "vt": cell.output_ports[1]},
    )
    return np.asarray(results.time), {
        k: np.asarray(v) for k, v in results.outputs.items()
    }


@LOADERS
def test_loaded_battery_discharges_along_the_same_trajectory(loader):
    diagram = _model()
    loaded = loader(json.loads(_dumps(diagram))).diagram
    t0, y0 = _discharge(diagram)
    t1, y1 = _discharge(loaded)
    # the profile drains about a third of the charge, across the SoC tables
    assert y0["soc"][0] == pytest.approx(0.9)
    assert y0["soc"][-1] < 0.6
    np.testing.assert_array_equal(t1, t0)
    for key in ("soc", "vt"):
        np.testing.assert_array_equal(y1[key], y0[key], err_msg=key)
