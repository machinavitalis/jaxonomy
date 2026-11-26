# SPDX-License-Identifier: MIT

"""A document written when the 2-DOF PID's inputs were unnamed still loads.

The block's inputs once took the default names ``in_0``, ``in_1``, …; they are
named now (``r``, ``y``, ``b``, ``c``, ``kp``, ``ki``, ``kd``, ``kff``,
``u_ext``, ``mode_flag``, those the flags declare). A document that still
writes the old names loads under either loader with the block's names, and
warns once per block with a ``DeprecationWarning`` that says each new name
(DEC-037).
"""

from __future__ import annotations

import json
import warnings

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.dashboard.serialization import from_model_json, to_model_json

_FLAGS = dict(b_dynamic=True, c_dynamic=True, kp_dynamic=True, ki_dynamic=True, kd_dynamic=True,
              kff_dynamic=True, tracking_enabled=True, tracking_enabled_dynamic=True)
_NAMES = ["r", "y", "b", "c", "kp", "ki", "kd", "kff", "u_ext", "mode_flag"]


def _document(old_names: bool, **flags) -> dict:
    b = jaxonomy.DiagramBuilder()
    pid = b.add(lib.PIDController2DOF(dt=0.01, kp=1.0, ki=0.5, kd=0.0, name="pid", **flags))
    for i, port in enumerate(pid.input_ports):
        source = b.add(lib.Constant(0.5 + i, name=f"c{i}"))
        b.connect(source.output_ports[0], port)
    plant = b.add(lib.Gain(1.0, name="plant"))
    b.connect(pid.output_ports[0], plant.input_ports[0])
    model, _ = to_model_json.convert(b.build(name="top"))
    document = json.loads(model.to_json())
    if old_names:
        node = next(n for n in document["diagram"]["nodes"] if n["name"] == "pid")
        for k, port in enumerate(node["inputs"]):
            port["name"] = f"in_{k}"
    return document


def _load(loader, document):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        context = getattr(from_model_json, loader)(document)
    pid = next(leaf for leaf in context.diagram.leaf_systems if leaf.name == "pid")
    said = [w for w in caught if issubclass(w.category, DeprecationWarning) and "PIDController2DOF" in str(w.message)]
    return context, pid, said


@pytest.mark.parametrize("loader", ["load_model", "load_model_strict"])
def test_old_names_load_as_the_new_ones_with_a_warning_naming_each(loader):
    context, pid, said = _load(loader, _document(old_names=True, **_FLAGS))
    assert [port.name for port in pid.input_ports] == _NAMES
    assert len(said) == 1, [str(w.message) for w in said]
    message = str(said[0].message)
    assert message.startswith("pid (core.PIDController2DOF): "), message
    for k, name in enumerate(_NAMES):
        assert f"'in_{k}' is now '{name}'" in message, message
    assert "3.8.0" in message, message
    assert pid.get_input_port("u_ext") == (pid.input_ports[pid.u_ext_index], pid.u_ext_index)
    diagram = context.diagram
    jaxonomy.simulate(diagram, diagram.create_context(), (0.0, 0.05))


def test_the_old_names_follow_the_flags_when_ports_are_left_out():
    _, pid, said = _load("load_model_strict", _document(old_names=True, tracking_enabled=True))
    assert [port.name for port in pid.input_ports] == ["r", "y", "u_ext"]
    assert "'in_2' is now 'u_ext'" in str(said[0].message)


def test_the_warning_is_shown_to_the_caller_under_the_default_filters():
    document = _document(old_names=True, tracking_enabled=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        from_model_json.load_model_strict(document)
    said = [w for w in caught if issubclass(w.category, DeprecationWarning) and "PIDController2DOF" in str(w.message)]
    assert said and said[0].filename == __file__, [(w.filename, str(w.message)) for w in said]


@pytest.mark.parametrize("loader", ["load_model", "load_model_strict"])
def test_a_document_with_the_new_names_loads_without_a_warning(loader):
    _, pid, said = _load(loader, _document(old_names=False, **_FLAGS))
    assert [port.name for port in pid.input_ports] == _NAMES
    assert not said
