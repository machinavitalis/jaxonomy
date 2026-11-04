# SPDX-License-Identifier: MIT
"""A ROS 2 block exports its message type as ``package/msg/Type``.

The block holds the message class itself; the loader resolves the class from
the ``package/msg/Type`` string, takes each field's name and data type from
the ports, and the period from ``dt``. ROS 2 is not needed: a stand-in
``rclpy`` and a message package in the shape ROS 2 generates are enough to
build the blocks.
"""

import json
import sys
import types
from unittest import mock

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, library
from jaxonomy.dashboard.serialization import block_interface
from jaxonomy.dashboard.serialization.from_model_json import load_model
from jaxonomy.dashboard.serialization.to_model_json import Ros2ExportError, convert

pytestmark = pytest.mark.minimal


class Twist:
    pass


Twist.__module__ = "geometry_stand_in.msg._twist"


class NotAMessage:
    pass


@pytest.fixture(autouse=True)
def _ros2_stand_in(monkeypatch):
    from jaxonomy.library import ros2

    package = types.ModuleType("geometry_stand_in")
    messages = types.ModuleType("geometry_stand_in.msg")
    messages.Twist = Twist
    package.msg = messages
    monkeypatch.setitem(sys.modules, "geometry_stand_in", package)
    monkeypatch.setitem(sys.modules, "geometry_stand_in.msg", messages)
    monkeypatch.setattr(ros2, "rclpy", mock.MagicMock())
    monkeypatch.setattr(block_interface, "try_import", lambda name: object())


def _node(document, name):
    return next(n for n in document["diagram"]["nodes"] if n["name"] == name)


def _export(block):
    builder = DiagramBuilder()
    builder.add(block)
    model, _ = convert(builder.build(name="root"))
    return json.loads(json.dumps(model.to_dict()))


def _publisher(**kw):
    return library.Ros2Publisher(
        dt=0.25,
        topic="/cmd_vel",
        msg_type=Twist,
        fields={"linear.x": float, "angular.z": float},
        name="pub",
        **kw,
    )


def test_the_message_type_is_written_as_package_msg_type():
    node = _node(_export(_publisher()), "pub")
    assert node["parameters"]["msg_type"] == {"value": "geometry_stand_in/msg/Twist", "is_string": True}
    assert node["parameters"]["topic"]["value"] == "/cmd_vel"
    assert "fields" not in node["parameters"]


def test_the_period_and_the_fields_survive_a_round_trip():
    document = _export(_publisher())
    node = _node(document, "pub")
    assert node["parameters"]["dt"]["value"] == "0.25"
    assert [
        (p["parameters"]["field_name"]["value"], p["parameters"]["dtype"]["value"])
        for p in node["inputs"]
    ] == [("linear.x", "float64"), ("angular.z", "float64")]

    again = load_model(document).diagram["pub"]
    assert type(again) is library.Ros2Publisher
    assert again.msg_type is Twist
    assert again.dt == 0.25
    assert again.fields == {"linear.x": np.float64, "angular.z": np.float64}
    assert [p.name for p in again.input_ports] == ["linear_x", "angular_z"]


def test_a_subscriber_writes_its_fields_on_the_output_ports():
    block = library.Ros2Subscriber(
        dt=0.1,
        topic="/pose",
        msg_type=Twist,
        fields={"linear.x": float, "flag": bool},
        read_before_start=False,
        name="sub",
    )
    document = _export(block)
    node = _node(document, "sub")
    assert [
        (p["parameters"]["field_name"]["value"], p["parameters"]["dtype"]["value"])
        for p in node["outputs"]
    ] == [("linear.x", "float64"), ("flag", "bool")]

    again = load_model(document).diagram["sub"]
    assert again.fields == {"linear.x": np.float64, "flag": np.bool_}
    assert again.read_before_start is False
    assert again.dt == 0.1


def test_a_class_that_is_not_a_ros2_message_is_refused_and_named():
    block = library.Ros2Publisher(
        dt=0.1, topic="/t", msg_type=NotAMessage, fields={"x": float}, name="pub"
    )
    with pytest.raises(Ros2ExportError, match="pub"):
        _export(block)
