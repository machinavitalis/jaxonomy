# SPDX-License-Identifier: MIT

import warnings

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework import Diagram, Parameter
from jaxonomy.library.reference_subdiagram import ReferenceSubdiagram
from jaxonomy.simulation import SimulatorOptions, load_manifest, moved_parts


def dummy_diagram_constructor(*args, instance_name, parameters, **kwargs):
    diagram = Diagram(name=instance_name)
    # Just store parameters for verification
    diagram.stored_parameters = parameters
    return diagram

@pytest.fixture(autouse=True)
def clear_registry():
    # Clear registry before each test to ensure isolation
    ReferenceSubdiagram._registry.clear()
    ReferenceSubdiagram._default_parameters.clear()
    ReferenceSubdiagram._versions.clear()
    yield

def test_register_reference_subdiagram():
    param_def = [Parameter(name="gain", value=1.0)]
    ref_id = ReferenceSubdiagram.register(
        constructor=dummy_diagram_constructor,
        parameter_definitions=param_def,
        ref_id="my_dummy_subdiagram"
    )
    
    assert ref_id == "my_dummy_subdiagram"
    assert "my_dummy_subdiagram" in ReferenceSubdiagram._registry
    assert ReferenceSubdiagram._registry["my_dummy_subdiagram"] == dummy_diagram_constructor
    
    # Check parameters
    retrieved_params = ReferenceSubdiagram.get_parameter_definitions("my_dummy_subdiagram")
    assert len(retrieved_params) == 1
    assert retrieved_params[0].name == "gain"
    assert retrieved_params[0].value == 1.0

def test_create_diagram_with_default_parameters():
    param_def = [Parameter(name="gain", value=1.0)]
    ref_id = ReferenceSubdiagram.register(
        constructor=dummy_diagram_constructor,
        parameter_definitions=param_def,
        ref_id="my_dummy_subdiagram"
    )
    
    diagram = ReferenceSubdiagram.create_diagram(
        ref_id="my_dummy_subdiagram",
        instance_name="test_instance"
    )
    
    assert diagram.name == "test_instance"
    assert diagram.ref_id == "my_dummy_subdiagram"
    # Should contain the default parameter
    assert "gain" in diagram.stored_parameters
    assert diagram.stored_parameters["gain"].value == 1.0
    
    # Check dynamic parameters declared on diagram
    assert "gain" in diagram.parameters

def test_create_diagram_with_instance_parameters_override():
    param_def = [
        Parameter(name="gain", value=1.0),
        Parameter(name="offset", value=0.0)
    ]
    ref_id = ReferenceSubdiagram.register(
        constructor=dummy_diagram_constructor,
        parameter_definitions=param_def,
        ref_id="my_dummy_subdiagram"
    )
    
    diagram = ReferenceSubdiagram.create_diagram(
        ref_id="my_dummy_subdiagram",
        instance_name="test_instance",
        instance_parameters={"gain": 5.0} # Override gain, leave offset
    )
    
    assert diagram.name == "test_instance"
    assert diagram.ref_id == "my_dummy_subdiagram"
    
    assert diagram.stored_parameters["gain"].value == 5.0
    assert diagram.stored_parameters["offset"].value == 0.0
    
    assert "gain" in diagram.instance_parameters
    assert "offset" not in diagram.instance_parameters

def test_create_diagram_invalid_ref_id():
    with pytest.raises(ValueError, match="not found"):
        ReferenceSubdiagram.create_diagram(
            ref_id="invalid_id",
            instance_name="test"
        )

def test_create_diagram_invalid_parameter():
    param_def = [Parameter(name="gain", value=1.0)]
    ref_id = ReferenceSubdiagram.register(
        constructor=dummy_diagram_constructor,
        parameter_definitions=param_def,
        ref_id="my_dummy_subdiagram"
    )
    
    with pytest.raises(ValueError, match="not found in parameter definitions"):
        ReferenceSubdiagram.create_diagram(
            ref_id="my_dummy_subdiagram",
            instance_name="test",
            instance_parameters={"unknown_param": 10.0}
        )


def _gain_part(gain):
    """A part: ``y = gain * u``, a closure over ``gain``."""

    def build(*args, instance_name, parameters, **kwargs):
        b = jaxonomy.DiagramBuilder()
        g = b.add(library.Gain(gain, name="g"))
        b.export_input(g.input_ports[0], name="u")
        b.export_output(g.output_ports[0], name="y")
        return b.build(instance_name)

    return build


def _model(motor_version=None, sensor_version=1):
    """A step through two motor instances and a pinned sensor."""
    b = jaxonomy.DiagramBuilder()
    step = b.add(library.Step(start_value=0.0, end_value=1.0, step_time=0.0, name="u"))
    front = b.add(ReferenceSubdiagram.create_diagram("motor", "front", version=motor_version))
    rear = b.add(ReferenceSubdiagram.create_diagram("motor", "rear", version=motor_version))
    sensor = b.add(ReferenceSubdiagram.create_diagram("sensor", "sensor", version=sensor_version))
    b.connect(step.output_ports[0], front.input_ports[0])
    b.connect(front.output_ports[0], rear.input_ports[0])
    b.connect(rear.output_ports[0], sensor.input_ports[0])
    return b.build(name="model"), sensor


class TestVersions:
    def test_each_registration_is_a_version_and_the_latest_is_the_default(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(3.0), ref_id="motor")
        assert ReferenceSubdiagram.versions("motor") == [1, 2]
        latest = ReferenceSubdiagram.create_diagram("motor", "m")
        pinned = ReferenceSubdiagram.create_diagram("motor", "m1", version=1)
        assert latest.ref_part.version == 2 and not latest.ref_part.pinned
        assert pinned.ref_part.version == 1 and pinned.ref_part.pinned
        assert latest["g"].parameters["gain"].get() == 3.0
        assert pinned["g"].parameters["gain"].get() == 2.0

    def test_registering_the_same_constructor_again_keeps_its_version(self):
        build = _gain_part(2.0)
        ReferenceSubdiagram.register(build, ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        assert ReferenceSubdiagram.versions("motor") == [1]

    def test_an_explicit_version_registers_that_version(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor", version=3)
        ReferenceSubdiagram.register(_gain_part(1.0), ref_id="motor", version=1)
        assert ReferenceSubdiagram.versions("motor") == [1, 3]
        assert ReferenceSubdiagram.create_diagram("motor", "m").ref_part.version == 3

    def test_replacing_a_registered_version_warns(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor", version=1)
        with pytest.warns(UserWarning, match="replacing version 1"):
            ReferenceSubdiagram.register(_gain_part(5.0), ref_id="motor", version=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ReferenceSubdiagram.register(_gain_part(5.0), ref_id="motor", version=1)

    def test_a_version_not_registered_is_refused(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        with pytest.raises(ValueError, match=r"no version 4; its versions are \[1\]"):
            ReferenceSubdiagram.create_diagram("motor", "m", version=4)
        with pytest.raises(TypeError, match="integer"):
            ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor", version="2")


class TestMovedParts:
    def _run(self, diagram, sensor):
        return jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, 1.0),
            recorded_signals={"y": sensor.output_ports[0]},
            options=SimulatorOptions(record_provenance=True),
        )

    def test_a_run_records_its_parts_and_bumping_one_names_that_part_only(self, tmp_path):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(0.5), ref_id="sensor")
        diagram, sensor = _model()
        run = self._run(diagram, sensor)
        assert float(np.asarray(run.outputs["y"])[-1]) == pytest.approx(2.0)
        parts = run.provenance.parts
        assert {k: (v["ref_id"], v["version"], v["pinned"]) for k, v in parts.items()} == {
            "front": ("motor", 1, False),
            "rear": ("motor", 1, False),
            "sensor": ("sensor", 1, True),
        }
        assert moved_parts(run.provenance) == []

        ReferenceSubdiagram.register(_gain_part(4.0), ref_id="motor")  # bump the motor
        ReferenceSubdiagram.register(_gain_part(9.0), ref_id="sensor")  # the sensor is pinned to 1
        run.provenance.save(tmp_path / "run.json")
        for manifest in (run.provenance, load_manifest(tmp_path / "run.json")):
            (moved,) = moved_parts(manifest)
            assert moved.ref_id == "motor"
            assert moved.instances == ("front", "rear")
            assert (moved.version, moved.current_version, moved.reason) == (1, 2, "version")

        # A run of the model rebuilt now has not moved.
        rebuilt = self._run(*_model())
        assert float(np.asarray(rebuilt.outputs["y"])[-1]) == pytest.approx(8.0)
        assert moved_parts(rebuilt.provenance) == []

    def test_a_manifest_saved_before_parts_were_recorded_still_verifies(self):
        from jaxonomy.simulation import ProvenanceManifest, verify_manifest

        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(0.5), ref_id="sensor")
        run = self._run(*_model())
        saved = run.provenance.to_dict()
        del saved["parts"]  # the form written before parts were recorded
        old = ProvenanceManifest.from_dict(saved)
        assert old.parts is None and moved_parts(old) == []
        verify_manifest(run.provenance, old)
        # A manifest that records them is still compared on them.
        recorded = ProvenanceManifest.from_dict(run.provenance.to_dict())
        recorded.parts["front"]["version"] = 7
        with pytest.raises(AssertionError, match="parts.front.version"):
            verify_manifest(run.provenance, recorded)

    def test_a_pinned_version_registered_again_names_its_constructor(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(0.5), ref_id="sensor")
        run = self._run(*_model())
        with pytest.warns(UserWarning, match="replacing version 1"):
            ReferenceSubdiagram.register(_gain_part(0.25), ref_id="sensor", version=1)
        (moved,) = moved_parts(run.provenance)
        assert (moved.ref_id, moved.instances, moved.reason) == ("sensor", ("sensor",), "constructor")
        assert moved.current_version == 1

    def test_a_part_no_longer_registered_is_named(self):
        ReferenceSubdiagram.register(_gain_part(2.0), ref_id="motor")
        ReferenceSubdiagram.register(_gain_part(0.5), ref_id="sensor")
        run = self._run(*_model())
        ReferenceSubdiagram._versions.pop("sensor")
        (moved,) = moved_parts(run.provenance)
        assert (moved.ref_id, moved.reason, moved.current_version) == ("sensor", "unregistered", None)
