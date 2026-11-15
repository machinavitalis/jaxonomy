# SPDX-License-Identifier: MIT

"""Conflicting fixed starts of rigidly joined parts fail before the run,
named at their parts, when the network comes from a model document.

A mass-spring-damper whose mass starts at 0 m, with a second mass on the
same node fixed at 0.5 m: both cannot hold, and loading the document names
both masses and their values as written. With the starts made to agree,
the document loads and its constraints hold at ``t0``.
"""

import json

import numpy as np
import pytest

import jaxonomy
from jaxonomy import DiagramBuilder
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import translational as trans
from jaxonomy.acausal.acausal_compiler import AcausalSystem
from jaxonomy.acausal.error import AcausalModelError
from jaxonomy.dashboard.serialization.from_model_json import load_model, load_model_strict
from jaxonomy.dashboard.serialization.to_model_json import convert
from jaxonomy.simulation.dae_drift import constraint_residual_norm
from jaxonomy.testing.markers import skip_if_not_jax

skip_if_not_jax()


def _document():
    """Both masses start at 0 m: a network that compiles, as a document."""
    ev = EqnEnv()
    force = trans.ForceSource(ev, name="force", f=1.0, enable_flange_b=False)
    mass = trans.Mass(ev, name="mass", M=2.0, initial_position=0.0, initial_position_fixed=True,
                      initial_velocity=0.0, initial_velocity_fixed=True)
    second = trans.Mass(ev, name="second", M=1.0, initial_position=0.0, initial_position_fixed=True)
    spring = trans.Spring(ev, name="spring", K=2.0)
    damper = trans.Damper(ev, name="damper", D=0.4)
    ground = trans.FixedPosition(ev, name="ground")
    ad = AcausalDiagram()
    ad.connect(force, "flange_a", mass, "flange")
    ad.connect(mass, "flange", spring, "flange_a")
    ad.connect(spring, "flange_b", ground, "flange")
    ad.connect(mass, "flange", damper, "flange_a")
    ad.connect(damper, "flange_b", ground, "flange")
    ad.connect(second, "flange", mass, "flange")
    builder = DiagramBuilder()
    builder.add(AcausalCompiler(ev, ad)(name="msd"))
    model, _ = convert(builder.build(name="msd_two_masses"))
    return json.loads(json.dumps(model.to_dict()))


def _with_start(document, name, value):
    node = next(n for n in document["diagram"]["nodes"] if n["name"] == name)
    node["parameters"]["initial_position"]["value"] = repr(float(value))
    return document


@pytest.mark.parametrize("load", [load_model, load_model_strict], ids=["loader", "strict"])
def test_a_document_with_conflicting_fixed_starts_names_both_masses(load):
    document = _with_start(_document(), "second", 0.5)
    with pytest.raises(AcausalModelError) as exc:
        load(document)
    msg = str(exc.value)
    assert "second (Mass) fixes second_flange_x = 0.5" in msg, msg
    assert "mass (Mass) fixes mass_flange_x = 0.0" in msg, msg
    assert sorted(c.name for c in exc.value.components) == ["mass", "second"]


def test_the_document_with_agreeing_starts_holds_its_constraints_at_t0():
    diagram = load_model(_document()).diagram
    context = diagram.create_context()
    system = next(n for n in diagram.nodes if isinstance(n, AcausalSystem))
    residual = constraint_residual_norm(system, context[system.system_id])
    assert residual is not None and residual < 1e-9  # a DAE: its constraints hold at t0
    results = jaxonomy.simulate(diagram, context, (0.0, 0.5))
    assert np.all(np.isfinite(np.asarray(results.context[system.system_id].continuous_state)))
