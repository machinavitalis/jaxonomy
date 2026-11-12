# SPDX-License-Identifier: MIT

"""An acausal component given a keyword it does not accept raises TypeError.

``VoltageSource(ev, V=5.0)`` used to be accepted and leave the source at its
1 V default, because the constructor took ``**kwargs``.
"""

import inspect

import pytest

import jaxonomy
from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal import electrical as elec
from jaxonomy.acausal.component_library.component_base import ComponentBase

pytestmark = pytest.mark.minimal


def _rc(**source_kwargs):
    ev, ad = EqnEnv(), AcausalDiagram()
    vs = elec.VoltageSource(ev, name="vs", **source_kwargs)
    r = elec.Resistor(ev, name="r", R=1.0)
    c = elec.Capacitor(ev, name="c", C=1.0, initial_voltage=0.0, initial_voltage_fixed=True)
    ref = elec.Ground(ev, name="ref")
    ad.connect(vs, "p", r, "p")
    ad.connect(r, "n", c, "p")
    ad.connect(c, "n", vs, "n")
    ad.connect(vs, "n", ref, "p")
    return AcausalCompiler(ev, ad)()


def test_voltage_source_rejects_unknown_keyword_with_close_match():
    with pytest.raises(TypeError, match=r"'V' \(did you mean 'v'\?\).*accepts .*\bv\b"):
        _rc(V=5.0)


def test_voltage_source_takes_its_value_from_v():
    system = _rc(v=5.0)
    b = jaxonomy.DiagramBuilder()
    b.add(system)
    ctx = b.build().create_context()
    assert float(ctx[system.system_id].parameters["vs_v"]) == 5.0


def test_current_source_rejects_unknown_keyword_with_close_match():
    with pytest.raises(TypeError, match=r"'I' \(did you mean 'i'\?\)"):
        elec.CurrentSource(EqnEnv(), name="cs", I=2.0)


def _components():
    seen, stack = [], list(ComponentBase.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls not in seen:
            seen.append(cls)
            stack.extend(cls.__subclasses__())
    return seen


def test_no_component_swallows_keywords():
    """Every component's constructor names what it accepts: none takes
    ``**kwargs``, so a misspelled parameter cannot vanish."""
    import jaxonomy.acausal  # noqa: F401  (registers every domain library)
    swallowing = [
        cls.__qualname__
        for cls in _components()
        if any(
            p.kind is p.VAR_KEYWORD
            for p in inspect.signature(cls.__init__).parameters.values()
        )
    ]
    assert swallowing == []


def test_resistor_misspelling_names_accepted_keywords():
    with pytest.raises(TypeError, match=r"Resistor\(\).*'resistance'.*accepts ev, name, R"):
        elec.Resistor(EqnEnv(), name="r", resistance=1.0)
