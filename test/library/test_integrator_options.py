"""Integrator options: wrapping, reset edges and an external initial state.

Every expected value is worked by hand from a unit-rate ramp.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError


def _run(integrator, tf, extra=None, rate=1.0):
    """Integrate a constant ``rate``; ``extra`` wires further ports."""
    b = jaxonomy.DiagramBuilder()
    integ = b.add(integrator)
    u = b.add(library.Constant(rate, name="u"))
    b.connect(u.output_ports[0], integ.input_ports[0])
    if extra is not None:
        extra(b, integ)
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, tf),
        options=jaxonomy.SimulatorOptions(
            rtol=1e-8, atol=1e-10, max_major_step_length=0.05
        ),
        recorded_signals={"y": integ.output_ports[0]},
    )
    return np.asarray(res.time), np.asarray(res.outputs["y"])


def _at(t, y, when):
    return np.interp(when, t, y)


def test_wrap_returns_to_the_lower_bound_at_the_upper():
    # x(t) = ((t + 1) mod 2) - 1 on [-1, 1)
    integ = library.Integrator(
        0.0, enable_wrap=True, lower_limit=-1.0, upper_limit=1.0, name="x"
    )
    t, y = _run(integ, 5.0)
    for when in (0.5, 0.9, 1.2, 1.9, 2.5, 3.1, 4.5):
        expect = ((when + 1.0) % 2.0) - 1.0
        assert _at(t, y, when) == pytest.approx(expect, abs=1e-6)
    assert y.max() <= 1.0 + 1e-9 and y.min() >= -1.0 - 1e-9


def test_wrap_works_downward():
    integ = library.Integrator(
        0.0, enable_wrap=True, lower_limit=-1.0, upper_limit=1.0, name="x"
    )
    t, y = _run(integ, 3.0, rate=-1.0)
    for when in (0.5, 1.2, 2.5):
        expect = ((-when + 1.0) % 2.0) - 1.0
        assert _at(t, y, when) == pytest.approx(expect, abs=1e-6)


def test_wrap_needs_both_bounds_and_excludes_saturation():
    with pytest.raises(BlockParameterError):
        library.Integrator(0.0, enable_wrap=True, lower_limit=0.0, name="x")
    with pytest.raises(BlockParameterError):
        library.Integrator(
            0.0, enable_wrap=True, enable_limits=True,
            lower_limit=0.0, upper_limit=1.0, name="x",
        )


def _window(b, integ, external=None):
    """Reset trigger high on [1, 2)."""
    clock = b.add(library.Clock(name="clock"))
    one = b.add(library.Constant(1.0, name="one"))
    two = b.add(library.Constant(2.0, name="two"))
    ge = b.add(library.Comparator(operator=">=", name="ge"))
    lt = b.add(library.Comparator(operator="<", name="lt"))
    both = b.add(library.LogicalOperator(function="and", name="both"))
    b.connect(clock.output_ports[0], ge.input_ports[0])
    b.connect(one.output_ports[0], ge.input_ports[1])
    b.connect(clock.output_ports[0], lt.input_ports[0])
    b.connect(two.output_ports[0], lt.input_ports[1])
    b.connect(ge.output_ports[0], both.input_ports[0])
    b.connect(lt.output_ports[0], both.input_ports[1])
    b.connect(both.output_ports[0], integ.input_ports[1])
    if external is not None:
        v = b.add(library.Constant(external, name="v"))
        b.connect(v.output_ports[0], integ.input_ports[2])


# x0 = 5, unit rate, trigger high on [1, 2).
@pytest.mark.parametrize(
    "edge, samples",
    [
        # resets at 1 and holds while high; then 5 + (t - 2)
        ("rising", {0.5: 5.5, 1.5: 5.0, 3.0: 6.0}),
        # runs through the window (reads 6.5), resets at t = 2
        ("falling", {0.5: 5.5, 1.5: 6.5, 2.5: 5.5, 3.0: 6.0}),
        # resets at 1 and at 2, runs in between
        ("either", {0.5: 5.5, 1.5: 5.5, 2.5: 5.5, 3.0: 6.0}),
    ],
)
def test_reset_edge(edge, samples):
    integ = library.Integrator(
        5.0, enable_reset=True, reset_edge=edge, name="x"
    )
    t, y = _run(integ, 3.0, extra=_window)
    for when, expect in samples.items():
        assert _at(t, y, when) == pytest.approx(expect, abs=1e-6), (edge, when)


def test_reset_on_level_holds_the_external_value_and_leaves_from_it():
    integ = library.Integrator(
        5.0, enable_reset=True, enable_external_reset=True,
        reset_edge="level", name="x",
    )
    t, y = _run(integ, 3.0, extra=lambda b, i: _window(b, i, external=20.0))
    assert _at(t, y, 0.5) == pytest.approx(5.5, abs=1e-6)
    assert _at(t, y, 1.5) == pytest.approx(20.0, abs=1e-6)
    assert _at(t, y, 2.5) == pytest.approx(20.5, abs=1e-6)
    assert _at(t, y, 3.0) == pytest.approx(21.0, abs=1e-6)


def test_reset_edge_is_validated():
    with pytest.raises(BlockParameterError):
        library.Integrator(0.0, enable_reset=True, reset_edge="sideways", name="x")


def test_external_initial_state_replaces_the_parameter():
    def wire(b, integ):
        x0 = b.add(library.Constant(3.0, name="x0"))
        b.connect(x0.output_ports[0], integ.input_ports[1])

    integ = library.Integrator(
        100.0, enable_external_initial_state=True, name="x"
    )
    t, y = _run(integ, 2.0, extra=wire)
    assert y[0] == pytest.approx(3.0)
    assert y[-1] == pytest.approx(5.0, abs=1e-6)
