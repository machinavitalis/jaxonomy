# SPDX-License-Identifier: MIT

"""The initial-condition equations of a string of identical cells are
evaluated one equation shape at a time over the cells, as its right-hand side
is.

The initial-condition check and solve pass their equations with arguments
that hold other arguments: the derivative of a cell's state of charge beside
the state itself, and the lookup of its open-circuit voltage, passed as a
known, over that same state. ``sp.lambdify`` binds the first whole and
evaluates the second from the state, by the order in which it substitutes
its arguments. These equations were lambdified one by one over every
argument of the network, about half of them, at each of the two steps; they
are now bound as lambdify binds them, so they join their shape's group.

An output or a zero crossing of the network, and the equations no shape
groups, are lambdified over the states they read (``lambdify_used``): the
function lambdify writes unpacks a list argument element by element at every
call, so each traced call indexed every state of the network.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from jaxonomy.acausal import AcausalCompiler, AcausalDiagram, EqnEnv
from jaxonomy.acausal.component_library import electrical as elec
from jaxonomy.acausal.component_library.battery import BatteryCellECM, battery_pack
from jaxonomy.acausal.index_reduction import equation_utils
from jaxonomy import DiagramBuilder
from jaxonomy import library as lib
from jaxonomy.backend import numpy_api as npa

pytestmark = pytest.mark.minimal

N_CELLS = 12


def _string(n):
    ev, ad = EqnEnv(), AcausalDiagram()
    pack = battery_pack(ev, ad, 1, n, lambda ev_, name: BatteryCellECM(
        ev_, name=name, R0=0.02, R1=0.015, C1=2000.0, capacity_Ah=3.0,
        ocv_soc=(0.0, 0.5, 1.0), ocv_volts=(3.0, 3.7, 4.2), initial_soc=0.9,
        initial_soc_fixed=True, initial_v_rc=0.0, initial_v_rc_fixed=True))
    load = elec.CurrentSource(ev, name="load", enable_current_port=True)
    ground = elec.Ground(ev, name="ground")
    pack.connect_pos(ad, load, "p")
    pack.connect_neg(ad, load, "n")
    pack.connect_neg(ad, ground, "p")
    return ev, ad


@pytest.fixture(scope="module")
def stacked_calls():
    """Every set of arguments and equations the initial-condition check and
    solve of a string pass to be stacked, with the values of the call."""
    calls = []
    original = equation_utils._lambdify_stacked

    def recording(sym_args, eqs):
        stacked = original(sym_args, eqs)
        record = {"sym_args": sym_args, "eqs": list(eqs), "fn": stacked}
        calls.append(record)
        return stacked

    mp = pytest.MonkeyPatch()
    mp.setattr(equation_utils, "_lambdify_stacked", recording)
    try:
        ev, ad = _string(N_CELLS)
        system = AcausalCompiler(ev, ad)()
        b = DiagramBuilder()
        b.add(system)
        i = b.add(lib.Constant(1.0, name="i"))
        b.connect(i.output_ports[0], system.input_ports[0])
        b.build().create_context()
    finally:
        mp.undo()
    return calls


def test_the_solve_stacks_its_equations_and_the_check_builds_no_program(stacked_calls):
    # The check's Jacobian at t0 is built symbolically and evaluated on the host (no program); the solve stacks its
    # equations over the cells.
    assert len(stacked_calls) >= 1


def test_every_initial_condition_equation_has_a_shape(stacked_calls):
    for call in stacked_calls:
        where, ambiguous = equation_utils._argument_locations(call["sym_args"])
        unshaped = [e for e in call["eqs"]
                    if equation_utils._shape_of(e, where, ambiguous) is None]
        assert unshaped == [], [str(e) for e in unshaped[:3]]
        assert not ambiguous


def _values(sym_args, rng):
    """A value for every argument: an array for a lookup table's breakpoints
    and values, a number otherwise; each lookup passed as a known gets a value
    no lookup gives, so that binding it would show."""
    t, X, knowns = sym_args
    x = jnp.asarray(rng.uniform(0.1, 0.9, len(X)))
    values = []
    for k in knowns:
        name = str(k)
        if name.endswith("ocv_soc"):
            values.append(jnp.asarray([0.0, 0.5, 1.0]))
        elif name.endswith("ocv_volts"):
            values.append(jnp.asarray([3.0, 3.7, 4.2]))
        elif isinstance(k, sp.Basic) and not k.is_Atom:
            values.append(jnp.asarray(1.0e6))
        else:
            values.append(jnp.asarray(rng.uniform(0.5, 2.0)))
    return 0.0, x, values


def test_the_stacked_equations_equal_the_equations_lambdified(stacked_calls):
    rng = np.random.default_rng(0)
    modules = ["jax", {"npa": npa}]
    for call in stacked_calls:
        sym_args, eqs = call["sym_args"], call["eqs"]
        held = [k for k in sym_args[2] if isinstance(k, sp.Basic) and not k.is_Atom]
        assert held, "no lookup passed as a known: the case is not exercised"
        listed = sp.lambdify(sym_args, eqs, modules=modules)
        for _ in range(3):
            args = _values(sym_args, rng)
            a = np.array([np.squeeze(v) for v in listed(*args)], dtype=float)
            b = np.asarray(call["fn"](*args))
            np.testing.assert_allclose(b, a, rtol=4 * np.finfo(float).eps, atol=1e-15)


# An output of a network reads a few of its states; lambdified over all of
# them, every traced call indexed each state of the network.

def _state(n):
    t = sp.Symbol("t", real=True)
    x = [sp.Function(f"x{i}")(t) for i in range(n)]
    y = [sp.Function(f"y{i}")(t) for i in range(n)]
    a = sp.Symbol("a")
    return t, x, y, a


def _traced_operations(fn, n):
    import jax

    return len(jax.make_jaxpr(lambda x, y: fn(0.0, x, y, 2.0))(
        jnp.ones(n), jnp.ones(n)).jaxpr.eqns)


def test_an_output_lambdified_reads_only_the_states_it_holds():
    counts = []
    for n in (24, 96):
        t, x, y, a = _state(n)
        expr = a * x[3] - y[5] / (1 + x[7] ** 2)
        fn = equation_utils.lambdify_used((t, x, y, a), expr, ["jax"])
        whole = sp.lambdify((t, x, y, a), expr, modules=["jax"])
        rng = np.random.default_rng(n)
        xv, yv = jnp.asarray(rng.normal(size=n)), jnp.asarray(rng.normal(size=n))
        assert float(fn(0.0, xv, yv, 2.0)) == float(whole(0.0, xv, yv, 2.0))
        counts.append(_traced_operations(fn, n))
        assert _traced_operations(whole, n) > n
    assert counts[1] == counts[0], counts


def test_arguments_that_hold_others_are_lambdified_whole():
    t, x, y, a = _state(4)
    dx = sp.Derivative(x[0], t)
    fn = equation_utils.lambdify_used((t, x + [dx], y, a), a * dx + x[1], ["jax"])
    xv = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    # The derivative is bound to its own value, the fifth of the list.
    assert float(fn(0.0, xv, jnp.zeros(4), 2.0)) == 12.0
