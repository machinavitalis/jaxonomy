# SPDX-License-Identifier: MIT

"""A BDF step that cannot be taken ends, and soon.

The retry loop shrinks a failed step and tries again until it is accepted or
falls below the floor where ``t`` no longer resolves it. A step of a few
roundings of ``t`` is not the step taken: ``t + dt`` rounds, the retry's
shrink can round back up to the step that failed, and the loop then tried the
same step forever, just above the floor. A step tried too many times now ends
whatever its size: a restart from the last accepted point, then the solver's
failure (a NaN state at the boundary).
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.backend import ODESolver
from jaxonomy.backend._jax import bdf
from jaxonomy.simulation import SimulatorOptions

pytestmark = pytest.mark.minimal

T0 = 8.5
BOUNDARY = 9.0


def _ramp_step(dt):
    """A one-state BDF solver at ``T0`` whose history says the state was still."""
    b = jaxonomy.DiagramBuilder()
    k = b.add(lib.Constant(0.0, name="c"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(k.output_ports[0], x.input_ports[0])
    diagram = b.build(name="ramp")
    options = SimulatorOptions(ode_solver_method="bdf", rtol=1e-6, atol=1e-6)
    solver = ODESolver(diagram, options=options.ode_options)
    state = solver.initialize(diagram.create_context())
    dtype = state.y.dtype
    t = jnp.asarray(T0, dtype=dtype)
    state = dataclasses.replace(
        state,
        t=t,
        t_prev=t,
        dt=jnp.asarray(dt, dtype=dtype),
        D=jnp.zeros_like(state.D).at[0].set(state.y),
    )
    return solver, state


def _count_attempts(monkeypatch):
    attempts = []
    attempt = bdf.BDFSolver.attempt_bdf_step

    def counted(self, func, boundary_time, carry):
        out = attempt(self, func, boundary_time, carry)
        jax.debug.callback(lambda: attempts.append(1))
        return out

    monkeypatch.setattr(bdf.BDFSolver, "attempt_bdf_step", counted)
    return attempts


def test_a_step_rounded_back_up_by_t_restarts(monkeypatch):
    # At this rate a step of two roundings of 8.5 fails its error test by a
    # little, the retry asks for 1.59 roundings and t rounds it back to two:
    # above the floor, the same step every time.
    attempts = _count_attempts(monkeypatch)
    rate = 1.1e9
    solver, state = _ramp_step(1.59 * np.spacing(T0))

    out = jax.jit(
        lambda s: solver.step(lambda y, t: jnp.full_like(y, rate), BOUNDARY, s)
    )(state)

    # ended after the allowed attempts, then restarted with the rate it has,
    # the ramp's step is taken
    assert bdf.MAX_STEP_ATTEMPTS <= len(attempts) <= bdf.MAX_STEP_ATTEMPTS + 4
    assert float(out.t) > T0
    np.testing.assert_allclose(np.asarray(out.y), rate * (float(out.t) - T0), rtol=1e-6)


def test_a_step_tried_too_often_ends_above_the_floor(monkeypatch):
    # A step far above the floor that fails every attempt ends after the
    # allowed attempts, once before the restart and once after: three
    # attempts from 1e-3 shrink it at most 125-fold, far from the floor.
    def run():
        attempts = _count_attempts(monkeypatch)
        solver, state = _ramp_step(1e-3)
        out = jax.jit(
            lambda s: solver.step(
                lambda y, t: jnp.where(t > T0, 1e12, 0.0) * jnp.ones_like(y),
                BOUNDARY,
                s,
            )
        )(state)
        monkeypatch.undo()
        return len(attempts), out

    to_the_floor, _ = run()
    monkeypatch.setattr(bdf, "MAX_STEP_ATTEMPTS", 3)
    capped, out = run()

    assert capped <= 2 * 3 < to_the_floor
    assert np.all(np.isnan(np.asarray(out.y)))
