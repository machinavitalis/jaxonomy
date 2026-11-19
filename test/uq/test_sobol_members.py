# SPDX-License-Identifier: MIT
"""``sobol_indices`` keeps the Saltelli members it ran.

Each of the ``N (d + 2)`` simulations behind the indices is a member of the
result: its swept values, the matrix and row it came from, its quantity of
interest, and a replay that runs it alone and gives the batch's row bit for
bit, as every other study's members do.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxonomy import DiagramBuilder, SimulatorOptions
from jaxonomy.library import Gain, Integrator
from jaxonomy.uq import SobolIndices, Uniform, sobol_indices

pytestmark = pytest.mark.minimal

OPTIONS = SimulatorOptions(
    math_backend="jax", ode_solver_method="dopri5", rtol=1e-8, atol=1e-10,
    max_major_steps=200,
)
DISTRIBUTIONS = {
    "g.gain": Uniform(-2.0, -0.5),
    "h.gain": Uniform(0.9, 1.1),
}
N = 8


def _decay():
    """x' = g x, x(0) = 1, read through a gain: y = h x."""
    b = DiagramBuilder()
    g = b.add(Gain(gain=-1.0, name="g"))
    intg = b.add(Integrator(initial_state=1.0, name="intg"))
    h = b.add(Gain(gain=1.0, name="h"))
    b.connect(g.output_ports[0], intg.input_ports[0])
    b.connect(intg.output_ports[0], g.input_ports[0])
    b.connect(intg.output_ports[0], h.input_ports[0])
    return b.build(name="decay")


def _final(res):
    return jnp.asarray(res.outputs["y"][:, -1])


def _study(fused):
    diagram = _decay()
    return sobol_indices(
        diagram,
        (0.0, 1.0),
        DISTRIBUTIONS,
        _final,
        n_samples=N,
        options=OPTIONS,
        recorded_signals={"y": diagram["h"].output_ports[0]},
        key=jax.random.PRNGKey(3),
        fused=fused,
    )


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "per_matrix"])
def test_sobol_indices_returns_its_members_beside_the_indices(fused):
    """The result is the indices as before, and every member opens alone:
    its values are its matrix row, and its replay is its row of the batch."""
    result = _study(fused)
    assert isinstance(result, SobolIndices) and isinstance(result, dict)
    assert set(result) == set(DISTRIBUTIONS)
    assert set(result["g.gain"]) == {"first_order", "total_order"}

    d = len(DISTRIBUTIONS)
    assert result.n_members == N * (d + 2)
    labels = [result.member(j).values["matrix"] for j in range(result.n_members)]
    assert labels == ["A"] * N + ["B"] * N + ["AB[g.gain]"] * N + ["AB[h.gain]"] * N

    for j in (0, N + 1, 2 * N + 2, 3 * N + 3):
        member = result.member(j)
        assert member.values["row"] == j % N
        replay = member.replay()
        final = float(np.asarray(replay.outputs["y"])[-1])
        assert final == member.values["qoi"]
        rate = float(np.asarray(member.parameters["g.gain"]))
        scale = float(np.asarray(member.parameters["h.gain"]))
        np.testing.assert_allclose(final, scale * np.exp(rate), rtol=1e-6)

    # an AB_i member is A's row with column i taken from B's row
    a, b, ab = result.member(1), result.member(N + 1), result.member(2 * N + 1)
    assert ab.parameters["g.gain"] == b.parameters["g.gain"]
    assert ab.parameters["h.gain"] == a.parameters["h.gain"]


def test_fused_and_per_matrix_studies_keep_the_same_members():
    fused, per_matrix = _study(True), _study(False)
    for j in range(fused.n_members):
        one, other = fused.member(j), per_matrix.member(j)
        assert one.parameters == other.parameters
        assert one.values == other.values


def test_an_analytic_study_has_no_members_to_open():
    """With no diagram nothing is simulated, so there is no run to open."""
    result = sobol_indices(
        None, None, DISTRIBUTIONS, lambda p: p["g.gain"] * p["h.gain"],
        n_samples=N, key=jax.random.PRNGKey(3),
    )
    assert result.n_members == 0
    with pytest.raises(ValueError, match="no diagram"):
        result.member(0)
