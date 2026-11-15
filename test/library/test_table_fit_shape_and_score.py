# SPDX-License-Identifier: MIT

"""A 2-D table fit keeps the shape the physics needs (monotone along an
axis), is scored on data it did not see, and its breakpoints are proposed
by that score.

The data is an engine torque map, ``tau = u * max(350 - 1.3e-3 (w - 360)^2,
0) * sigmoid(6 (u - 0.5))``, measured at random operating points with 4 N m
of dyno noise: three independent sessions (fit, choose, held out).
"""

import numpy as np
import pytest

from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

TAU_MAX = 350.0
HELDOUT_RMSE_MAX = 0.02 * TAU_MAX     # 7 N m: a dyno's repeatability class, against a 4 N m noise floor


def torque(w, u):
    base = np.clip(TAU_MAX - 1.3e-3 * (w - 360.0) ** 2, 0.0, None)
    return u * base / (1.0 + np.exp(-6.0 * (u - 0.5)))


def session(seed, n):
    rng = np.random.default_rng(seed)
    w, u = rng.uniform(80.0, 650.0, n), rng.uniform(0.0, 1.0, n)
    return w, u, torque(w, u) + rng.normal(0.0, 4.0, n)


def test_a_noisy_cloud_breaks_monotonicity_unless_the_fit_is_constrained():
    w, u, z = session(101, 800)
    xp, yp = np.linspace(80.0, 650.0, 13), np.linspace(0.0, 1.0, 13)
    free = np.asarray(lib.fit_table_2d(xp, yp, w, u, z, smoothness=0.05))
    assert (np.diff(free, axis=1) < 0).any()      # the repro: not monotone in throttle
    held = np.asarray(lib.fit_table_2d(xp, yp, w, u, z, smoothness=0.05, monotone=(None, "increasing")))
    assert (np.diff(held, axis=1) >= -1e-9).all()
    score = lib.score_table_2d(xp, yp, held, *session(303, 300))
    assert score.monotone[1] == "increasing" and score.samples == 300


def test_proposed_breakpoints_meet_the_held_out_bound_and_the_shape():
    train, val, test = session(101, 800), session(202, 300), session(303, 300)
    choice = lib.propose_breakpoints_2d(*train, val, smoothness=0.05, monotone=(None, "increasing"))
    assert len(choice.scores) == 8 and choice.score is choice.scores[(len(choice.xp), len(choice.yp))]
    held_out = lib.score_table_2d(choice.xp, choice.yp, choice.table, *test)
    assert held_out.rmse <= HELDOUT_RMSE_MAX
    assert held_out.monotone[1] == "increasing"


def test_both_axes_can_be_constrained():
    w, u, z = session(7, 400)
    xp, yp = np.linspace(80.0, 650.0, 6), np.linspace(0.0, 1.0, 6)
    table = np.asarray(lib.fit_table_2d(xp, yp, w, u, -z, monotone=("decreasing", "decreasing")))
    assert (np.diff(table, axis=0) <= 1e-7).all() and (np.diff(table, axis=1) <= 1e-7).all()
