# SPDX-License-Identifier: MIT

"""A packaged analytic-policy-gradient trainer: ``RLEnv.rollout`` through
``env.step``, a seeded ``mlp_policy`` and ``train_policy`` (Adam), on a
first-order plant asked to track a setpoint."""

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("brax")
pytest.importorskip("optax")

from jaxonomy import library as lib  # noqa: E402
from jaxonomy.optimization import RLEnv, mlp_policy, train_policy  # noqa: E402

pytestmark = pytest.mark.minimal

SETPOINT, HORIZON, DT = 1.0, 40, 0.05


class Lag(RLEnv):
    def get_reward(self, pipeline_state, obs, act):
        return -jnp.sum((obs - SETPOINT) ** 2)


def env():
    plant = lib.LTISystem(np.array([[-1.0]]), np.array([[1.0]]), np.array([[1.0]]), np.array([[0.0]]), name="lag")
    return Lag(plant, 1, DT)


def episode_loss(e, policy):
    def loss(params):
        obs, actions, _ = e.rollout(policy, params, HORIZON)
        return jnp.mean((jnp.ravel(obs)[HORIZON // 2:] - SETPOINT) ** 2) + 1e-3 * jnp.mean(actions**2)

    return loss


def test_the_trainer_reduces_the_episode_loss_and_tracks_the_setpoint():
    e = env()
    params, policy = mlp_policy((1, 8, 1), seed=0)
    loss = episode_loss(e, policy)
    result = train_policy(loss, params, iterations=150, learning_rate=0.02)
    assert result.losses.shape == (150,)
    assert result.losses[-1] < 0.05 * result.losses[0]
    obs, _, _ = e.rollout(policy, result.params, HORIZON)
    assert abs(float(jnp.ravel(obs)[-1]) - SETPOINT) < 0.1


def test_the_same_seed_trains_the_same_policy():
    e = env()
    runs = []
    for _ in range(2):
        params, policy = mlp_policy((1, 8, 1), seed=3)
        runs.append(train_policy(episode_loss(e, policy), params, iterations=20, learning_rate=0.02).losses)
    np.testing.assert_array_equal(runs[0], runs[1])
