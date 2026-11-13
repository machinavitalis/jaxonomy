# SPDX-License-Identifier: MIT

# Skip the entire module when flax/brax are not installed (RLEnv hard-depends on both)
import pytest
pytest.importorskip("flax", reason="flax not installed; skipping RL tests")
pytest.importorskip("brax", reason="brax not installed; skipping RL tests")

import jax
import jax.numpy as jnp

import jaxonomy
from jaxonomy import library
from jaxonomy.optimization import RLEnv
from jaxonomy.testing import requires_jax


def make_submodel(name="double_integrator"):
    builder = jaxonomy.DiagramBuilder()
    int_v = builder.add(library.Integrator(initial_state=[0.0], name="int_v"))
    int_x = builder.add(library.Integrator(initial_state=[0.0], name="int_x"))

    mux = builder.add(library.Multiplexer(2, name="state"))
    builder.connect(int_x.output_ports[0], mux.input_ports[0])
    builder.connect(int_v.output_ports[0], mux.input_ports[1])

    builder.connect(int_v.output_ports[0], int_x.input_ports[0])
    builder.export_input(int_v.input_ports[0], "u")
    builder.export_output(mux.output_ports[0], "x")

    return builder.build(name=name)


class DoubleIntegratorEnv(RLEnv):
    def __init__(self, dt):
        plant = make_submodel(name="plant")
        self.int_x_id = plant["int_x"].system_id
        self.int_v_id = plant["int_v"].system_id
        super().__init__(plant, act_size=1, dt=dt)

    def randomize(self, context, key):
        x0, v0 = jax.random.uniform(key, (2, 1))
        x_context = context[self.int_x_id].with_continuous_state(x0)
        v_context = context[self.int_v_id].with_continuous_state(v0)
        return context.with_subcontext(self.int_x_id, x_context).with_subcontext(
            self.int_v_id, v_context
        )

    def get_reward(self, context, obs, act):
        x = obs
        Q = jnp.array([[1.0, 0.0], [0.0, 0.0]])
        xQx = jnp.dot(x, jnp.dot(Q, x))
        uRu = 1e-2 * jnp.sum(jnp.square(act))
        return -self.dt * (xQx + uRu)

    def get_done(self, context, obs):
        x = context[self.int_x_id].continuous_state[0]
        v = context[self.int_v_id].continuous_state[0]
        return jnp.where(
            (jnp.abs(x) < 0.01) & (jnp.abs(v) < 0.01),
            1.0,
            0.0,
        )


@pytest.fixture
def env():
    dt = 0.1
    return DoubleIntegratorEnv(dt)


@pytest.fixture
def rng():
    return jax.random.PRNGKey(0)


@requires_jax()
def test_initialization(env):
    assert env is not None
    assert env.action_size == 1
    assert hasattr(env, "int_x_id")
    assert hasattr(env, "int_v_id")


@requires_jax()
def test_step_function(env, rng):
    initial_state = env.reset(rng)
    action = jnp.array([0.1])
    next_state = env.step(initial_state, action)

    assert next_state is not None
    assert isinstance(next_state.obs, jax.Array)
    assert isinstance(next_state.reward, jax.Array)
    assert isinstance(next_state.done, jax.Array)


@requires_jax()
def test_reward_calculation(env, rng):
    initial_state = env.reset(rng)
    action = jnp.array([0.1])
    obs = env._get_obs(initial_state.pipeline_state, action)
    reward = env.get_reward(initial_state.pipeline_state, obs, action)

    assert reward is not None
    assert isinstance(reward, jax.Array)


@requires_jax()
def test_termination_condition(env, rng):
    initial_state = env.reset(rng)
    action = jnp.array([0.0])
    next_state = env.step(initial_state, action)

    done = env.get_done(next_state.pipeline_state, next_state.obs)

    assert done is not None
    assert isinstance(done, jax.Array)


@requires_jax()
def test_randomization(env, rng):
    context = env.reset(rng).pipeline_state
    randomized_context = env.randomize(context, rng)

    assert randomized_context is not None
    assert isinstance(randomized_context, jaxonomy.framework.ContextBase)


def _first_order_plant(adapter):
    """x' = -x + u, built from a Gain and an Integrator (scalar signals)."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(library.Integrator(0.0, name="x"))
    k = b.add(library.Gain(-1.0, name="k"))
    s = b.add(library.Adder(2, operators="++", name="s"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[0])
    b.connect(s.output_ports[0], x.input_ports[0])
    if adapter:
        a = b.add(library.FeedthroughBlock(lambda u: u[0], name="adapter"))
        b.connect(a.output_ports[0], s.input_ports[1])
        b.export_input(a.input_ports[0], "u")
    else:
        b.export_input(s.input_ports[1], "u")
    b.export_output(x.output_ports[0], "y")
    return b.build(name="plant")


class _TrackOne(RLEnv):
    def get_reward(self, pipeline_state, obs, act):
        return -jnp.sum((obs - 1.0) ** 2)


@requires_jax()
@pytest.mark.parametrize("adapter", [True, False], ids=["adapter", "scalar_input"])
def test_reward_is_differentiable_through_step(adapter):
    env = _TrackOne(_first_order_plant(adapter), 1, 0.1)
    state = env.reset(jax.random.PRNGKey(0))

    def reward(a):
        return env.step(state, a).reward

    grad = jax.grad(reward)(jnp.array([0.5]))
    # y(dt) = u (1 - e^-dt) from y(0) = 0, so d/du -(y - 1)^2 = -2 (y - 1)(1 - e^-dt)
    g = 1.0 - jnp.exp(-0.1)
    expected = -2.0 * (0.5 * g - 1.0) * g
    assert grad.shape == (1,)
    assert float(grad[0]) == pytest.approx(float(expected), rel=1e-4)


def _sampled_plant():
    """x' = -x + u, with u held by a zero-order hold at a quarter of dt."""
    b = jaxonomy.DiagramBuilder()
    x = b.add(library.Integrator(0.0, name="x"))
    k = b.add(library.Gain(-1.0, name="k"))
    hold = b.add(library.ZeroOrderHold(0.025, name="hold"))
    s = b.add(library.Adder(2, operators="++", name="s"))
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], s.input_ports[0])
    b.connect(hold.output_ports[0], s.input_ports[1])
    b.connect(s.output_ports[0], x.input_ports[0])
    b.export_input(hold.input_ports[0], "u")
    b.export_output(x.output_ports[0], "y")
    return b.build(name="plant")


def _episode_gradient(env, n_steps=20):
    state0 = env.reset(jax.random.PRNGKey(0))

    def total(actions):
        def body(state, a):
            state = env.step(state, a)
            return state, state.reward

        return jnp.sum(jax.lax.scan(body, state0, actions)[1])

    return jax.jit(jax.grad(total)), jnp.linspace(0.0, 1.0, n_steps)[:, None]


_GENEROUS = jaxonomy.SimulatorOptions(enable_autodiff=True, max_major_steps=200)


@requires_jax()
@pytest.mark.parametrize("make_plant", [lambda: _first_order_plant(False), _sampled_plant],
                         ids=["continuous", "sampled"])
def test_default_step_bound_keeps_the_episode_gradient(make_plant):
    env = _TrackOne(make_plant(), 1, 0.1)
    # One period of the continuous plant is one major step; the sampled one
    # adds the hold's updates in it.
    assert env.sim_options.max_major_steps <= 2 * (1 + 2 * 5)
    grad, actions = _episode_gradient(env)
    ref_grad, _ = _episode_gradient(_TrackOne(make_plant(), 1, 0.1, sim_options=_GENEROUS))
    g, ref = grad(actions), ref_grad(actions)
    assert jnp.all(jnp.abs(ref) > 1e-3)
    assert jnp.allclose(g, ref, rtol=1e-10, atol=0.0), (g, ref)


@requires_jax()
def test_default_step_bound_makes_the_episode_gradient_cheaper():
    import statistics
    import time

    def warm_median(env, runs=7):
        grad, actions = _episode_gradient(env)
        jax.block_until_ready(grad(actions))
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            jax.block_until_ready(grad(actions))
            times.append(time.perf_counter() - t0)
        return statistics.median(times)

    fast = warm_median(_TrackOne(_first_order_plant(False), 1, 0.1))
    slow = warm_median(_TrackOne(_first_order_plant(False), 1, 0.1, sim_options=_GENEROUS))
    # About 6 to 10 times here; 2 leaves room for a loaded machine.
    assert slow > 2.0 * fast, (slow, fast)
