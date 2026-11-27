# SPDX-License-Identifier: MIT

"""Wrapper for training system models using reinforcement learning."""

from __future__ import annotations
import abc
import copy
from functools import partial
from typing import TYPE_CHECKING, Hashable

import numpy as np

import jax
import jax.numpy as jnp

import flax
from brax.envs.base import Env as BraxEnv, State as BraxState

import jaxonomy
from jaxonomy.library import Constant
from jaxonomy.framework import DiagramBuilder
from jaxonomy.framework.error import ShapeMismatchError
from jaxonomy.simulation import SimulatorOptions

if TYPE_CHECKING:
    from jaxonomy.framework import SystemBase, ContextBase

__all__ = ["RLEnv"]


def _wrapper_diagram(
    plant: SystemBase, act_size: int, input_name: str = "const_in", shape=None
) -> SystemBase:
    """Embed the plant into a larger diagram with a constant input."""
    builder = DiagramBuilder()
    submodel = builder.add(plant)
    shape = (act_size,) if shape is None else shape
    const_in = builder.add(Constant(value=np.zeros(shape), name=input_name))
    builder.connect(const_in.output_ports[0], submodel.input_ports[0])
    return builder.build()


def _prepare_context(input_id, context: ContextBase, u: jax.Array) -> ContextBase:
    """Prepare the context by updating the input port with the new value."""
    shape = jnp.shape(context[input_id].parameters["value"])
    u_context = context[input_id].with_parameter("value", jnp.reshape(u, shape))
    return context.with_subcontext(input_id, u_context)


def _forward(
    system: SystemBase,
    dt: float,
    input_id: Hashable,
    options: SimulatorOptions,
    context: ContextBase,
    u: jax.Array,
) -> ContextBase:
    """Simulate the system forward in time and return the final context."""
    context = _prepare_context(input_id, context, u)
    t0 = context.time
    results = jaxonomy.simulate(system, context, (t0, t0 + dt), options=options)
    return results.context


def _major_step_bound(system: SystemBase, dt: float) -> int:
    """Major steps one call of ``step`` (a run of length ``dt``) can take,
    doubled for safety: the end of the period, each update of every periodic
    timing that falls inside it, and two firings of each zero-crossing event.

    The reverse pass of ``step`` costs in proportion to this bound, and
    ``estimate_max_major_steps``, which sizes a whole run, never answers below
    100 (200 without a periodic event).
    """
    timings = {
        (float(ev.event_data.period), float(ev.event_data.offset))
        for ev in system.periodic_events
    }
    n = 1 + sum(int(np.ceil(dt / period)) + 1 for period, _ in timings if period > 0)
    n += 2 * system.zero_crossing_events.num_events
    return 2 * n


def _get_obs(
    plant: SystemBase, input_id: Hashable, context: ContextBase, u: jax.Array
) -> jax.Array:
    """Return the observation from the plant given the current context."""
    context = _prepare_context(input_id, context, u)
    return plant.output_ports[0].eval(context)


# Dummy subclass of brax.envs.base.State to distinguish from jaxonomy.State
# This uses flax.struct.dataclass for consistency with brax, although this is
# different from how we define custom pytrees in the rest of jaxonomy.
@flax.struct.dataclass
class RLState(BraxState):
    pass


class RLEnv(BraxEnv):
    """Base class for reinforcement learning environments in Jaxonomy.

    ``step`` is differentiable: ``jax.grad`` of a reward through it works, as
    the simulation runs with ``enable_autodiff=True`` and a major-step bound
    sized for one ``dt`` unless ``sim_options`` says otherwise: twice the end
    of the period, the periodic updates inside it and two firings of each
    zero-crossing event.  A plant whose events fire more often than that in
    one ``dt`` needs ``sim_options`` with a larger ``max_major_steps``.  The action
    is a vector of ``act_size`` entries; a plant whose input is a scalar gets
    the single entry of a one-entry action.
    """

    def __init__(
        self,
        plant: SystemBase,
        act_size: int,
        dt: float,
        sim_options: SimulatorOptions = None,
    ):
        if len(plant.input_ports) != 1:
            raise ValueError("Plant must have exactly one input port.")

        if len(plant.output_ports) != 1:
            raise ValueError("Plant must have exactly one output port.")

        self._act_size = act_size
        self._plant = plant
        self._plant_id = plant.system_id
        self.dt = dt

        # Embed the plant within a simple wrapper diagram that has a constant
        # input: a vector of ``act_size``, or a scalar for a one-entry action
        # into a plant that takes a scalar.
        input_name = "const_in"
        shape = None
        if act_size == 1:
            # Probed on a copy: a failed context creation leaves shapes
            # inferred from the wrong input in the blocks it touched.
            try:
                _wrapper_diagram(copy.deepcopy(plant), 1).create_context()
            except ShapeMismatchError:
                shape = ()
        self.diagram = _wrapper_diagram(
            plant, act_size, input_name=input_name, shape=shape
        )
        self._static_context = self.diagram.create_context()
        input_id = self.diagram[input_name].system_id

        if sim_options is None:
            sim_options = SimulatorOptions(
                enable_autodiff=True,
                max_major_steps=_major_step_bound(self.diagram, dt),
            )
        self.sim_options = sim_options

        self._forward = partial(_forward, self.diagram, dt, input_id, sim_options)
        self._get_obs = partial(_get_obs, plant, input_id)
        obs = self._get_obs(self._static_context, jnp.zeros(self._act_size))
        self._obs_size = obs.size

    @partial(jax.jit, static_argnums=0)
    def reset(self, rng: jax.Array) -> RLState:
        pipeline_state = self._static_context

        # Randomize the plant context as defined by the user-provided randomize function
        pipeline_state = self.randomize(pipeline_state, rng)

        obs = self._get_obs(pipeline_state, jnp.zeros(self._act_size))
        reward, done = jnp.zeros(2)
        metrics = {}
        return RLState(pipeline_state, obs, reward, done, metrics)  # pylint: disable=too-many-function-args

    @partial(jax.jit, static_argnums=0)
    def step(self, state: RLState, action: jax.Array) -> RLState:
        pipeline_state = self._forward(state.pipeline_state, action)
        obs = self._get_obs(pipeline_state, action)
        reward = self.get_reward(pipeline_state, obs, action)
        done = self.get_done(pipeline_state, obs)
        return state.replace(
            pipeline_state=pipeline_state, obs=obs, reward=reward, done=done
        )

    def rollout(self, policy, params, horizon: int, state: RLState = None, seed: int = 0):
        """Run ``horizon`` control periods of ``policy(params, obs)`` (an
        action of ``action_size`` entries, or a scalar for a one-entry
        action) from ``state`` (``reset`` with ``seed`` by default), through
        :meth:`step`, so ``jax.grad`` of a loss of the result is the
        analytic policy gradient.

        Returns:
            ``(observations, actions, final_state)``: the observation at
            the end of each period, shape ``(horizon, ...)``, the action
            taken in it (chosen from the observation before it), and the
            state after the last one.
        """
        if state is None:
            state = self.reset(jax.random.PRNGKey(seed))

        def body(state, _):
            action = jnp.reshape(jnp.asarray(policy(params, state.obs)), (self._act_size,))
            state = self.step(state, action)
            return state, (state.obs, action)

        final, (observations, actions) = jax.lax.scan(body, state, None, length=horizon)
        return observations, actions, final

    @property
    def action_size(self) -> int:
        return self._act_size

    @property
    def observation_size(self) -> int:
        return self._obs_size

    @property
    def backend(self) -> str:
        return "jaxonomy"

    #
    # To be overridden by subclasses
    #
    @abc.abstractmethod
    def get_reward(
        self, pipeline_state: ContextBase, obs: jax.Array, act: jax.Array
    ) -> jax.Array:
        """Return the reward for the current state and observation."""
        pass

    def get_done(self, pipeline_state: ContextBase, obs: jax.Array) -> jax.Array:
        """Return a boolean indicating whether the episode is done."""
        return 0.0

    def randomize(self, pipeline_state: ContextBase, rng: jax.Array) -> ContextBase:
        """Randomize the initial states, parameters, etc."""
        return pipeline_state

    def render(
        self,
        trajectory: list[RLState],
        height: int = 240,
        width: int = 320,
        camera: str = None,
    ) -> list[np.ndarray]:
        """Render the trajectory"""
        raise NotImplementedError(
            "Rendering is not yet supported for Jaxonomy environments."
        )


def mlp_policy(sizes, seed: int = 0, scale: float = 0.5):
    """A seeded multilayer perceptron ``policy(params, x)``: ``tanh`` hidden
    layers, a linear output; ``sizes`` from the input to the output width.
    Each layer's weights are drawn from ``normal * scale / sqrt(fan_in)``,
    its biases are zero, all from ``jax.random.PRNGKey(seed)``.

    Returns:
        ``(params, policy)``: the initial parameters (a list of
        ``{"W", "b"}`` per layer) and the function that applies them.
    """
    keys = jax.random.split(jax.random.PRNGKey(seed), len(sizes) - 1)
    params = [
        {"W": scale * jax.random.normal(k, (m, n)) / np.sqrt(m), "b": jnp.zeros(n)}
        for k, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]

    def policy(params, x):
        h = jnp.ravel(jnp.asarray(x))
        for layer in params[:-1]:
            h = jnp.tanh(h @ layer["W"] + layer["b"])
        return h @ params[-1]["W"] + params[-1]["b"]

    return params, policy


@flax.struct.dataclass
class PolicyTraining:
    """The result of :func:`train_policy`.

    Attributes:
        params: The trained parameters.
        losses: The loss before each update, one per iteration.
        stopped_at: The iteration an early stop ended the training at
            (``patience``), or ``None`` when it ran every iteration.
    """

    params: object
    losses: object
    stopped_at: object = flax.struct.field(pytree_node=False, default=None)


def train_policy(
    loss,
    params,
    *,
    iterations: int,
    learning_rate: float = 1e-3,
    callback=None,
    patience: int | None = None,
    min_delta: float = 0.0,
) -> PolicyTraining:
    """Train policy parameters by gradient descent on ``loss(params)``: Adam,
    ``iterations`` updates of ``learning_rate``, the gradient by reverse-mode
    autodiff through whatever ``loss`` runs (with :meth:`RLEnv.rollout`, the
    analytic policy gradient through the simulation). Deterministic given
    ``params``: seed the policy (:func:`mlp_policy`) and the episodes.

    Each iteration is one compiled step: the loss, its gradient and the Adam
    update together.

    ``callback(iteration, loss)``, when given, is called after each update
    with its number (from 1) and the loss before it (its entry of
    ``losses``), to report progress while the training runs.

    ``patience``, when given, stops the training early, as Keras'
    ``EarlyStopping`` does: once the loss has gone ``patience`` iterations
    without falling more than ``min_delta`` below its best, the training
    ends after that iteration's update (``stopped_at``). By default it runs
    every iteration.
    """
    import optax

    if patience is not None and int(patience) < 1:
        raise ValueError(f"train_policy: patience must be at least 1, got {patience}")
    if float(min_delta) < 0.0:
        raise ValueError(f"train_policy: min_delta must be >= 0, got {min_delta}")
    optimiser = optax.adam(learning_rate)
    value_and_grad = jax.value_and_grad(loss)

    @jax.jit
    def step(params, opt_state):
        value, grads = value_and_grad(params)
        updates, opt_state = optimiser.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, value

    opt_state, losses = optimiser.init(params), []
    best, waited, stopped_at = np.inf, 0, None
    for i in range(int(iterations)):
        params, opt_state, value = step(params, opt_state)
        losses.append(float(value))
        if callback is not None:
            callback(i + 1, losses[-1])
        if patience is not None:
            if losses[-1] < best - float(min_delta):
                best, waited = losses[-1], 0
            else:
                waited += 1
            if waited >= int(patience):
                stopped_at = i + 1
                break
    return PolicyTraining(params=params, losses=np.asarray(losses), stopped_at=stopped_at)
