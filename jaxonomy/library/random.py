# SPDX-License-Identifier: MIT

"""Blocks for random number generation."""

from __future__ import annotations
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from jax import random
import jax.numpy as jnp
import numpy as np

from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.error import BlockParameterError
from ._primitives_common import prng_key

if TYPE_CHECKING:
    from ..backend.typing import Array, DTypeLike, ShapeLike


__all__ = [
    "RandomNumber",
    "WhiteNoise",
    "Sensor",
    "allan_deviation",
    "AllanTerms",
    "allan_terms",
]

# NOTE: Pure-numpy versions of RandomNumber and WhiteNoise are not yet implemented.
# These would be needed when running with a numpy-only backend (no JAX).  The current
# blocks delegate to jax.random, which requires JAX to be available.


class RandomNumber(LeafSystem):
    """Discrete-time random number generator.

    Generates independent, identically distributed random numbers at each time step.
    Dispatches to `jax.random` for the actual random number generation.

    Supported distributions include "ball", "cauchy", "choice", "dirichlet",
    "exponential", "gamma", "lognormal", "maxwell", "normal", "orthogonal",
    "poisson", "randint", "truncated_normal", and "uniform".

    See https://jax.readthedocs.io/en/latest/jax.random.html#random-samplers
    for a full list of available distributions and associated parameters.

    Although the JAX random number generator is a deterministic function of the
    key, this block maintains the key as part of the discrete state, making it a
    stateful RNG.  The block can be seeded for reproducibility by passing an integer
    seed; if None, a random seed will be generated using numpy.random.

    Note that this block should typically not be used as a source of randomness for
    continuous-time systems, as it generates a discrete-time signal. For continuous
    systems, use a continuous-time noise source, such as `WhiteNoise`.

    Input ports:
        None

    Output ports:
        (0) The most recently generated random number.

    Parameters:
        dt: The rate at which random numbers are generated.
        distribution: The name of the random distribution to sample from.
        seed: An integer seed for the random number generator. If None, a random 32-bit
            seed will be generated.
        dtype: data type of the random number.  If None, the default data type for the
            specified distribution will be used.  Not all distributions support all
            data types; check the JAX documentation for details.
        distribution_parameters: A dictionary of additional parameters to pass to the
            distribution function.
    """

    class RNGState(NamedTuple):
        key: Array
        val: Array

    @classmethod
    def with_key(cls, key: "jax.Array", **kwargs) -> "RandomNumber":
        """
        Construct RandomNumber with an explicit JAX PRNGKey.

        Use this when you need independent noise streams in 
        batched (jax.vmap) simulations.

        Example:
            keys = jax.random.split(jax.random.PRNGKey(0), 16)
            
            # Each diagram gets a different key
            diagrams = [
                build_diagram_with(
                    RandomNumber.with_key(keys[i], ...)
                )
                for i in range(16)
            ]
            
            # OR with with_parameters (preferred):
            diagram.with_parameters({"noise.key": keys[i]})

        Args:
            key: JAX PRNGKey array (shape (2,) for default RNG)
            **kwargs: other constructor arguments
        """
        instance = cls(**kwargs)
        instance._explicit_key = key
        return instance

    @parameters(static=["distribution", "seed", "shape"])
    def __init__(
        self,
        dt: float,
        distribution: str = "normal",  # UI only exposes 'normal' for now
        seed: int = None,
        dtype: DTypeLike = None,
        shape: ShapeLike = (),
        name: str = None,
        ui_id: str = None,
        **distribution_parameters,
    ):
        super().__init__(name=name, ui_id=ui_id)
        self.dt = dt

        # Declare config parameters for serialization
        self.declare_static_parameters(**distribution_parameters)

        # Add to the data type if specified.  Since not all distributions
        # support this parameter (though most do), we don't want to do this
        # unconditionally.
        if dtype is not None:
            distribution_parameters["dtype"] = dtype

        self.declare_output_port(
            self._output,
            period=dt,
            offset=0.0,
        )

        self.declare_periodic_update(
            self._update,
            period=dt,
            offset=0.0,
        )

    def initialize(
        self,
        distribution: str = "normal",  # UI only exposes 'normal' for now
        seed: int = None,
        shape: ShapeLike = (),
        **distribution_parameters,
    ):
        # Supposedly all distributions support the shape parameter
        if shape is not None and shape != ():
            distribution_parameters["shape"] = shape

        self.rng = partial(getattr(random, distribution), **distribution_parameters)

        if hasattr(self, "_explicit_key"):
            key = self._explicit_key
            self.unseeded = False
        else:
            self.unseeded = seed is None
            key = random.PRNGKey(
                np.random.randint(0, 2**32, dtype=np.int64) if seed is None else seed
            )

        self.declare_discrete_state(
            default_value=self._initial_state(key), as_array=False
        )

    def _initial_state(self, key):
        # The discrete state is a tuple of (key, val) pairs.  Because of the way that
        # JAX maintains RNG state, we need to keep track of the key as well as the
        # most recently generated value.
        key, subkey = random.split(key)
        return self.RNGState(
            key=key,
            val=self.rng(subkey),  # Initial random number with the right data type
        )

    def rng_state_for_seed(self, seed: int):
        """The discrete state this block starts from when seeded with ``seed``."""
        return self._initial_state(prng_key(seed))

    def _output(self, _time, state, *_inputs, **_parameters):
        return state.discrete_state.val

    def _update(self, _time, state, *_inputs, **_parameters):
        key, subkey = random.split(state.discrete_state.key)
        return self.RNGState(
            key=key,
            val=self.rng(subkey),
        )


class WhiteNoise(LeafSystem):
    """Continuous-time white noise generator.

    Generates a band-limited white noise signal using a sinc-interpolated random
    number generator.  The output signal is a continuous-time signal, but the
    underlying random number generator is discrete-time.  As a result, the signal
    is not truly white, but is band-limited by the sample rate.  The resulting signal
    has the following approximate two-sided power spectral density:
    ```
    S(f) = A / fs if |f| < fs / 2 else 0,
    ```
    where `A` is the noise power and `fs = 1 / correlation_time` is the sample
    rate: the one-sided density is `2 A / fs` from 0 to `fs / 2`. A white noise
    of two-sided density `N**2` up to `fs / 2` has `noise_power = N**2 * fs`.

    See Ch. 10.4 in Baraniuk, "Signal Processing and Modeling" for details:
        https://shorturl.at/floRZ

    The output signal will have variance `A`, zero mean, and will decorrelate at
    the sample rate.

    Input ports:
        None

    Output ports:
        (0) The band-limited white noise signal with variance `noise_power`, zero
            mean, and correlation time `dt`.

    Parameters:
        correlation_time: The correlation time of the output signal and the inverse of
            the bandwidth. It is the sample frequency of the underlying random number
            generator.
        noise_power: The variance of the white noise signal. Also scales the amplitude
            of the power spectral density.
        num_samples: The number of samples to use for sinc interpolation.  More samples
            will result in a more accurate approximation of the ideal power spectrum,
            but will also increase the computational cost.  The default of 10 is
            sufficient for most applications.
        seed: An integer seed for the random number generator. If None, a random 32-bit
            seed will be generated.
        dtype: data type of the random number.  If None, defaults to float.
        shape: The shape of the output signal.  If empty, the output will be a scalar.
    """

    class RNGState(NamedTuple):
        key: Array
        samples: Array
        t_last: float = 0.0

    @classmethod
    def with_key(cls, key: "jax.Array", **kwargs) -> "WhiteNoise":
        """
        Construct WhiteNoise with an explicit JAX PRNGKey.

        Use this when you need independent noise streams in 
        batched (jax.vmap) simulations.

        Example:
            keys = jax.random.split(jax.random.PRNGKey(0), 16)
            
            # Each diagram gets a different key
            diagrams = [
                build_diagram_with(
                    WhiteNoise.with_key(keys[i], ...)
                )
                for i in range(16)
            ]
            
            # OR with with_parameters (preferred):
            diagram.with_parameters({"noise.key": keys[i]})

        Args:
            key: JAX PRNGKey array (shape (2,) for default RNG)
            **kwargs: other constructor arguments
        """
        instance = cls(**kwargs)
        instance._explicit_key = key
        return instance

    @parameters(
        static=["num_samples", "shape", "seed", "noise_power"],
        dynamic=["correlation_time"],
    )
    def __init__(
        self,
        correlation_time,
        noise_power: float = 1.0,
        num_samples: int = 10,
        seed: int = None,
        dtype: DTypeLike = None,
        shape: ShapeLike = (),
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dtype = dtype

        self.declare_output_port(self._output)
        self.declare_periodic_update(
            self._update,
            period=correlation_time,
            offset=0.0,
        )

    def initialize(
        self,
        correlation_time,
        noise_power: float = 1.0,
        num_samples: int = 10,
        seed: int = None,
        shape: ShapeLike = (),
    ):
        self.shape = tuple(map(int, shape))
        self.N = num_samples

        self.noise_power = noise_power
        self.shift = np.arange(self.N) - (self.N - 1) / 2
        self.rng = partial(random.normal, dtype=self.dtype)

        # The default state is a tuple of (key, samples) pairs.  The continuous-time
        # output signal is reconstructed from the samples using a sinc interpolation.
        if hasattr(self, "_explicit_key"):
            key = self._explicit_key
            self.unseeded = False
        else:
            self.unseeded = seed is None
            seed = (
                np.random.randint(0, 2**32, dtype=np.int64) if seed is None else int(seed)
            )
            key = random.PRNGKey(int(seed))
        self.declare_discrete_state(
            default_value=self._initial_state(key), as_array=False
        )

    def _initial_state(self, key):
        key, subkey = random.split(key)
        return self.RNGState(
            key=key,
            samples=self.sample(subkey, shape=(self.N, *self.shape)),
        )

    def rng_state_for_seed(self, seed: int):
        """The discrete state this block starts from when seeded with ``seed``."""
        return self._initial_state(prng_key(seed))

    def sample(self, key, shape):
        return jnp.sqrt(self.noise_power) * self.rng(key, shape)

    def _output(self, time, state, *_inputs, **parameters):
        t_last = state.discrete_state.t_last

        # Time relative to the last discrete sample, in units of
        # samples.  This is the argument to the sinc function.
        w = (time - t_last) / parameters["correlation_time"] - self.shift

        # Clip the time values to limit discontinuities resulting
        # from sample updates.
        w = jnp.clip(w, -self.N // 2, self.N // 2)

        # Shift the axes so that the last axis is the sample index.
        # This is the index that will be contracted over
        samples = jnp.moveaxis(state.discrete_state.samples, 0, -1)

        return jnp.sum(samples * jnp.sinc(w), axis=-1)

    def _update(self, time, state, *_inputs, **_parameters):
        key, subkey = random.split(state.discrete_state.key)

        new_sample = self.sample(subkey, (1, *self.shape))
        samples = jnp.concatenate((state.discrete_state.samples[1:], new_sample))

        return self.RNGState(
            key=key,
            samples=samples,
            t_last=time,
        )


# The bias instability is 1/f noise made as a sum of first-order Gauss-Markov
# processes whose time constants are half a decade apart, from the sample
# period up to this many seconds.
_FLICKER_LONGEST_S = 1.0e4
_FLICKER_SPACING = np.sqrt(10.0)


class Sensor(LeafSystem):
    """A sampled sensor built from the figures of its datasheet.

    At each tick ``t[k] = k * dt`` the block samples its input, the true
    value ``u``, and takes the measurement
    ```
    m[k] = Q(u(t[k]) + w[k] + b[k] + r[k])
    ```
    with ``w`` white noise, ``b`` the bias instability (flicker, or 1/f,
    noise), ``r`` the rate random walk and ``Q`` rounding to the quantisation
    step. Each measurement is delivered ``latency`` seconds after it is taken
    and held until the next one. A sample is lost with probability
    ``dropout_probability``: the output then holds the last measurement
    delivered and ``valid`` is False. ``valid`` is held between ticks like
    ``y``, so a Kalman filter's validity input takes it as is only at the
    sensor's own rate; a filter that samples faster reads the same
    measurement as valid on every one of its ticks until the next arrives.

    The three noise figures are the coefficients of IEEE Std 952-1997
    (Annex C), in the units of the measured quantity ("units" below). At rest
    the output's Allan deviation (:func:`allan_deviation`) is
    ```
    sigma(tau)**2 = N**2 / tau + (2 ln 2 / pi) * B**2 + K**2 * tau / 3
    ```
    a slope of -1/2 where the white noise dominates, a floor of
    ``0.664 * B`` and a slope of +1/2 where the random walk dominates. For a
    gyro in deg/s, ``N`` is the angle random walk (deg/s/sqrt(Hz), or deg/sqrt(s);
    times 60 for deg/sqrt(h)) and ``K`` the rate random walk.

    Input ports:
        (0) The true value, of shape ``shape``.

    Output ports:
        (0) y: the measurement delivered at the last tick, held between ticks.
        (1) valid: True where that tick delivered a new measurement; False
            on a lost sample and before the first measurement arrives
            (``t < latency``), when ``y`` holds the last one delivered (0
            before the first). Of shape ``shape``.
        (2) fresh, with ``fresh_output=True``: ``valid`` at the sensor's own
            ticks and False between them, so a block that samples faster
            (a Kalman filter at a higher rate) reads each measurement as new
            once, on the tick it arrives. A reader whose ticks never fall on
            the sensor's never sees it. Of shape ``shape``.

    Parameters:
        dt: The sample period, in seconds.
        noise_density: ``N``, in units/sqrt(Hz): the white noise. Its
            two-sided power spectral density is ``N**2``, so each sample's
            white noise has standard deviation ``N / sqrt(dt)``; a density
            quoted one-sided (an rms noise of ``D * sqrt(f)`` over a bandwidth
            ``f``) is ``N = D / sqrt(2)``. Default 0.
        bias_instability: ``B``, in units: the Allan deviation's floor is
            ``B * sqrt(2 ln 2 / pi) = 0.664 * B``, so a datasheet that quotes
            that floor gives ``B = floor / 0.664``. The 1/f noise is a sum of
            first-order Gauss-Markov processes with time constants half a
            decade apart, from ``dt`` to 1e4 s, each of variance
            ``B**2 ln(sqrt(10)) / pi``: the floor holds to 2 % from about
            ``30 dt`` to about 1000 s. The bias starts at 0 (no turn-on bias).
            Default 0.
        rate_random_walk: ``K``, in units/sqrt(s): a random walk of the bias,
            whose Allan deviation is ``K * sqrt(tau / 3)``. Default 0.
        quantization_step: The output resolution (one LSB), in units: each
            measurement is rounded to a multiple of it. 0, the default, for
            none.
        latency: The delay from taking a measurement to delivering it, in
            seconds; a whole number of sample periods. Default 0, which makes
            the output feedthrough from the input.
        dropout_probability: The probability that a sample is lost,
            independently of the others. Default 0.
        shape: The shape of the input and of the outputs. Default ``()``.
        seed: An integer seed of the noise. If None, one is drawn from
            numpy.random, and ``simulate(..., seed=N)`` replaces it with one
            derived from ``N`` and the block's id (DEC-034).
        fresh_output: Declare the output ``fresh``. Default False.
    """

    # It samples its input at ``dt`` by design, as a ``ZeroOrderHold`` does:
    # the rate check takes it as the sampler of a continuous input.
    _jaxonomy_resamples_input = True

    class SensorState(NamedTuple):
        key: Array
        # the noise of the sample due at the next tick
        white: Array
        bias: Array  # its Gauss-Markov components, shape (n_bias, *shape)
        walk: Array
        lost: Array  # whether that sample is lost
        # measurements taken and not yet delivered, oldest first
        in_flight: Array  # shape (n_delay, *shape)
        arrived: Array  # False for a slot that predates the first measurement
        output: Array  # the last measurement delivered

    @parameters(
        static=[
            "dt",
            "noise_density",
            "bias_instability",
            "rate_random_walk",
            "quantization_step",
            "latency",
            "dropout_probability",
            "shape",
            "seed",
            "fresh_output",
        ]
    )
    def __init__(
        self,
        dt,
        noise_density=0.0,
        bias_instability=0.0,
        rate_random_walk=0.0,
        quantization_step=0.0,
        latency=0.0,
        dropout_probability=0.0,
        shape=(),
        seed=None,
        fresh_output=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dt = dt
        self.shape = tuple(map(int, shape))
        self.n_delay = self._whole_periods(dt, latency)

        self.declare_input_port()
        # With a latency the output is a measurement taken earlier: state only.
        feedthrough = self.n_delay == 0
        prerequisites = [DependencyTicket.xd]
        if feedthrough:
            prerequisites.append(self.input_ports[0].ticket)
        held = dict(
            period=dt,
            offset=0.0,
            requires_inputs=feedthrough,
            prerequisites_of_calc=prerequisites,
        )
        self.declare_output_port(
            self._output_y, name="y", default_value=jnp.zeros(self.shape), **held
        )
        valid = self.declare_output_port(
            self._output_valid,
            name="valid",
            default_value=jnp.zeros(self.shape, dtype=bool),
            **held,
        )
        # What the rate check says to a faster block reading the held flag.
        self.output_ports[valid].read_faster_instead = (
            "'valid' is held between the sensor's ticks, so a faster block takes "
            "each measurement as new on every one of its own ticks: "
            + ("read" if fresh_output else "build it with Sensor(fresh_output=True) and read")
            + " its 'fresh' output instead, true only on the tick a measurement "
            "arrives and made to be read at any rate"
        )
        if fresh_output:
            # Not held: read at the instant, True only on the sensor's ticks,
            # and made to be read at another rate (no crossing to hold).
            idx = self.declare_output_port(
                self._output_fresh,
                name="fresh",
                default_value=jnp.zeros(self.shape, dtype=bool),
                requires_inputs=feedthrough,
                prerequisites_of_calc=[*prerequisites, DependencyTicket.time],
            )
            self.output_ports[idx].read_at_any_rate = True
        self.declare_periodic_update(self._update, period=dt, offset=0.0)

    def _whole_periods(self, dt, latency):
        n = int(round(latency / dt))
        if latency < 0 or abs(n * dt - latency) > 1e-9 * max(dt, latency):
            raise BlockParameterError(
                message=(
                    f"Sensor {self.name}: latency {latency} s is not a whole "
                    f"number of sample periods of {dt} s."
                ),
                system=self,
                parameter_name="latency",
            )
        return n

    def initialize(
        self,
        dt,
        noise_density,
        bias_instability,
        rate_random_walk,
        quantization_step,
        latency,
        dropout_probability,
        shape,
        seed,
        fresh_output=False,
    ):
        figures = dict(
            noise_density=noise_density,
            bias_instability=bias_instability,
            rate_random_walk=rate_random_walk,
            quantization_step=quantization_step,
        )
        for name, value in figures.items():
            if value < 0:
                raise BlockParameterError(
                    message=f"Sensor {self.name}: {name} must be >= 0, got {value}.",
                    system=self,
                    parameter_name=name,
                )
        if not 0 <= dropout_probability < 1:
            raise BlockParameterError(
                message=(
                    f"Sensor {self.name}: dropout_probability must be in [0, 1), "
                    f"got {dropout_probability}."
                ),
                system=self,
                parameter_name="dropout_probability",
            )

        self.quantization_step = quantization_step
        self.dropout_probability = dropout_probability
        self.white_std = noise_density / np.sqrt(dt)
        self.walk_step = rate_random_walk * np.sqrt(dt)
        if bias_instability > 0:
            n_bias = 1 + int(
                np.floor(np.log(_FLICKER_LONGEST_S / dt) / np.log(_FLICKER_SPACING))
            )
            tau = dt * _FLICKER_SPACING ** np.arange(max(n_bias, 1))
        else:
            tau = np.zeros(0)
        decay = np.exp(-dt / tau)
        std = bias_instability * np.sqrt(np.log(_FLICKER_SPACING) / np.pi)
        column = (-1,) + (1,) * len(self.shape)
        self.bias_decay = decay.reshape(column)
        self.bias_drive = (std * np.sqrt(1.0 - decay**2)).reshape(column)

        self.unseeded = seed is None
        if seed is None:
            seed = int(np.random.randint(0, 2**32, dtype=np.int64))
        self.declare_discrete_state(
            default_value=self._initial_state(prng_key(seed)), as_array=False
        )

    def _initial_state(self, key):
        key, k_white, k_lost = random.split(key, 3)
        return self.SensorState(
            key=key,
            white=self.white_std * random.normal(k_white, self.shape),
            bias=jnp.zeros(self.bias_decay.shape[:1] + self.shape),
            walk=jnp.zeros(self.shape),
            lost=random.uniform(k_lost) < self.dropout_probability,
            in_flight=jnp.zeros((self.n_delay, *self.shape)),
            arrived=jnp.zeros(self.n_delay, dtype=bool),
            output=jnp.zeros(self.shape),
        )

    def rng_state_for_seed(self, seed: int):
        """The discrete state this block starts from when seeded with ``seed``."""
        return self._initial_state(prng_key(seed))

    def _measure(self, s, u):
        m = u + s.white + jnp.sum(s.bias, axis=0) + s.walk
        if self.quantization_step > 0:
            m = self.quantization_step * jnp.round(m / self.quantization_step)
        return m

    def _deliver(self, s, u):
        """The output of this tick and whether it is a new measurement."""
        if self.n_delay == 0:
            candidate, arrived = self._measure(s, u), True
        else:
            candidate, arrived = s.in_flight[0], s.arrived[0]
        valid = jnp.logical_and(arrived, jnp.logical_not(s.lost))
        return jnp.where(valid, candidate, s.output), valid

    def _output_y(self, _time, state, *inputs, **_params):
        u = inputs[0] if inputs else None
        return self._deliver(state.discrete_state, u)[0]

    def _output_valid(self, _time, state, *inputs, **_params):
        u = inputs[0] if inputs else None
        return jnp.broadcast_to(self._deliver(state.discrete_state, u)[1], self.shape)

    def _output_fresh(self, time, state, *inputs, **_params):
        u = inputs[0] if inputs else None
        k = jnp.round(time / self.dt)
        on_tick = jnp.abs(time - k * self.dt) <= 1e-9 * jnp.maximum(self.dt, jnp.abs(time))
        valid = self._deliver(state.discrete_state, u)[1]
        return jnp.broadcast_to(jnp.logical_and(valid, on_tick), self.shape)

    def _update(self, _time, state, u, **_params):
        s = state.discrete_state
        output, _ = self._deliver(s, u)
        in_flight, arrived = s.in_flight, s.arrived
        if self.n_delay > 0:
            in_flight = jnp.concatenate([in_flight[1:], self._measure(s, u)[None]])
            arrived = jnp.concatenate([arrived[1:], jnp.ones(1, dtype=bool)])
        key, k_white, k_bias, k_walk, k_lost = random.split(s.key, 5)
        return self.SensorState(
            key=key,
            white=self.white_std * random.normal(k_white, self.shape),
            bias=self.bias_decay * s.bias
            + self.bias_drive * random.normal(k_bias, s.bias.shape),
            walk=s.walk + self.walk_step * random.normal(k_walk, self.shape),
            lost=random.uniform(k_lost) < self.dropout_probability,
            in_flight=in_flight,
            arrived=arrived,
            output=output,
        )


def allan_deviation(y, dt, taus):
    """The overlapping Allan deviation of an evenly sampled signal.

    The estimator of IEEE Std 952-1997 (Annex C): with ``theta`` the
    integral of ``y`` and a cluster time ``tau = m * dt``,
    ```
    sigma(tau)**2 = sum_k (theta[k + 2m] - 2 theta[k + m] + theta[k])**2
                    / (2 tau**2 (n + 1 - 2m))
    ```
    over every ``k``, so the clusters overlap. A constant or linear trend in
    ``theta`` (a constant ``y``) does not change it.

    Args:
        y: The samples, of shape ``(n,)`` or ``(n, ...)``: one channel per
            trailing index.
        dt: The sample period, in seconds.
        taus: The cluster times, in seconds. Each is rounded to a whole
            number ``m`` of samples, with ``1 <= m <= n / 2``.

    Returns:
        ``(tau, adev)``: the cluster times used, ``m * dt``, and the Allan
        deviation at each, of shape ``(len(taus), ...)``.
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    m = np.round(np.atleast_1d(np.asarray(taus, dtype=float)) / dt).astype(int)
    if np.any(m < 1) or np.any(2 * m > n):
        raise ValueError(
            f"cluster times must lie between dt = {dt} and n * dt / 2 = "
            f"{n * dt / 2} for {n} samples, got {np.asarray(taus)}"
        )
    theta = dt * np.concatenate(
        [np.zeros((1, *y.shape[1:])), np.cumsum(y - y.mean(axis=0), axis=0)]
    )
    adev = np.empty((len(m), *y.shape[1:]))
    for i, mi in enumerate(m):
        d = theta[2 * mi :] - 2 * theta[mi : n + 1 - mi] + theta[: n + 1 - 2 * mi]
        adev[i] = np.sqrt(np.mean(d**2, axis=0) / 2) / (mi * dt)
    return m * dt, adev


class AllanTerms(NamedTuple):
    """The noise terms :func:`allan_terms` reads from an Allan deviation.

    Attributes:
        N: The white noise density (angle or velocity random walk), in
            units/sqrt(Hz), i.e. units * sqrt(s); ``Sensor``'s ``noise_density``.
        B: The bias instability, in units; ``Sensor``'s ``bias_instability``
            (the floor of the deviation is ``0.664 * B``).
        K: The rate random walk, in units/sqrt(s); ``Sensor``'s
            ``rate_random_walk``.
        tau: The cluster times fitted, in seconds.
        fitted_adev: The fitted Allan deviation at each of them, in units.
    """

    N: float
    B: float
    K: float
    tau: np.ndarray
    fitted_adev: np.ndarray


def allan_terms(tau, adev, samples, dt) -> AllanTerms:
    """The white noise ``N``, bias instability ``B`` and rate random walk ``K``
    of an Allan deviation, as IEEE Std 952-1997 (Annex C) defines them.

    Fits
    ```
    sigma(tau)**2 = N**2 / tau + (2 ln 2 / pi) * B**2 + K**2 * tau / 3
    ```
    the standard's form, whose flat term is ``(2 ln 2 / pi) B**2`` (a floor
    of ``sqrt(2 ln 2 / pi) B = 0.664 B``), as ``Sensor`` takes ``B``. The fit
    is a weighted non-negative least squares on ``sigma**2``, linear in
    ``(N**2, B**2, K**2)``. Each cluster time is weighted by its confidence:
    with ``n = samples`` and ``m = tau / dt`` samples per cluster, the
    estimate's relative error is ``d = 1 / sqrt(2 (n / m - 1))`` (IEEE Std
    952-1997, Annex C; El-Sheimy, Hou and Niu, IEEE Trans. Instrum. Meas.
    57(1), 2008), so ``sigma**2`` has standard error ``2 d sigma**2`` and
    weight ``1 / (2 d sigma**2)**2``. ``sigma**2`` in the weights is the
    fitted curve, refined from the measured one over three passes, so a
    point that happens to scatter low does not pull the fit down.

    Args:
        tau: The cluster times, in seconds, as :func:`allan_deviation`
            returns them; each at most half the record.
        adev: The Allan deviation of one channel at each, in the units of the
            signal, shape ``(len(tau),)``.
        samples: The number of samples of the record ``adev`` was computed
            from.
        dt: Its sample period, in seconds.

    Returns:
        An :class:`AllanTerms` with ``N``, ``B``, ``K`` and the fitted curve.
        A term the data does not support is 0.
    """
    from scipy.optimize import nnls

    tau = np.asarray(tau, dtype=float)
    adev = np.asarray(adev, dtype=float)
    if tau.ndim != 1 or adev.shape != tau.shape:
        raise ValueError(
            f"allan_terms takes one channel: adev must have the shape of tau "
            f"{tau.shape}, got {adev.shape}; pass adev[:, i] for channel i"
        )
    if not (np.isfinite(adev).all() and np.all(adev >= 0)):
        raise ValueError("allan_terms: adev must be finite and non-negative")
    m = tau / dt
    if np.any(m < 1 - 1e-9) or np.any(2 * m > samples * (1 + 1e-9)):
        raise ValueError(
            f"cluster times must lie between dt = {dt} and samples * dt / 2 = "
            f"{samples * dt / 2} for {samples} samples, got {tau}"
        )
    relative = 1.0 / np.sqrt(2.0 * (samples / m - 1.0))
    variance = adev**2
    basis = np.stack(
        [1.0 / tau, np.full_like(tau, 2.0 * np.log(2.0) / np.pi), tau / 3.0], axis=1
    )

    def solve(expected):
        w = 1.0 / (2.0 * relative * expected)
        design = basis * w[:, None]
        scale = np.linalg.norm(design, axis=0)
        coef, _ = nnls(design / scale, variance * w)
        return coef / scale

    coef = np.zeros(3)
    if np.any(variance > 0):
        coef = solve(np.where(variance > 0, variance, variance[variance > 0].min()))
        for _ in range(3):
            coef = solve(basis @ coef)
    n_, b_, k_ = np.sqrt(coef)
    return AllanTerms(
        N=float(n_), B=float(b_), K=float(k_), tau=tau, fitted_adev=np.sqrt(basis @ coef)
    )
