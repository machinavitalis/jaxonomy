# SPDX-License-Identifier: MIT

"""Fault injection: a block that corrupts a signal, a run per fault, a deadline check.

:class:`Fault` sits on a signal (a sensor reading, an actuator command) and
passes it through until the fault strikes, at a time or on a trigger input;
from then on it outputs the faulted signal. :func:`simulate_faults` runs one
scenario per :class:`FaultSpec` as one batch, with every other fault held
off, and :func:`check_safe_state` reads that batch: for each fault, the first
time the recorded signals satisfy a safe-state predicate after the fault
struck, and whether that was within the fault's deadline.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np
from jax import random

from ..backend import numpy_api as npa
from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.diagram import Diagram
from ..framework.system_base import UpstreamEvalError
from ..logging import logger
from ._primitives_common import prng_key

if TYPE_CHECKING:
    from ..backend.typing import Array
    from ..framework.port import OutputPort
    from ..simulation import BatchSimulationResults, ResultsOptions, SimulatorOptions

__all__ = [
    "FAULT_KINDS",
    "Fault",
    "FaultSpec",
    "SafeStateOutcome",
    "check_safe_state",
    "simulate_faults",
]

FAULT_KINDS = ("stuck", "freeze", "offset", "scale", "dropout", "noise")
"""The kinds of :class:`Fault`."""

# Modes of a Fault: healthy (before it strikes), active, cleared (after
# ``duration``).
_HEALTHY, _ACTIVE, _CLEARED = 0, 1, 2


class Fault(LeafSystem):
    """Pass a signal through until a fault strikes, then corrupt it.

    While the fault is active the output is, by ``kind``:

    - ``"stuck"``: ``value`` (a reading that reads NaN is ``value=nan``);
    - ``"freeze"``: the input as it was when the fault struck;
    - ``"offset"``: the input plus ``value``;
    - ``"scale"``: ``value`` times the input;
    - ``"dropout"``: zero, as a lost command reaches an actuator;
    - ``"noise"``: the input plus ``value`` times a standard normal sample
      drawn every ``dt``, seeded like the other random blocks: ``seed``, or
      the job seed of ``simulate(..., seed=N)`` when ``seed`` is ``None``
      (DEC-034).

    The fault strikes at ``t_start`` (an event, located in time; a
    ``t_start`` at or before the start of the run strikes at the start).
    With ``trigger=True`` the block has a second input and the fault strikes
    at the first instant at or after ``t_start`` at which that input is
    non-zero. It stays active for ``duration`` (for good by default), then
    the output is the input again. It strikes once per run.

    The output jumps at the strike, an event of this block: a block that
    switches on a zero crossing of its own (a ``Relay``) does not see a jump
    made at another block's event, so sample the faulted signal (a
    ``ZeroOrderHold``) before such a block.

    Input ports:
        (0) The signal.
        (1) The trigger, with ``trigger=True``.

    Output ports:
        (0) The signal, faulted while the fault is active.
        (1) ``active``: 1.0 while the fault is active, else 0.0.

    Parameters:
        kind: One of :data:`FAULT_KINDS`.
        value: The stuck value, the offset, the factor or the noise standard
            deviation; unused by ``"freeze"`` and ``"dropout"``.
        t_start: When the fault strikes, or with a trigger when it is armed.
            Default: never without a trigger, from the start with one.
        duration: How long the fault lasts once it struck.
        trigger: Whether the fault strikes on a trigger input.
        dt: The period of the noise samples (``"noise"`` only).
        seed: The seed of the noise (``"noise"`` only).
    """

    class FaultState(NamedTuple):
        held: Array  # the input when the fault struck
        t_on: Array  # when the fault struck (inf before)

    class NoiseFaultState(NamedTuple):
        held: Array
        t_on: Array
        key: Array
        sample: Array

    @parameters(
        static=["kind", "trigger", "dt", "seed"],
        dynamic=["value", "t_start", "duration"],
    )
    def __init__(
        self,
        kind: str,
        value: float = 0.0,
        t_start: float | None = None,
        duration: float = math.inf,
        trigger: bool = False,
        dt: float | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if kind not in FAULT_KINDS:
            raise ValueError(
                f"Fault {self.name!r}: kind must be one of {FAULT_KINDS}, got {kind!r}"
            )
        if kind == "noise" and not (dt is not None and dt > 0):
            raise ValueError(
                f"Fault {self.name!r}: a noise fault needs a positive dt, the "
                "period of its samples"
            )
        self._kind = kind
        self._trigger = bool(trigger)
        self._signal = np.zeros(())  # the input's shape and dtype, once known
        if t_start is None:  # the decorator declares only a value given
            self.declare_dynamic_parameter(
                "t_start", 0.0 if self._trigger else math.inf
            )
        self.declare_input_port(name="u")
        if self._trigger:
            self.declare_input_port(name="trigger")
        self.declare_default_mode(_HEALTHY)
        self.declare_zero_crossing(
            self._strike_guard,
            reset_map=self._strike,
            start_mode=_HEALTHY,
            end_mode=_ACTIVE,
            direction="non_negative",
            name="strike",
        )
        self.declare_zero_crossing(
            self._clear_guard,
            start_mode=_ACTIVE,
            end_mode=_CLEARED,
            direction="non_negative",
            name="clear",
        )
        if kind == "noise":
            self.declare_periodic_update(self._draw, period=dt, offset=0.0)
        self.declare_output_port(
            self._output,
            name="y",
            requires_inputs=[0],
            prerequisites_of_calc=[
                self.input_ports[0].ticket,
                DependencyTicket.mode,
                DependencyTicket.xd,
            ],
        )
        self.declare_output_port(
            self._active,
            name="active",
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.mode],
        )

    def initialize(self, kind, value, t_start, duration, trigger, dt, seed):
        if self._kind == "noise":
            self.unseeded = seed is None
            if seed is None:
                seed = int(np.random.randint(0, 2**31 - 1, dtype=np.int64))
            self._seed = seed
        self.declare_discrete_state(default_value=self._initial_state(), as_array=False)

    def initialize_static_data(self, context):
        # The held input and the noise sample take the shape of the signal.
        try:
            u = np.asarray(self.eval_input(context, 0))
        except UpstreamEvalError:
            logger.debug("Fault %s: input not connected yet", self.name)
        else:
            self._signal = np.zeros(u.shape, dtype=u.dtype)
            self._default_discrete_state = self._initial_state()
            # Replaced whole: ``with_discrete_state`` keeps the old shapes.
            local = context[self.system_id]
            local = local.with_state(
                dataclasses.replace(
                    local.state, discrete_state=self._default_discrete_state
                )
            )
            context = context.with_subcontext(self.system_id, local)
        return super().initialize_static_data(context)

    def _initial_state(self, seed=None):
        held = npa.asarray(self._signal)
        t_on = npa.asarray(math.inf)
        if self._kind != "noise":
            return self.FaultState(held=held, t_on=t_on)
        key, subkey = random.split(prng_key(self._seed if seed is None else seed))
        sample = random.normal(subkey, held.shape)
        return self.NoiseFaultState(held=held, t_on=t_on, key=key, sample=sample)

    @property
    def rng_state_for_seed(self):
        """The discrete state this block starts from when seeded with a
        seed (a noise fault only: the other kinds draw nothing)."""
        if self._kind != "noise":
            raise AttributeError("rng_state_for_seed")
        return lambda seed: self._initial_state(seed)

    def _strike_guard(self, time, state, *inputs, **params):
        g = time - params["t_start"]
        if self._trigger:
            g = npa.minimum(g, npa.where(inputs[1] != 0, 1.0, -1.0))
        return g

    def _strike(self, time, state, *inputs, **params):
        ds = state.discrete_state
        held = npa.reshape(npa.asarray(inputs[0], dtype=ds.held.dtype), ds.held.shape)
        t_on = npa.asarray(time, dtype=ds.t_on.dtype)
        return state.with_discrete_state(ds._replace(held=held, t_on=t_on))

    def _clear_guard(self, time, state, *inputs, **params):
        return time - (state.discrete_state.t_on + params["duration"])

    def _draw(self, time, state, *inputs, **params):
        ds = state.discrete_state
        key, subkey = random.split(ds.key)
        sample = random.normal(subkey, ds.sample.shape, ds.sample.dtype)
        return ds._replace(key=key, sample=sample)

    def _faulted(self, u, ds, value):
        if self._kind == "stuck":
            dtype = npa.result_type(u, value)
            return npa.broadcast_to(npa.asarray(value, dtype=dtype), npa.shape(u))
        if self._kind == "freeze":
            return ds.held
        if self._kind == "offset":
            return u + value
        if self._kind == "scale":
            return value * u
        if self._kind == "dropout":
            return npa.zeros_like(u)
        return u + value * ds.sample

    def _output(self, time, state, u, *_trigger, **params):
        faulted = self._faulted(u, state.discrete_state, params["value"])
        return npa.where(state.mode == _ACTIVE, faulted, u)

    def _active(self, time, state, *inputs, **params):
        return npa.where(state.mode == _ACTIVE, 1.0, 0.0)


@dataclasses.dataclass(frozen=True)
class FaultSpec:
    """One fault scenario: which :class:`Fault` strikes, when, and the time
    allowed from then to the safe state.

    Attributes:
        fault: The ``Fault`` block, or its dot path below the diagram (its
            name, when that is unique).
        t_start: When it strikes (with a trigger input, when it is armed).
        deadline: The time allowed from ``t_start`` to the safe state.
        value: The block's ``value`` in this scenario (its own by default).
        duration: The block's ``duration`` in this scenario (its own by
            default).
        name: A label for the scenario; the block's name by default.
    """

    fault: Fault | str
    t_start: float
    deadline: float = math.inf
    value: Any = None
    duration: float | None = None
    name: str | None = None


@dataclasses.dataclass(frozen=True)
class SafeStateOutcome:
    """Whether a fault scenario reached its safe state within its deadline.

    Attributes:
        name: The scenario's label.
        t_fault: When the fault struck (the spec's ``t_start``).
        t_safe: The first recorded time at or after ``t_fault`` at which the
            safe-state predicate held, or ``None`` if it never did.
        deadline: The time allowed from ``t_fault`` to ``t_safe``.
        passed: ``t_safe`` exists and ``t_safe - t_fault <= deadline``.
    """

    name: str
    t_fault: float
    t_safe: float | None
    deadline: float
    passed: bool

    @property
    def latency(self) -> float | None:
        """``t_safe - t_fault``, or ``None`` if the safe state was never reached."""
        return None if self.t_safe is None else self.t_safe - self.t_fault


def _faults_of(diagram: Diagram) -> list[Fault]:
    return [leaf for leaf in diagram.leaf_systems if isinstance(leaf, Fault)]


def _resolve_fault(diagram: Diagram, faults: list[Fault], fault) -> Fault:
    from ..simulation.batch import _path_below

    if isinstance(fault, Fault):
        if any(fault is f for f in faults):
            return fault
        raise ValueError(f"Fault {fault.name!r} is not a block of {diagram.name!r}")
    paths = {_path_below(diagram, f): f for f in faults}
    if fault in paths:
        return paths[fault]
    named = [f for f in faults if f.name == fault]
    if len(named) == 1:
        return named[0]
    raise ValueError(
        f"no single Fault block {fault!r} in {diagram.name!r}; its Fault blocks "
        f"are {sorted(paths)}"
    )


def simulate_faults(
    diagram: Diagram,
    specs: list[FaultSpec],
    t_span: tuple[float, float],
    recorded_signals: dict[str, "OutputPort"],
    options: "SimulatorOptions | None" = None,
    results_options: "ResultsOptions | None" = None,
    use_vmap: bool = False,
    seed: int | None = None,
) -> "BatchSimulationResults":
    """Run one scenario per fault spec, as one :func:`simulate_batch`.

    In member ``i`` the fault of ``specs[i]`` strikes at its ``t_start``
    with its ``value`` and ``duration``, and every other :class:`Fault` block
    of ``diagram`` is held off (its ``t_start`` is ``inf``). The swept
    parameters are dynamic, so the batch compiles once.

    The other arguments are those of :func:`simulate_batch`. Without a
    fixed-interval ``results_options`` the members are resampled onto the
    first member's time grid; with one, every member records the same grid
    and :func:`check_safe_state` reads each at that interval.
    """
    from ..simulation.batch import _path_below, simulate_batch

    faults = _faults_of(diagram)
    if not specs:
        raise ValueError("simulate_faults needs at least one FaultSpec")
    struck = [_resolve_fault(diagram, faults, spec.fault) for spec in specs]
    batches = {}
    for fault in faults:
        path = _path_below(diagram, fault)
        own = {k: fault.dynamic_parameters[k].get() for k in ("value", "duration")}
        rows = {"t_start": [], "value": [], "duration": []}
        for spec, block in zip(specs, struck):
            mine = block is fault
            rows["t_start"].append(spec.t_start if mine else math.inf)
            for k in ("value", "duration"):
                given = getattr(spec, k)
                rows[k].append(given if mine and given is not None else own[k])
        for k, values in rows.items():
            batches[f"{path}.{k}"] = np.stack(
                [np.asarray(v, dtype=float) for v in values]
            )
    return simulate_batch(
        diagram,
        t_span,
        batches,
        options=options,
        recorded_signals=recorded_signals,
        results_options=results_options,
        use_vmap=use_vmap,
        seed=seed,
    )


def check_safe_state(
    results: "BatchSimulationResults",
    specs: list[FaultSpec],
    safe: Callable[[dict[str, np.ndarray]], Any],
) -> list[SafeStateOutcome]:
    """For each fault scenario of :func:`simulate_faults`, whether its run
    reached the safe state within the fault's deadline.

    ``safe`` takes one member's recorded signals (``{name: array}``, time
    along the first axis) and returns a boolean per recorded time: whether
    the system is in its safe state then. A scenario reaches its safe state
    at the first recorded time at or after its fault's ``t_start`` at which
    ``safe`` holds, so the times are those of ``results.time``. For a fault
    with a trigger input the deadline runs from ``t_start``, when it is
    armed, which is never after it strikes.

    Returns:
        One :class:`SafeStateOutcome` per spec, in order.
    """
    t = np.asarray(results.time)
    if results.size != len(specs):
        raise ValueError(
            f"the batch has {results.size} members and there are {len(specs)} specs"
        )
    outcomes = []
    for i, spec in enumerate(specs):
        row = {k: np.asarray(v[i]) for k, v in results.outputs.items()}
        holds = np.asarray(safe(row), dtype=bool).reshape(-1)
        if holds.shape != t.shape:
            raise ValueError(
                f"safe returned {holds.shape[0]} values for {t.shape[0]} recorded times"
            )
        hits = np.flatnonzero(holds & (t >= spec.t_start))
        t_safe = float(t[hits[0]]) if hits.size else None
        if spec.name is not None:
            name = spec.name
        else:
            name = spec.fault if isinstance(spec.fault, str) else spec.fault.name
        outcomes.append(
            SafeStateOutcome(
                name=name,
                t_fault=float(spec.t_start),
                t_safe=t_safe,
                deadline=float(spec.deadline),
                passed=t_safe is not None and t_safe - spec.t_start <= spec.deadline,
            )
        )
    return outcomes
