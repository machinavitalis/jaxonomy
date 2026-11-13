# SPDX-License-Identifier: MIT

"""Requirements on a simulated trajectory, scored over a batch.

A :class:`Requirement` is a metric of one run, a bound and a direction
(``"<="`` or ``">="``). The same object scores a run recorded differentiably
for an optimizer (:func:`jaxonomy.simulation.record_trajectory`), and every
member of a :func:`~jaxonomy.simulation.simulate_batch` result:

* :func:`pass_rate` turns a Monte Carlo batch into "passes in this share of
  cases", with an exact (Clopper-Pearson) confidence bound and the failing
  members, each of which replays alone;

The margin of a value is ``(bound - value) / |bound|`` for ``"<="`` and
``(value - bound) / |bound|`` for ``">="`` (``|bound|`` replaced by 1 when the
bound is 0): non-negative when the requirement holds, and comparable across
requirements in different units.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping, Sequence

import jax
import numpy as np

__all__ = [
    "Requirement",
    "PassRate",
    "pass_rate",
    "clopper_pearson",
]


@dataclasses.dataclass(frozen=True)
class Requirement:
    """A bound on a metric of one run.

    Attributes:
        name: What the requirement is called in tables and messages.
        metric: The name of a trajectory metric (``"overshoot"``,
            ``"settling_time"``, ``"peak"``, ``"iae"``, ``"ise"``; see
            :mod:`jaxonomy.library.trajectory_metrics`) applied to
            ``signal``, or a callable taking a run (anything with ``time``
            and ``outputs``, such as a :class:`~jaxonomy.simulation.Trajectory`
            or ``SimulationResults``) and returning a scalar. Write a callable
            with ``jax.numpy`` to use it as an optimizer's constraint.
        bound: The limit.
        sense: ``"<="`` (the metric must not exceed ``bound``) or ``">="``.
        signal: The recorded signal a named metric reads.
        options: Keyword arguments of a named metric, e.g.
            ``{"final_value": 1.0, "band": 0.02}`` for ``"settling_time"``.
    """

    name: str
    metric: Any
    bound: float
    sense: str = "<="
    signal: str | None = None
    options: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.sense not in ("<=", ">="):
            raise ValueError(
                f"Requirement {self.name!r}: sense must be '<=' or '>=', got {self.sense!r}"
            )
        if isinstance(self.metric, str):
            from ..library.trajectory_metrics import TRAJECTORY_METRICS

            if self.metric not in TRAJECTORY_METRICS:
                raise ValueError(
                    f"Requirement {self.name!r}: unknown metric {self.metric!r}; "
                    f"named metrics are {sorted(TRAJECTORY_METRICS)}, or pass a callable"
                )
            if self.signal is None:
                raise ValueError(
                    f"Requirement {self.name!r}: the named metric {self.metric!r} "
                    "needs the recorded signal it reads (signal=...)"
                )
        elif not callable(self.metric):
            raise TypeError(
                f"Requirement {self.name!r}: metric must be a metric name or a callable"
            )

    def value(self, run):
        """The metric of one run (anything with ``time`` and ``outputs``)."""
        if callable(self.metric):
            return self.metric(run)
        from ..library.trajectory_metrics import TRAJECTORY_METRICS

        if self.signal not in run.outputs:
            raise KeyError(
                f"Requirement {self.name!r} reads signal {self.signal!r}, which "
                f"the run did not record (it has {sorted(run.outputs)})"
            )
        return TRAJECTORY_METRICS[self.metric](
            run.time, run.outputs[self.signal], **dict(self.options)
        )

    def margin(self, value):
        """The relative margin of ``value``; >= 0 when the requirement holds."""
        scale = abs(float(self.bound)) or 1.0
        if self.sense == "<=":
            return (self.bound - value) / scale
        return (value - self.bound) / scale

    def constraint(self, run):
        """A constraint value for an optimizer: >= 0 exactly when the
        requirement holds on ``run``.

        The margin of the metric, except for an upper bound on a named
        ``"settling_time"``: there it is ``1 - excursion / band``, with
        ``excursion`` the response's largest distance from its final value
        after the bound (:func:`~jaxonomy.library.trajectory_metrics.band_excursion`).
        The settling time jumps as the parameters move the last excursion
        from one oscillation peak to another, and is infinite for a response
        that has not settled by the end of the record; the excursion is
        continuous and finite, and has the same sign."""
        if self.metric == "settling_time" and self.sense == "<=":
            from ..library.trajectory_metrics import band_excursion

            opts = dict(self.options)
            band = opts.pop("band", 0.02)
            excursion = band_excursion(
                run.time, run.outputs[self.signal], after=self.bound, **opts
            )
            return 1.0 - excursion / band
        return self.margin(self.value(run))


class _Row:
    """One member of a batch, read as a run."""

    __slots__ = ("time", "outputs", "context")

    def __init__(self, time, outputs):
        self.time = time
        self.outputs = outputs
        self.context = None


def _requirements(requirements) -> list:
    if isinstance(requirements, Requirement) or callable(requirements):
        return [requirements]
    return list(requirements)


def _score(batch, requirement) -> np.ndarray:
    """The metric of every member, shape ``(N,)``."""
    n = int(np.shape(next(iter(batch.outputs.values())))[0])
    time = np.asarray(batch.time)
    if isinstance(requirement, Requirement) and isinstance(requirement.metric, str):
        # Named metrics are written with jax.numpy: one vmapped call.
        signal = requirement.signal
        if signal not in batch.outputs:
            raise KeyError(
                f"Requirement {requirement.name!r} reads signal {signal!r}, which "
                f"the batch did not record (it has {sorted(batch.outputs)})"
            )

        def one(y):
            return requirement.value(_Row(time, {signal: y}))

        return np.asarray(jax.vmap(one)(np.asarray(batch.outputs[signal])), dtype=float)
    fn = requirement.value if isinstance(requirement, Requirement) else requirement
    values = []
    for i in range(n):
        row = _Row(time, {k: np.asarray(v[i]) for k, v in batch.outputs.items()})
        values.append(np.asarray(fn(row)))
    return np.asarray(values)


def _name(requirement, i) -> str:
    if isinstance(requirement, Requirement):
        return requirement.name
    return getattr(requirement, "__name__", None) or f"requirement_{i}"


# ---------------------------------------------------------------------------
# Pass rate
# ---------------------------------------------------------------------------


def clopper_pearson(passed: int, n: int, confidence: float = 0.95):
    """Exact binomial bounds on a pass rate.

    Returns ``(lower, upper, interval)``: the one-sided lower and upper bounds
    at ``confidence`` and the two-sided ``(low, high)`` interval at
    ``confidence`` (each tail ``(1 - confidence) / 2``), from the beta
    quantiles of Clopper and Pearson (1934).
    """
    from scipy.stats import beta

    k, n = int(passed), int(n)
    if not 0 <= k <= n or n < 1:
        raise ValueError(f"need 0 <= passed <= n and n >= 1; got passed={k}, n={n}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    alpha = 1.0 - confidence

    def low(a):
        return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))

    def high(a):
        return 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))

    return low(alpha), high(alpha), (low(alpha / 2.0), high(alpha / 2.0))


@dataclasses.dataclass
class PassRate:
    """The share of a batch that meets its requirements, with its bounds.

    Attributes:
        n: Members scored.
        passed: Members that meet every requirement.
        rate: ``passed / n``.
        confidence: The level of the bounds.
        lower: One-sided lower Clopper-Pearson bound at ``confidence``: the
            rate is at least this with that confidence.
        upper: One-sided upper bound at ``confidence``.
        interval: Two-sided exact interval at ``confidence``.
        mask: ``(n,)`` booleans, True for a member that passes.
        values: ``{requirement name: (n,) metric values}``.
        failures: The failing members, each a
            :class:`~jaxonomy.simulation.BatchMember` with its parameters,
            seed and manifest row, its metric values in ``values``, and
            ``replay()``.
    """

    n: int
    passed: int
    rate: float
    confidence: float
    lower: float
    upper: float
    interval: tuple
    mask: np.ndarray
    values: dict
    failures: list

    def summary(self) -> str:
        lo, hi = self.interval
        return (
            f"{self.passed}/{self.n} passed ({self.rate:.4f}); at "
            f"{self.confidence:.0%} confidence the rate is at least {self.lower:.4f} "
            f"(two-sided interval {lo:.4f} to {hi:.4f}); {self.n - self.passed} failing "
            "member(s) kept for replay"
        )


def pass_rate(batch, requirements, *, confidence: float = 0.95) -> PassRate:
    """Score a Monte Carlo batch against requirements.

    Args:
        batch: A :func:`~jaxonomy.simulation.simulate_batch` result (or any
            object with ``time`` and ``outputs`` of shape ``(N, T, ...)``;
            only a ``simulate_batch`` result's failures replay).
        requirements: A :class:`Requirement`, a list of them (a member
            passes when it meets all), or a callable taking one member
            (``time``, ``outputs``) and returning True when it passes.
        confidence: The level of the Clopper-Pearson bounds.

    Returns:
        A :class:`PassRate`.

    Example::

        reqs = [Requirement("settling", "settling_time", 0.6, signal="w",
                            options={"final_value": 100.0}),
                Requirement("overshoot", "overshoot", 5.0, signal="w",
                            options={"final_value": 100.0})]
        rate = pass_rate(batch, reqs)
        rate.lower >= 0.90            # demonstrated at 95 %
        rate.failures[0].replay()     # the first failing member, alone
    """
    reqs = _requirements(requirements)
    if not reqs:
        raise ValueError("pass_rate needs at least one requirement")
    values, ok = {}, None
    for i, req in enumerate(reqs):
        v = _score(batch, req)
        name = _name(req, i)
        if isinstance(req, Requirement):
            values[name] = v
            met = req.margin(v) >= 0.0
        else:
            met = v.astype(bool)
        ok = met if ok is None else ok & met
    ok = np.asarray(ok, dtype=bool).reshape(-1)
    n, k = ok.size, int(ok.sum())
    lower, upper, interval = clopper_pearson(k, n, confidence)
    failures = []
    member = getattr(batch, "member", None)
    for i in np.flatnonzero(~ok):
        row_values = {name: float(v[i]) for name, v in values.items()}
        if member is not None and getattr(batch, "parameters", None) is not None:
            failures.append(member(int(i), row_values))
        else:
            from ..simulation.batch import BatchMember

            failures.append(BatchMember(int(i), {}, None, None, row_values))
    return PassRate(
        n=n,
        passed=k,
        rate=k / n,
        confidence=float(confidence),
        lower=lower,
        upper=upper,
        interval=interval,
        mask=ok,
        values=values,
        failures=failures,
    )
