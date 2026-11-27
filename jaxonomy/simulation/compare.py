# SPDX-License-Identifier: MIT

"""Two runs compared signal by signal, each against its tolerance.

:func:`compare_results` judges a run against a baseline as a data inspector's
run comparison does (Simulink Data Inspector's): signals are matched by name;
each has an absolute, a relative and a time tolerance; both runs are read on
one time base; and each signal passes or fails, with its largest difference,
what was allowed there, and the first time the tolerance is broken.

* **The time base** is the union of both runs' sample times over the span
  they share, and each signal is interpolated onto it, linearly or holding
  its last value (``interpolation="zoh"``, for a discrete signal). Where a run
  holds two rows at one instant (before and after an event), the later row
  is read there.
* **The tolerance** at an instant is ``max(abs, rel * |baseline|)``. With a
  time tolerance ``tau`` the allowed band is widened over the window
  ``[t - tau, t + tau]``: the compared value passes at ``t`` when it lies
  between the lowest and the highest of ``baseline -+ tolerance`` over the
  window, so a signal shifted in time by at most ``tau`` passes.
* **Signals in one run only** are listed, not judged.
* **How each signal was aligned** is kept (``SignalComparison.alignment``):
  a run recorded at its solver's steps is read between those steps where the
  other run has a sample, and its interpolation error is then in the
  difference. ``RunComparison.read_between`` names those signals. Compare
  runs made with the same solver options (their steps fall together), or
  both recorded on one grid (``ResultsOptions(mode=ResultsMode.fixed_interval,
  fixed_results_interval=...)``), so a difference is the runs' own.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterator, Mapping, Optional

import numpy as np

__all__ = ["Tolerance", "SignalComparison", "RunComparison", "compare_results"]


@dataclasses.dataclass(frozen=True)
class Tolerance:
    """What a compared signal may differ from its baseline by.

    Attributes:
        abs: The absolute tolerance, in the signal's units.
        rel: The relative tolerance, a fraction of the baseline's magnitude
            at the same instant.
        time: The time tolerance, in seconds: how far in time the compared
            signal may lag or lead the baseline.

    At an instant the value tolerance is ``max(abs, rel * |baseline|)``; all
    zero (the default) asks for the same value at every instant.
    """

    abs: float = 0.0
    rel: float = 0.0
    time: float = 0.0

    def __post_init__(self):
        for field in ("abs", "rel", "time"):
            value = float(getattr(self, field))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Tolerance.{field} must be finite and >= 0, got {getattr(self, field)!r}")


@dataclasses.dataclass
class SignalComparison:
    """One signal of two runs, judged against its tolerance.

    Attributes:
        name: The signal.
        passed: Whether the compared signal stays within the allowed band at
            every instant of the time base.
        tolerance: The :class:`Tolerance` it was judged by.
        max_difference: The largest ``|compared - baseline|`` (over every
            element of a vector signal).
        time_of_max_difference: When it occurs.
        allowed_at_max_difference: The value tolerance at that instant,
            ``max(abs, rel * |baseline|)``.
        max_excess: The furthest the compared signal goes outside the
            allowed band (``0.0`` when it passes).
        first_failure: The first instant the compared signal is outside the
            band, or ``None`` when it passes.
        time: The time base, ``(T,)``.
        baseline, compared: Both signals on it, ``(T, ...)``.
        lower, upper: The allowed band, ``(T, ...)``.
        alignment: How each run was put on the time base: ``{"baseline": {...},
            "compared": {...}}``, each with its ``samples`` (its own, distinct
            instants in the span), ``read_between`` (the instants of the time
            base that fall between its samples, where it was interpolated or
            held) and ``how`` (``"linear"`` or ``"zoh"``).
    """

    name: str
    passed: bool
    tolerance: Tolerance
    max_difference: float
    time_of_max_difference: float
    allowed_at_max_difference: float
    max_excess: float
    first_failure: Optional[float]
    time: np.ndarray = dataclasses.field(repr=False)
    baseline: np.ndarray = dataclasses.field(repr=False)
    compared: np.ndarray = dataclasses.field(repr=False)
    lower: np.ndarray = dataclasses.field(repr=False)
    upper: np.ndarray = dataclasses.field(repr=False)
    alignment: dict = dataclasses.field(default_factory=dict)

    @property
    def read_between(self) -> bool:
        """Whether either run was read between its own samples."""
        return any(side.get("read_between", 0) > 0 for side in self.alignment.values())

    @property
    def difference(self) -> np.ndarray:
        """``compared - baseline`` on the time base."""
        return self.compared - self.baseline


@dataclasses.dataclass
class RunComparison:
    """Two runs compared signal by signal (:func:`compare_results`).

    Attributes:
        signals: ``{name: SignalComparison}``, one per signal both runs hold.
        passed: Whether every judged signal passed.
        first_divergence: ``(signal, time)`` of the earliest failure over the
            signals, or ``None`` when all passed.
        only_in_baseline, only_in_compared: Signals one run holds and the
            other does not; they are not judged.
        span: ``(t0, t1)``, the span both runs cover, where they are compared.
        time_base: How the two runs were put on one time base, in words.

    ``len()`` is the number of signals judged; iterating gives their
    :class:`SignalComparison` s, and ``comparison["x"]`` one of them.
    """

    signals: dict
    passed: bool
    first_divergence: Optional[tuple]
    only_in_baseline: list
    only_in_compared: list
    span: tuple
    time_base: str

    def __len__(self) -> int:
        return len(self.signals)

    def __iter__(self) -> Iterator[SignalComparison]:
        return iter(self.signals.values())

    def __getitem__(self, name: str) -> SignalComparison:
        return self.signals[name]

    @property
    def read_between(self) -> list:
        """The signals either run was read between its own samples for: their
        differences hold that reading's error too (see :func:`compare_results`)."""
        return [s.name for s in self.signals.values() if s.read_between]

    @property
    def failed(self) -> list:
        """The names of the signals that failed, in order of first failure."""
        bad = [s for s in self.signals.values() if not s.passed]
        return [s.name for s in sorted(bad, key=lambda s: s.first_failure)]

    def table(self) -> str:
        """One line per signal: its verdict, largest difference, what was
        allowed there, and its first failure."""
        rows = [f"{'signal':16s} {'verdict':7s} {'max |diff|':>12s} {'at t':>10s} {'allowed':>12s} {'first failure':>14s}"]
        for s in self.signals.values():
            first = "" if s.first_failure is None else f"{s.first_failure:.6g}"
            rows.append(
                f"{s.name:16s} {'pass' if s.passed else 'FAIL':7s} {s.max_difference:12.4g} "
                f"{s.time_of_max_difference:10.6g} {s.allowed_at_max_difference:12.4g} {first:>14s}"
            )
        for s in self.signals.values():
            for side, a in s.alignment.items():
                if a.get("read_between"):
                    rows.append(
                        f"{s.name:16s} the {side} read between its {a['samples']} samples at {a['read_between']} of "
                        f"{len(s.time)} instants ({a['how']}): compare runs made with the same options, or on one grid"
                    )
        for name in self.only_in_baseline:
            rows.append(f"{name:16s} only in the baseline: not judged")
        for name in self.only_in_compared:
            rows.append(f"{name:16s} only in the compared run: not judged")
        return "\n".join(rows)

    def __str__(self) -> str:
        head = "passed" if self.passed else (
            f"failed: {self.first_divergence[0]} first, at t = {self.first_divergence[1]:.6g} s"
        )
        return f"RunComparison ({len(self)} signals, {head}; {self.time_base})\n{self.table()}"

    def to_dict(self) -> dict:
        """The verdicts as plain values (no arrays), e.g. for a report."""
        return {
            "passed": self.passed,
            "first_divergence": None if self.first_divergence is None else list(self.first_divergence),
            "span": list(self.span),
            "time_base": self.time_base,
            "only_in_baseline": list(self.only_in_baseline),
            "only_in_compared": list(self.only_in_compared),
            "signals": {
                s.name: {
                    "passed": s.passed,
                    "tolerance": dataclasses.asdict(s.tolerance),
                    "max_difference": s.max_difference,
                    "time_of_max_difference": s.time_of_max_difference,
                    "allowed_at_max_difference": s.allowed_at_max_difference,
                    "max_excess": s.max_excess,
                    "first_failure": s.first_failure,
                    "alignment": s.alignment,
                }
                for s in self.signals.values()
            },
        }


def _signals(run) -> dict:
    """``{name: (time, values)}`` of a run: ``SimulationResults``,
    ``LazyResults``, or anything with ``time`` and ``outputs``."""
    if hasattr(run, "signal") and hasattr(run, "collect") and not hasattr(run, "outputs"):
        names = [k for k in run.collect() if k != "time"]
        return {k: tuple(np.asarray(a, dtype=float) for a in run.signal(k)) for k in names}
    outputs = getattr(run, "outputs", None)
    if outputs is None:
        raise TypeError(
            f"compare_results: {type(run).__name__} has no recorded outputs; pass SimulationResults, "
            "LazyResults, or anything with time and outputs"
        )
    time_for = getattr(run, "time_for", None)
    out = {}
    for k, v in outputs.items():
        t = time_for(k) if callable(time_for) else run.time
        out[k] = (np.asarray(t, dtype=float), np.asarray(v, dtype=float))
    return out


def _last_at_each_time(t: np.ndarray, y: np.ndarray):
    """The run's rows with one per instant, the later one kept, in time order."""
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    keep = np.ones(t.shape[0], dtype=bool)
    keep[:-1] = t[1:] != t[:-1]
    return t[keep], y[keep]


def _on(grid: np.ndarray, t: np.ndarray, y: np.ndarray, how: str) -> np.ndarray:
    """``y(t)`` read at ``grid``, per element of a vector signal."""
    flat = y.reshape(y.shape[0], -1)
    if how == "zoh":
        idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, t.shape[0] - 1)
        out = flat[idx]
    else:
        out = np.stack([np.interp(grid, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((grid.shape[0],) + y.shape[1:])


def _window_extreme(values: np.ndarray, lo_idx: np.ndarray, hi_idx: np.ndarray, op) -> np.ndarray:
    """``op`` (np.maximum or np.minimum) of ``values[lo:hi+1]`` for each row's
    window, by a sparse table: O(T log T)."""
    n = values.shape[0]
    table = [values]
    k = 1
    while (1 << k) <= n:
        prev = table[-1]
        half = 1 << (k - 1)
        table.append(op(prev[:-half], prev[half:]))
        k += 1
    length = hi_idx - lo_idx + 1
    level = np.floor(np.log2(np.maximum(length, 1))).astype(int)
    out = np.empty_like(values)
    for lv in np.unique(level):
        rows = np.flatnonzero(level == lv)
        span = 1 << lv
        out[rows] = op(table[lv][lo_idx[rows]], table[lv][hi_idx[rows] - span + 1])
    return out


def _band(grid, base_t, base_y, tol: Tolerance, how: str):
    """The lowest and highest allowed value at each instant of ``grid``."""
    base = _on(grid, base_t, base_y, how)
    allowed = np.maximum(tol.abs, tol.rel * np.abs(base))
    lower, upper = base - allowed, base + allowed
    if tol.time > 0.0:
        # The band over [t - tau, t + tau]: the grid's rows inside the window,
        # and the baseline read at the window's two ends (between rows).
        lo_idx = np.searchsorted(grid, grid - tol.time, side="left")
        hi_idx = np.searchsorted(grid, grid + tol.time, side="right") - 1
        lower = _window_extreme(lower, lo_idx, hi_idx, np.minimum)
        upper = _window_extreme(upper, lo_idx, hi_idx, np.maximum)
        for shift in (-tol.time, tol.time):
            at = np.clip(grid + shift, grid[0], grid[-1])
            b = _on(at, base_t, base_y, how)
            a = np.maximum(tol.abs, tol.rel * np.abs(b))
            lower, upper = np.minimum(lower, b - a), np.maximum(upper, b + a)
    return base, allowed, lower, upper


def _tolerance(spec) -> Tolerance:
    if isinstance(spec, Tolerance):
        return spec
    if isinstance(spec, Mapping):
        unknown = set(spec) - {"abs", "rel", "time"}
        if unknown:
            raise ValueError(f"compare_results: a tolerance takes abs, rel and time; got {sorted(unknown)}")
        return Tolerance(**{k: float(v) for k, v in spec.items()})
    return Tolerance(abs=float(spec))


def compare_results(
    baseline,
    compared,
    tolerances: Any = None,
    *,
    default: Any = None,
    signals=None,
    interpolation: str = "linear",
) -> RunComparison:
    """Compare a run against a baseline, signal by signal, each within its tolerance.

    Args:
        baseline: The reference run: ``SimulationResults``, ``LazyResults``
            (one saved with ``to_parquet`` and read back, say), or anything
            with ``time`` and ``outputs``.
        compared: The run judged against it, of the same kinds.
        tolerances: ``{signal: tolerance}``, each a number (an absolute
            tolerance), a :class:`Tolerance`, or ``{"abs":, "rel":, "time":}``;
            or one tolerance for every signal.
        default: The tolerance of a signal ``tolerances`` does not name
            (default: none, the same value at every instant).
        signals: Judge only these signals (default: every signal both runs
            hold).
        interpolation: How a signal is read between its samples on the
            common time base: ``"linear"`` (default) or ``"zoh"`` (its last
            value, for a discrete signal).

    Returns:
        A :class:`RunComparison`: each signal's verdict, its largest
        difference and what was allowed there, its first failure, and the
        first divergence over the signals.

    Raises:
        ValueError: when the runs share no span of time, or ``tolerances``
            or ``signals`` name a signal one of the runs does not hold.

    A run recorded at its solver's steps is read between them where the
    other has a sample, and that reading's error is in the difference: a
    baseline made at the default tolerances, against the same model run at
    tighter ones, can fail a tight tolerance from it alone. Compare runs made
    with the same options, or record both on one grid; ``read_between`` says
    when a signal was read between its samples.

    Example::

        grid = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01)
        base = simulate(diagram, context, (0.0, 10.0), recorded_signals=signals, results_options=grid)
        new = simulate(edited, edited_context, (0.0, 10.0), recorded_signals=signals, results_options=grid)
        c = compare_results(base, new, tolerances={"x": 1e-3, "v": Tolerance(abs=1e-3, rel=1e-3)})
        assert not c.read_between  # one grid: every instant is each run's own sample
        print(c)  # each signal's verdict, largest difference and first failure
    """
    if interpolation not in ("linear", "zoh"):
        raise ValueError(f"compare_results: interpolation is 'linear' or 'zoh', got {interpolation!r}")
    a, b = _signals(baseline), _signals(compared)
    if isinstance(tolerances, Mapping):
        per_signal = {k: _tolerance(v) for k, v in tolerances.items()}
        fallback = Tolerance() if default is None else _tolerance(default)
    else:
        per_signal = {}
        fallback = _tolerance(tolerances) if tolerances is not None else (
            Tolerance() if default is None else _tolerance(default)
        )
    both = [k for k in a if k in b]
    for k in per_signal:
        if k not in both:
            where = "either run" if k not in a and k not in b else ("the compared run" if k in a else "the baseline")
            raise ValueError(f"compare_results: a tolerance names {k!r}, which {where} does not hold")
    if signals is not None:
        signals = list(signals)
        missing = [k for k in signals if k not in both]
        if missing:
            raise ValueError(f"compare_results: {missing} are not held by both runs (both hold {both})")
        both = signals

    # Compared where both runs hold every judged signal.
    if both:
        t0 = max(max(float(np.min(a[k][0])), float(np.min(b[k][0]))) for k in both)
        t1 = min(min(float(np.max(a[k][0])), float(np.max(b[k][0]))) for k in both)
        if t1 < t0:
            raise ValueError("compare_results: the runs share no span of time (their recordings do not overlap)")
    else:
        t0 = t1 = float("nan")

    results = {}
    for k in both:
        ta, ya = _last_at_each_time(*a[k])
        tb, yb = _last_at_each_time(*b[k])
        if ya.shape[1:] != yb.shape[1:]:
            raise ValueError(f"compare_results: {k!r} has shape {ya.shape[1:]} in the baseline and {yb.shape[1:]} in the compared run")
        grid = np.union1d(ta[(ta >= t0) & (ta <= t1)], tb[(tb >= t0) & (tb <= t1)])
        grid = np.union1d(grid, [t0, t1])
        tol = per_signal.get(k, fallback)
        base, allowed, lower, upper = _band(grid, ta, ya, tol, interpolation)
        comp = _on(grid, tb, yb, interpolation)
        excess = np.maximum(np.maximum(comp - upper, lower - comp), 0.0)
        diff = np.abs(comp - base)
        bad_rows = np.any(excess.reshape(grid.shape[0], -1) > 0.0, axis=1) | ~np.all(
            np.isfinite(comp.reshape(grid.shape[0], -1)), axis=1
        )
        flat_diff = np.nan_to_num(diff.reshape(grid.shape[0], -1), nan=np.inf)
        row, col = np.unravel_index(int(np.argmax(flat_diff)), flat_diff.shape)
        results[k] = SignalComparison(
            name=k,
            passed=not bool(bad_rows.any()),
            tolerance=tol,
            max_difference=float(flat_diff[row, col]),
            time_of_max_difference=float(grid[row]),
            allowed_at_max_difference=float(allowed.reshape(grid.shape[0], -1)[row, col]),
            max_excess=float(np.max(np.nan_to_num(excess, nan=np.inf))) if excess.size else 0.0,
            first_failure=float(grid[np.argmax(bad_rows)]) if bad_rows.any() else None,
            time=grid,
            baseline=base,
            compared=comp,
            lower=lower,
            upper=upper,
            alignment={side: {"samples": int(t.shape[0]), "read_between": int(np.count_nonzero(~np.isin(grid, t))), "how": interpolation}
                       for side, t in (("baseline", ta[(ta >= t0) & (ta <= t1)]), ("compared", tb[(tb >= t0) & (tb <= t1)]))},
        )
    failures = [(s.first_failure, i, s.name) for i, s in enumerate(results.values()) if not s.passed]
    first = None if not failures else (min(failures)[2], min(failures)[0])
    how = "linearly interpolated" if interpolation == "linear" else "held at its last value between samples"
    return RunComparison(
        signals=results,
        passed=not failures,
        first_divergence=first,
        only_in_baseline=[k for k in a if k not in b],
        only_in_compared=[k for k in b if k not in a],
        span=(t0, t1),
        time_base=f"the union of both runs' sample times over [{t0:.6g}, {t1:.6g}] s, each signal {how} onto it",
    )
