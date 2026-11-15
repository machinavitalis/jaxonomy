# SPDX-License-Identifier: MIT

"""Post-hoc analysis helpers that catch common silent failure modes.

These utilities operate on the results of a `jaxonomy.simulate` call and
surface conditions that almost always indicate a bug, but which the
simulator itself cannot detect — typically because the integration runs
cleanly even when the system is producing meaningless output.

Each function returns a structured report (dataclass). When called via
``warn=True`` (the default), the function additionally emits a
``UserWarning`` so that the failure mode is impossible to miss in a
notebook or CI log.

The three diagnostics here all came directly from real bugs found while
authoring the returning-booster tutorial series:

- ``analyze_saturation`` would have surfaced the bang-bang gimbal
  oscillation in v3-v7 of Part 3 — the controller hit ±10° saturation
  for ~95% of the boost-back phase, which is a textbook indicator of
  a controller-tuning bug or, as it turned out, a hidden sign error.

- ``analyze_phase_activity`` would have surfaced the dispatcher bug in
  v7-v17 of Part 3 — the boost-back state never fired because its guard
  encoded an implicit assumption about the initial velocity that broke
  when the IC was scoped down. The diagnostic catches "this phase was
  scheduled in the state machine but never selected during simulation".

- ``analyze_control_oscillation`` catches limit-cycle behaviour by
  counting sign changes per unit time. A well-tuned controller produces
  a smooth control signal; a bang-bang one zero-crosses many times per
  second.

``chart_coverage`` measures, over a set of runs, the states a state chart
visited, the transitions it took and the outcomes each of its guards had,
with :class:`Waiver` records for what is accepted as not covered.

``check_rules`` runs the static checks of a diagram (units, types, shapes,
algebraic loops, unconnected inputs, dead outputs, naming, custom block
scripts) as one rule set, before any simulation, and reports every failure at
the path of the element at fault, with :class:`Waiver` records for the
failures accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import re
import warnings

import numpy as np


__all__ = [
    "SaturationReport",
    "PhaseActivityReport",
    "OscillationReport",
    "HorizonCompletionReport",
    "Waiver",
    "CoverageItem",
    "ChartCoverageReport",
    "Rule",
    "RuleFailure",
    "RuleNotRun",
    "RuleReport",
    "DEFAULT_RULES",
    "TRUTH_TABLE_RULE",
    "analyze_saturation",
    "analyze_phase_activity",
    "analyze_control_oscillation",
    "analyze_horizon_completion",
    "chart_coverage",
    "check_rules",
]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class SaturationReport:
    """Result of `analyze_saturation`.

    Attributes:
        n_samples: number of samples analyzed.
        fraction_at_upper: fraction of samples within ``atol`` of upper limit.
        fraction_at_lower: fraction of samples within ``atol`` of lower limit.
        fraction_saturated: sum of upper + lower fractions.
        warning_triggered: True if `fraction_saturated >= warn_threshold`.
        message: Human-readable summary.
    """

    n_samples: int
    fraction_at_upper: float
    fraction_at_lower: float
    fraction_saturated: float
    warning_triggered: bool
    message: str

    def __repr__(self) -> str:
        return (
            f"SaturationReport(saturated={self.fraction_saturated:.1%}, "
            f"upper={self.fraction_at_upper:.1%}, lower={self.fraction_at_lower:.1%}, "
            f"warn={self.warning_triggered})"
        )


@dataclass
class PhaseActivityReport:
    """Result of `analyze_phase_activity`.

    Attributes:
        phases_seen: sorted list of unique phase values observed.
        fraction_per_phase: dict mapping phase value → fraction of samples in it.
        never_fired: list of phase values that appear in ``expected_phases``
            but were never active during simulation.
        warning_triggered: True if any expected phase was never active.
        message: Human-readable summary.
    """

    phases_seen: list
    fraction_per_phase: dict
    never_fired: list
    warning_triggered: bool
    message: str

    def __repr__(self) -> str:
        return (
            f"PhaseActivityReport(seen={self.phases_seen}, "
            f"never_fired={self.never_fired}, "
            f"warn={self.warning_triggered})"
        )


@dataclass
class OscillationReport:
    """Result of `analyze_control_oscillation`.

    Attributes:
        zero_crossings: number of sign changes detected.
        duration: time span analyzed.
        crossings_per_second: zero_crossings / duration.
        warning_triggered: True if `crossings_per_second >= warn_threshold`.
        message: Human-readable summary.
    """

    zero_crossings: int
    duration: float
    crossings_per_second: float
    warning_triggered: bool
    message: str

    def __repr__(self) -> str:
        return (
            f"OscillationReport(crossings/s={self.crossings_per_second:.2f}, "
            f"warn={self.warning_triggered})"
        )


@dataclass
class HorizonCompletionReport:
    """Result of :func:`analyze_horizon_completion`.

    Attributes:
        final_value: the accumulator's value at simulation end (the
            ``state.continuous_state`` slot the user reads as the
            differentiable cost).
        t_end: the simulation horizon supplied to the diagnostic.
        completion_ratio: ``final_value / t_end`` (1.0 = never-finished).
        warning_triggered: True if ``completion_ratio >= atol_fraction``.
        message: Human-readable summary.
    """

    final_value: float
    t_end: float
    completion_ratio: float
    warning_triggered: bool
    message: str

    def __repr__(self) -> str:
        return (
            f"HorizonCompletionReport(ratio={self.completion_ratio:.3f}, "
            f"warn={self.warning_triggered})"
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def analyze_saturation(
    values,
    *,
    lower: Optional[float] = None,
    upper: Optional[float] = None,
    atol: float = 1e-3,
    warn_threshold: float = 0.5,
    name: str = "signal",
    warn: bool = True,
    mode: str = "symmetric",
) -> SaturationReport:
    """Report the fraction of time a signal sits at its saturation limit(s).

    A well-tuned controller should rarely saturate its actuators. A signal
    saturated for >50% of the simulation is almost always a sign of: too-
    aggressive gains, insufficient actuator authority, a sign error, or a
    reference that is dynamically infeasible. Surfacing this number turns
    a silent integration into a loud warning.

    Args:
        values: 1-D or N-D array of signal values. The whole array is
            flattened along the time axis (axis 0) for the fraction count.
        lower: lower saturation limit (e.g., ``-DELTA_MAX``). Pass None to
            skip lower-bound detection.
        upper: upper saturation limit. Pass None to skip upper-bound detection.
        atol: tolerance for "at the limit" — usually 0.1% of the range.
        warn_threshold: fraction at which a UserWarning is emitted.
        name: name to include in the warning message.
        warn: if True, emit a UserWarning when threshold exceeded.
        mode: ``"symmetric"`` (default), ``"upper_only"``, or
            ``"lower_only"``. On one-sided actuators (throttle pedal
            ``[0, 1]``, brake, PWM duty cycle, valve opening), the
            *natural rest state* sits at one rail — counting that rail
            as "saturated" produces misleading warnings on every motor
            / vehicle / PWM tutorial. ``"upper_only"`` treats the
            ``upper`` rail as the saturation; ``"lower_only"`` treats
            the ``lower`` rail. Both still *report* both fractions in
            the returned :class:`SaturationReport` for diagnostic
            visibility; only the warning threshold uses the active
            rail. ``mode`` is also auto-promoted to the right one-sided
            flavour when exactly one of ``lower``/``upper`` is supplied
            (matching the documented workaround), so a single-rail call
            picks up the right semantics without extra plumbing.

    Returns:
        A `SaturationReport`.

    Example:
        >>> u = np.array([0.0, 0.5, 1.0, 1.0, 1.0, 0.8, 1.0])  # mostly at upper
        >>> r = analyze_saturation(u, lower=-1.0, upper=1.0, name="throttle", warn=False)
        >>> r.fraction_saturated
        0.5714285714285714

    Example (one-sided throttle pedal, default ``mode``):
        >>> # Sitting at 0 (idle) is the natural rest state, not a saturation.
        >>> u = np.concatenate([np.ones(40), np.zeros(25), np.linspace(0, 1, 35)])
        >>> r = analyze_saturation(u, lower=0.0, upper=1.0, mode="upper_only",
        ...                        name="throttle", warn=False)
        >>> r.warning_triggered  # only counts the upper rail against the threshold
        False
    """
    if mode not in ("symmetric", "upper_only", "lower_only"):
        raise ValueError(
            f"analyze_saturation: mode must be one of 'symmetric', "
            f"'upper_only', 'lower_only'; got {mode!r}."
        )

    arr = np.asarray(values)
    if arr.size == 0:
        return SaturationReport(
            n_samples=0, fraction_at_upper=0.0, fraction_at_lower=0.0,
            fraction_saturated=0.0, warning_triggered=False,
            message="(empty input)",
        )

    n = arr.size
    frac_upper = 0.0
    if upper is not None:
        frac_upper = float(np.mean(np.abs(arr - upper) <= atol))
    frac_lower = 0.0
    if lower is not None:
        frac_lower = float(np.mean(np.abs(arr - lower) <= atol))
    frac_sat = frac_upper + frac_lower

    # Auto-promote ``mode`` when the user supplied exactly one rail —
    # the documented workaround for one-sided actuators (passing only
    # ``upper=`` for a throttle / valve / PWM signal). Explicit
    # ``mode=`` always wins.
    if mode == "symmetric":
        if upper is not None and lower is None:
            effective_mode = "upper_only"
        elif lower is not None and upper is None:
            effective_mode = "lower_only"
        else:
            effective_mode = "symmetric"
    else:
        effective_mode = mode

    if effective_mode == "upper_only":
        threshold_frac = frac_upper
    elif effective_mode == "lower_only":
        threshold_frac = frac_lower
    else:
        threshold_frac = frac_sat

    triggered = threshold_frac >= warn_threshold
    parts = []
    if upper is not None:
        parts.append(f"{frac_upper:.0%} at upper={upper:.3g}")
    if lower is not None:
        parts.append(f"{frac_lower:.0%} at lower={lower:.3g}")
    mode_note = ""
    if effective_mode != "symmetric":
        rail = "upper" if effective_mode == "upper_only" else "lower"
        mode_note = f" [{rail}_only mode; only {rail} rail counts against threshold]"
    msg = (
        f"{name}: {', '.join(parts)}.{mode_note} "
        f"Total saturated: {frac_sat:.0%} of {n} samples."
    )
    if triggered and warn:
        warnings.warn(
            f"[analyze_saturation] {msg} "
            f"This is above the {warn_threshold:.0%} threshold and usually "
            f"indicates a controller-tuning bug or insufficient actuator "
            f"authority.",
            UserWarning,
            stacklevel=2,
        )

    return SaturationReport(
        n_samples=n,
        fraction_at_upper=frac_upper,
        fraction_at_lower=frac_lower,
        fraction_saturated=frac_sat,
        warning_triggered=triggered,
        message=msg,
    )


def analyze_phase_activity(
    phase_signal,
    *,
    expected_phases: Optional[Sequence] = None,
    name: Optional[str] = None,
    warn: bool = True,
) -> PhaseActivityReport:
    """Report how often each phase / discrete mode was active.

    Use this on the output of a state-machine block (or any signal that
    encodes a discrete mode integer). If you declared K phases but
    simulation shows only K-1 of them were ever active, you almost
    certainly have a guard-condition bug. We hit this bug in Part 3 of
    the returning-booster tutorial: the boost-back state's guard
    encoded an assumption about the IC that broke when the IC was
    scoped down, silently disabling BBB for eleven iterations.

    Args:
        phase_signal: 1-D array of integer (or roundable-to-integer)
            phase values over time.
        expected_phases: iterable of phase values you expected to see.
            If provided, missing phases trigger a warning.
        name: optional label prefixed to the warning message, matching
            the convention used by :func:`analyze_saturation` and
            :func:`analyze_control_oscillation` (e.g. ``name="gear"``).
        warn: if True, emit a UserWarning on missing phases.

    Returns:
        A `PhaseActivityReport`.

    Example:
        >>> phases = np.array([0, 0, 1, 1, 2, 2, 2])  # phase 3 never fires
        >>> r = analyze_phase_activity(phases, expected_phases=[0, 1, 2, 3], warn=False)
        >>> r.never_fired
        [3]
    """
    arr = np.asarray(phase_signal).reshape(-1)
    if arr.size == 0:
        return PhaseActivityReport(
            phases_seen=[], fraction_per_phase={}, never_fired=list(expected_phases or []),
            warning_triggered=bool(expected_phases),
            message="(empty input)",
        )

    # Coerce to integer phases; tolerate floats from a state-machine
    # output port like 0.0, 1.0, 2.0.
    int_phases = np.round(arr).astype(int)
    uniq, counts = np.unique(int_phases, return_counts=True)
    frac_map = {int(p): float(c) / float(arr.size) for p, c in zip(uniq, counts)}
    phases_seen = sorted(frac_map.keys())

    never_fired = []
    if expected_phases is not None:
        expected = [int(p) for p in expected_phases]
        never_fired = sorted([p for p in expected if p not in frac_map])

    triggered = bool(never_fired)
    label = f"{name}: " if name else ""
    msg = (
        f"{label}Phases observed: {phases_seen} "
        f"(fractions: {{{', '.join(f'{p}: {frac_map[p]:.0%}' for p in phases_seen)}}})"
    )
    if never_fired:
        msg += f". NEVER FIRED: {never_fired}"

    if triggered and warn:
        warnings.warn(
            f"[analyze_phase_activity] {msg} "
            f"A state-machine phase that never fires is almost always a "
            f"guard-condition bug. Check the transition guards.",
            UserWarning,
            stacklevel=2,
        )

    return PhaseActivityReport(
        phases_seen=phases_seen,
        fraction_per_phase=frac_map,
        never_fired=never_fired,
        warning_triggered=triggered,
        message=msg,
    )


# ---------------------------------------------------------------------------
# Coverage of a state chart
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Waiver:
    """An item accepted as not covered (or a rule failure accepted), and why.

    Attributes:
        kind: For :func:`chart_coverage`, ``"state"``, ``"transition"`` or
            ``"decision"``; for :func:`check_rules`, a rule id.
        item: For coverage, the state's name or the transition's label
            (:class:`~jaxonomy.library.state_machine.ChartTransition`; a
            decision is named by its transition). For a rule, the path of
            the element at fault; a block's path also covers its ports and,
            for a subsystem, everything in it.
        reason: Why the item is accepted; required, a report lists it.
    """

    kind: str
    item: str
    reason: str

    def __post_init__(self):
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError(
                f"Waiver({self.kind!r}, {self.item!r}) needs a reason: a "
                "waived item is listed with it."
            )


@dataclass
class CoverageItem:
    """One state, transition or decision of a chart, as the runs covered it.

    Attributes:
        kind: ``"state"``, ``"transition"`` or ``"decision"``.
        name: The state's name or the transition's label.
        covered: Exercised by the runs: a state entered, a transition
            taken, a decision seen both true and false.
        count: Entries into a state (the initial state's start counts) or
            takes of a transition, over all runs; for a decision, takes of
            its transition.
        guard: The guard's source text (transitions and decisions).
        detail: What the runs showed, in words.
        waiver: The reason it is accepted, when a waiver names it and the
            runs did not cover it.
    """

    kind: str
    name: str
    covered: bool
    count: int = 0
    guard: Optional[str] = None
    detail: str = ""
    waiver: Optional[str] = None


@dataclass
class ChartCoverageReport:
    """Result of :func:`chart_coverage`.

    Attributes:
        chart: The chart's name path.
        runs: The number of runs measured.
        states, transitions, decisions: One :class:`CoverageItem` each.
        unused_waivers: Waivers of items the runs covered anyway.
    """

    chart: str
    runs: int
    states: list
    transitions: list
    decisions: list
    unused_waivers: list = field(default_factory=list)

    @property
    def items(self) -> list:
        return self.states + self.transitions + self.decisions

    @property
    def gaps(self) -> list:
        """Items neither covered nor waived."""
        return [i for i in self.items if not i.covered and i.waiver is None]

    @property
    def waived(self) -> list:
        """Items covered by a waiver, each with its reason."""
        return [i for i in self.items if i.waiver is not None]

    def fraction(self, kind: str) -> float:
        """Covered or waived items of ``kind`` over all items of it (1.0 for
        a chart that has none)."""
        items = [i for i in self.items if i.kind == kind]
        if not items:
            return 1.0
        return sum(1 for i in items if i.covered or i.waiver is not None) / len(items)

    def summary(self) -> str:
        lines = [f"Coverage of {self.chart} over {self.runs} run(s):"]
        for kind, items in (
            ("state", self.states),
            ("transition", self.transitions),
            ("decision", self.decisions),
        ):
            covered = sum(1 for i in items if i.covered)
            waived = sum(1 for i in items if i.waiver is not None)
            lines.append(
                f"  {kind}s: {covered}/{len(items)} covered, {waived} waived "
                f"({self.fraction(kind):.0%})"
            )
        for i in self.gaps:
            lines.append(f"  NOT COVERED {i.kind} {i.name!r}: {i.detail}")
        for i in self.waived:
            lines.append(f"  WAIVED {i.kind} {i.name!r}: {i.waiver}")
        for w in self.unused_waivers:
            lines.append(f"  waiver of {w.kind} {w.item!r} not needed: covered")
        return "\n".join(lines)


def _coverage_runs(runs, keys):
    """``(final transition counts, guard outcomes)`` of each run, a batch
    result's members as runs of their own."""
    counts_key, outcomes_key = keys
    found = []
    for run in runs:
        outputs = getattr(run, "outputs", run)
        missing = [k for k in keys if k not in outputs]
        if missing:
            raise KeyError(
                f"chart_coverage: a run did not record {missing}; record "
                f"chart.coverage_signals() (it has {sorted(outputs)})"
            )
        counts = np.asarray(outputs[counts_key])
        outcomes = np.asarray(outputs[outcomes_key])
        for name, values in ((counts_key, counts), (outcomes_key, outcomes)):
            if not np.all(values == np.round(values)):
                raise ValueError(
                    f"chart_coverage: {name} holds values that are not whole "
                    "numbers, so the run was resampled; record a batch with "
                    "ResultsMode.fixed_interval."
                )
        if counts.ndim == 3:  # a batch: (members, time, exits)
            found += [(c[-1], o) for c, o in zip(counts, outcomes)]
        else:
            found.append((counts[-1], outcomes))
    return found


def chart_coverage(chart, runs, *, waivers: Sequence[Waiver] = ()) -> ChartCoverageReport:
    """State, transition and decision coverage of a state chart over runs.

    The chart is a :class:`~jaxonomy.library.StateMachine` built with
    ``record_coverage=True``; each run recorded ``chart.coverage_signals()``.
    The guards stay in the chart: it counts the transitions it takes and
    evaluates its own guards for the outcome signal.

    * A state is covered when the chart entered it: its initial state, or the
      destination of a transition taken.
    * A transition is covered when it was taken at least once.
    * A decision is the guard of a guarded transition; it is covered when it
      was seen true and seen false. A guard is seen at a recorded sample in
      which its source state is active, and a taken transition is a true
      outcome of its guard (a zero-crossing chart takes it at the instant the
      guard turns true, so no sample shows it true). A state the chart only
      passes through within one instant shows its guards at no sample.

    Args:
        chart: The chart block.
        runs: Simulation results (anything with ``outputs``, or the outputs
            mapping itself). A ``simulate_batch`` result counts one run per
            member; record it with ``ResultsMode.fixed_interval`` so the
            members are not resampled.
        waivers: :class:`Waiver` records of items accepted as not covered. A
            waived item counts as covered by its waiver and the report lists
            it with the reason.

    Returns:
        A :class:`ChartCoverageReport`.
    """
    keys = tuple(chart.coverage_signals())
    table = chart.exit_transitions
    states = chart.state_names
    names = {
        "state": states,
        "transition": [t.label for t in table],
        "decision": [t.label for t in table if t.guard is not None],
    }
    waiver_of = {}
    for w in waivers:
        if w.kind not in names:
            raise ValueError(
                f"chart_coverage: waiver kind {w.kind!r} is not one of "
                f"{sorted(names)}"
            )
        if w.item not in names[w.kind]:
            raise ValueError(
                f"chart_coverage: no {w.kind} named {w.item!r} in chart "
                f"{chart.name!r}; its {w.kind}s are {names[w.kind]}"
            )
        waiver_of[(w.kind, w.item)] = w

    measured = _coverage_runs(runs, keys)
    n = len(table)
    taken = np.zeros(n, dtype=int)
    sampled_true = np.zeros(n, dtype=int)
    sampled_false = np.zeros(n, dtype=int)
    for counts, outcomes in measured:
        taken += np.asarray(counts, dtype=int).reshape(n)
        outcomes = np.asarray(outcomes).reshape(-1, n)
        sampled_true += np.sum(outcomes == 1, axis=0)
        sampled_false += np.sum(outcomes == 0, axis=0)

    entries = {s: 0 for s in states}
    entries[chart.initial_state_name] += len(measured)
    for t, c in zip(table, taken):
        entries[t.dest] += int(c)

    def _item(kind, name, covered, **kw):
        w = waiver_of.get((kind, name))
        reason = None if covered or w is None else w.reason
        return CoverageItem(kind, name, covered, waiver=reason, **kw)

    state_items = [
        _item("state", s, entries[s] > 0, count=entries[s], detail=f"entered {entries[s]} time(s)")
        for s in states
    ]
    transition_items = [
        _item(
            "transition", t.label, c > 0, count=int(c), guard=t.guard,
            detail=f"taken {int(c)} time(s)",
        )
        for t, c in zip(table, taken)
    ]
    decision_items = []
    for t, c, st, sf in zip(table, taken, sampled_true, sampled_false):
        if t.guard is None:
            continue
        if c == 0 and st == 0 and sf == 0:
            detail = "never evaluated"
        else:
            detail = f"taken {int(c)} time(s); sampled true {int(st)}, false {int(sf)}"
        decision_items.append(
            _item(
                "decision", t.label, (c > 0 or st > 0) and sf > 0, count=int(c),
                guard=t.guard, detail=detail,
            )
        )
    covered = {
        (i.kind, i.name)
        for i in state_items + transition_items + decision_items
        if i.covered
    }
    return ChartCoverageReport(
        chart=chart.name_path_str,
        runs=len(measured),
        states=state_items,
        transitions=transition_items,
        decisions=decision_items,
        unused_waivers=[w for key, w in waiver_of.items() if key in covered],
    )


def analyze_control_oscillation(
    values,
    times,
    *,
    warn_threshold_per_second: float = 5.0,
    name: str = "signal",
    detrend: bool = True,
    warn: bool = True,
) -> OscillationReport:
    """Detect bang-bang / limit-cycle behaviour by counting sign changes.

    A well-tuned controller produces a smooth control signal; bang-bang
    behaviour shows up as many zero crossings per unit time, often near
    actuator saturation. Combined with `analyze_saturation`, this is a
    strong signal of a sign error or grossly mistuned PD gains. The
    Part-3 retrograde-tracking BBB controller crossed zero ~3 times per
    second during boost-back — a value that should set off any alarm.

    Args:
        values: 1-D array of control signal samples.
        times: 1-D array of sample times (same length as values).
        warn_threshold_per_second: zero-crossing rate above which a warning
            is emitted.
        name: name to include in the warning message.
        detrend: if True, subtract the mean before counting crossings (so
            a signal that hovers near a nonzero set point isn't reported
            as silently oscillating around zero).
        warn: if True, emit a UserWarning when threshold exceeded.

    Returns:
        An `OscillationReport`.
    """
    v = np.asarray(values).reshape(-1)
    t = np.asarray(times).reshape(-1)
    if v.size < 3 or t.size != v.size:
        return OscillationReport(
            zero_crossings=0, duration=0.0, crossings_per_second=0.0,
            warning_triggered=False,
            message="(too few samples or time mismatch)",
        )
    duration = float(t[-1] - t[0])
    if duration <= 0:
        return OscillationReport(
            zero_crossings=0, duration=duration, crossings_per_second=0.0,
            warning_triggered=False, message="(non-positive duration)",
        )

    series = v - np.mean(v) if detrend else v
    # Count sign changes
    signs = np.sign(series)
    # Ignore zeros — treat them as not-a-crossing
    signs_nonzero = signs[signs != 0]
    if signs_nonzero.size < 2:
        crossings = 0
    else:
        crossings = int(np.sum(np.diff(signs_nonzero) != 0))
    rate = crossings / duration

    triggered = rate >= warn_threshold_per_second
    msg = (
        f"{name}: {crossings} sign changes over {duration:.2f} s "
        f"= {rate:.2f} crossings/s"
    )
    if triggered and warn:
        warnings.warn(
            f"[analyze_control_oscillation] {msg}. "
            f"This is above the {warn_threshold_per_second:.1f}/s threshold "
            f"and usually indicates bang-bang behaviour (PD-gain or sign bug).",
            UserWarning,
            stacklevel=2,
        )

    return OscillationReport(
        zero_crossings=crossings,
        duration=duration,
        crossings_per_second=rate,
        warning_triggered=triggered,
        message=msg,
    )


def analyze_horizon_completion(
    final_value,
    t_end: float,
    *,
    atol_fraction: float = 0.99,
    name: str = "cost-accumulator",
    warn: bool = True,
) -> HorizonCompletionReport:
    """Detect when a smoothed-indicator integrator never crossed its event.

    The canonical "cost as integrator" pattern under autodiff (Part 2 of
    the F1 tutorial series, ``LapTimeAccumulator``, ``FuelEmptyTime``,
    ``MissionDuration``, etc.) integrates a smooth one-shot indicator
    ``0.5 * (1 - tanh((s - S)/sigma))`` from ``0`` to ``t_end``. If the
    underlying system actually crosses the event (``s >= S``) before
    ``t_end``, the integral equals the event time and its gradient w.r.t.
    the system parameters is meaningful. If the system *never* crosses
    the event (a short ``t_end`` for autodiff tractability, or a setup
    too far off to ever finish), the integral equals ``t_end * 1.0 =
    t_end`` regardless of parameters — and ``jax.grad`` faithfully
    returns zeros that look like real (tiny) sensitivities.

    Call this diagnostic on the accumulator's final continuous-state
    value once the simulation has returned, before reporting any
    gradients downstream. When the integrator pegged at ``~t_end`` the
    diagnostic fires a ``UserWarning`` so the gradients aren't silently
    misinterpreted as a per-parameter sensitivity.

    Args:
        final_value: The accumulator's final value (typically
            ``results.context[acc.system_id].continuous_state[0]``).
        t_end: The simulation horizon used.
        atol_fraction: Trigger the warning when ``final_value / t_end >=
            atol_fraction``. Default ``0.99`` is conservative — a real
            lap-completion run with ``t_end`` ~30% above the lap time
            sits at ``ratio ≈ lap_time / t_end ≈ 0.77`` and won't fire.
        name: Label for the warning text (e.g. ``"laptime"``,
            ``"fuel"``).
        warn: When True (default), emit the ``UserWarning``; pass
            ``False`` to just get the report back.

    Returns:
        :class:`HorizonCompletionReport`.

    Example:
        >>> # A simulation where the lap never finished:
        >>> r = analyze_horizon_completion(final_value=120.0, t_end=120.0,
        ...                                name="laptime", warn=False)
        >>> r.warning_triggered
        True
        >>> # A real lap completion before t_end:
        >>> r = analyze_horizon_completion(final_value=90.0, t_end=120.0,
        ...                                name="laptime", warn=False)
        >>> r.warning_triggered
        False
    """
    if t_end <= 0:
        raise ValueError(
            f"analyze_horizon_completion: t_end must be > 0, got {t_end}"
        )
    if not (0.0 < atol_fraction <= 1.0):
        raise ValueError(
            f"analyze_horizon_completion: atol_fraction must lie in (0, 1], "
            f"got {atol_fraction}"
        )

    final_val = float(np.asarray(final_value).reshape(()))
    ratio = final_val / float(t_end)
    triggered = ratio >= atol_fraction

    msg = (
        f"{name}: final_value = {final_val:.4g}, t_end = {t_end:.4g}, "
        f"completion_ratio = {ratio:.4f}."
    )
    if triggered:
        msg += (
            f" Integrator pegged at the horizon — the underlying event "
            f"(e.g. lap completion, fuel-empty crossing) likely did not "
            f"fire before t_end. jax.grad of this readout is "
            f"mathematically zero; any per-parameter sensitivity you "
            f"report will be meaningless."
        )

    if triggered and warn:
        warnings.warn(
            f"[analyze_horizon_completion] {msg}",
            UserWarning,
            stacklevel=2,
        )

    return HorizonCompletionReport(
        final_value=final_val,
        t_end=float(t_end),
        completion_ratio=ratio,
        warning_triggered=triggered,
        message=msg,
    )


# ---------------------------------------------------------------------------
# Modelling rules
# ---------------------------------------------------------------------------


class RuleNotRun(Exception):
    """Raised by a rule's check when the diagram stops it from running (the
    message says why); :func:`check_rules` lists the rule as not run."""


@dataclass(frozen=True)
class Rule:
    """A modelling rule.

    Attributes:
        id: What reports and waivers call it.
        severity: ``"error"`` or ``"warning"``.
        description: What the rule asks of a diagram.
        check: ``check(diagram)`` returns an iterable of ``(path, message)``,
            one per failure, ``path`` the dot path of the element at fault (a
            block, or a block's port as ``block.port``); it raises
            :class:`RuleNotRun` when the diagram stops it from running.
    """

    id: str
    severity: str
    description: str
    check: Callable

    def __post_init__(self):
        if self.severity not in ("error", "warning"):
            raise ValueError(
                f"Rule {self.id!r}: severity must be 'error' or 'warning', "
                f"got {self.severity!r}"
            )


@dataclass
class RuleFailure:
    """One failure of a rule: the rule, its severity, the element's path, what
    is wrong, and the reason it is accepted when a waiver covers it."""

    rule: str
    severity: str
    path: str
    message: str
    waiver: Optional[str] = None


@dataclass
class RuleReport:
    """Result of :func:`check_rules`.

    Attributes:
        rules: The ids of the rules run, in order.
        failures: Every failure, waived ones included, in rule order.
        not_run: ``{rule id: why}`` for each rule the diagram stopped.
        unused_waivers: Waivers that covered no failure.
    """

    rules: list
    failures: list
    not_run: dict = field(default_factory=dict)
    unused_waivers: list = field(default_factory=list)

    @property
    def open(self) -> list:
        """Failures no waiver covers."""
        return [f for f in self.failures if f.waiver is None]

    @property
    def waived(self) -> list:
        """Failures a waiver covers, each with its reason."""
        return [f for f in self.failures if f.waiver is not None]

    @property
    def passed(self) -> bool:
        """Every rule ran and every failure is waived."""
        return not self.open and not self.not_run

    def summary(self) -> str:
        lines = [
            f"{len(self.rules)} rules: {len(self.open)} open failure(s), "
            f"{len(self.waived)} waived, {len(self.not_run)} not run"
        ]
        for f in self.open:
            lines.append(f"  {f.severity.upper()} [{f.rule}] {f.path}: {f.message}")
        for f in self.waived:
            lines.append(f"  WAIVED [{f.rule}] {f.path}: {f.message} ({f.waiver})")
        for rule, why in self.not_run.items():
            lines.append(f"  not run [{rule}]: {why}")
        for w in self.unused_waivers:
            lines.append(f"  waiver [{w.kind}] {w.item!r} covered no failure")
        return "\n".join(lines)


def _diagrams(diagram) -> list:
    """``diagram`` and every subsystem inside it, outermost first."""
    from .framework.diagram import Diagram

    found = [diagram]
    for node in diagram.nodes:
        if isinstance(node, Diagram):
            found += _diagrams(node)
    return found


def _systems(diagram) -> list:
    """Every block and subsystem inside ``diagram``."""
    return [node for d in _diagrams(diagram) for node in d.nodes]


def _port_path(port) -> str:
    return f"{port.system.name_path_str}.{port.name}"


def _located(diagram, name_path, direction=None, index=None) -> str:
    """The dot path of the block at ``name_path``, and of its port when one
    is named."""
    path = ".".join(name_path or [])
    if index is None or direction not in ("in", "out"):
        return path
    for system in _systems(diagram):
        if list(system.name_path) == list(name_path):
            ports = system.input_ports if direction == "in" else system.output_ports
            if 0 <= index < len(ports):
                return _port_path(ports[index])
    return path


def _check_units(diagram):
    # The propagation without stamping its result on the ports.
    from .framework.unit_propagation import _solve_units
    from .framework.units import UnitMismatchError

    try:
        _solve_units(diagram)
    except UnitMismatchError as exc:
        where = _located(diagram, exc.name_path, exc.port_direction, exc.port_index)
        return [(where, str(exc.message or exc))]
    return []


def _type_check_errors(diagram) -> list:
    """What ``create_context(check_types=True)`` collects: every block's
    ``check_types`` and every port evaluated once. A loop or an open input
    stops the context it needs."""
    from .framework.diagram import AlgebraicLoopError
    from .framework.error import ErrorCollector, InputNotConnectedError, JaxonomyError

    collector = ErrorCollector()
    try:
        diagram.create_context(check_types=True, error_collector=collector)
    except AlgebraicLoopError:
        raise RuleNotRun(
            "the diagram has an algebraic loop (rule algebraic_loops), so the "
            "context the check evaluates cannot be created"
        ) from None
    except InputNotConnectedError:
        raise RuleNotRun(
            "an input is not connected (rule unconnected_inputs), so the "
            "context the check evaluates cannot be created"
        ) from None
    except JaxonomyError as exc:
        collector.errors.append(exc)
    found, seen = [], set()
    for exc in collector.errors:
        # the wrapped cause is collected too; keep the error that names a block
        if not isinstance(exc, JaxonomyError) or isinstance(exc, InputNotConnectedError):
            continue
        key = (type(exc), tuple(exc.name_path or ()), str(exc))
        if key not in seen:
            seen.add(key)
            found.append(exc)
    return found


def _is_shape_error(exc) -> bool:
    """A ``ShapeMismatchError``, or a block whose evaluation failed on
    incompatible shapes (an array operation's broadcasting error)."""
    from .framework.error import ShapeMismatchError

    cause = exc.__cause__
    return isinstance(exc, ShapeMismatchError) or (
        cause is not None and "shape" in str(cause)
    )


def _check_types(diagram):
    return [
        (_located(diagram, exc.name_path, exc.port_direction, exc.port_index), str(exc))
        for exc in _type_check_errors(diagram)
        if not _is_shape_error(exc)
    ]


def _check_shapes(diagram):
    return [
        (_located(diagram, exc.name_path, exc.port_direction, exc.port_index), str(exc))
        for exc in _type_check_errors(diagram)
        if _is_shape_error(exc)
    ]


def _check_algebraic_loops(diagram):
    from .framework.diagram import AlgebraicLoopError

    found = []
    for d in _diagrams(diagram):
        try:
            d.check_no_algebraic_loops()
        except AlgebraicLoopError as exc:
            for loop in exc.loops:
                ports = [
                    _located(diagram, i.name_path, i.port_direction, i.port_index)
                    for i in loop
                ]
                found.append((ports[0], "algebraic loop: " + " -> ".join(ports)))
    return found


def _check_unconnected_inputs(diagram):
    found = []
    for d in _diagrams(diagram):
        exported = d.exported_input_ports
        for node in d.nodes:
            for port in node.input_ports:
                if port.locator in d.connection_map or port.is_fixed:
                    continue
                if port.locator in exported:
                    # Driven from outside `d`: checked where `d` sits, unless
                    # `d` is the root, whose inputs nothing drives.
                    outer = d.input_ports[exported[port.locator]]
                    if d.parent is None and not outer.is_fixed:
                        found.append((
                            _port_path(port),
                            f"exported as the input {outer.name!r} of the root "
                            "diagram, which nothing drives",
                        ))
                    continue
                found.append((_port_path(port), "input is not connected"))
    return found


def _check_dead_outputs(diagram):
    found = []
    for d in _diagrams(diagram):
        used = set(d.connection_map.values()) | set(d.exported_output_ports)
        for node in d.nodes:
            for port in node.output_ports:
                if port.locator not in used:
                    found.append(
                        (_port_path(port), "output feeds nothing and is not exported")
                    )
    return found


def _check_naming(diagram):
    found = []
    for system in _systems(diagram):
        if re.fullmatch(rf"{re.escape(type(system).__name__)}_\d+_", system.name):
            found.append((
                system.name_path_str,
                f"{system.name!r} is the name an unnamed block is given",
            ))
    return found


# Static parameters of a custom block that are not the script's own.
_CUSTOM_BLOCK_SETTINGS = frozenset({
    "dt", "init_script", "user_statements", "finalize_script",
    "accelerate_with_jax", "time_mode",
})


def _check_scripts(diagram):
    # The checks a custom block runs at construction with strict=True:
    # names a script reads that nothing defines (with the empty-inputs hint)
    # and a dead store that looks like a typo of an output.
    from .framework.error import BlockParameterError
    from .library.custom import CustomJaxBlock, _validate_custom_block_signature

    found = []
    for system in _systems(diagram):
        if not isinstance(system, CustomJaxBlock):
            continue
        static = {k: p.get() for k, p in system.static_parameters.items()}
        try:
            _validate_custom_block_signature(
                system,
                init_script=static.get("init_script") or "",
                user_statements=static.get("user_statements") or "",
                finalize_script=static.get("finalize_script") or "",
                inputs=list(system.input_names),
                outputs=list(system.output_names),
                parameter_names=[
                    n for n in [*system.dynamic_parameters, *static]
                    if n not in _CUSTOM_BLOCK_SETTINGS
                ],
                has_time_binding=True,
            )
        except BlockParameterError as exc:
            found.append((system.name_path_str, str(exc.message or exc)))
    return found


DEFAULT_RULES = (
    Rule("units", "error",
         "units agree through every block that carries them", _check_units),
    Rule("types", "error",
         "every block accepts the data types it is given", _check_types),
    Rule("shapes", "error",
         "every block accepts the shapes it is given", _check_shapes),
    Rule("algebraic_loops", "error",
         "no cycle of direct feedthrough", _check_algebraic_loops),
    Rule("unconnected_inputs", "error",
         "every input is driven", _check_unconnected_inputs),
    Rule("dead_outputs", "warning",
         "every output feeds something or is exported", _check_dead_outputs),
    Rule("naming", "warning",
         "no block keeps the name an unnamed block is given", _check_naming),
    Rule("scripts", "warning",
         "custom block scripts read only names they can see and store no "
         "unread look-alike of an output", _check_scripts),
)
"""The built-in rule set, in the order :func:`check_rules` runs it."""


def _listed(indices) -> str:
    *head, last = [str(i) for i in indices]
    return f"{', '.join(head)} and {last}"


def _combination(ports, values) -> str:
    return "(" + ", ".join(f"{p.name}={v}" for p, v in zip(ports, values)) + ")"


def _check_truth_tables(diagram):
    from .library.logic import TruthTable

    found = []
    for system in _systems(diagram):
        if not isinstance(system, TruthTable):
            continue
        report = system.validate()
        ports = system.input_ports
        for values in report["missing_patterns"]:
            found.append((
                system.name_path_str,
                f"no row matches {_combination(ports, values)}; it falls "
                "through to default_output",
            ))
        for values, rows in report["overlapping_combinations"]:
            found.append((
                system.name_path_str,
                f"rows {_listed(rows)} {'both' if len(rows) == 2 else 'all'} "
                f"match {_combination(ports, values)}; row {rows[0]} wins",
            ))
    return found


TRUTH_TABLE_RULE = Rule(
    "truth_tables", "warning",
    "every input combination of a truth table matches exactly one row",
    _check_truth_tables,
)
"""Runs :meth:`~jaxonomy.library.TruthTable.validate` on every truth table in
a diagram: one failure per input combination no row matches and per
combination two or more rows claim, at the table's path.

Not in :data:`DEFAULT_RULES`: the rule set has no informational severity, a
warning fails :attr:`RuleReport.passed`, and a gap (which takes
``default_output``) or an overlap (the first row wins) is defined behaviour
that ``validate`` itself only reports unless asked to be strict, so a table
listing only the rows that differ from its default would fail every check.
Ask for it with ``check_rules(diagram, rules=(*DEFAULT_RULES,
TRUTH_TABLE_RULE))``."""


def check_rules(
    diagram,
    *,
    rules: Sequence[Rule] = DEFAULT_RULES,
    waivers: Sequence[Waiver] = (),
) -> RuleReport:
    """Check a built diagram against a rule set, before any simulation.

    Every rule runs, whatever the others find, and every failure is reported
    with the path of the element at fault. The built-in rules
    (:data:`DEFAULT_RULES`) are the engine's own checks: ``units`` is unit
    propagation (it stops at its first mismatch, and stamps nothing on the
    ports), ``types`` and ``shapes`` are ``create_context(check_types=True)``
    with every error collected, ``algebraic_loops`` is
    :meth:`~jaxonomy.framework.Diagram.check_no_algebraic_loops` on every
    level of the diagram, ``scripts`` the strict-mode checks of custom
    blocks; ``unconnected_inputs``, ``dead_outputs`` and ``naming`` read the
    connections and names. The type and shape checks need a context, which
    an algebraic loop or an open input prevents: they are then listed as not
    run, not as passed.

    Args:
        diagram: A built diagram.
        rules: The :class:`Rule` set to run; add rules of one's own with a
            ``check`` function, or :data:`TRUTH_TABLE_RULE`, which the
            default set leaves out.
        waivers: :class:`Waiver` records, ``kind`` a rule id and ``item`` the
            path of the element (a block's path covers its ports and what is
            inside it). A waived failure is listed with the reason.

    Returns:
        A :class:`RuleReport`.
    """
    rules = list(rules)
    ids = [r.id for r in rules]
    for w in waivers:
        if w.kind not in ids:
            raise ValueError(
                f"check_rules: the waiver of {w.item!r} names no rule {w.kind!r}; "
                f"the rules are {ids}"
            )
    failures, not_run, used = [], {}, set()
    for rule in rules:
        try:
            found = list(rule.check(diagram))
        except RuleNotRun as exc:
            not_run[rule.id] = str(exc)
            continue
        for path, message in found:
            reason = None
            for i, w in enumerate(waivers):
                if w.kind == rule.id and (path == w.item or path.startswith(w.item + ".")):
                    reason = w.reason
                    used.add(i)
                    break
            failures.append(RuleFailure(rule.id, rule.severity, path, message, reason))
    return RuleReport(
        rules=ids,
        failures=failures,
        not_run=not_run,
        unused_waivers=[w for i, w in enumerate(waivers) if i not in used],
    )
