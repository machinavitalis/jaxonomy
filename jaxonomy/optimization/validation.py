# SPDX-License-Identifier: MIT

"""
Scoring an identified model on a validation record.

A fitted model is judged on data it was not fitted to, the way
system-identification tools do it:

* :func:`fit_percent` — the normalised-RMS fit that ``compare`` reports,
  ``100 · (1 − ‖y − ŷ‖ / ‖y − mean(y)‖)`` per output channel. 100 is a
  perfect match, 0 is no better than the record's mean, and it goes
  negative for a model worse than that.
* :func:`free_run` — simulate the model on the recorded input from the
  initial state that best explains the start of the record, and score it.
* :func:`whiteness_test` — are the residuals white? Normalised
  autocorrelation with its confidence band, and the Ljung–Box test.
* :func:`validation_report` — the two together: the free run on held-out
  data, its fit against a target and the whiteness of its residuals.
* :func:`detrend`, :func:`tare` and :func:`resample` — bring an imported
  record to the form the functions above expect (offsets removed, from
  the whole record or a stated window; uniform sampling).

These are post-processing tools on NumPy arrays: nothing here is traced or
differentiable. :func:`free_run` runs the jaxonomy simulator, but the
initial-state search around it is a NumPy Gauss–Newton loop.

References
----------
* L. Ljung, "System Identification: Theory for the User", 2nd ed., §16.6
  (model validation, residual analysis).
* G. M. Ljung & G. E. P. Box (1978), "On a measure of lack of fit in time
  series models", Biometrika 65(2).
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ..framework import DependencyTicket, DiagramBuilder, LeafContext, LeafSystem

__all__ = [
    "fit_percent",
    "free_run",
    "FreeRunResult",
    "whiteness_test",
    "WhitenessResult",
    "validation_report",
    "ValidationReport",
    "detrend",
    "tare",
    "Tare",
    "resample",
]


def _as_columns(a, name: str) -> tuple[np.ndarray, bool]:
    """Return ``a`` as a float ``(N, channels)`` array and whether it was 1-D."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(
        f"{name} must be 1-D (one channel) or 2-D (samples × channels); "
        f"got shape {arr.shape}."
    )


def _per_channel(values: np.ndarray, one_d: bool):
    """A per-channel result: a scalar for a 1-D record, else an array."""
    return values[0] if one_d else values


# ---------------------------------------------------------------------------
# Fit percentage
# ---------------------------------------------------------------------------


def fit_percent(y, y_hat):
    """Normalised-RMS fit of a prediction, per output channel, in percent.

    ``100 · (1 − ‖y − ŷ‖ / ‖y − mean(y)‖)``, the figure ``compare`` reports
    in other system-identification tools. With white measurement noise of
    standard deviation σ on an otherwise exact model, the fit tends to
    ``100 · (1 − σ√N / ‖y − mean(y)‖)``: noise caps it below 100.

    Args:
        y: Measured output, shape ``(N,)`` or ``(N, p)``.
        y_hat: Predicted output, same shape.

    Returns:
        A float for 1-D input, else an array of shape ``(p,)``. A channel
        whose measurement is constant has no spread to normalise by; its
        fit is ``nan`` and a warning names it.
    """
    y2, one_d = _as_columns(y, "y")
    yh2, _ = _as_columns(y_hat, "y_hat")
    if yh2.shape != y2.shape:
        raise ValueError(
            f"fit_percent: y_hat has shape {np.shape(y_hat)}, y has shape "
            f"{np.shape(y)}; they must match."
        )
    err = np.linalg.norm(y2 - yh2, axis=0)
    spread = np.linalg.norm(y2 - y2.mean(axis=0), axis=0)
    flat = spread == 0.0
    if np.any(flat):
        warnings.warn(
            f"fit_percent: measured channel(s) {np.flatnonzero(flat).tolist()} "
            f"are constant, so the fit is undefined there (nan).",
            UserWarning,
            stacklevel=2,
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = np.where(flat, np.nan, 100.0 * (1.0 - err / np.where(flat, 1.0, spread)))
    return _per_channel(fit, one_d)


# ---------------------------------------------------------------------------
# Residual whiteness
# ---------------------------------------------------------------------------


@dataclass
class WhitenessResult:
    """Result of :func:`whiteness_test`.

    Per-channel fields are scalars for a 1-D residual and arrays over the
    channels (last axis) for a 2-D one.

    Attributes:
        lags: The lags tested, ``1 .. max_lag``.
        autocorrelation: Normalised autocorrelation ``r_k`` at those lags,
            shape ``(max_lag,)`` or ``(max_lag, p)``.
        band: Half-width of the confidence band, ``z / √N``.
        confidence: The confidence level of the band and of the test.
        lags_outside: Lags with ``|r_k| > band`` (a list, or one list per
            channel). Roughly ``(1 − confidence) · max_lag`` of them are
            expected by chance for white residuals.
        ljung_box: The Ljung–Box statistic ``Q``.
        p_value: Probability of a ``Q`` at least this large for white
            residuals (χ² with ``max_lag`` degrees of freedom).
        passed: ``p_value > 1 − confidence`` — whiteness is not rejected.
    """

    lags: np.ndarray
    autocorrelation: np.ndarray
    band: float
    confidence: float
    lags_outside: Any
    ljung_box: Any
    p_value: Any
    passed: Any


def whiteness_test(residuals, max_lag: int = 25, confidence: float = 0.95) -> WhitenessResult:
    """Test whether model residuals are white.

    The normalised autocorrelation ``r_k = Σ e_t e_{t+k} / Σ e_t²`` of the
    mean-removed residuals ``e`` is computed for lags ``1 .. max_lag``
    (biased estimator, divided by ``N``). For white residuals each ``r_k``
    is approximately normal with standard deviation ``1/√N``, which gives
    the band ``±z/√N`` with ``z`` the two-sided normal quantile at
    ``confidence`` (1.96 at 95 %).

    Pass or fail is decided by the Ljung–Box portmanteau test over all the
    lags together, ``Q = N (N + 2) Σ r_k² / (N − k)`` against χ² with
    ``max_lag`` degrees of freedom, at significance ``1 − confidence``.
    The per-lag band is reported for inspection but not used for the
    verdict: some lags fall outside it by chance (about 1 in 20 at 95 %).
    Channels are tested separately; cross-correlation between channels,
    and between residuals and input, is not tested.

    Args:
        residuals: ``y − ŷ``, shape ``(N,)`` or ``(N, p)``.
        max_lag: Highest lag ``M`` tested (default 25); ``1 ≤ M < N``.
        confidence: Level of the band and the test, in ``(0, 1)``.
    """
    from scipy.stats import chi2, norm

    e2, one_d = _as_columns(residuals, "residuals")
    N = e2.shape[0]
    max_lag = int(max_lag)
    if not 1 <= max_lag < N:
        raise ValueError(
            f"whiteness_test: max_lag must lie in [1, N) = [1, {N}); got {max_lag}."
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError(
            f"whiteness_test: confidence must lie in (0, 1); got {confidence!r}."
        )
    e = e2 - e2.mean(axis=0)
    energy = np.sum(e * e, axis=0)
    if np.any(energy == 0.0):
        raise ValueError(
            f"whiteness_test: residual channel(s) "
            f"{np.flatnonzero(energy == 0.0).tolist()} are constant; their "
            f"autocorrelation is undefined."
        )
    lags = np.arange(1, max_lag + 1)
    r = np.stack([np.sum(e[k:] * e[:-k], axis=0) for k in lags]) / energy
    band = float(norm.ppf(0.5 + confidence / 2.0) / np.sqrt(N))
    q = N * (N + 2.0) * np.sum(r**2 / (N - lags)[:, None], axis=0)
    p_value = chi2.sf(q, df=max_lag)
    outside = [lags[np.abs(r[:, j]) > band].tolist() for j in range(r.shape[1])]
    return WhitenessResult(
        lags=lags,
        autocorrelation=r[:, 0] if one_d else r,
        band=band,
        confidence=float(confidence),
        lags_outside=outside[0] if one_d else outside,
        ljung_box=_per_channel(q, one_d),
        p_value=_per_channel(p_value, one_d),
        passed=_per_channel(p_value > 1.0 - confidence, one_d),
    )


# ---------------------------------------------------------------------------
# Record preparation
# ---------------------------------------------------------------------------


def detrend(y, kind: str = "constant", t=None):
    """Remove a constant or a linear trend from a record, per channel.

    Args:
        y: Record, shape ``(N,)`` or ``(N, p)``.
        kind: ``"constant"`` subtracts the mean; ``"linear"`` subtracts the
            least-squares straight line.
        t: Sample times for ``"linear"`` (shape ``(N,)``), so a
            non-uniformly sampled record is detrended against time. Default:
            the sample index.

    Returns:
        The detrended record, same shape as ``y``.
    """
    y2, one_d = _as_columns(y, "y")
    N = y2.shape[0]
    if kind == "constant":
        out = y2 - y2.mean(axis=0)
    elif kind == "linear":
        x = np.arange(N, dtype=float) if t is None else np.asarray(t, dtype=float)
        if x.shape != (N,):
            raise ValueError(
                f"detrend: t must have shape ({N},) to match y; got {x.shape}."
            )
        X = np.column_stack([np.ones(N), x - x.mean()])
        coef, *_ = np.linalg.lstsq(X, y2, rcond=None)
        out = y2 - X @ coef
    else:
        raise ValueError(
            f"detrend: unknown kind {kind!r}; expected 'constant' or 'linear'."
        )
    return out[:, 0] if one_d else out


@dataclass
class Tare:
    """Result of :func:`tare`: a record with its offsets removed.

    Attributes:
        y: The record minus ``offset``, same shape as the record.
        offset: Each channel's mean over the window (a scalar for a 1-D
            record).
        window: ``(start, end)`` as given; samples with ``start <= t < end``
            were read.
        samples: How many samples the window held.
    """

    y: Any
    offset: Any
    window: tuple
    samples: int

    def apply(self, y):
        """Remove these offsets from another record of the same channels."""
        return np.asarray(y, dtype=float) - self.offset


def tare(t, y, window) -> Tare:
    """Remove each channel's offset, read over a stated window of the record.

    A sensor's zero is read where the plant is known to be at rest, such as
    a rest at the start of a session: the offset of each channel is its
    mean over the samples with ``window[0] <= t < window[1]``, and it is
    removed from the whole record. :func:`detrend` removes the whole
    record's mean instead, which also takes away the mean of the response
    the record was made to capture.

    Args:
        t: Sample times, shape ``(N,)``.
        y: Record, shape ``(N,)`` or ``(N, p)``.
        window: ``(start, end)`` in the units of ``t``.

    Returns:
        :class:`Tare`.

    Raises:
        ValueError: no sample in the window, or a non-finite sample in it.
    """
    t = np.asarray(t, dtype=float)
    y2, one_d = _as_columns(y, "y")
    if t.shape != (y2.shape[0],):
        raise ValueError(
            f"tare: t must have shape ({y2.shape[0]},) to match y; got {t.shape}."
        )
    start, end = (float(w) for w in window)
    inside = (t >= start) & (t < end)
    if not inside.any():
        raise ValueError(
            f"tare: no sample in the window [{start}, {end}); the record spans "
            f"[{t.min()}, {t.max()}]."
        )
    if not np.all(np.isfinite(y2[inside])):
        raise ValueError(f"tare: the window [{start}, {end}) holds a non-finite sample.")
    offset = y2[inside].mean(axis=0)
    out = y2 - offset
    return Tare(
        y=out[:, 0] if one_d else out,
        offset=float(offset[0]) if one_d else offset,
        window=(start, end),
        samples=int(inside.sum()),
    )


_ANTI_ALIAS_ORDER = 8
_ANTI_ALIAS_CUTOFF = 0.8  # fraction of the new Nyquist frequency
_SAME_RATE_TOLERANCE = 0.01


def _interp_columns(t_new, t, y2, method):
    if method == "linear":
        return np.column_stack([np.interp(t_new, t, y2[:, j]) for j in range(y2.shape[1])])
    # Zero-order hold: the last sample at or before each new time.
    idx = np.searchsorted(t, t_new, side="right") - 1
    return y2[np.clip(idx, 0, t.size - 1)]


def resample(t, y, rate: float, *, method: str = "linear", anti_alias: bool = True,
             t_start=None, t_end=None):
    """Resample a record onto a uniform time grid.

    The new grid is ``t_start + k / rate`` for every ``k`` that stays within
    ``t_end``; it never extrapolates beyond the record.

    **Aliasing.** When ``rate`` is more than 1 % below the record's sample
    rate (taken as ``1 / median(diff(t))``; closer than that is the same
    rate, so time-stamp jitter does not switch the filter), content above
    the new Nyquist frequency ``rate / 2`` would fold onto lower
    frequencies. With ``anti_alias=True``
    (default) the record is first brought onto a uniform grid at its own
    rate and low-pass filtered by a zero-phase 8th-order Butterworth filter
    (run forward and backward, so it adds no delay) with its cutoff at
    80 % of the new Nyquist frequency; components at the new Nyquist
    frequency are attenuated by about 31 dB, and more above it. Only then
    is it sampled on the new grid. The filter runs on the record minus the
    straight line through its end samples (added back afterwards), extended
    at both ends by its point reflection, so offsets and linear trends pass
    unchanged; samples within a few filter time constants (``≈ 1 / rate``)
    of either end still carry edge effects of the removed high-frequency
    content. ``anti_alias=False`` skips the filter. Upsampling never
    filters.

    Args:
        t: Sample times, shape ``(N,)``, strictly increasing. Drop repeated
            time stamps first.
        y: Record, shape ``(N,)`` or ``(N, p)``.
        rate: New sample rate, samples per unit of ``t`` (Hz for seconds).
        method: ``"linear"`` interpolation, or ``"zoh"``, which takes the
            last sample at or before each new time (for held commands).
        anti_alias: Low-pass filter before downsampling (see above).
        t_start, t_end: Grid limits, within ``[t[0], t[-1]]``. Default: the
            record's.

    Returns:
        ``(t_new, y_new)``, with ``y_new`` 1-D if ``y`` was.
    """
    t = np.asarray(t, dtype=float)
    y2, one_d = _as_columns(y, "y")
    if t.ndim != 1 or t.size != y2.shape[0]:
        raise ValueError(
            f"resample: t must be 1-D with one entry per sample of y "
            f"({y2.shape[0]}); got shape {t.shape}."
        )
    if t.size < 2:
        raise ValueError("resample: the record needs at least two samples.")
    steps = np.diff(t)
    bad = np.flatnonzero(steps <= 0.0)
    if bad.size:
        i = int(bad[0]) + 1
        raise ValueError(
            f"resample: t must be strictly increasing; sample {i} (t={t[i]!r}) "
            f"does not come after sample {i - 1} (t={t[i - 1]!r}). Drop or "
            f"merge repeated time stamps first."
        )
    if not rate > 0:
        raise ValueError(f"resample: rate must be positive; got {rate!r}.")
    if method not in ("linear", "zoh"):
        raise ValueError(
            f"resample: unknown method {method!r}; expected 'linear' or 'zoh'."
        )
    t_start = float(t[0]) if t_start is None else float(t_start)
    t_end = float(t[-1]) if t_end is None else float(t_end)
    if not t[0] <= t_start <= t_end <= t[-1]:
        raise ValueError(
            f"resample: need t[0] <= t_start <= t_end <= t[-1], i.e. "
            f"{t[0]!r} <= {t_start!r} <= {t_end!r} <= {t[-1]!r}; resample "
            f"does not extrapolate."
        )
    n_new = int(np.floor((t_end - t_start) * rate * (1.0 + 1e-12))) + 1
    t_new = t_start + np.arange(n_new) / rate

    fs = 1.0 / float(np.median(steps))
    t_src, y_src = t, y2
    # Within 1 % of the record's own rate is the same rate: jitter in the
    # time stamps must not switch the filter on or off.
    if anti_alias and rate < (1.0 - _SAME_RATE_TOLERANCE) * fs:
        from scipy.signal import butter, sosfiltfilt

        # A uniform grid over the whole record, at least as fine as its median step.
        n_u = int(np.ceil((t[-1] - t[0]) * fs * (1.0 - 1e-12))) + 1
        t_u = np.linspace(t[0], t[-1], n_u)
        y_u = _interp_columns(t_u, t, y2, method)
        fs_u = (n_u - 1) / (t[-1] - t[0])
        sos = butter(_ANTI_ALIAS_ORDER, _ANTI_ALIAS_CUTOFF * rate / fs_u, output="sos")
        min_len = 3 * (2 * len(sos) + 1)
        if n_u <= min_len:
            raise ValueError(
                f"resample: the record is too short ({n_u} samples at its own "
                f"rate) for the anti-aliasing filter, which needs more than "
                f"{min_len}. Pass anti_alias=False to resample without it."
            )
        # Filter around the line through the end samples, so trends pass
        # unchanged even when the record is short next to the filter's
        # time constant, and pad with the longest point reflection.
        line = y_u[:1] + (y_u[-1:] - y_u[:1]) * ((t_u - t_u[0]) / (t_u[-1] - t_u[0]))[:, None]
        filtered = sosfiltfilt(sos, y_u - line, axis=0, padtype="odd", padlen=n_u - 1)
        t_src, y_src = t_u, filtered + line
    y_new = _interp_columns(t_new, t_src, y_src, method)
    return t_new, (y_new[:, 0] if one_d else y_new)


# ---------------------------------------------------------------------------
# Free run from an estimated initial state
# ---------------------------------------------------------------------------


class _RecordPlayer(LeafSystem):
    """Outputs sample ``k`` of a uniformly sampled record on ``[t_k, t_{k+1})``.

    A periodic update rather than a function of time: it makes every sample
    time a major-step boundary, so the solver never steps across an input
    jump and the simulator records the output exactly at each ``t_k``.
    """

    def __init__(self, t0, period, values, **kwargs):
        super().__init__(**kwargs)
        self._t0 = float(t0)
        self._period = float(period)
        self._values = jnp.asarray(values)
        self.declare_discrete_state(default_value=self._values[0])
        self.declare_periodic_update(self._update, period=self._period, offset=self._t0)
        self.declare_output_port(
            self._output,
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
        )

    def _update(self, time, state, *inputs, **params):
        k = jnp.round((time - self._t0) / self._period).astype(int)
        return self._values[jnp.clip(k, 0, self._values.shape[0] - 1)]

    def _output(self, time, state, *inputs, **params):
        return state.discrete_state


class _SampledRecordPlayer(LeafSystem):
    """Outputs sample ``k`` of a uniformly sampled record at ``t_k``, read
    from the time rather than held in a state.

    For a discrete-time model: its update at ``t_k`` reads its input before
    any update at ``t_k`` takes effect, so a player that held the sample in
    a state of its own would hand it sample ``k - 1``.
    """

    def __init__(self, t0, period, values, **kwargs):
        super().__init__(**kwargs)
        self._t0 = float(t0)
        self._period = float(period)
        self._values = jnp.asarray(values)
        self.declare_output_port(
            self._output,
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.time],
        )

    def _output(self, time, state, *inputs, **params):
        # Sample times are uniform to 1e-6 of a period (checked by free_run).
        k = jnp.floor((time - self._t0) / self._period + 1e-6).astype(int)
        return self._values[jnp.clip(k, 0, self._values.shape[0] - 1)]


class _StampedRecordPlayer(LeafSystem):
    """Outputs sample ``k`` of a record on ``[t_k, t_{k+1})`` for sample
    times that are not uniform.

    A time guard per sample: the crossing of ``t_{k+1}`` ends the major
    step there, its reset moves the player to sample ``k + 1``, and the
    simulator records the output at that instant, so the solver never steps
    across an input jump.
    """

    def __init__(self, times, values, **kwargs):
        super().__init__(**kwargs)
        self._times = jnp.asarray(times)
        self._values = jnp.asarray(values)
        self._last = self._times.shape[0] - 1
        # past the record, so the guard never crosses after its last sample
        self._beyond = float(times[-1] + (times[-1] - times[0]) + 1.0)
        self.declare_discrete_state(default_value=jnp.array(0, dtype=jnp.int32), as_array=True)
        self.declare_zero_crossing(
            self._guard, reset_map=self._advance, direction="negative_then_non_negative",
            name="next_sample",
        )
        self.declare_output_port(
            self._output,
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
        )

    def _guard(self, time, state, *inputs, **params):
        k = state.discrete_state
        nxt = jnp.where(k < self._last, self._times[jnp.minimum(k + 1, self._last)], self._beyond)
        return time - nxt

    def _advance(self, time, state, *inputs, **params):
        return state.with_discrete_state(jnp.minimum(state.discrete_state + 1, self._last))

    def _output(self, time, state, *inputs, **params):
        return self._values[state.discrete_state]


@dataclass
class FreeRunResult:
    """Result of :func:`free_run`.

    Attributes:
        time: The record's sample times.
        prediction: Simulated output at those times, shaped like ``y``.
        residuals: ``y − prediction``.
        fit: :func:`fit_percent` of the prediction over the whole record.
        initial_state: The estimated state at ``time[0]``, flattened in the
            order of ``context.continuous_state`` (or of
            ``context.discrete_state`` for a model with no continuous state).
        context: The given context with that state.
        init_window: Length of the start of the record the initial state was
            fitted on, in the units of ``time``.
    """

    time: np.ndarray
    prediction: np.ndarray
    residuals: np.ndarray
    fit: Any
    initial_state: np.ndarray
    context: Any
    init_window: float


_FD_STEP = 1e-3
_X_TOL = 1e-6


def _single_port(ports, kind, system):
    if len(ports) != 1:
        names = [p.name for p in ports]
        raise ValueError(
            f"free_run: {system.name!r} has {len(ports)} {kind} ports {names}; "
            f"pass {kind}_port= to choose one."
        )
    return ports[0]


def free_run(
    system,
    context,
    time,
    u,
    y,
    *,
    input_port=None,
    output_port=None,
    init_window: float | None = None,
    options=None,
    max_iterations: int = 10,
) -> FreeRunResult:
    """Simulate a model on a recorded input from an estimated initial state.

    The model is driven by the input record held constant between samples
    (zero-order hold, as a logged sampled input is), and its output is
    compared with the measured one at the sample times.

    **Irregular sample times.** For a model with continuous state the
    times need not be uniform, as on a logger whose stamps jitter: input
    sample ``k`` is held from ``time[k]`` to ``time[k + 1]`` and the output
    is read at each ``time[k]``, with no resampling. Each sample time ends
    a major step (a zero crossing on time), so the solver never steps
    across an input jump.

    **Initial state.** The continuous state ``x₀`` at ``time[0]`` minimises
    ``Σ ‖y_k − ŷ_k(x₀)‖²`` (unweighted, all output channels) over the
    samples with ``time[k] − time[0] ≤ init_window``, by default the first
    10 % of the record's duration. It is solved by Gauss–Newton starting
    from the context's continuous state, with forward-difference
    sensitivities (one extra simulation per state, step
    ``1e-3 · max(|x_i|, 1)``) and a least-squares step; for a linear model
    the first step is exact up to solver tolerance. The solver's error
    makes the sensitivities noisy at roughly ``rtol`` relative, so state
    directions whose sensitivity over the window is below
    ``max(1e-6, 1000 · rtol)`` of the strongest count as not determined by
    the window: they keep their context values (truncated least-squares
    step), with a warning. Discrete states and parameters are taken from
    the context as they are. Scale output channels to comparable units
    beforehand if they differ.

    **Discrete-time models.** A model with no continuous state, such as an
    ``LTISystemDiscrete`` built from a :func:`~jaxonomy.library.dmdc` fit,
    has its discrete state at ``time[0]`` estimated the same way. Its
    updates must fall on the sample times: its update at ``time[k]`` reads
    input sample ``k``, and its output there is compared with ``y[k]``
    (``y_k = C x_k + D u_k`` for a linear model).

    Then the model runs freely over the whole record from that state, and
    the result carries the prediction, the residuals and the fit.

    Args:
        system: The model, a ``LeafSystem`` or ``Diagram`` with continuous
            state, or with discrete state only.
        context: Its context, created by ``system.create_context()``
            (parameters set as they should be scored).
        time: Sample times, shape ``(N,)``, strictly increasing; uniformly
            spaced for a model with discrete state only (use
            :func:`resample` on an irregular record, or
            :func:`~jaxonomy.library.discrete_to_continuous` to run a
            discrete-time linear fit in continuous time).
        u: Input record, shape ``(N,)`` for a scalar input or ``(N, m)``;
            ``None`` for a model with no input port.
        y: Measured output, shape ``(N,)`` or ``(N, p)``.
        input_port: The input port of ``system`` that ``u`` drives. Default:
            its only input port. A fixed value on it (needed to create the
            context of a diagram with an exported input) is released for
            the run and restored afterwards.
        output_port: The output port of ``system`` compared with ``y``.
            Default: its only output port.
        init_window: Length, in units of ``time``, of the start of the
            record the initial state is fitted on. Default: 10 % of
            ``time[-1] − time[0]``.
        options: :class:`~jaxonomy.SimulatorOptions` for the simulations.
            ``buffer_length`` defaults to ``max(2048, 32 N)`` so every
            sample time is recorded, and on irregular times
            ``max_major_steps`` to ``4 N + 100``.
        max_iterations: Gauss–Newton iterations at most (default 10).

    Returns:
        :class:`FreeRunResult`.

    Notes:
        The model is placed in a temporary diagram with the input source
        for the run; ``system.parent`` is restored afterwards.
    """
    from ..simulation import SimulatorOptions, simulate

    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError(
            f"free_run: time must be 1-D with at least two samples; got shape {t.shape}."
        )
    N = t.size
    span = t[-1] - t[0]
    period = span / (N - 1)
    if not np.all(np.diff(t) > 0):
        raise ValueError("free_run: time must be strictly increasing.")
    uniform = np.max(np.abs(np.diff(t) - period)) <= 1e-6 * period
    y2, y_one_d = _as_columns(y, "y")
    if y2.shape[0] != N:
        raise ValueError(f"free_run: y has {y2.shape[0]} samples, time has {N}.")
    if u is not None:
        u_arr = np.asarray(u, dtype=float)
        if u_arr.ndim not in (1, 2) or u_arr.shape[0] != N:
            raise ValueError(
                f"free_run: u must have shape ({N},) or ({N}, m); got {u_arr.shape}."
            )

    if output_port is None:
        output_port = _single_port(system.output_ports, "output", system)
    elif not any(p is output_port for p in system.output_ports):
        raise ValueError(f"free_run: output_port is not an output port of {system.name!r}.")
    if u is None:
        if input_port is not None or system.input_ports:
            raise ValueError(
                f"free_run: {system.name!r} has input ports; pass the input record as u."
            )
    elif input_port is None:
        input_port = _single_port(system.input_ports, "input", system)
    elif not any(p is input_port for p in system.input_ports):
        raise ValueError(f"free_run: input_port is not an input port of {system.name!r}.")
    if getattr(context, "owning_system", None) is not system:
        raise ValueError(
            f"free_run: context was not created by {system.name!r}; pass "
            f"system.create_context() (with its parameters and states set)."
        )

    if init_window is None:
        init_window = 0.1 * span
    init_window = float(init_window)
    if not init_window > 0:
        raise ValueError(f"free_run: init_window must be positive; got {init_window!r}.")
    if int(max_iterations) < 1:
        raise ValueError(f"free_run: max_iterations must be at least 1; got {max_iterations!r}.")
    tol = 1e-6 * period
    window = (t - t[0]) <= init_window + tol

    options = SimulatorOptions() if options is None else options
    if options.buffer_length is None:
        options = dataclasses.replace(options, buffer_length=max(2048, 32 * N))
    if not uniform and options.max_major_steps is None:
        # one major step ends at each sample time, besides the model's own
        options = dataclasses.replace(options, max_major_steps=4 * N + 100)
    rcond = max(1e-6, 1e3 * float(options.rtol))
    x_tol = max(_X_TOL, 1e2 * float(options.rtol))

    # A model with no continuous state has its discrete state estimated.
    discrete = ravel_pytree(context.continuous_state)[0].size == 0
    if discrete:
        if not uniform:
            raise ValueError(
                f"free_run: {system.name!r} has discrete state only, so it runs "
                f"on uniformly spaced samples (within 1e-6 of the mean step); "
                f"resample the record with jaxonomy.optimization.resample, or "
                f"score a continuous-time model at the record's own times."
            )
        state_of = lambda c: c.discrete_state  # noqa: E731
        with_state = lambda c, x: c.with_discrete_state(x)  # noqa: E731
        player = _SampledRecordPlayer(t[0], period, np.zeros(N) if u is None else u_arr,
                                      name=f"{system.name}_free_run_input")
    else:
        state_of = lambda c: c.continuous_state  # noqa: E731
        with_state = lambda c, x: c.with_continuous_state(x)  # noqa: E731
        values = np.zeros(N) if u is None else u_arr
        name = f"{system.name}_free_run_input"
        player = (_RecordPlayer(t[0], period, values, name=name) if uniform
                  else _StampedRecordPlayer(t, values, name=name))

    old_parent = system.parent
    fixed = u is not None and input_port.is_fixed
    fixed_value = input_port.default_value if fixed else None
    try:
        if fixed:
            input_port.unfix()
        builder = DiagramBuilder()
        builder.add(system)
        player = builder.add(player)
        if u is not None:
            builder.connect(player.output_ports[0], input_port)
        wrapper = builder.build(name=f"{system.name}_free_run")

        sources = (
            {context.system_id: context}
            if isinstance(context, LeafContext)
            else dict(context.subcontexts)
        )
        wctx = wrapper.create_context()
        for sid, src in sources.items():
            wctx = wctx.with_subcontext(
                sid, dataclasses.replace(wctx[sid], state=src.state, parameters=src.parameters)
            )
        x, unravel = ravel_pytree(state_of(wctx))
        n = x.size
        if n == 0:
            raise ValueError(
                f"free_run: {system.name!r} has no state to estimate; simulate "
                f"it directly and score it with fit_percent."
            )
        if discrete and not all(
            jnp.issubdtype(jnp.result_type(leaf), jnp.floating)
            for leaf in jax.tree_util.tree_leaves(state_of(wctx))
        ):
            raise ValueError(
                f"free_run: {system.name!r} has a discrete state that is not "
                f"floating-point (a counter or a mode); its initial state "
                f"cannot be estimated by least squares."
            )
        x_dtype = x.dtype

        def predict(x_flat):
            ctx = with_state(wctx, unravel(jnp.asarray(x_flat, dtype=x_dtype)))
            res = simulate(wrapper, ctx, (t[0], t[-1]), options=options,
                           recorded_signals={"y": output_port})
            tt = np.asarray(res.time, dtype=float)
            yy = np.asarray(res.outputs["y"], dtype=float).reshape(tt.size, -1)
            if yy.shape[1] != y2.shape[1]:
                raise ValueError(
                    f"free_run: the model output has {yy.shape[1]} channel(s), "
                    f"y has {y2.shape[1]}."
                )
            idx = np.searchsorted(tt, t + tol, side="right") - 1
            if np.any(idx < 0) or np.any(np.abs(tt[np.maximum(idx, 0)] - t) > tol):
                raise RuntimeError(
                    f"free_run: the simulation did not record every sample time "
                    f"(buffer_length={options.buffer_length}); pass "
                    f"SimulatorOptions(buffer_length=...) larger."
                )
            return yy[idx]

        x = np.asarray(x, dtype=float)
        y_win = y2[window]
        warned = False
        for _ in range(int(max_iterations)):
            y0 = predict(x)[window]
            J = np.empty((y_win.size, n))
            for i in range(n):
                h = _FD_STEP * max(abs(x[i]), 1.0)
                xp = x.copy()
                xp[i] += h
                J[:, i] = (predict(xp)[window] - y0).ravel() / h
            dx, _, rank, _ = np.linalg.lstsq(J, (y_win - y0).ravel(), rcond=rcond)
            x = x + dx
            if rank < n and not warned:
                warned = True
                warnings.warn(
                    f"free_run: the first {init_window:g} time units of the record "
                    f"determine only {rank} of the {n} initial-state directions; "
                    f"the others keep their context values. Lengthen init_window.",
                    UserWarning,
                    stacklevel=2,
                )
            if np.linalg.norm(dx) <= x_tol * (1.0 + np.linalg.norm(x)):
                break
        else:
            warnings.warn(
                f"free_run: the initial-state estimate did not settle in "
                f"{max_iterations} Gauss–Newton iterations (last step norm "
                f"{np.linalg.norm(dx):.3g}).",
                UserWarning,
                stacklevel=2,
            )
        y_pred = predict(x)
        wctx_est = with_state(wctx, unravel(jnp.asarray(x, dtype=x_dtype)))
    finally:
        system.parent = old_parent
        if fixed:
            input_port.fix_value(fixed_value)

    estimated = context
    for sid, src in sources.items():
        if src.has_discrete_state if discrete else src.has_continuous_state:
            estimated = estimated.with_subcontext(
                sid, with_state(src, state_of(wctx_est[sid]))
            )
    prediction = y_pred[:, 0] if y_one_d else y_pred
    residuals = np.asarray(y, dtype=float) - prediction
    return FreeRunResult(
        time=t,
        prediction=prediction,
        residuals=residuals,
        fit=fit_percent(y, prediction),
        initial_state=np.asarray(ravel_pytree(state_of(estimated))[0], dtype=float),
        context=estimated,
        init_window=init_window,
    )


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Result of :func:`validation_report`: a model scored on held-out data.

    Per-channel fields are scalars for a 1-D record and arrays over the
    output channels for a 2-D one.

    Attributes:
        free_run: The :class:`FreeRunResult` on the record.
        fit: Fit percent of the free run (``free_run.fit``).
        whiteness: :func:`whiteness_test` of the free-run residuals.
        fit_target: The fit asked for, in percent, or ``None``.
        fit_met: ``fit >= fit_target``, or ``None`` with no target.
        white: ``whiteness.passed``: each channel tested at
            ``1 − confidence`` on its own.
        p_value: Each channel's Ljung–Box p-value (``whiteness.p_value``).
        family_wise_level: ``(1 − confidence) / p`` over ``p`` output
            channels (Bonferroni).
        family_wise_white: Every channel's ``p_value`` above
            ``family_wise_level``. With ``p`` channels each tested at
            ``1 − confidence``, a white residual fails some channel up to
            ``p`` times as often; this verdict keeps that chance at or below
            ``1 − confidence`` for the whole set.
        passed: Every channel white and, with a target, meeting it.
        tare: The :class:`Tare` removed from the record before scoring, or
            ``None``.
    """

    free_run: FreeRunResult
    fit: Any
    whiteness: WhitenessResult
    fit_target: float | None
    fit_met: Any
    white: Any
    p_value: Any
    family_wise_level: float
    family_wise_white: bool
    passed: bool
    tare: Tare | None = None


def validation_report(
    system,
    context,
    time,
    u,
    y,
    *,
    fit_target: float | None = None,
    max_lag: int = 25,
    confidence: float = 0.95,
    tare: tuple | None = None,
    **free_run_options,
) -> ValidationReport:
    """Score a model on a record it was not fitted to: fit and whiteness.

    Runs :func:`free_run` (the initial state estimated from the start of the
    record, continuous or, for a discrete-time model, discrete), then
    :func:`fit_percent` and :func:`whiteness_test` of its residuals. A model
    is validated when its residuals are white (nothing left that the input
    or the past explains) and, with ``fit_target``, its fit reaches it on
    every output channel. ``passed`` tests each channel at
    ``1 − confidence``; with several channels, ``family_wise_white`` is
    the verdict at that level for the set (Bonferroni).

    Args:
        system, context, time, u, y: As for :func:`free_run`.
        fit_target: Fit in percent each channel must reach; ``None`` to
            report the fit without judging it.
        max_lag, confidence: As for :func:`whiteness_test`.
        tare: A ``(start, end)`` window of the record where the plant is at
            rest: each output channel's mean over it is removed before the
            free run (:func:`tare`), and reported as ``report.tare``. Tare
            the record the model was fitted to the same way.
        **free_run_options: ``input_port``, ``output_port``,
            ``init_window``, ``options`` and ``max_iterations`` for
            :func:`free_run`.

    Returns:
        :class:`ValidationReport`.
    """
    tared = None
    if tare is not None:
        tared = _tare(time, y, tare)
        y = tared.y
    run = free_run(system, context, time, u, y, **free_run_options)
    white = whiteness_test(run.residuals, max_lag=max_lag, confidence=confidence)
    fit_met = None if fit_target is None else np.asarray(run.fit) >= float(fit_target)
    passed = bool(np.all(white.passed) and (fit_met is None or np.all(fit_met)))
    if fit_met is not None and np.ndim(run.fit) == 0:
        fit_met = bool(fit_met)
    level = (1.0 - white.confidence) / np.size(white.p_value)
    return ValidationReport(
        free_run=run,
        fit=run.fit,
        whiteness=white,
        fit_target=None if fit_target is None else float(fit_target),
        fit_met=fit_met,
        white=white.passed,
        p_value=white.p_value,
        family_wise_level=float(level),
        family_wise_white=bool(np.all(np.asarray(white.p_value) > level)),
        passed=passed,
        tare=tared,
    )


_tare = tare  # ``validation_report`` takes an argument of the same name
