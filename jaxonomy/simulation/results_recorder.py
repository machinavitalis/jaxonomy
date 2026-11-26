# SPDX-License-Identifier: MIT

"""Results recording, decoupled from the Simulator class.

Encapsulates the logic for initializing and updating simulation results data,
previously inlined in ``Simulator.initialize`` and ``Simulator.save_results``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backend import ResultsData
    from ..framework import ContextBase
    from ..framework.port import OutputPort
    from ..backend.typing import Array


class RecordingCutWarning(UserWarning):
    """A signal recorded in its own buffer (``per_signal_timestamps``) had
    more rows than the buffer holds: ``simulate`` names each one, the rows it
    kept and the time of the last, and the ``buffer_length`` that keeps all."""


def maybe_warn_recording_truncation(
    results_data,
    options_buffer_length: int | None,
    caller: str = "jaxonomy.simulate_batch",
) -> bool:
    """Warn once if the recording buffer overflowed during a run.

    Host-side, post-materialization check (the same idiom as the
    T-138 check in ``simulate``: it runs *after* the JIT'd kernel
    returns, so it never disturbs jit/vmap tracing).  Detection is
    exact: the JAX backend's ``record_stride`` ends > 1 iff at least
    one T-138 buffer compaction ran, i.e. the fixed ``buffer_length``
    ring filled and the trajectory was decimated to keep spanning
    [t0, tf] at reduced resolution.

    Callers that materialize results without going through
    ``simulate`` (the batch kernel and vmap paths) use this to close
    a silent-truncation gap reported by a downstream consumer.

    Args:
        results_data: A (possibly vmapped/batched) backend
            ``ResultsData``; backends without the T-138 decimation
            fields are silently skipped.
        options_buffer_length: The user-configured
            ``SimulatorOptions.buffer_length`` (None means auto-sized).
        caller: Prefix naming the API entry point in the message.

    Returns:
        True iff a ``UserWarning`` was emitted.
    """
    import warnings

    import numpy as np

    if results_data is None:
        return False
    inner = getattr(results_data, "_solution_data", results_data)
    stride = getattr(inner, "record_stride", None)
    if stride is None:
        return False
    try:
        stride_arr = np.asarray(stride)
        max_stride = int(stride_arr.max())
        total_steps = int(np.max(np.asarray(inner.step_count)))
        n_kept = int(np.max(np.asarray(inner.buffer_index)))
    except (TypeError, ValueError):
        # Traced / abstract values (still inside a transform) — skip.
        return False
    if max_stride <= 1:
        return False

    buf_str = (
        f"buffer_length={options_buffer_length}"
        if options_buffer_length is not None
        else "buffer_length=None (auto)"
    )
    run_str = ""
    if stride_arr.ndim > 0 and stride_arr.size > 1:
        n_overflowed = int((stride_arr > 1).sum())
        run_str = f" in {n_overflowed} of {stride_arr.size} runs"
    warnings.warn(
        f"{caller}: the recording buffer ({buf_str}) filled{run_str}; "
        f"the trajectory was recorded at reduced resolution "
        f"(~{n_kept} of {total_steps} samples kept, keeping every "
        f"{max_stride}th at worst, and each run's last). The recorded "
        f"time-series starts at t0 and ends at each run's last sample; "
        f"BatchSimulationResults.record_stride gives each row's stride. Set "
        f"SimulatorOptions(buffer_length="
        f"{max(total_steps + 1, 4000)}) or larger to capture every "
        f"sample, loosen rtol/atol, or reduce the number of recorded "
        f"signals.",
        UserWarning,
        stacklevel=3,
    )
    return True


_NS_PER_S = 1_000_000_000
# Rows are addressed by an int32 grid index.
_MAX_FIXED_ROWS = 2**31 - 1


def _edge_ticks(time):
    """``IntegerTime.edge_tolerance`` at ``time``, in ticks of the integer
    clock: how far before a located crossing a results instant still reads
    the state the crossing made.

    A crossing is located at the first tick its guard reads crossed. The
    instant the model means (a fault's end at ``t_on + duration``, a chart's
    ``t - t_mark >= 1.0``) can read a hair short of zero there from the
    rounding of the guard, which puts the crossing a tick or two past it; a
    row exactly on that instant then read the state before it. Timed sources
    read an edge as reached within the same tolerance (``Step``, ``Pulse``).
    """
    from ..backend import numpy_api as npa
    from ..framework.event import IntegerTime

    ticks = npa.round(IntegerTime.edge_tolerance(time) * IntegerTime.inv_time_scale)
    return npa.asarray(ticks, dtype=IntegerTime.dtype)


def _ravel(tree):
    """Concatenate a state pytree's leaves, as the solvers' ``ravel`` does."""
    from jax import tree_util

    from ..backend import numpy_api as npa

    return npa.concatenate([npa.ravel(x) for x in tree_util.tree_leaves(tree)])


def fixed_results_grid_spec(
    t_span: tuple[float, float], interval: float
) -> tuple[int, int, int]:
    """Return ``(t0_ns, interval_ns, n)`` for ``ResultsMode.fixed_interval``.

    The grid is ``t0_ns + k * interval_ns`` for ``k = 0..n``, with ``n`` the
    number of whole intervals that fit in ``t_span``.  ``t0`` and the interval
    must each be a whole number of nanoseconds, so every instant is one too.
    """
    import math

    if interval is None or isinstance(interval, bool):
        raise ValueError(
            "ResultsMode.fixed_interval needs "
            "ResultsOptions.fixed_results_interval (seconds, > 0)."
        )
    try:
        t0, tf, dt = float(t_span[0]), float(t_span[1]), float(interval)
    except TypeError as exc:  # a traced t_span or interval
        raise ValueError(
            "ResultsMode.fixed_interval needs a concrete t_span and "
            "fixed_results_interval: the number of output instants sets the "
            "shape of the results."
        ) from exc
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(
            f"fixed_results_interval must be a positive, finite number of "
            f"seconds; got {interval!r}."
        )

    def _whole_ns(value, what):
        x = value * _NS_PER_S
        ns = round(x)
        # Float rounding of the literal (a few ulps of ``x``) is not a
        # fractional nanosecond.
        if abs(x - ns) > max(1e-3, 8 * abs(x) * 2.0**-52):
            raise ValueError(
                f"ResultsMode.fixed_interval records on integer nanoseconds; "
                f"{what}={value!r} s is not a whole number of nanoseconds."
            )
        return int(ns)

    dt_ns = _whole_ns(dt, "fixed_results_interval")
    if dt_ns < 1:
        raise ValueError(
            f"fixed_results_interval must be at least 1 ns; got {interval!r}."
        )
    t0_ns = _whole_ns(t0, "t_span[0]")
    if not math.isfinite(tf) or tf < t0:
        raise ValueError(f"t_span must be finite and increasing; got {t_span!r}.")
    # Whole intervals that fit: compare in exact integers, allowing ``tf`` to
    # sit a hair below a grid instant from float rounding of its literal.
    n = max((int(math.floor(tf * _NS_PER_S + 1e-3)) - t0_ns) // dt_ns, 0)
    if n + 1 > _MAX_FIXED_ROWS:
        raise ValueError(
            f"fixed_results_interval={interval!r} over t_span={t_span!r} is "
            f"{n + 1} rows; at most {_MAX_FIXED_ROWS} are supported."
        )
    return t0_ns, dt_ns, int(n)


class FixedResultsGrid:
    """The output instants of ``ResultsMode.fixed_interval``.

    ``times[k]`` is the float nearest ``(t0_ns + k * interval_ns) / 1e9``
    (an exact integer divided once, so it is the same on every platform);
    ``int_times[k]`` is the same instant on the simulator's integer clock,
    which is what decides whether an instant coincides with a discrete update
    or a major-step boundary.
    """

    def __init__(self, t0_ns: int, dt_ns: int, n: int):
        import numpy as np

        from ..framework.event import IntegerTime

        self.n = int(n)
        ns = int(t0_ns) + np.arange(self.n + 1, dtype=np.int64) * int(dt_ns)
        self.times = ns / float(_NS_PER_S)

        # Integer clock ticks per nanosecond (1000 at the default picosecond
        # scale). Exact when the clock is at least as fine as a nanosecond;
        # a coarser clock (very long horizons) rounds to its nearest tick.
        ratio = 1.0 / (_NS_PER_S * IntegerTime.time_scale)
        r = round(ratio)
        if r >= 1 and abs(ratio - r) <= 1e-9 * r:
            int_times = ns * np.int64(r)
        else:
            int_times = np.rint(ns * ratio).astype(np.int64)
        self.int_times = int_times.astype(np.dtype(IntegerTime.dtype))


class ResultsRecorder:
    """Manages simulation results initialization and recording.

    Args:
        save_time_series: Whether results should be recorded at all.
        recorded_outputs: Dictionary of output ports to record.
        buffer_length: Size of the results buffer for JAX-traced recording.
        per_signal_buffers_classifications: T-013a-followup-mode-a-buffers
            opt-in.  When non-None, the underlying ``ResultsData`` is
            initialized with per-signal ``(times, values, count)`` buffers
            keyed by signal name; periodic signals only consume a slot on
            their cadence ticks.  When None (default), the legacy single-
            shared-time buffer is used and behaviour is byte-equivalent.
    """

    def __init__(
        self,
        save_time_series: bool,
        recorded_outputs: dict[str, "OutputPort"] | None,
        buffer_length: int | None,
        per_signal_buffers_classifications: dict[str, dict] | None = None,
        record_solver_states: bool = False,
        fixed_grid: FixedResultsGrid | None = None,
    ):
        self.save_time_series = save_time_series
        # ResultsMode.fixed_interval: when set, ``save`` is a no-op and rows
        # are written only by the ``save_fixed_*`` methods, one per grid
        # instant, into a buffer of exactly ``fixed_grid.n + 1`` rows.
        self.fixed_grid = fixed_grid
        self.recorded_outputs = recorded_outputs
        self.buffer_length = buffer_length
        self.per_signal_buffers_classifications = per_signal_buffers_classifications
        # T-012a-followup: snapshot the solver's per-step interpolant
        # data alongside ``(time, outputs)`` whenever the user opted in.
        # When ``False`` (default), ``save`` ignores any solver_state
        # passed in — byte-equivalent to the legacy hot path.
        self.record_solver_states = record_solver_states

    def _interpolant_template(self, context: "ContextBase") -> tuple[int, int] | None:
        """T-012a-followup: probe the solver's interp_coeff shape.

        Returns ``(n_coeff, n_y)`` for the JAX backend's Dopri5 path so
        the recorder can pre-allocate the per-step interpolant ring.
        Returns ``None`` for solvers that don't expose a polynomial
        interpolant (e.g. RK4 / BDF in the current implementation —
        their state lacks a fixed-shape ``interp_coeff`` attribute the
        ring can carry verbatim).  In that case the recorder falls back
        to the PCHIP marker so ``query()`` still gets a higher-order
        path.
        """
        try:
            import jax.numpy as _jnp
            xc = getattr(context, "continuous_state", None)
            if xc is None:
                return None
            # Flatten to discover n_y the same way Dopri5State.__post_init__
            # does (interp_coeff defaults to ``[y, y, y, y, y]``).
            import jax
            leaves = jax.tree_util.tree_leaves(xc)
            n_y = int(sum(int(_jnp.asarray(leaf).size) for leaf in leaves))
            if n_y == 0:
                return None
            return (5, n_y)
        except Exception:
            return None

    def initialize(self, context: "ContextBase") -> "ResultsData | None":
        """Create initial ResultsData from context, if recording is enabled.

        Args:
            context: The initial simulation context.

        Returns:
            Initialized ResultsData, or None if recording is disabled.
        """
        if not self.save_time_series:
            return None

        from ..backend import ResultsData

        if self.fixed_grid is not None:
            results_data = ResultsData.initialize(
                context, self.recorded_outputs, self.fixed_grid.n + 1
            )
            return ResultsData(
                results_data._solution_data.with_fixed_interval_state()
            )

        interp_template = None
        if self.record_solver_states:
            interp_template = self._interpolant_template(context)

        # T-013a-followup-mode-a-buffers: if classifications were
        # supplied, forward them to the JAX backend so it can allocate
        # per-signal buffers.  The numpy backend doesn't support this
        # kwarg yet — fall back to the legacy initializer there.
        if self.per_signal_buffers_classifications is not None:
            try:
                return ResultsData.initialize(
                    context,
                    self.recorded_outputs,
                    self.buffer_length,
                    per_signal_classifications=(
                        self.per_signal_buffers_classifications
                    ),
                    interpolant_template=interp_template,
                )
            except TypeError:
                # Backend doesn't accept the kwarg — silently fall back
                # to the legacy path (caller will get post-finalize
                # Mode A behaviour instead of in-JIT Mode A).
                pass
        if interp_template is not None:
            try:
                return ResultsData.initialize(
                    context,
                    self.recorded_outputs,
                    self.buffer_length,
                    interpolant_template=interp_template,
                )
            except TypeError:
                # Backend doesn't accept ``interpolant_template`` — fall
                # back to the legacy initializer (PCHIP path then).
                pass
        return ResultsData.initialize(
            context, self.recorded_outputs, self.buffer_length
        )

    def save(
        self,
        results_data: "ResultsData | None",
        context: "ContextBase",
        ode_solver_state: object = None,
    ) -> "ResultsData | None":
        """Record a sample if time series recording is enabled.

        Args:
            results_data: The current results buffer (may be None).
            context: The current simulation context.
            ode_solver_state: Optional ODE solver state.  Passed only
                when ``record_solver_states=True``; the recorder forwards
                it to ``ResultsData.update`` so the per-step interpolant
                ring is populated.  Ignored otherwise.

        Returns:
            Updated ResultsData, or the original if recording is disabled.
        """
        if not self.save_time_series or self.fixed_grid is not None:
            return results_data
        if self.record_solver_states and ode_solver_state is not None:
            try:
                return results_data.update(context, ode_solver_state=ode_solver_state)
            except TypeError:
                # Backend doesn't accept the kwarg — drop silently.
                pass
        return results_data.update(context)

    # ------------------------------------------------------------------
    # ResultsMode.fixed_interval
    #
    # The grid instants are written in time order through a pointer
    # (``fixed_index``, the next instant to write). Each call writes every
    # instant from the pointer that lies in the interval it covers, so the
    # intervals partition the run: a minor step covers ``[t_a, t_b)``, the
    # held state of a system without continuous state covers its major step,
    # and the final save covers the end time. An instant on a major-step
    # boundary therefore falls to the step that starts there, after its
    # discrete update or reset. Whether an instant is before a boundary is
    # decided on the integer clock (``fixed_bound`` is the current major
    # step's integer end), so float rounding cannot put it on the wrong side.
    # ------------------------------------------------------------------

    def _fixed_enabled(self, results_data) -> bool:
        return (
            self.save_time_series
            and self.fixed_grid is not None
            and results_data is not None
        )

    def begin_fixed_interval(self, results_data, int_tf):
        """Record the integer end of the major step about to be integrated."""
        if not self._fixed_enabled(results_data):
            return results_data
        from ..backend import ResultsData
        from ..framework.event import IntegerTime
        import dataclasses
        from ..backend import numpy_api as npa

        inner = results_data._solution_data
        bound = npa.asarray(int_tf, dtype=IntegerTime.dtype)
        return ResultsData(dataclasses.replace(inner, fixed_bound=bound))

    def _write_instants(self, results_data, include, sample):
        """Write grid instants from the pointer while ``include(t, int_t)``.

        ``sample(t)`` returns the context to evaluate the recorded signals in.
        """
        import dataclasses
        from .. import backend
        from ..backend import ResultsData
        from ..backend import numpy_api as npa

        grid = self.fixed_grid
        n = grid.n
        times = npa.asarray(grid.times)
        int_times = npa.asarray(grid.int_times)
        inner = results_data._solution_data

        def _cond(carry):
            k, _ = carry
            kc = npa.minimum(k, n)
            return (k <= n) & include(times[kc], int_times[kc], inner.fixed_bound)

        def _body(carry):
            k, rd = carry
            t = times[k]
            context = sample(t).refresh_port_cache()
            return k + 1, rd.write_at(k, context, t)

        k, inner = backend.while_loop(_cond, _body, (inner.fixed_index, inner))
        return ResultsData(dataclasses.replace(inner, fixed_index=k))

    def save_fixed_step(
        self,
        results_data,
        context_t0,
        step_state,
        t_end,
        tf,
        triggered,
    ):
        """Write the instants a minor step covers, from its continuous extension.

        Args:
            results_data: The results buffer.
            context_t0: The context at the start of the step; its discrete
                state is held for every instant in the step.
            step_state: The solver state after the step; its interpolant is
                valid on ``[context_t0.time, step_state.t]``.
            t_end: Where the step's trajectory stops being valid: the
                localized zero-crossing time if one triggered (the state after
                it is the reset state), else ``step_state.t``.
            tf: The float end of the major step.
            triggered: Whether a zero crossing ended the step.
        """
        if not self._fixed_enabled(results_data):
            return results_data
        from ..backend import numpy_api as npa
        from ..framework.event import IntegerTime

        dense = getattr(step_state, "eval_dense_output", None)
        if dense is None:
            dense = step_state.eval_interpolant
        t_a = context_t0.time
        t_b = step_state.t
        y_a = _ravel(context_t0.continuous_state)
        y_b = step_state.y
        # A triggered step covers the instants before the crossing on the
        # integer clock, less its edge tolerance (``_edge_ticks``), which is
        # where the next major step (the reset state) starts. The step that
        # reaches the end of the major step covers every instant before the
        # major step's integer end. Any other step covers the instants before
        # its own (float) end.
        triggered = npa.asarray(triggered)
        reached_end = (~triggered) & (t_b >= tf)
        int_zc = npa.where(
            triggered,
            IntegerTime.from_decimal(t_end) - _edge_ticks(t_end),
            npa.asarray(IntegerTime.max_int_time, dtype=IntegerTime.dtype),
        )

        def _include(t, int_t, bound):
            before_end = (int_t < bound) & (int_t < int_zc)
            return before_end & (triggered | reached_end | (t < t_end))

        def _sample(t):
            t = npa.asarray(t, dtype=npa.asarray(t_b).dtype)
            y = _ravel(dense(t))
            # The step's own endpoint states exactly, not the interpolant's
            # rounding of them.
            y = npa.where(t == t_b, y_b, npa.where(t == t_a, y_a, y))
            return context_t0.with_time(t).with_continuous_state(
                step_state.unravel(y)
            )

        return self._write_instants(results_data, _include, _sample)

    def save_fixed_held(self, results_data, context, int_tf):
        """Write the instants of a major step without continuous state.

        The state is held at its value at the step's start; the recorded
        signals are evaluated at each instant's own time. The instants are
        written up to the step's planned end before its zero crossings are
        checked, so a step a crossing cuts short has written the instants
        after the crossing with the state before it: each step therefore
        starts writing at its own start, the crossing where the step before
        it ended (less its edge tolerance, ``_edge_ticks``), and writes those
        instants again from the reset state.
        """
        if not self._fixed_enabled(results_data):
            return results_data
        import dataclasses

        from ..backend import ResultsData
        from ..backend import numpy_api as npa
        from ..framework.event import IntegerTime

        inner = results_data._solution_data
        int_t0 = IntegerTime.from_decimal(context.time) - _edge_ticks(context.time)
        first = npa.sum(npa.asarray(self.fixed_grid.int_times) < int_t0)
        first = npa.asarray(first, dtype=npa.asarray(inner.fixed_index).dtype)
        results_data = ResultsData(dataclasses.replace(
            inner, fixed_index=npa.minimum(inner.fixed_index, first)
        ))

        int_tf = npa.asarray(int_tf, dtype=IntegerTime.dtype)

        def _include(t, int_t, bound):
            return int_t < int_tf

        def _sample(t):
            return context.with_time(t)

        return self._write_instants(results_data, _include, _sample)

    def save_fixed_final(self, results_data, context, int_time):
        """Write the instants up to and including the end of the run."""
        if not self._fixed_enabled(results_data):
            return results_data
        from ..backend import numpy_api as npa
        from ..framework.event import IntegerTime

        int_time = npa.asarray(int_time, dtype=IntegerTime.dtype)
        time = context.time

        def _include(t, int_t, bound):
            return int_t <= int_time

        def _sample(t):
            return context.with_time(npa.asarray(t, dtype=npa.asarray(time).dtype))

        return self._write_instants(results_data, _include, _sample)

    @staticmethod
    def classify_signal_cadence(
        recorded_signals: dict[str, "OutputPort"] | None,
        once_per_tick: bool = False,
    ) -> dict[str, dict]:
        """T-013a Mode A: classify each recorded signal's natural cadence.

        Inspects the source ``OutputPort`` (and its owning block) to decide
        whether the signal is continuous (sampled every major step), periodic
        (sampled on a fixed period+offset schedule via a cache-update or
        state-update event), or unclassifiable ("default" — fall back to the
        Mode B value-diff dedup).

        The classification is purely structural: it reads the static
        port/event metadata once at simulator init / pre-finalize and never
        introspects runtime values.  An ``OutputPort`` carries a
        ``PeriodicEventData``-shaped ``event`` when it was declared with
        ``period=...`` (e.g. ``ZeroOrderHold``); ports without an event are
        assumed continuous if they read continuous state, default otherwise.

        Args:
            recorded_signals: Mapping of name → OutputPort (or None).
            once_per_tick: Mark the periodic signals to be recorded once
                per tick of their port (``"once_per_tick": True``), as
                ``per_signal_timestamps_mode="ticks"`` records them.

        Returns:
            Mapping of name → cadence info, where each value is one of:
              - ``{"kind": "continuous"}`` — sampled every major step.
              - ``{"kind": "periodic", "period": float, "offset": float}``
                — sampled on a schedule (with ``"once_per_tick": True``
                when ``once_per_tick``).
              - ``{"kind": "default"}`` — no usable cadence metadata; the
                schedule path will fall back to value-diff dedup.
        """
        classifications: dict[str, dict] = {}
        if not recorded_signals:
            return classifications
        for name, port in recorded_signals.items():
            cls = {"kind": "default"}
            try:
                event = getattr(port, "event", None)
                if event is not None:
                    event_data = getattr(event, "event_data", None)
                    period = getattr(event_data, "period", None)
                    offset = getattr(event_data, "offset", 0.0)
                    if period is not None:
                        try:
                            period_f = float(period)
                            offset_f = float(offset)
                            if period_f > 0:
                                cls = {
                                    "kind": "periodic",
                                    "period": period_f,
                                    "offset": offset_f,
                                }
                                if once_per_tick:
                                    cls["once_per_tick"] = True
                        except (TypeError, ValueError):
                            pass
                else:
                    # No event ⇒ either a continuous-state-output port or a
                    # plain feedthrough output.  We tag it as "continuous"
                    # only when the source block reports a non-trivial
                    # continuous state; everything else stays "default" so
                    # Mode B value-diff dedup still cleans constants up.
                    system = getattr(port, "system", None)
                    has_xc = False
                    if system is not None:
                        # ``_default_continuous_state`` is the LeafSystem's
                        # template for the CT state vector; non-None means
                        # the block integrates a CT state.
                        xc_template = getattr(
                            system, "_default_continuous_state", None,
                        )
                        if xc_template is not None:
                            try:
                                # Empty array → no CT state.
                                import numpy as _np
                                has_xc = _np.asarray(xc_template).size > 0
                            except Exception:
                                has_xc = True
                    if has_xc:
                        cls = {"kind": "continuous"}
            except Exception:
                # Defensive: any classification failure falls back to Mode B.
                cls = {"kind": "default"}
            classifications[name] = cls
        return classifications

    @staticmethod
    def compute_per_signal_schedule(
        time: "Array",
        outputs: dict[str, "Array"],
        classifications: dict[str, dict],
        atol: float = 1e-12,
    ) -> tuple[dict[str, "Array"], dict[str, "Array"]]:
        """T-013a Mode A: derive per-signal (times, values) using cadences.

        For each signal:
          - ``continuous`` → keep all samples (full ``time`` / full
            ``outputs[name]``).
          - ``periodic`` → keep only the indices where the recorded ``time``
            entry is an integer multiple of ``period`` (offset by
            ``offset``), within ``atol``.  Both the time vector and the
            output vector are subset, so the output array is genuinely
            shorter — that's the storage saving over Mode B.
          - ``default`` → fall back to ``compute_per_signal_times`` (value-
            diff dedup); the output vector stays at full length.  This
            matches Mode B exactly for unclassifiable signals.

        Returns ``(per_signal_times, per_signal_outputs)``.  The outputs
        dict is identical to the input for ``default``-kind signals (full
        length) and shorter for ``continuous`` (still full length —
        continuous keeps every sample) and ``periodic`` (subset to the
        schedule).
        """
        import numpy as _np

        t = _np.asarray(time)
        per_signal_times: dict[str, "Array"] = {}
        per_signal_outputs: dict[str, "Array"] = {}
        if t.ndim == 0 or t.shape[0] == 0:
            for name, arr in outputs.items():
                per_signal_times[name] = t
                per_signal_outputs[name] = _np.asarray(arr)
            return per_signal_times, per_signal_outputs

        # Pre-compute the value-diff fallback once — only used for
        # "default"-kind signals, but cheap to reuse the helper.
        diff_times = ResultsRecorder.compute_per_signal_times(
            time, outputs, atol=atol,
        )

        for name, arr in outputs.items():
            a = _np.asarray(arr)
            cls = classifications.get(name, {"kind": "default"})
            kind = cls.get("kind", "default")

            if a.shape[0] != t.shape[0]:
                # Pipeline invariant violation — keep originals.
                per_signal_times[name] = t
                per_signal_outputs[name] = a
                continue

            if kind == "continuous":
                per_signal_times[name] = t
                per_signal_outputs[name] = a
                continue

            if kind == "periodic":
                period = cls["period"]
                offset = cls.get("offset", 0.0)
                # Index where ``(t - offset)`` is an integer multiple of
                # ``period`` modulo ``atol``.  Use a tolerance scaled to
                # the period so float drift over long simulations is
                # absorbed.  ``atol`` here is a time tolerance, not a
                # value tolerance.
                shifted = t - offset
                k = _np.rint(shifted / period)
                residual = _np.abs(shifted - k * period)
                tick_tol = max(atol, 1e-9 * max(period, 1.0))
                mask = residual <= tick_tol
                # Always keep the first sample (t=0) so the array is
                # never empty even when offset > 0 and the first tick
                # hasn't fired yet — the recorded value at t=0 is the
                # initial port output.
                if mask.shape[0] > 0:
                    mask = mask.copy()
                    mask[0] = True
                per_signal_times[name] = t[mask]
                per_signal_outputs[name] = a[mask]
                continue

            # default: Mode B value-diff dedup for times; outputs stay
            # at full length so existing align() can reconstruct via
            # searchsorted.  Bit-equivalent to Mode B for this signal.
            per_signal_times[name] = diff_times.get(name, t)
            per_signal_outputs[name] = a

        return per_signal_times, per_signal_outputs

    @staticmethod
    def compute_per_signal_times(
        time: "Array",
        outputs: dict[str, "Array"],
        atol: float = 1e-12,
    ) -> dict[str, "Array"]:
        """T-013a Mode B: derive per-signal timestamp vectors by deduplication.

        The recording pipeline emits one sample per major step for every
        recorded signal — but a zero-order-hold or periodic-update output
        only *advances* on its own clock.  Mode B detects this by looking
        for indices where ``outputs[name]`` differs from its previous
        value (max-abs over leading dimensions for vector signals); the
        first sample is always retained.

        Operates on the post-``finalize`` numpy / jax arrays — i.e.
        outside any JAX trace.  No simulator-side coordination is
        required and the legacy global-vector path is untouched.

        Args:
            time: 1-D global time vector (shape ``(N,)``).
            outputs: Mapping of signal name → recorded array, with
                leading dimension ``N``.
            atol: Absolute tolerance for detecting a change between
                consecutive samples.  Defaults to ``1e-12`` — well below
                any realistic float64 round-off and above the noise floor
                of a typical simulation.

        Returns:
            ``per_signal_times`` mapping ``name -> 1-D time vector`` of
            indices where the signal's value advances.  A constant
            signal collapses to a length-1 vector ``[time[0]]``; a
            continuous signal is identical to ``time``.
        """
        import numpy as _np

        t = _np.asarray(time)
        per_signal_times: dict[str, "Array"] = {}
        if t.ndim == 0 or t.shape[0] == 0:
            # Degenerate: nothing recorded.  Hand back the global time
            # vector for every signal — keeps ``time_for`` well-defined.
            for name in outputs:
                per_signal_times[name] = t
            return per_signal_times

        for name, arr in outputs.items():
            a = _np.asarray(arr)
            if a.shape[0] != t.shape[0]:
                # Pipeline invariant violation; fall back to global time
                # rather than guess at a slicing convention.
                per_signal_times[name] = t
                continue
            if a.shape[0] == 1:
                per_signal_times[name] = t
                continue
            if a.ndim == 1:
                diffs = _np.abs(_np.diff(a))
                changed_tail = diffs > atol
            else:
                d = _np.diff(a, axis=0)
                # Reduce all non-leading axes — any element changing
                # marks the sample as new.
                changed_tail = _np.any(
                    _np.abs(d) > atol,
                    axis=tuple(range(1, d.ndim)),
                )
            mask = _np.concatenate(([True], changed_tail))
            per_signal_times[name] = t[mask]
        return per_signal_times
