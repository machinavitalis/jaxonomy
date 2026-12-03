# SPDX-License-Identifier: MIT

"""Batch (ensemble) simulation over parameter sweeps.

``simulate_batch`` runs many simulations that differ only by dynamic parameters.
Two execution paths are provided:

**Loop path (always safe)**:
  Runs N simulations sequentially in a Python loop using ``diagram.with_parameters``
  + ``simulate``. Handles ``CustomPythonBlock``, FMU, and any host-callback based
  block. Each iteration re-JIT-compiles the simulation (N compilations total).

**Kernel path (pure-JAX diagrams only)**:
  When the diagram contains no ``CustomPythonBlock`` or FMU blocks — that is, every
  block is JAX-traceable — a single ``Simulator`` is built once and its
  ``advance_to`` method is compiled into one JIT-cached kernel.  Parameter values
  are injected into a fresh context using a purely-functional patch (no
  ``ParameterCache`` mutations) and the same compiled XLA program is reused for all
  N batch elements.  This eliminates N−1 expensive recompilation calls, giving a
  significant speedup for large sweeps on CPU and GPU alike.

  An optional ``use_vmap=True`` flag additionally vectorises over the batch
  dimension with ``jax.vmap`` so that all N simulations run in a single
  XLA launch (true data-parallelism on GPU/TPU).

The path is selected automatically (kernel path when pure-JAX, loop path otherwise)
unless overridden with the ``_force_loop`` keyword argument.
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import time as _time
import warnings
import weakref
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..framework.diagram import Diagram
from ..framework.error import StaticParameterError, UnknownParameterError
from ..framework.port import OutputPort
from ._charts import settle_charts
from .errors import remap_simulation_errors
from .provenance import ProvenanceManifest, compute_provenance
from .results_recorder import maybe_warn_recording_truncation
from .seeding import (
    check_job_seed,
    describe_seeds,
    find_random_blocks,
    initial_random_states,
    member_seed,
    seed_member,
)
from .simulator import simulate, _apply_results_options, _check_options
from .types import ResultsOptions, SimulationResults, SimulatorOptions

__all__ = [
    "attach_provenance_to_batch",
    "BatchCostEstimate",
    "BatchMember",
    "BatchSimulationResults",
    "BatchStepMetrics",
    "estimate_batch_cost",
    "simulate_batch",
]

# The name of the batch axis of ``simulate_batch(use_vmap=True)``. Not
# ``"batch"``: a block that folds ``axis_index("batch")`` into its draws would
# make a member depend on where it sits in the vmap, which a plain ``simulate``
# cannot replay; ``simulate_batch`` seeds each member's initial state instead.
_MEMBER_AXIS = "simulate_batch_member"


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class BatchMember:
    """One member of a batch: what tells it apart, and how to run it alone.

    Attributes:
        index: Its row in the batch.
        parameters: Its swept values, keyed by dot path.
        seed: The job seed it ran with, or ``None``.
        manifest: Its row's :class:`ProvenanceManifest` when the batch
            recorded provenance, else ``None``.
        values: Whatever a study scored it with (``{name: value}``).
    """

    index: int
    parameters: dict[str, Any]
    seed: int | None
    manifest: ProvenanceManifest | None
    values: dict[str, Any] = dataclasses.field(default_factory=dict)
    _batch: Any = dataclasses.field(default=None, repr=False, compare=False)

    def replay(self) -> SimulationResults:
        """Run this member again, its row bit for bit; see
        :meth:`BatchSimulationResults.replay`."""
        if self._batch is None:
            raise ValueError("this member was not taken from a batch result")
        return self._batch.replay(self.index)


@dataclasses.dataclass
class BatchSimulationResults:
    """Results from :func:`simulate_batch`.

    Attributes:
        time: Time vector of shape ``(T,)`` taken from the first batch run.  Later runs
            are linearly interpolated onto this grid so all batch rows align.
        outputs: Mapping ``signal_name -> array`` with shape ``(N, T, ...)`` where
            ``N`` is batch size.
        used_vmap: ``True`` if the vectorised vmap path was used.
        provenance: Optional :class:`ProvenanceManifest` capturing library
            versions, options and the system fingerprint at batch-start
            (T-110-followup-attach-on-batch).  ``None`` unless
            ``SimulatorOptions.record_provenance=True``.  It describes the
            batch as a whole; ``manifests`` describes each row.
        parameters: The swept values of each row: ``{path: array}`` with the
            batch size as leading axis, keyed by each parameter's full dot
            path from the diagram (the spelling ``Diagram.with_parameters``
            takes). ``None`` only for a result built by hand.
        seeds: The job seed each row ran with (:func:`member_seed` of the
            batch's ``seed`` and the row index), or ``None`` when the batch
            had no job seed. ``simulate(diagram.with_parameters(row values),
            ..., seed=seeds[i])`` replays row ``i``.
        manifests: One :class:`ProvenanceManifest` per row when
            ``record_provenance=True``, else ``None``: the manifest that
            replaying that row with ``simulate`` records (same
            ``config_hash``), so a row can be told apart from the others
            and matched to its replay.
        record_stride: Each row's recording stride, an integer array of the
            batch size: 1 where every accepted step is a row, N > 1 where
            the row's recording buffer filled and was decimated (every Nth
            sample kept, and the run's last one after them, at its end
            time). ``None`` where a path does not record it.
    """

    time: Any
    outputs: dict[str, Any]
    used_vmap: bool = False
    provenance: ProvenanceManifest | None = None
    parameters: dict[str, Any] | None = None
    seeds: list[int] | None = None
    manifests: list[ProvenanceManifest] | None = None
    record_stride: Any = None
    # What ``simulate_batch`` ran, for :meth:`replay`.
    _run: dict | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def size(self) -> int:
        """The number of members."""
        return int(np.shape(next(iter(self.outputs.values())))[0])

    def member_parameters(self, idx: int) -> dict[str, Any]:
        """Row ``idx``'s swept values, keyed by dot path."""
        if self.parameters is None:
            raise ValueError("this batch result carries no parameters")
        return {path: values[idx] for path, values in self.parameters.items()}

    def member(self, idx: int, values: dict | None = None) -> BatchMember:
        """Member ``idx`` as a :class:`BatchMember` (parameters, seed,
        manifest), which replays alone with one call."""
        idx = int(idx)
        return BatchMember(
            index=idx,
            parameters=self.member_parameters(idx) if self.parameters is not None else {},
            seed=None if self.seeds is None else self.seeds[idx],
            manifest=None if self.manifests is None else self.manifests[idx],
            values=dict(values or {}),
            _batch=self,
        )

    def replay(self, idx: int) -> SimulationResults:
        """Run member ``idx`` again from the row's values and job seed, with
        the batch's options, recorded signals and results options. Its
        outputs equal row ``idx`` bit for bit.

        On the kernel and loop paths the member runs alone with ``simulate``.
        A vmap batch's vectorised kernel can round differently from a single
        run, so its member runs through that kernel again, at the batch's
        size and on its devices, every row a copy of the member: this
        compiles nothing while the batch's kernel is cached, but costs one
        batch run, and the result has no final ``context`` (the kernel
        returns none) and the row's manifest as its ``provenance``.

        Available on a result returned by :func:`simulate_batch`.
        """
        if self._run is None:
            raise ValueError(
                "replay needs the batch's diagram and options; it works on a "
                "result returned by simulate_batch"
            )
        idx = int(idx)
        if not 0 <= idx < self.size:
            raise IndexError(f"member {idx} is outside a batch of {self.size}")
        run = self._run
        if self.used_vmap:
            members = _Copies(run["diagram"], self.parameters, self.size, run["seed"], idx)
            again = _simulate_batch_kernel(
                run["diagram"], run["t_span"], run["kernel_options"],
                run["recorded_signals"], run["results_options"], True, members,
                devices=run["devices"],
            )
            return SimulationResults(
                None,
                time=again.time,
                outputs={k: v[0] for k, v in again.outputs.items()},
                provenance=None if self.manifests is None else self.manifests[idx],
                record_stride=None if again.record_stride is None else int(again.record_stride[0]),
            )
        diagram = run["diagram"]
        member = diagram.with_parameters(
            {path: jnp.asarray(v) for path, v in self.member_parameters(idx).items()}
        )
        ctx = member.create_context()
        seed = None if self.seeds is None else self.seeds[idx]
        if seed is None:
            blocks = find_random_blocks(member)
            ctx = seed_member(blocks, ctx, idx, None)
        results = simulate(
            member,
            ctx,
            run["t_span"],
            options=dataclasses.replace(run["options"], enable_autodiff=False),
            recorded_signals=_remap_recorded_signals(
                diagram, member, run["recorded_signals"]
            ),
            results_options=run["results_options"],
            seed=seed,
        )
        if seed is None and results.provenance is not None:
            # ``simulate`` cannot tell this member's index; its blocks with a
            # stream per member started from it.
            results = results._replace(
                provenance=dataclasses.replace(
                    results.provenance, random_seeds=describe_seeds(blocks, None, idx)
                ),
            )
        return results

    def step_metrics(
        self,
        signal: str,
        *,
        settling_band: float = 0.02,
        channel=None,
        **step_options,
    ) -> "BatchStepMetrics":
        """The step metrics of every member: the results grid of a sweep.

        Runs :func:`~jaxonomy.library.step_metrics` on each member's
        ``signal`` over the batch's time grid, with the same options for
        all (``step_time``, ``initial_value``, ``final_value``,
        ``reference``, ``rise_limits``; ``final_value`` and ``reference``
        may also be given per member, one value each). Each member keeps its
        link to its run: :meth:`BatchStepMetrics.member` returns it with its
        metrics, and it replays alone.

        Args:
            signal: A recorded signal of the batch.
            settling_band: Half-width of the settling band, a fraction of the
                step amplitude; stated on the result.
            channel: Index of one element when the signal is not a scalar.
            **step_options: The other options of ``step_metrics``.

        Returns:
            :class:`BatchStepMetrics`.
        """
        from ..library.linearization_workflow import StepMetrics, step_metrics

        y = np.asarray(self.outputs[signal], dtype=float)
        if channel is not None:
            y = y[(slice(None), slice(None)) + np.index_exp[channel]]
        if y.ndim != 2:
            raise ValueError(
                f"step_metrics: {signal!r} has shape {y.shape[2:]} per sample; "
                f"pick one element with channel=..."
            )
        per_member = {
            k: np.broadcast_to(np.asarray(step_options.pop(k), dtype=float), (y.shape[0],))
            for k in ("final_value", "reference")
            if k in step_options and step_options[k] is not None
        }
        metrics, problems = [], {}
        for i, row in enumerate(y):
            own = {k: float(v[i]) for k, v in per_member.items()}
            try:
                metrics.append(step_metrics(
                    self.time, row, settling_band=settling_band, **own, **step_options,
                ))
            except ValueError as exc:  # a member that failed or never stepped
                nan = float("nan")
                metrics.append(StepMetrics(nan, float("inf"), nan, nan, nan, nan, nan, nan, False))
                problems[i] = str(exc)
        return BatchStepMetrics(
            signal=signal, settling_band=float(settling_band), metrics=metrics,
            problems=problems, _batch=self,
        )

    def mean(self, signal: str) -> Any:
        """Mean trajectory across the batch (axis 0)."""
        return jnp.mean(self.outputs[signal], axis=0)

    def std(self, signal: str) -> Any:
        """Standard deviation across the batch (axis 0)."""
        return jnp.std(self.outputs[signal], axis=0)

    def percentile(self, signal: str, p: float) -> Any:
        """``p``-th percentile across the batch at each time index; ``p`` in ``[0, 100]``."""
        return jnp.percentile(self.outputs[signal], p, axis=0)

    def to_simulation_results(self, idx: int) -> SimulationResults:
        """Slice one batch index into a :class:`SimulationResults` (no final context)."""
        return SimulationResults(
            None,
            time=self.time,
            outputs={k: v[idx] for k, v in self.outputs.items()},
            parameters=None,
            provenance=None if self.manifests is None else self.manifests[idx],
            record_stride=None if self.record_stride is None else int(self.record_stride[idx]),
        )


@dataclasses.dataclass
class BatchStepMetrics:
    """Step metrics of every member of a batch; see
    :meth:`BatchSimulationResults.step_metrics`.

    Each :class:`~jaxonomy.library.StepMetrics` field reads as an array over
    the members (``grid.settling_time``, ``grid.overshoot``, ...), in the
    batch's row order, so a sweep's grid is ``grid.settling_time.reshape``
    to its axes.

    Attributes:
        signal: The signal measured.
        settling_band: The settling band's half-width, a fraction of the
            step amplitude.
        metrics: One ``StepMetrics`` per member.
        problems: ``{member: reason}`` for members with no step metrics (a
            non-finite trace, a zero-amplitude step); their fields are
            ``nan``, ``settling_time`` is ``inf`` and ``settled`` False.
    """

    signal: str
    settling_band: float
    metrics: list
    problems: dict = dataclasses.field(default_factory=dict)
    _batch: Any = dataclasses.field(default=None, repr=False, compare=False)

    def __getattr__(self, name):
        from ..library.linearization_workflow import StepMetrics

        if name in {f.name for f in dataclasses.fields(StepMetrics)}:
            return np.array([getattr(m, name) for m in self.metrics])
        raise AttributeError(name)

    def __len__(self) -> int:
        return len(self.metrics)

    def member(self, idx: int) -> BatchMember:
        """Member ``idx`` with its step metrics as ``values``: its swept
        values, seed and manifest, and it replays alone."""
        values = dict(dataclasses.asdict(self.metrics[int(idx)]), settling_band=self.settling_band)
        return self._batch.member(idx, values=values)


def attach_provenance_to_batch(
    results: BatchSimulationResults,
    system: Diagram | None,
    options: SimulatorOptions | None,
) -> BatchSimulationResults:
    """Attach a :class:`ProvenanceManifest` to ``results`` in place and return it.

    Standalone helper for the rare case where a user has a
    :class:`BatchSimulationResults` produced without
    ``record_provenance=True`` and now wants reproducibility metadata
    attached (for example, after-the-fact archival).  In the normal flow,
    :func:`simulate_batch` and :func:`simulate_distributed` already wire
    up the manifest when ``options.record_provenance=True``; this helper
    is just the explicit, opt-in escape hatch.

    Args:
        results: A :class:`BatchSimulationResults` to mutate.
        system: The diagram that was simulated (passed through to
            :func:`compute_provenance`).
        options: The :class:`SimulatorOptions` used for the batch run.

    Returns:
        The same ``results`` instance, with ``results.provenance``
        populated.
    """
    results.provenance = compute_provenance(
        system, options, include_git=getattr(options, "provenance_git", True)
    )
    return results


# ---------------------------------------------------------------------------
# Helpers shared by both paths
# ---------------------------------------------------------------------------

def _remap_recorded_signals(
    template_diagram: Diagram,
    updated_diagram: Diagram,
    recorded_signals: dict[str, OutputPort],
) -> dict[str, OutputPort]:
    """Map template output ports to the homologous ports on ``updated_diagram``."""
    out: dict[str, OutputPort] = {}
    for name, port in recorded_signals.items():
        if not isinstance(port, OutputPort):
            raise TypeError(
                f"recorded_signals[{name!r}] must be an OutputPort, got {type(port)}"
            )
        sys_t = port.system
        # Diagram-level output on the root diagram (identity, not name match)
        if sys_t is template_diagram:
            out[name] = updated_diagram.output_ports[port.index]
            continue
        path = sys_t.name_path_str
        sub = updated_diagram.find_system_with_path(path)
        if sub is None:
            raise ValueError(
                f"Could not remap recorded signal {name!r}: no subsystem {path!r} "
                f"under diagram {updated_diagram.name!r}"
            )
        out[name] = sub.output_ports[port.index]
    return out


def _interp_on_time(y: Any, t_from: Any, t_to: Any) -> Any:
    """Resample time series ``y`` defined on ``t_from`` onto grid ``t_to``."""
    y = jnp.asarray(y)
    t_from = jnp.asarray(t_from).reshape(-1)
    t_to = jnp.asarray(t_to).reshape(-1)
    if y.shape[0] != t_from.shape[0]:
        raise ValueError(
            f"interp_on_time: length mismatch y.shape[0]={y.shape[0]} vs len(t_from)={t_from.shape[0]}"
        )
    if y.ndim == 1:
        return jnp.interp(t_to, t_from, y)
    flat = y.reshape((t_from.shape[0], -1))

    def interp_col(fp):
        return jnp.interp(t_to, t_from, fp)

    out = jax.vmap(interp_col, in_axes=1, out_axes=1)(flat)
    return out.reshape((t_to.shape[0],) + y.shape[1:])


def _interp_on_time_np(y: Any, t_from: Any, t_to: Any) -> np.ndarray:
    """Numpy-host variant of :func:`_interp_on_time` (T-017c).

    The ``_scan_kernel_path`` and ``_simulate_batch_loop`` paths receive
    per-element outputs that have already been materialised to numpy by
    ``JaxResultsData._trim``.  Calling the JAX variant on those numpy arrays
    re-jits ``jnp.interp`` for every distinct shape combination
    (``len(t_from)`` varies because adaptive ODE solvers terminate on
    different step counts).  At N=100 that re-compile dominates wall clock
    (~10 ms each × ~25 distinct shapes ≈ 250 ms; combined with the
    surrounding host→device copies the loop spends ~1 s on resampling
    alone).  ``numpy.interp`` runs on already-host arrays in ~µs and has
    no compile cost, so this helper completely removes that hotspot.
    Output is bit-equivalent to the JAX path (same linear-interp formula,
    float64 throughout).
    """
    y = np.asarray(y)
    t_from = np.asarray(t_from).reshape(-1)
    t_to = np.asarray(t_to).reshape(-1)
    if y.shape[0] != t_from.shape[0]:
        raise ValueError(
            f"interp_on_time_np: length mismatch y.shape[0]={y.shape[0]} "
            f"vs len(t_from)={t_from.shape[0]}"
        )
    if y.ndim == 1:
        return np.interp(t_to, t_from, y)
    flat = y.reshape((t_from.shape[0], -1))
    # numpy.interp is 1-D only; vectorise over the trailing flattened axis.
    out = np.empty((t_to.shape[0], flat.shape[1]), dtype=y.dtype)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t_to, t_from, flat[:, j])
    return out.reshape((t_to.shape[0],) + y.shape[1:])


def _batched_searchsorted(t_rows: np.ndarray, tq: np.ndarray) -> np.ndarray:
    """Row-wise ``np.searchsorted(t_rows[i], tq, side="right")``, vectorised.

    T-019-followup: numpy has no batched searchsorted, but each row of the
    recorded time buffer is sorted ascending with an ``inf`` tail (unused
    slots), so a manual binary search vectorised over ``(N, M)`` replaces
    the per-row Python loop. ``O(N·M·log T)`` fully in C.

    Args:
        t_rows: ``(N, T)`` per-row sorted times (``inf``-padded tails).
        tq: ``(M,)`` query grid.

    Returns:
        ``(N, M)`` int64 insertion indices (``side="right"`` convention).
    """
    n, t_len = t_rows.shape
    m = tq.shape[0]
    lo = np.zeros((n, m), dtype=np.int64)
    hi = np.full((n, m), t_len, dtype=np.int64)
    rows = np.arange(n)[:, None]
    for _ in range(int(np.ceil(np.log2(max(t_len, 2)))) + 1):
        mid = (lo + hi) >> 1
        go_right = t_rows[rows, mid] <= tq[None, :]
        lo = np.where(go_right, mid + 1, lo)
        hi = np.where(go_right, hi, mid)
    return lo


def _batched_interp_rows(
    t_rows: np.ndarray,
    y_rows: np.ndarray,
    counts: np.ndarray,
    tq: np.ndarray,
) -> np.ndarray:
    """Linearly resample every batch row onto ``tq`` in one vectorised pass.

    Equivalent to ``np.stack([np.interp(tq, t_rows[i, :counts[i]],
    y_rows[i, :counts[i]]) for i in range(N)])`` (with trailing signal
    dims handled by broadcasting), including the endpoint-clamp
    extrapolation semantics of :func:`np.interp`.

    Args:
        t_rows: ``(N, T)`` per-row times, sorted, ``inf``-padded.
        y_rows: ``(N, T, *sig)`` recorded values.
        counts: ``(N,)`` number of valid samples per row (each ``>= 2``).
        tq: ``(M,)`` reference grid.

    Returns:
        ``(N, M, *sig)`` resampled values.
    """
    n = t_rows.shape[0]
    rows = np.arange(n)[:, None]
    # Bracket [j0, j1] fully inside each row's valid region.
    j1 = np.clip(_batched_searchsorted(t_rows, tq), 1, counts[:, None] - 1)
    j0 = j1 - 1
    x0 = t_rows[rows, j0]
    x1 = t_rows[rows, j1]
    denom = x1 - x0
    denom = np.where(denom == 0.0, 1.0, denom)
    # Clamp to [0, 1]: queries left of the first sample take it verbatim,
    # queries right of the last valid sample take that one (np.interp
    # endpoint semantics).
    w = np.clip((tq[None, :] - x0) / denom, 0.0, 1.0)
    y0 = y_rows[rows, j0]
    y1 = y_rows[rows, j1]
    w = w.reshape(w.shape + (1,) * (y_rows.ndim - 2))
    return y0 + w * (y1 - y0)


def _infer_batch_size(param_batches: dict[str, Any]) -> int:
    if not param_batches:
        raise ValueError("param_batches must be non-empty")
    sizes = []
    for k, v in param_batches.items():
        a = jnp.asarray(v)
        if a.ndim < 1:
            raise ValueError(
                f"param_batches[{k!r}] must be at least 1-D with leading batch size, "
                f"got shape {a.shape}"
            )
        sizes.append(int(a.shape[0]))
    n0 = sizes[0]
    for k, s in zip(param_batches.keys(), sizes):
        if s != n0:
            raise ValueError(
                "param_batches must share the same leading batch size; "
                f"got {n0} vs {s} for key {k!r}"
            )
    return n0


# ---------------------------------------------------------------------------
# Pure-JAX detection
# ---------------------------------------------------------------------------

def _is_vmap_safe(diagram: Diagram) -> bool:
    """Return ``True`` iff the diagram tree contains no non-JAX-traceable blocks.

    Specifically, returns ``False`` if any block is a :class:`CustomPythonBlock`
    (uses ``io_callback``) or an FMU block (also uses host callbacks).  All other
    standard library blocks are JAX-traceable and therefore safe for the kernel /
    vmap path.
    """
    from ..framework.validation import _is_custom_python_block, _is_fmu_block

    def _walk(system) -> bool:
        if _is_custom_python_block(system) or _is_fmu_block(system):
            return False
        if hasattr(system, "nodes"):
            return all(_walk(sub) for sub in system.nodes)
        return True

    return _walk(diagram)


# ---------------------------------------------------------------------------
# Pure-functional context parameter injection (no ParameterCache side effects)
# ---------------------------------------------------------------------------

def _own_name(block, name: str) -> str:
    """The block's own name for the parameter its model document names
    ``name`` (a ``PID``'s ``Kp`` is its ``kp``); ``name`` otherwise."""
    from ..dashboard.serialization.to_model_json import _PARAM_NAME_MAP

    for own, written in _PARAM_NAME_MAP.get(type(block).__name__, {}).items():
        if written == name and not _declares(block, name):
            return own
    return name


def resolve_parameter_path(system, path: str):
    """The ``(owner, name)`` of the parameter that ``path`` names below ``system``.

    ``path`` is the parameter's dot path from ``system``, as
    :meth:`Diagram.with_parameters` and :meth:`Diagram.list_parameters` spell
    it: ``"inner.g.gain"`` for parameter ``gain`` of block ``g`` inside the
    sub-diagram ``inner``.  For compatibility, ``"g.gain"`` is also accepted
    for a leaf block ``g`` at any depth when exactly one leaf has that name.
    A parameter may be named as the model's document names it, where that
    differs from the block's own name (a ``PID``'s ``Kp`` for its ``kp``, a
    ``TransferFunction``'s ``denominator_coefficients`` for its ``den``); the
    name returned is the block's own.

    Raises:
        UnknownParameterError: (a ``KeyError``) no parameter has that name (the
            message lists the closest names), or the leaf-only spelling matches
            more than one block.
    """
    parts = path.split(".")
    owner = system
    for part in parts[:-1]:
        if not isinstance(owner, Diagram):
            owner = None
            break
        owner = next((n for n in owner.nodes if n.name == part), None)
        if owner is None:
            break
    name = parts[-1]
    if owner is not None and _declares(owner, _own_name(owner, name)):
        return owner, _own_name(owner, name)

    if len(parts) == 2 and isinstance(system, Diagram):
        matches = [
            leaf for leaf in _leaves(system)
            if leaf.name == parts[0] and _declares(leaf, _own_name(leaf, name))
        ]
        if len(matches) == 1:
            return matches[0], _own_name(matches[0], name)
        if len(matches) > 1:
            spelled = sorted(_path_below(system, leaf) + "." + name for leaf in matches)
            raise UnknownParameterError(
                f"Parameter {path!r} is ambiguous in {system.name!r}: it names "
                f"{', '.join(map(repr, spelled))}. Use the full path."
            )

    known = list(system.list_parameters()) if isinstance(system, Diagram) else sorted(
        {*system.dynamic_parameters, *system.static_parameters}
    )
    close = difflib.get_close_matches(path, known, n=3, cutoff=0.5)
    hint = f" Closest: {', '.join(map(repr, close))}." if close else ""
    if owner is not None and owner is not system:
        # The block exists: name every parameter it takes.
        names = [*owner.dynamic_parameters, *owner.static_parameters]
        hint = (
            f" {'.'.join(parts[:-1])!r} takes: {', '.join(map(repr, names))}"
            " (names are case-sensitive)." + hint
        )
    raise UnknownParameterError(f"No parameter {path!r} in {system.name!r}.{hint}")


def _leaves(system):
    for node in system.nodes:
        if isinstance(node, Diagram):
            yield from _leaves(node)
        else:
            yield node


def _declares(system, name) -> bool:
    return name in system.dynamic_parameters or name in system.static_parameters


def _path_below(root, system) -> str:
    names = []
    while system is not None and system is not root:
        names.append(system.name)
        system = system.parent
    return ".".join(reversed(names))


def _canonical_parameter_names(diagram, param_batches: dict[str, Any]) -> dict[str, Any]:
    """``param_batches`` keyed by each parameter's full dot path from ``diagram``."""
    canonical = {}
    for path, value in param_batches.items():
        owner, name = resolve_parameter_path(diagram, path)
        if name not in owner.dynamic_parameters:
            raise StaticParameterError(
                f"Parameter {path!r} is static; static parameters cannot be "
                "replaced at runtime without recompilation."
            )
        below = _path_below(diagram, owner)
        canonical[f"{below}.{name}" if below else name] = value
    return canonical


def _pure_patch_context(
    ctx, updates: dict[str, Any], reseed: bool = False, keep=()
):
    """Inject parameter values into a context tree without ``ParameterCache`` mutations.

    The context is a JAX pytree; this function performs only structural
    (Python-level) replacements that leave the pytree shape intact.  As a
    result, a ``jax.jit``-compiled function that previously accepted ``ctx``
    will accept the patched context without recompilation, because the
    abstract pytree structure (shapes, dtypes, tree def) is identical.

    Each key is resolved by :func:`resolve_parameter_path` against the
    context's system.  A parameter computed from a replaced one (a block gain
    given as an expression of a diagram parameter) is recomputed with it.

    Args:
        ctx: Root :class:`DiagramContext` or :class:`LeafContext`.
        updates: Dot-path → value mapping, e.g. ``{"gain.gain": 2.0}``.
        reseed: Also give each block that owns a replaced parameter the
            default state its new parameters give (an ``Integrator``'s
            ``initial_state``), as a ``with_parameters`` copy's fresh context
            has it. For a context that starts from the defaults (a batch's
            members); a state set by hand on such a block is replaced.
        keep: System ids whose state ``reseed`` leaves as it is (the random
            blocks a member's seed already started).

    Returns:
        New context with updated parameter values.

    Raises:
        UnknownParameterError: an unknown or ambiguous name (a ``KeyError``).
        StaticParameterError: a static parameter, which the compiled program
            bakes in.
    """
    from ..framework.context import _coerce_param_for_jit_cache
    from ..framework.parameter import ParameterCache

    if not updates:
        return ctx

    system = ctx.owning_system
    overrides = {}
    for path, val in updates.items():
        owner, name = resolve_parameter_path(system, path)
        if name not in owner.dynamic_parameters:
            raise StaticParameterError(
                f"Parameter {path!r} is static; static parameters cannot be "
                "replaced at runtime without recompilation."
            )
        param = owner.dynamic_parameters[name]
        if owner is system:
            current = ctx.parameters.get(name)
        elif owner.system_id in getattr(ctx, "subcontexts", {}):
            current = ctx[owner.system_id].parameters.get(name)
        else:
            current = param.get()
        overrides[param] = _coerce_param_for_jit_cache(current, val)

    with ParameterCache.overrides(overrides) as affected:
        patched = ctx._with_affected_parameters(affected)
    if reseed:
        patched = _reseeded(patched, affected, frozenset(keep))
    return patched


def _reseeded(ctx, affected, keep=frozenset()):
    """``ctx`` with each leaf that owns a parameter in ``affected`` started
    from the default state its context's parameters give, each state array in
    the dtype and shape it had (so a compiled kernel takes it unchanged)."""

    def _like(new, old):
        return jax.tree_util.tree_map(
            lambda n, o: jnp.reshape(jnp.asarray(n, dtype=jnp.result_type(o)), jnp.shape(o)),
            new, old,
        )

    def _leaf(sub):
        if sub.owning_system.system_id in keep:
            return sub
        declared = sub.owning_system.dynamic_parameters.values()
        if not any(p in affected for p in declared):
            return sub
        fresh = sub.with_new_state().state
        state = sub.state
        try:
            state = dataclasses.replace(
                state,
                continuous_state=_like(fresh.continuous_state, state.continuous_state),
                discrete_state=_like(fresh.discrete_state, state.discrete_state),
                mode=_like(fresh.mode, state.mode),
            )
        except (TypeError, ValueError):
            # A state whose structure its parameters change cannot be swept
            # under one kernel; keep it, as before.
            return sub
        return dataclasses.replace(sub, state=state)

    subcontexts = getattr(ctx, "subcontexts", None)
    if subcontexts is None:
        return _leaf(ctx)
    return dataclasses.replace(
        ctx,
        subcontexts=type(subcontexts)((k, _leaf(v)) for k, v in subcontexts.items()),
    )


# ---------------------------------------------------------------------------
# Kernel reuse across calls
# ---------------------------------------------------------------------------

def _cached_batch_kernel(kind: str, diagram, opts, t_span, build):
    """The jitted batch kernel ``build()`` makes, reused across calls.

    Kept in ``simulate``'s kernel cache (so ``clear_simulate_cache`` releases
    it and ``simulate_cache_info`` counts it), under the same key discipline:
    the diagram, every resolved option, the recorded ports, the integer-time
    scale, the x64 flag and the static-parameter epoch, plus the horizon,
    which the batch kernels close over. ``build`` returns ``(sim, run)``.
    """
    from . import simulator as _sim

    key = None
    if opts.reuse_compiled_kernel:
        key = _sim._simulate_cache_key(diagram, opts, t_span, None)
    if key is not None:
        key = ("simulate_batch", kind, float(t_span[0]), float(t_span[1]), *key)
        entry = _sim._SIMULATE_CACHE.get(key)
        if entry is not None and entry.system_ref() is diagram:
            if key in _sim._SIMULATE_CACHE:
                _sim._SIMULATE_CACHE.move_to_end(key)
            _sim._SIMULATE_CACHE_STATS["hits"] += 1
            return entry.run
    sim, run = build()
    if key is None:
        _sim._SIMULATE_CACHE_STATS["uncacheable"] += 1
        return run
    _sim._SIMULATE_CACHE[key] = _sim._CachedKernel(
        sim=sim, run=run, options=opts, system_ref=weakref.ref(diagram)
    )
    _sim._SIMULATE_CACHE.move_to_end(key)
    while len(_sim._SIMULATE_CACHE) > _sim._SIMULATE_CACHE_MAXSIZE:
        _sim._SIMULATE_CACHE.popitem(last=False)
    _sim._SIMULATE_CACHE_STATS["misses"] += 1
    return run


# ---------------------------------------------------------------------------
# Members: parameter values, seeds, solver choice, manifests
# ---------------------------------------------------------------------------

class _Members:
    """What tells the members of one batch apart, and how to start one."""

    def __init__(self, diagram, param_batches, n, seed):
        self.diagram = diagram
        self.param_batches = {p: jnp.asarray(v) for p, v in param_batches.items()}
        self.n = n
        self.seed = seed

    # Made on first use: the loop path copies the diagram first, and a block
    # that cannot be copied once initialized (a loaded FMU) must not be
    # initialized by the batch before that.
    @functools.cached_property
    def base_ctx(self):
        return self.diagram.create_context()

    @functools.cached_property
    def blocks(self):
        # After a context: blocks decide in ``initialize`` whether they draw
        # entropy and whether they want a stream per member.
        self.base_ctx
        return find_random_blocks(self.diagram)

    @functools.cached_property
    def seeded_ids(self):
        if self.seed is not None:
            moved = [b for b in self.blocks if b.takes_job_seed]
        else:
            moved = [b for b in self.blocks if b.per_member]
        return [b.system.system_id for b in moved]

    def updates(self, i):
        return {path: jnp.asarray(arr[i]) for path, arr in self.param_batches.items()}

    def seeds(self):
        if self.seed is None:
            return None
        return [member_seed(self.seed, i) for i in range(self.n)]

    def start(self, context, i):
        """``context`` as member ``i`` starts it (only its random blocks move)."""
        if not self.seeded_ids:
            return context
        return seed_member(self.blocks, context, i, self.seed)

    def context(self, i):
        """Member ``i``'s initial context: its parameter values, then its seed."""
        return self.start(
            _pure_patch_context(self.base_ctx, self.updates(i), reseed=True), i
        )

    def stacked_random_leaves(self):
        """``{system_id: leaf context}`` of the seeded blocks, stacked over
        members, or ``{}`` when no member differs from another by its seed."""
        if not self.seeded_ids:
            return {}
        rows = [
            [ctx[sid] for sid in self.seeded_ids]
            for ctx in (self.context(i) for i in range(self.n))
        ]
        return {
            sid: jax.tree_util.tree_map(
                lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]),
                *[row[k] for row in rows],
            )
            for k, sid in enumerate(self.seeded_ids)
        }

    def resolve_solver(self, options, t_span):
        """``options`` with ``ode_solver_method="auto"`` resolved as
        ``simulate`` resolves it, from member 0, and the reason (or ``None``).

        ``simulate`` keeps one decision per model lineage, so a member
        replayed alone on a ``with_parameters`` copy runs the same method.
        """
        if not (
            options.ode_solver_method in ("auto", "default")
            and options.math_backend == "jax"
            and options.enable_tracing
            and not options.record_solver_states
        ):
            return options, None
        from .stiffness import resolve_auto_method

        method, reason = resolve_auto_method(
            self.diagram, self.context(0), t_span, options.rtol, options.atol
        )
        options = dataclasses.replace(options, ode_solver_method=method)
        return options, {"method": method, **reason}

    def manifests(self, options, solver_choice):
        """The manifest ``simulate`` records for each member replayed alone."""
        from ..framework.parameter import ParameterCache
        from .provenance import _block_hashes, _compute_config_hash, _system_fingerprint

        shared = compute_provenance(
            self.diagram, options, solver_choice=solver_choice,
            include_git=getattr(options, "provenance_git", True),
        )
        seeds = self.seeds() or [None] * self.n
        states = None if self.seeded_ids else initial_random_states(
            self.diagram, self.base_ctx
        )
        owners = {}
        for path in self.param_batches:
            owner, name = resolve_parameter_path(self.diagram, path)
            owners[path] = owner.dynamic_parameters[name]
        rows = []
        for i in range(self.n):
            overrides = {
                param: self.param_batches[path][i] for path, param in owners.items()
            }
            with ParameterCache.overrides(overrides):
                system = _system_fingerprint(self.diagram)
                blocks = _block_hashes(self.diagram, shared.fingerprint_algorithm)
            random_states = (
                states if states is not None
                else initial_random_states(self.diagram, self.context(i))
            )
            config_hash = _compute_config_hash(
                options=shared.options,
                system=system,
                jaxonomy_version=shared.jaxonomy_version,
                jax_version=shared.jax_version,
                seed=seeds[i],
                random_states=random_states,
            )
            rows.append(
                dataclasses.replace(
                    shared,
                    system=system,
                    blocks=blocks,
                    config_hash=config_hash,
                    seed=seeds[i],
                    random_states=dict(random_states),
                    random_seeds=describe_seeds(
                        self.blocks, seeds[i], None if self.seed is not None else i
                    ),
                )
            )
        return rows


class _Copies(_Members):
    """``n`` copies of member ``index`` of a batch: that member at the
    batch's size, for a replay through its vectorised kernel."""

    def __init__(self, diagram, param_batches, n, seed, index):
        rows = {p: np.broadcast_to(v[index], np.shape(v)) for p, v in param_batches.items()}
        super().__init__(diagram, rows, n, seed)
        self.index = index

    def start(self, context, i):
        return super().start(context, self.index)


# ---------------------------------------------------------------------------
# Kernel path (single JIT compilation, optional vmap)
# ---------------------------------------------------------------------------

def _build_kernel(diagram: Diagram, opts: SimulatorOptions, t_span, recorded_signals):
    """Build a JIT-compiled simulation kernel for a pure-JAX diagram.

    Returns a callable ``kernel(context) -> (time, outputs_dict)`` where:

    * The ``Simulator`` and ``ODESolver`` are built **once**.
    * The kernel is compiled once by ``jax.jit``.
    * Calling it with different contexts that have the same pytree structure
      (same shapes/dtypes, only different array values) reuses the compiled
      XLA program — O(1) compilation regardless of batch size.

    ``recorded_signals`` must refer to ports on ``diagram`` (not a copy).
    """
    from ..backend import ODESolver, set_backend
    from .results_recorder import ResultsRecorder
    from .simulator import Simulator

    set_backend("jax")

    ode_solver = ODESolver(diagram, options=opts.ode_options)
    sim = Simulator(diagram, ode_solver=ode_solver, options=opts)

    recorder = ResultsRecorder(recorded_signals, opts)
    t0, tf = float(t_span[0]), float(t_span[1])

    @jax.jit
    def _kernel(context):
        initial_context = context.with_time(t0)
        # Re-initialize results_data inside the JIT so buffer shapes are correct
        results_data = recorder.initialize(initial_context)
        # Manually set the results_data on the initial SimulatorState
        sim_state = sim.initialize(initial_context)
        sim_state = dataclasses.replace(sim_state, results_data=results_data)
        sim_state = sim.advance_to(tf, sim_state.context)
        return sim_state.results_data

    def run(context):
        results_data = _kernel(context)
        time, outputs = results_data.finalize()
        return time, outputs

    return run


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

@remap_simulation_errors
def simulate_batch(
    diagram: Diagram,
    t_span: tuple[float, float],
    param_batches: dict[str, Any],
    options: SimulatorOptions | None = None,
    recorded_signals: dict[str, OutputPort] | None = None,
    results_options: ResultsOptions | None = None,
    use_vmap: bool = False,
    _force_loop: bool = False,
    lazy: bool = False,
    seed: int | None = None,
    devices=None,
) -> BatchSimulationResults:
    """Run ``N`` simulations differing only by parameters given in ``param_batches``.

    **On every core.** ``devices=k`` (with ``use_vmap=True``) splits the
    members into ``k`` shards of the vectorised batch, one per JAX device,
    run side by side. On a CPU, JAX has one device unless asked for more
    before it starts::

        import jax
        jax.config.update("jax_num_cpu_devices", 8)   # first, before any JAX call
        results = simulate_batch(..., use_vmap=True, devices=8)

    (or the environment variable ``JAX_NUM_CPU_DEVICES=8``, read when JAX
    starts). A member's row is the same on any number of devices, and still
    replays from its seed; :func:`estimate_batch_cost` with the same
    ``devices`` prices the run before it starts.

    **Reproducing a member.** With ``seed=N`` (a job seed, as for
    :func:`simulate`), member ``i`` runs with the job seed
    ``member_seed(N, i)`` (``N`` itself for member 0), recorded in
    ``results.seeds``; its swept values are in ``results.parameters``. So::

        row = {k: v[i] for k, v in results.parameters.items()}
        simulate(diagram.with_parameters(row), ..., seed=results.seeds[i])

    gives row ``i`` bit for bit (same options, recorded signals and results
    options), except on the vmap path where a block multiplies matrices (an
    ``LTISystem``): XLA takes the batch's matrix-vector products as one
    matrix-matrix product, which can round differently in the last digits;
    ``results.replay(i)`` gives row ``i`` bit for bit on every path. The
    solver ``"auto"`` resolves to is picked once, from member
    0, as ``simulate`` picks it. A random block built with
    ``fold_in_batch_index=True`` draws a stream of its own in each member:
    from the job seed when there is one, otherwise from
    ``member_seed(<its seed>, i)``, so member 0 is the model run alone. The
    rows are the same on every execution path. See
    :mod:`jaxonomy.simulation.seeding`.

    **Kernel reuse.** The compiled kernel is kept in ``simulate``'s kernel
    cache, so a second call on the same diagram with the same options,
    recorded signals and horizon compiles nothing (on the vmap path, for
    the same batch size).

    **Execution paths**:

    * **Kernel path** (default for pure-JAX diagrams): builds the simulator once,
      compiles a single JIT kernel, and injects each batch element's parameters
      directly into a context pytree (no ``ParameterCache`` mutations).  This
      eliminates N−1 recompilations and is substantially faster for moderate to
      large N.

    * **vmap path** (opt-in, ``use_vmap=True``, pure-JAX only): further vectorises
      over the batch dimension with ``jax.vmap`` so all N simulations run as a
      single XLA call.  Requires that all parameter values have compatible shapes
      and that the simulation fits in device memory N-fold.

      **CPU note (updated by T-019-followup, 2026-07-10).** The
      post-vmap finalize is now fully vectorised (batched trim +
      batched binary-search linear resampling instead of a per-row
      host loop), which removed the old CPU penalty: on the CPU
      damped-oscillator sweep at ``N=1000`` the vmap path improved
      from ~1.28 s to ~0.41 s against ~0.33 s for the kernel path
      (naive loop ~130 s, FastRestart ~0.30 s). CPU kernel-path wins
      are now marginal; on GPU / TPU vmap wins decisively. The old
      CPU+small-batch ``UserWarning`` was removed along with the
      penalty it warned about.

    * **Loop path** (forced when ``CustomPythonBlock`` or FMU blocks are present,
      or when ``_force_loop=True``): the safe fallback — N independent calls to
      ``simulate`` + ``with_parameters``.

    Args:
        diagram: Template diagram (unchanged).
        t_span: ``(t_start, t_stop)``.
        param_batches: Dot-path keys mapping to 1-D arrays of length ``N`` (same ``N``
            for every entry), e.g. ``{"gain.gain": jnp.linspace(0.5, 2.0, 16)}``.
        options: :class:`SimulatorOptions` with ``math_backend="jax"`` and
            ``max_major_steps`` set (required).
        recorded_signals: Same convention as :func:`simulate` (ports refer to the
            template ``diagram``; they are remapped per updated diagram for the loop
            path but used directly for the kernel / vmap path).
        results_options: Optional :class:`ResultsOptions` passed through.
            With ``ResultsMode.fixed_interval`` every member records the same
            time grid, so no member is resampled onto another's grid.
        use_vmap: If ``True``, attempt vectorisation via ``jax.vmap`` (pure-JAX
            diagrams only). Raises ``ValueError`` if the diagram is not pure-JAX.
        _force_loop: If ``True``, always use the loop path regardless of diagram
            type (useful for testing / debugging).
        seed: Optional job seed, an integer in ``[0, 2**63 - 1]``; each
            member's seed is derived from it and the member's index.
        devices: ``None`` (one device), a number ``k`` of devices (the first
            ``k`` of ``jax.devices()``) or a list of ``jax.Device``, to run
            the vmapped batch sharded over them; needs ``use_vmap=True``. A
            batch size that ``k`` does not divide is padded with copies of
            the last member, which are dropped from the results.

    Returns:
        :class:`BatchSimulationResults` with ``outputs[name].shape[0] == N``,
        the swept values in ``parameters``, the member seeds in ``seeds``
        and, with ``record_provenance=True``, one manifest per row in
        ``manifests``.

    Raises:
        ValueError: Inconsistent batch sizes, missing options, or invalid backend.
        TypeError: ``diagram`` is not a :class:`~jaxonomy.framework.diagram.Diagram`.
    """
    # Error-message remapping is handled by the @remap_simulation_errors
    # decorator on simulate_batch itself.
    if not isinstance(diagram, Diagram):
        raise TypeError(f"simulate_batch expects a Diagram, got {type(diagram)}")
    if recorded_signals is None:
        raise ValueError("simulate_batch requires recorded_signals (same as simulate).")
    if options is None:
        raise ValueError(
            "simulate_batch requires SimulatorOptions with math_backend='jax' and "
            "max_major_steps set."
        )
    if options.max_major_steps is None or options.max_major_steps <= 0:
        raise ValueError(
            "simulate_batch requires options.max_major_steps to be set to a positive int."
        )
    if options.math_backend != "jax":
        raise ValueError(
            f"simulate_batch only supports math_backend='jax', got {options.math_backend!r}."
        )

    if seed is not None:
        seed = check_job_seed(seed)
    n = _infer_batch_size(param_batches)
    opts = dataclasses.replace(options, enable_autodiff=False)

    vmap_safe = _is_vmap_safe(diagram)

    if use_vmap and not vmap_safe:
        raise ValueError(
            "use_vmap=True requires a pure-JAX diagram (no CustomPythonBlock / FMU). "
            "The diagram contains non-traceable blocks. Use use_vmap=False or the "
            "loop path."
        )
    devices = _resolve_devices(devices)
    if devices is not None and not use_vmap:
        raise ValueError(
            "simulate_batch(devices=...) shards the vectorised batch over the "
            "devices: pass use_vmap=True with it."
        )

    # T-019-followup (2026-07-10): the CPU+small-batch UserWarning that
    # used to fire here was removed together with the per-row host-loop
    # finalize it warned about — the finalize is now vectorised and the
    # vmap path is within ~25% of the kernel path on CPU at N=1000
    # (0.41 s vs 0.33 s on the reference damped-oscillator sweep).

    use_kernel = vmap_safe and not _force_loop
    param_batches = _canonical_parameter_names(diagram, param_batches)

    # T-110-followup-attach-on-batch: capture provenance ONCE at the start
    # of the batch.  Captured before dispatch so the manifest's
    # timestamp records when the batch began; default-off path stays
    # byte-equivalent because ``compute_provenance`` is never called when
    # ``record_provenance=False``.
    provenance_manifest: ProvenanceManifest | None = None
    if getattr(options, "record_provenance", False):
        provenance_manifest = compute_provenance(
            diagram, options, seed=seed,
            include_git=getattr(options, "provenance_git", True),
        )

    members = _Members(diagram, param_batches, n, seed)

    if use_kernel:
        opts, solver_choice = members.resolve_solver(opts, t_span)
        result = _simulate_batch_kernel(
            diagram, t_span, opts, recorded_signals,
            results_options, use_vmap, members, lazy=lazy, devices=devices,
        )
    else:
        # ``simulate`` resolves "auto" for each member; a ``with_parameters``
        # copy shares the decision of its original, which is read back after.
        result = _simulate_batch_loop(
            diagram, t_span, param_batches, opts, recorded_signals,
            results_options, n, seed,
        )
        if provenance_manifest is not None:
            opts, solver_choice = members.resolve_solver(opts, t_span)

    result.parameters = {
        path: np.asarray(values) for path, values in param_batches.items()
    }
    result.seeds = members.seeds()
    result._run = dict(
        diagram=diagram,
        t_span=t_span,
        options=options,
        recorded_signals=recorded_signals,
        results_options=results_options,
        # what the kernel paths ran with, for a vmap member's replay
        kernel_options=opts,
        seed=seed,
        devices=devices,
    )
    if provenance_manifest is not None:
        result.provenance = provenance_manifest
        resolved = _apply_results_options(
            _check_options(diagram, opts, t_span, recorded_signals),
            results_options,
            t_span,
        )
        result.manifests = members.manifests(resolved, solver_choice)
    return result


# Members in the timed probe of ``estimate_batch_cost``: enough to share the
# per-call overhead among them, few enough to stay cheap.
_PROBE_MEMBERS = 8


@dataclasses.dataclass(frozen=True)
class BatchCostEstimate:
    """What :func:`estimate_batch_cost` predicts for a batch of ``n`` members.

    Attributes:
        n: The number of members priced.
        wall_time: Seconds for ``simulate_batch`` with ``n`` members on a cold
            kernel cache: ``compile_time + n * time_per_member``.
        memory: Bytes held at once: ``state_bytes_per_member`` for every
            member resident on the device (all ``n`` on the vmap path, one
            otherwise) plus ``n * result_bytes_per_member`` and the time
            vector on the host.
        compile_time: Seconds the first call took beyond a warm one (tracing
            and compiling). A later call on the same diagram, options and
            horizon reuses the kernel and does not pay it, except on the vmap
            path with another batch size.
        time_per_member: Seconds of the warm call divided by the members it
            ran (its per-call overhead shared among them).
        state_bytes_per_member: Bytes of one member's recording buffers and
            context.
        result_bytes_per_member: Bytes of one member's finished rows.
        method: How the numbers were obtained, and what they leave out.
    """

    n: int
    wall_time: float
    memory: int
    compile_time: float
    time_per_member: float
    state_bytes_per_member: int
    result_bytes_per_member: int
    method: str


def estimate_batch_cost(
    diagram: Diagram,
    t_span: tuple[float, float],
    param_batches: dict[str, Any],
    options: SimulatorOptions | None = None,
    recorded_signals: dict[str, OutputPort] | None = None,
    results_options: ResultsOptions | None = None,
    use_vmap: bool = False,
    *,
    n: int | None = None,
    seed: int | None = None,
    devices=None,
) -> BatchCostEstimate:
    """Estimate the wall time (seconds) and memory (bytes) of a batch.

    With ``devices`` (as for :func:`simulate_batch`, with ``use_vmap=True``)
    it prices the batch sharded over them: the shards run side by side, so
    the run part is one shard's, ``ceil(n / k)`` members, timed on one
    device from a probe of up to that many members.

    Runs the first ``m = min(n, 8)`` members of ``param_batches`` (fewer if
    it has fewer) through :func:`simulate_batch` twice, with the arguments
    the batch would take: the first call traces and compiles, the second
    reuses the compiled kernel. The time is linear in ``n`` from that warm
    call, which shares the per-call overhead among its ``m`` members. It
    takes the compile of the probe's size for the batch's, which on the
    vmap path (compiled per batch size) may differ, and on a parallel device,
    where the vmap path runs members side by side, the run part over-counts.
    Memory counts the recording buffers and context of each
    member resident at once and the finished rows of every member; it
    leaves out solver workspace, XLA temporaries and compiled code. The
    returned ``method`` says the same with the measured numbers.

    Args:
        diagram, t_span, param_batches, options, recorded_signals,
            results_options, use_vmap, seed: As for :func:`simulate_batch`.
        n: The number of members to price; defaults to the batch size of
            ``param_batches``.

    Returns:
        A :class:`BatchCostEstimate`; ``wall_time`` in seconds, ``memory``
        in bytes.
    """
    size = _infer_batch_size(param_batches)
    n = size if n is None else int(n)
    if n < 1:
        raise ValueError(f"n must be a positive number of members, got {n}")
    devices = _resolve_devices(devices)
    if devices is not None and not use_vmap:
        raise ValueError(
            "estimate_batch_cost(devices=...) prices the sharded vectorised "
            "batch: pass use_vmap=True with it."
        )
    k = 1 if devices is None else len(devices)
    shard = -(-n // k)  # members each device runs
    m = min(shard, size, _PROBE_MEMBERS)
    probe = {path: jnp.asarray(v)[:m] for path, v in param_batches.items()}

    def run():
        start = _time.perf_counter()
        result = simulate_batch(
            diagram, t_span, probe, options, recorded_signals,
            results_options=results_options, use_vmap=use_vmap, seed=seed,
        )
        return _time.perf_counter() - start, result

    cold, _ = run()
    warm, result = run()
    compile_time = max(cold - warm, 0.0)
    per_member = warm / m
    # Over k devices each runs one shard at the same time.
    run_members = n if k == 1 else shard

    # Recorded rows per member: the fixed grid, or the recording buffer.
    resolved = _apply_results_options(
        _check_options(
            diagram, dataclasses.replace(options, enable_autodiff=False),
            t_span, recorded_signals,
        ),
        results_options,
        t_span,
    )
    grid = getattr(resolved, "_fixed_results_grid", None)
    rows = int(grid[2]) + 1 if grid is not None else int(resolved.buffer_length)
    time_row = np.asarray(result.time).dtype.itemsize
    signal_row = sum(
        int(np.prod(np.shape(v)[2:], dtype=np.int64)) * np.asarray(v).dtype.itemsize
        for v in result.outputs.values()
    )
    context_bytes = sum(
        int(np.asarray(leaf).nbytes)
        for leaf in jax.tree_util.tree_leaves(diagram.create_context())
    )
    state_bytes = rows * (time_row + signal_row) + context_bytes
    result_bytes = sum(int(np.asarray(v).nbytes) // m for v in result.outputs.values())
    time_bytes = int(np.asarray(result.time).nbytes)
    resident = n if use_vmap else 1
    sharding = (
        "" if k == 1 else
        f"; over {k} devices, one shard of {shard} member(s) each, run side "
        f"by side, so the run part is {shard} x {per_member:.3g} s"
    )
    method = (
        f"Timed a batch of the first {m} member(s) twice: {cold:.3g} s cold "
        f"(tracing and compiling) and {warm:.3g} s warm; wall time = compile "
        f"({compile_time:.3g} s) + {run_members} x {per_member:.3g} s, linear in the "
        f"number of members (the per-call overhead shared among {m}; the "
        "vmap path compiles again for another batch size, and on a parallel "
        f"device runs members side by side{sharding}). Memory = "
        f"{resident} member(s) resident x {state_bytes} B ({rows} recorded "
        f"rows of {time_row + signal_row} B plus a {context_bytes} B "
        f"context) + {n} x {result_bytes} B of finished rows + the "
        f"{time_bytes} B time vector; solver workspace, XLA temporaries "
        "and compiled code are not counted."
    )
    return BatchCostEstimate(
        n=n,
        wall_time=compile_time + run_members * per_member,
        memory=resident * state_bytes + n * result_bytes + time_bytes,
        compile_time=compile_time,
        time_per_member=per_member,
        state_bytes_per_member=state_bytes,
        result_bytes_per_member=result_bytes,
        method=method,
    )


# ---------------------------------------------------------------------------
# Kernel path implementation
# ---------------------------------------------------------------------------

def _simulate_batch_kernel(
    diagram, t_span, opts, recorded_signals,
    results_options, use_vmap, members, lazy=False, devices=None,
):
    """Execute the batch using a single JIT-compiled kernel (or vmap)."""
    from ..backend import set_backend
    set_backend("jax")

    opts_k = _check_options(diagram, opts, t_span, recorded_signals)
    # ResultsMode.fixed_interval: every member records the same grid, so the
    # finalize below takes its exact-slicing path instead of resampling.
    opts_k = _apply_results_options(opts_k, results_options, t_span)

    if use_vmap:
        return _vmap_path(
            diagram, t_span, opts_k, recorded_signals, members, lazy=lazy,
            devices=devices,
        )
    else:
        return _scan_kernel_path(
            diagram, t_span, opts_k, recorded_signals, members, lazy=lazy,
        )


def _record_strides(results_data, n=None):
    """Each row's recording stride from a (batched) backend recorder, as an int array; ``None`` without one."""
    inner = getattr(results_data, "_solution_data", results_data)
    stride = getattr(inner, "record_stride", None)
    if stride is None:
        return None
    try:
        strides = np.asarray(stride).astype(int).reshape(-1)
    except (TypeError, ValueError):  # traced
        return None
    return strides if n is None else strides[:n]


def _scan_kernel_path(
    diagram, t_span, opts, recorded_signals, members, lazy=False,
):
    """Single JIT compilation; run N times sequentially with different contexts."""
    from .simulator import Simulator
    from ..backend import ODESolver, set_backend

    set_backend("jax")

    t0 = float(t_span[0])
    tf = float(t_span[1])
    n = members.n

    def build():
        ode_solver = ODESolver(diagram, options=opts.ode_options)
        sim = Simulator(diagram, ode_solver=ode_solver, options=opts)

        @jax.jit
        def _kernel(context):
            """JIT-compiled kernel: accepts context, returns SimulatorState."""
            return sim.advance_to(tf, context.with_time(t0))

        return sim, _kernel

    _kernel = _cached_batch_kernel("scan", diagram, opts, t_span, build)

    # Overflow (T-138 decimation) is detected host-side after each
    # kernel call; warn at most once per batch to avoid N repeats.
    _overflow_warned = False

    strides = []
    if lazy:
        time_list = []
        out_lists = {k: [] for k in recorded_signals}
        for i in range(n):
            sim_state = _kernel(members.context(i))
            settle_charts(diagram, sim_state.context)
            if not _overflow_warned:
                _overflow_warned = maybe_warn_recording_truncation(
                    sim_state.results_data, opts.buffer_length,
                )
            strides.append(_record_strides(sim_state.results_data))
            time_list.append(sim_state.results_data.time)
            for sig_name in recorded_signals:
                out_lists[sig_name].append(sim_state.results_data.outputs[sig_name])

        stacked_time = jnp.stack(time_list, axis=0)
        stacked_out = {k: jnp.stack(vs, axis=0) for k, vs in out_lists.items()}
        return BatchSimulationResults(time=stacked_time, outputs=stacked_out, used_vmap=False,
                                      record_stride=_stacked_strides(strides))

    time_ref = None
    out_lists: dict[str, list] = {k: [] for k in recorded_signals}

    # T-017c: ``_trim`` returns numpy arrays; resample on the host with
    # ``numpy.interp`` (no recompile per distinct trim length).  At N=100
    # this drops ~1 s off wall clock vs. ``jnp.interp`` which re-jits per
    # shape combination.
    for i in range(n):
        sim_state = _kernel(members.context(i))
        settle_charts(diagram, sim_state.context)
        results_data = sim_state.results_data
        if not _overflow_warned:
            _overflow_warned = maybe_warn_recording_truncation(
                results_data, opts.buffer_length,
            )
        strides.append(_record_strides(results_data))
        time_i, outputs_i = results_data.finalize()

        if time_ref is None:
            time_ref = time_i
            for sig_name in recorded_signals:
                out_lists[sig_name].append(np.asarray(outputs_i[sig_name]))
        else:
            t_ref_end = float(time_ref[-1])
            t_run_end = float(time_i[-1])
            if abs(t_run_end - t_ref_end) / max(abs(t_ref_end), 1e-10) > 0.01:
                warnings.warn(
                    f"simulate_batch: run {i} ended at t={t_run_end:.4g} but reference "
                    f"run ended at t={t_ref_end:.4g}. Outputs will be interpolated "
                    "(clamped) to fill the time grid.",
                    UserWarning,
                    stacklevel=3,
                )
            same_grid = (
                time_i.shape == time_ref.shape and np.array_equal(time_i, time_ref)
            )
            for sig_name in recorded_signals:
                if same_grid:
                    out_lists[sig_name].append(np.asarray(outputs_i[sig_name]))
                else:
                    out_lists[sig_name].append(
                        _interp_on_time_np(outputs_i[sig_name], time_i, time_ref)
                    )

    stacked_out = {k: np.stack(vs, axis=0) for k, vs in out_lists.items()}
    return BatchSimulationResults(time=time_ref, outputs=stacked_out, used_vmap=False,
                                  record_stride=_stacked_strides(strides))


def _stacked_strides(strides):
    """One stride per row, from each row's own (``None`` when a row has none)."""
    if not strides or any(st is None for st in strides):
        return None
    return np.concatenate([np.asarray(st).reshape(-1) for st in strides]).astype(int)


def _resolve_devices(devices):
    """``None`` for one device, else the list of devices ``devices`` names."""
    if devices is None:
        return None
    available = jax.devices()
    if isinstance(devices, (int, np.integer)):
        k = int(devices)
        if k < 1:
            raise ValueError(f"simulate_batch: devices must be at least 1, got {k}.")
        if k > len(available):
            raise ValueError(
                f"simulate_batch: devices={k} but JAX has {len(available)} "
                f"device(s). On a CPU, ask for more before JAX starts: "
                f"jax.config.update('jax_num_cpu_devices', {k}) as the first "
                f"JAX call of the process, or the environment variable "
                f"JAX_NUM_CPU_DEVICES={k}."
            )
        devices = available[:k]
    devices = list(devices)
    if not devices:
        raise ValueError("simulate_batch: devices is empty.")
    return None if len(devices) == 1 else devices



def _shard_map():
    try:
        from jax import shard_map
    except ImportError:  # pragma: no cover - older JAX
        from jax.experimental.shard_map import shard_map
    return shard_map


def _vmap_path(
    diagram, t_span, opts, recorded_signals, members, lazy=False, devices=None,
):
    """True vmap: vectorise the simulation over the batch dimension.

    Creates a batched context (all arrays in the context have a leading batch
    dimension ``N``) then calls ``jax.vmap(kernel)(batched_ctx)`` so that XLA
    executes all N simulations in a single vectorised kernel.
    """
    from .simulator import Simulator
    from ..backend import ODESolver, set_backend

    set_backend("jax")

    t0 = float(t_span[0])
    tf = float(t_span[1])
    n = members.n
    # The random blocks a member's seed starts keep that start when the
    # swept parameters seed the other blocks' states again.
    keep = frozenset(members.seeded_ids)

    def build():
        ode_solver = ODESolver(diagram, options=opts.ode_options)
        sim = Simulator(diagram, ode_solver=ode_solver, options=opts)
        sim.batched = True  # run under jax.vmap below
        sim.batch_axis_name = _MEMBER_AXIS

        def _kernel_single(context, updates):
            """Unbatched kernel used as vmap target."""
            # Patched per member, so a parameter computed from a varied one is
            # recomputed from that member's value.
            context = _pure_patch_context(context, updates, reseed=True, keep=keep)
            return sim.advance_to(tf, context.with_time(t0))

        vmapped = jax.vmap(_kernel_single, axis_name=_MEMBER_AXIS)
        if devices is None:
            return sim, jax.jit(vmapped)
        # One shard of the members per device, each vectorised on its own:
        # a member depends on its own inputs only, so its row is the same.
        from jax.sharding import Mesh, PartitionSpec

        mesh = Mesh(np.asarray(devices), ("simulate_batch_device",))
        spec = PartitionSpec("simulate_batch_device")
        shard_map = _shard_map()
        try:
            sharded = shard_map(vmapped, mesh=mesh, in_specs=(spec, spec),
                                out_specs=spec, check_vma=False)
        except TypeError:  # pragma: no cover - older JAX
            sharded = shard_map(vmapped, mesh=mesh, in_specs=(spec, spec),
                                out_specs=spec, check_rep=False)
        return sim, jax.jit(sharded)

    kind = "vmap" if devices is None else ("vmap", tuple(d.id for d in devices))
    if keep:
        kind = (kind, tuple(sorted(keep, key=repr)))
    batched_kernel = _cached_batch_kernel(kind, diagram, opts, t_span, build)

    # Over devices the batch is padded to a multiple of their number with
    # copies of the last member (dropped again below).
    n_run = n if devices is None else -(-n // len(devices)) * len(devices)

    def _pad(x):
        x = jnp.asarray(x)
        if n_run == n:
            return x
        return jnp.concatenate([x, jnp.broadcast_to(x[-1:], (n_run - n,) + x.shape[1:])])

    # Build a batched context by broadcasting all arrays to shape (N, ...); the
    # batch-varied parameters are patched in per member inside the vmap, and
    # the random blocks a member seed moves start from each member's state.
    batched_ctx = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (n_run,) + jnp.asarray(x).shape),
        members.base_ctx,
    )
    for system_id, leaf in members.stacked_random_leaves().items():
        batched_ctx = batched_ctx.with_subcontext(
            system_id, jax.tree_util.tree_map(_pad, leaf)
        )
    updates = {path: _pad(v) for path, v in members.param_batches.items()}

    batch_sim_states = batched_kernel(batched_ctx, updates)
    if n_run != n:
        batch_sim_states = jax.tree_util.tree_map(lambda x: x[:n], batch_sim_states)
    settle_charts(diagram, batch_sim_states.context)

    # Finalize: the results_data has shape (N, T, ...) due to vmap
    results_data_batch = batch_sim_states.results_data

    # Post-vmap, host-side overflow check.  ``record_stride`` is a
    # batched (N,) array here; any entry > 1 means that run's recording
    # buffer filled and was decimated (T-138) — warn once for the batch.
    maybe_warn_recording_truncation(results_data_batch, opts.buffer_length)
    strides = _record_strides(results_data_batch, n)

    if lazy:
        return BatchSimulationResults(
            time=results_data_batch.time,
            outputs=results_data_batch.outputs,
            used_vmap=True,
            record_stride=strides,
        )

    # T-019-followup-batched-vmap-finalize: the finalize is fully
    # vectorised — one D2H transfer per array, then batched numpy ops.
    # The previous per-row Python loop (trim + per-column np.interp per
    # element) cost O(N) host time and reversed the vmap advantage on
    # CPU at moderate N.
    np_time = np.asarray(results_data_batch.time)
    np_outputs = {k: np.asarray(results_data_batch.outputs[k]) for k in recorded_signals}

    valid = np.isfinite(np_time)  # (N, T)
    valid0 = valid[0]
    time_ref = np_time[0][valid0]

    # Fast path: every row recorded the identical grid (fixed-step
    # solvers, or adaptive runs that happened to step identically).
    # Pure slicing — bit-equivalent to the old loop's same_grid branch.
    same_grid = bool((valid == valid0).all()) and bool(
        (np_time[:, valid0] == time_ref).all()
    )
    if same_grid:
        stacked_out = {k: v[:, valid0] for k, v in np_outputs.items()}
        return BatchSimulationResults(
            time=time_ref, outputs=stacked_out, used_vmap=True, record_stride=strides
        )

    counts = valid.sum(axis=1)
    if int(counts.min()) < 2 or time_ref.shape[0] < 1:
        # Degenerate rows (a single recorded sample) can't be linearly
        # resampled by the batched kernel; keep the safe per-row loop.
        out_lists: dict[str, list] = {k: [] for k in recorded_signals}
        for i in range(n):
            valid_i = valid[i]
            time_i = np_time[i][valid_i]
            for sig_name in recorded_signals:
                val_i = np_outputs[sig_name][i][valid_i]
                if time_i.shape == time_ref.shape and np.array_equal(
                    time_i, time_ref
                ):
                    out_lists[sig_name].append(val_i)
                else:
                    out_lists[sig_name].append(
                        _interp_on_time_np(val_i, time_i, time_ref)
                    )
        stacked_out = {k: np.stack(vs, axis=0) for k, vs in out_lists.items()}
        return BatchSimulationResults(
            time=time_ref, outputs=stacked_out, used_vmap=True, record_stride=strides
        )

    # General (ragged) path: batched binary search + linear interpolation,
    # vectorised over rows, query points, and trailing signal dims.
    # NOTE the recorder guarantees each row's valid samples occupy a
    # sorted prefix with an inf tail, which is exactly the layout
    # _batched_searchsorted requires.
    stacked_out = {
        k: _batched_interp_rows(np_time, v, counts, time_ref)
        for k, v in np_outputs.items()
    }
    return BatchSimulationResults(time=time_ref, outputs=stacked_out, used_vmap=True, record_stride=strides)


# ---------------------------------------------------------------------------
# Loop path implementation (original, always-safe fallback)
# ---------------------------------------------------------------------------

def _simulate_batch_loop(
    diagram, t_span, param_batches, opts, recorded_signals, results_options, n,
    seed=None,
):
    """Execute the batch using the safe Python loop (one simulate() call per element)."""
    time_ref = None
    out_lists: dict[str, list] = {k: [] for k in recorded_signals}
    strides = []

    # T-110-followup-attach-on-batch: per-replica provenance gathering
    # would defeat the "one manifest per batch" contract and add wall-time
    # overhead.  ``simulate_batch`` already captures a shared manifest at
    # batch-start (see top-level dispatch), so we explicitly suppress
    # per-replica capture inside the loop.
    if getattr(opts, "record_provenance", False):
        opts = dataclasses.replace(opts, record_provenance=False)

    for i in range(n):
        updates = {path: jnp.asarray(arr[i]) for path, arr in param_batches.items()}
        d = diagram.with_parameters(updates)
        ctx = d.create_context()
        if seed is None:
            # Only the blocks that ask for a stream per member move.
            ctx = seed_member(find_random_blocks(d), ctx, i, None)
        sig = _remap_recorded_signals(diagram, d, recorded_signals)
        opts_i = _check_options(d, opts, t_span, sig)
        res = simulate(
            d,
            ctx,
            t_span,
            options=opts_i,
            results_options=results_options,
            recorded_signals=sig,
            seed=None if seed is None else member_seed(seed, i),
        )
        if res.outputs is None:
            raise RuntimeError("simulate_batch: simulate returned no outputs")
        strides.append(res.record_stride)
        if time_ref is None:
            time_ref = res.time
            for name in recorded_signals:
                out_lists[name].append(np.asarray(res.outputs[name]))
        else:
            t_ref_end = float(time_ref[-1])
            t_run_end = float(res.time[-1])
            if abs(t_run_end - t_ref_end) / max(abs(t_ref_end), 1e-10) > 0.01:
                warnings.warn(
                    f"simulate_batch: run {i} ended at t={t_run_end:.4g} but reference "
                    f"run ended at t={t_ref_end:.4g}. Outputs will be extrapolated "
                    "(clamped) to fill the time grid.",
                    UserWarning,
                    stacklevel=3,
                )
            same_grid = (
                np.asarray(res.time).shape == np.asarray(time_ref).shape
                and np.array_equal(np.asarray(res.time), np.asarray(time_ref))
            )
            for name in recorded_signals:
                if same_grid:
                    out_lists[name].append(np.asarray(res.outputs[name]))
                else:
                    out_lists[name].append(
                        _interp_on_time_np(res.outputs[name], res.time, time_ref)
                    )

    stacked = {k: np.stack(vs, axis=0) for k, vs in out_lists.items()}
    return BatchSimulationResults(time=time_ref, outputs=stacked, used_vmap=False,
                                  record_stride=_stacked_strides(strides))
