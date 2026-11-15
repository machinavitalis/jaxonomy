# SPDX-License-Identifier: MIT

"""Split the wall time of one ``simulate`` call into compile, run and record.

A jitted call traces, compiles and executes in one go, so the split cannot be
read off a stopwatch around the kernel. JAX reports the span of every trace,
lowering and XLA compile through :mod:`jax.monitoring`; the clock below keeps
those spans (per thread, since compilation runs in the calling thread) and
subtracts them from the windows it measures itself. Observing the spans leaves
the kernel and its cache untouched.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import NamedTuple, Optional

import jax

__all__ = ["SimulateTimings"]


class SimulateTimings(NamedTuple):
    """Where the wall time of one ``simulate`` call went, in seconds.

    Attributes:
        compile: tracing, lowering and XLA-compiling the kernel, plus any
            other JAX program compiled during the call, and on a call that
            compiles, the host work JAX does between those steps, for which
            it reports no span (closing the trace, preparing the lowering).
            About zero when a repeated call reuses the compiled kernel; call
            :func:`~jaxonomy.simulation.clear_simulate_cache` first to
            measure a cold call.
        run: executing the compiled kernel (until its results are ready).
            On a call that compiles, this is the executable's first
            execution, which also holds the one-time work XLA's CPU runtime
            does the first time each kernel of it runs (about a microsecond
            a kernel when the machine is quiet, more under load). JAX
            reports no span for it and it is interleaved with the run, so it
            cannot be told apart without running the kernel again.
        record: turning the recorded buffers into the result arrays and the
            post-run checks, compile time excluded.
        total: the whole call. It also holds the Python-side setup (option
            checks, building the simulator), which the other three leave out.
    """

    compile: float
    run: float
    record: float
    total: float


_COMPILE_EVENTS = frozenset(
    {
        "/jax/core/compile/jaxpr_trace_duration",
        "/jax/core/compile/jaxpr_to_mlir_module_duration",
        "/jax/core/compile/backend_compile_duration",
    }
)
_local = threading.local()
_lock = threading.Lock()


def _spans() -> collections.deque:
    spans = getattr(_local, "spans", None)
    if spans is None:
        spans = _local.spans = collections.deque(maxlen=4096)
    return spans


def _on_span(event, start, end, **_kwargs):
    if event in _COMPILE_EVENTS:
        _spans().append((start, end))


def _listen():
    # Re-register on every call: a user may have cleared JAX's listeners.
    with _lock:
        try:
            jax.monitoring.unregister_event_time_span_listener(_on_span)
        except (AssertionError, ValueError):
            pass
        jax.monitoring.register_event_time_span_listener(_on_span)


def _covered(spans, lo, hi) -> float:
    """Length of [lo, hi] covered by the union of ``spans`` (nested trace
    spans of inner jitted functions are counted once)."""
    total, reached = 0.0, lo
    for start, end in sorted(spans):
        start, end = max(start, reached), min(end, hi)
        if end > start:
            total += end - start
            reached = end
    return total


def _under_transformation() -> Optional[bool]:
    """Whether the caller runs under a JAX transformation (``jit``, ``vmap``,
    ``grad``...); ``None`` if JAX internals moved and it cannot tell. O(1),
    unlike flattening a context."""
    try:
        from jax._src import core

        return not isinstance(core.trace_ctx.trace, core.EvalTrace)
    except Exception:  # pragma: no cover - defensive against JAX internals
        return None


class CallClock:
    """Stopwatch for one ``simulate`` call; JAX's span clock is ``time.time``."""

    def __init__(self):
        _listen()
        self._t0 = time.time()
        self._traced = _under_transformation()
        self._kernel = None  # (start, end) once the kernel ran untraced

    def kernel_started(self):
        self._k0 = time.time()

    def kernel_done(self, *outputs):
        """Mark the kernel finished once its ``outputs`` are ready.

        Under ``jit``/``vmap``/``grad`` of ``simulate`` itself no timings
        are reported: a staged kernel has not run, and a batched or
        differentiated one is not the call being timed. The outputs come
        from one executable, so one leaf is ready when all are.
        """
        if self._traced:
            return
        leaves = next((ls for ls in map(jax.tree.leaves, outputs) if ls), None)
        if not leaves or isinstance(leaves[0], jax.core.Tracer):
            return
        returned = time.time()
        jax.block_until_ready(leaves[0])
        self._kernel = (self._k0, returned, time.time())

    def finish(self) -> Optional[SimulateTimings]:
        if self._kernel is None:
            return None
        t1 = time.time()
        k0, returned, k1 = self._kernel
        # Spans are appended as they end: read back from the newest one.
        spans = []
        for s in reversed(_spans()):
            if s[1] <= self._t0:
                break
            spans.append(s)
        # The kernel cannot run before its own compile ends: on a call that
        # compiles, the kernel window up to the last span that ends before
        # the call returns is compile, the gaps between JAX's spans included.
        ready = max((end for _, end in spans if k0 <= end <= returned), default=k0)
        return SimulateTimings(
            compile=_covered(spans, self._t0, t1) + (ready - k0) - _covered(spans, k0, ready),
            run=(k1 - ready) - _covered(spans, ready, k1),
            record=(t1 - k1) - _covered(spans, k1, t1),
            total=t1 - self._t0,
        )
