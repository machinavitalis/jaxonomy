# SPDX-License-Identifier: MIT

"""Regression tests for ``jaxonomy.profiling.Profiler``."""

from __future__ import annotations

import pytest

from jaxonomy.profiling import Profiler


def test_profiler_stop_without_start_does_not_raise():
    """``Profiler.stop`` must be a no-op when ``start`` was never called.

    Previously ``stop`` raised ``KeyError`` inside ``ScopedProfiler.__exit__``,
    which masked the original exception coming out of the wrapped code.
    """
    Profiler.clear()
    # Should silently return rather than raise KeyError.
    Profiler.stop("never_started")


def test_scoped_profiler_does_not_mask_inner_exception():
    """The real exception must propagate through ``ScopedProfiler.__exit__``.

    Construct a scenario where ``start`` succeeds, the body raises, and
    ``stop`` runs cleanly — i.e. the inner exception is what the user sees.
    """
    Profiler.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with Profiler.ScopedProfiler("scope_a"):
            raise RuntimeError("boom")
    # Internal bookkeeping should not retain the started entry.
    assert "scope_a" not in Profiler._profiles


def test_scoped_profiler_records_count_on_clean_exit():
    """Basic happy path: timings accumulate after a normal scope exit."""
    Profiler.clear()
    with Profiler.ScopedProfiler("scope_b"):
        pass
    assert Profiler._counts.get("scope_b") == 1
    assert "scope_b" not in Profiler._profiles  # popped after stop


_JAXJIT_SCRIPT = """
import jaxonomy
import jaxonomy.logging as jl
from jaxonomy import library as lib
jl.set_log_level(jl.DEBUG)
b = jaxonomy.DiagramBuilder()
c = b.add(lib.Constant(1.0)); i = b.add(lib.Integrator(0.0))
b.connect(c.output_ports[0], i.input_ports[0])
d = b.build()
r = jaxonomy.simulate(d, d.create_context(), (0.0, 1.0),
                      recorded_signals={"x": i.output_ports[0]})
print("final", float(r.outputs["x"][-1]))
"""


def test_jaxjit_profiling_switch_runs_simulate_on_installed_jaxlib():
    """``JAXONOMY_JAXJIT_PROFILING=1`` is read at import, hence a fresh
    interpreter; the jitted kernel is timed in its lower/compile/execute
    phases and the run completes."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, JAXONOMY_JAXJIT_PROFILING="1", LOG_COLOR="0")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(repo_root), env.get("PYTHONPATH")) if p
    )
    proc = subprocess.run(
        [sys.executable, "-c", _JAXJIT_SCRIPT],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=170,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-3000:]
    final = [ln for ln in proc.stdout.splitlines() if ln.startswith("final ")]
    assert final and float(final[-1].split()[1]) == pytest.approx(1.0), out[-3000:]
    for phase in ("lower", "compile", "execute"):
        assert f"jit:_wrapped_simulate:{phase}:" in out, out[-3000:]
