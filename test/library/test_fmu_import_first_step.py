# SPDX-License-Identifier: MIT
"""ModelicaFMU's samples of a co-simulation FMU against a master's trace.

An FMI master such as fmusim records the FMU's outputs at each
communication point ``t_k = k dt``: the initial outputs at ``t_0``, then,
after each ``doStep(t_k, dt)``, the outputs at ``t_{k+1}``. ModelicaFMU's
default reproduces that trace; ``first_step_at_zero=False`` fires the first
step at ``t = dt`` and records one communication step behind it.

The FMU is the first-order lag the host-binary tests compile from its C
sources; it steps with its exact discretisation, so the master's trace is
the closed-form solution at every communication point.
"""

from __future__ import annotations

import numpy as np

from test.library.test_fmu_import_host_binary import (  # noqa: F401 (fixture)
    _TAU,
    _lag_fmu,
    _run,
    fmu_cache,
    requires_cc,
)

U, DT, T_END = 3.0, 0.1, 2.0


def _reference_trace():
    """The trace a master writes driving the lag FMU with ``u = U``."""
    t = np.arange(round(T_END / DT) + 1) * DT
    return t, U * (1.0 - np.exp(-t / _TAU))


@requires_cc
def test_default_first_step_matches_reference_trace(tmp_path, fmu_cache):
    t_ref, y_ref = _reference_trace()
    t, y = _run(_lag_fmu(tmp_path / "FirstOrderLag.fmu"), U, DT, T_END)
    np.testing.assert_allclose(t, t_ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(y, y_ref, rtol=0.0, atol=1e-12)


@requires_cc
def test_first_step_at_dt_lags_reference_trace_by_one_step(tmp_path, fmu_cache):
    t_ref, y_ref = _reference_trace()
    t, y = _run(
        _lag_fmu(tmp_path / "FirstOrderLag.fmu"), U, DT, T_END,
        first_step_at_zero=False,
    )
    np.testing.assert_allclose(t, t_ref, rtol=0.0, atol=1e-12)
    assert y[0] == y_ref[0]
    np.testing.assert_allclose(y[1:], y_ref[:-1], rtol=0.0, atol=1e-12)
