# SPDX-License-Identifier: MIT

"""A 2-DOF PID's tracking time constant must exceed half its sample period.

Tracking pulls the integral term toward ``u_ext`` each tick by
``(u_ext - u) * dt / Tt``, which multiplies its error by ``1 - dt / Tt``:
for ``Tt <= dt / 2`` that factor is at or past -1, so the iteration grows
without bound (``Tt = 2e-4`` at ``dt = 1 ms`` ended in NaN). It is refused
when the block is built, naming the block, the parameter, the bound and the
way out.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal

DT = 1e-3


def test_a_tracking_gain_at_or_below_half_a_step_is_refused():
    for tt in (2e-4, DT / 2):
        with pytest.raises(BlockParameterError) as info:
            lib.PIDController2DOF(
                DT, kp=1.0, ki=5.0, kd=0.0, tracking_enabled=True,
                tracking_gain=tt, name="pid",
            )
        msg = str(info.value)
        for part in ("'pid'", "tracking_gain", "dt / 2 = 0.0005", "above"):
            assert part in msg, msg


def test_a_tracking_gain_above_half_a_step_tracks():
    b = jaxonomy.DiagramBuilder()
    pid = b.add(lib.PIDController2DOF(
        DT, kp=0.0, ki=5.0, kd=0.0, tracking_enabled=True, tracking_gain=2 * DT,
        name="pid"))
    for i, v in enumerate((0.0, 0.0, 2.0)):
        src = b.add(lib.Constant(v, name=f"in{i}"))
        b.connect(src.output_ports[0], pid.input_ports[i])
    d = b.build()
    res = jaxonomy.simulate(d, d.create_context(), (0.0, 0.1),
                            recorded_signals={"u": pid.output_ports[0]})
    u = np.asarray(res.outputs["u"])
    assert np.all(np.isfinite(u)) and abs(u[-1] - 2.0) < 1e-6


def test_tracking_off_takes_any_gain():
    lib.PIDController2DOF(DT, kp=1.0, ki=5.0, kd=0.0, tracking_gain=1e-5, name="pid")
