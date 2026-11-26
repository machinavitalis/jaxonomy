# SPDX-License-Identifier: MIT

"""A recording whose buffer fills still ends at the run's end.

On overflow the buffer keeps every Nth sample (uniform decimation). By the
solver-output norm (MATLAB's ``ode45``, SciPy's ``solve_ivp``), the last row is
the run's last accepted sample, at its end time, whatever the stride: it is
written to the next free slot whenever the stride skips it, and the next kept
sample takes the slot over.
"""

from __future__ import annotations

import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.backend._jax.results_data import JaxResultsData, _trim
from jaxonomy.simulation import SimulatorOptions


def _recorder(length):
    return JaxResultsData(
        source_dict={"y": None},
        time=jnp.full((length,), jnp.inf),
        outputs={"y": jnp.zeros((length,))},
        buffer_length=length,
    )


def _record(rd, t):
    import dataclasses

    outputs, time, index, stride = rd._record_row(jnp.asarray(float(t)), {"y": jnp.asarray(10.0 * t)})
    return dataclasses.replace(rd, outputs=outputs, time=time, n_steps=rd.n_steps + 1, buffer_index=index,
                               record_stride=stride, step_count=rd.step_count + 1)


@pytest.mark.parametrize("length", [4, 5, 8])
def test_after_every_update_the_last_row_is_that_update_and_the_rest_keep_the_stride(length):
    rd = _recorder(length)
    for n in range(1, 60):
        rd = _record(rd, n - 1)
        time, outputs = _trim(rd)
        assert time[0] == 0.0 and time[-1] == n - 1, (length, n, time)
        assert outputs["y"][-1] == 10.0 * (n - 1)
        assert np.all(np.diff(time) > 0), (length, n, time)
        stride = int(rd.record_stride)
        assert all(t % stride == 0 for t in time[:-1]), (length, n, stride, time)
        assert len(time) <= length + 1


def _decay():
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(1.0, name="x"))
    g = b.add(lib.Gain(-1.0, name="g"))
    s = b.add(lib.Sine(frequency=7.0, name="s"))
    add = b.add(lib.Adder(2, name="add"))
    b.connect(x.output_ports[0], g.input_ports[0])
    b.connect(g.output_ports[0], add.input_ports[0])
    b.connect(s.output_ports[0], add.input_ports[1])
    b.connect(add.output_ports[0], x.input_ports[0])
    return b.build(name="decay"), x


_TF = 3.0


def _run(buffer_length):
    diagram, x = _decay()
    options = SimulatorOptions(rtol=1e-10, atol=1e-12, buffer_length=buffer_length, max_major_steps=400)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return jaxonomy.simulate(diagram, diagram.create_context(), (0.0, _TF), options=options,
                                 recorded_signals={"x": x.output_ports[0]})


def test_an_overflowing_run_ends_at_its_end_time_with_the_unbounded_recordings_last_row():
    full = _run(100_000)
    short = _run(32)
    assert len(full.time) > 4 * 32, len(full.time)  # it does overflow, several times
    assert full.time[-1] == _TF
    assert short.time[-1] == full.time[-1]
    assert short.outputs["x"][-1] == full.outputs["x"][-1]
    assert short.time[0] == 0.0 and len(short.time) <= 33
    # The results say it was decimated, and at what stride; the full one was not.
    assert full.record_stride == 1 and short.record_stride > 1
    rows = np.flatnonzero(np.isin(full.time, short.time))
    assert np.all(rows[:-1] % short.record_stride == 0) and rows[-1] == len(full.time) - 1


def test_the_warning_keeps_its_counts_in_the_form_readers_parse():
    diagram, x = _decay()
    options = SimulatorOptions(rtol=1e-10, atol=1e-12, buffer_length=32, max_major_steps=400)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short = jaxonomy.simulate(diagram, diagram.create_context(), (0.0, _TF), options=options,
                                  recorded_signals={"x": x.output_ports[0]})
    texts = [str(w.message) for w in caught if "recording buffer" in str(w.message)]
    assert len(texts) == 1, texts
    found = re.search(r"\((\d+) of (\d+) samples, keeping every (\d+)th", texts[0])
    assert found, texts[0]
    kept, steps, every = (int(g) for g in found.groups())
    assert kept == len(short.time) and every == short.record_stride
    assert steps == len(_run(100_000).time)  # the samples an unbounded recording holds


@pytest.mark.parametrize("use_vmap", [True, False])
def test_a_batch_of_overflowing_runs_ends_each_at_its_end_time(use_vmap):
    diagram, x = _decay()
    options = SimulatorOptions(rtol=1e-10, atol=1e-12, buffer_length=32, max_major_steps=400)
    full_options = SimulatorOptions(rtol=1e-10, atol=1e-12, buffer_length=100_000, max_major_steps=400)
    gains = {"g.gain": np.array([-1.0, -2.0, -0.5])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        short = jaxonomy.simulate_batch(diagram, (0.0, _TF), gains, options=options, use_vmap=use_vmap,
                                        recorded_signals={"x": x.output_ports[0]})
        full = jaxonomy.simulate_batch(diagram, (0.0, _TF), gains, options=full_options, use_vmap=use_vmap,
                                       recorded_signals={"x": x.output_ports[0]})
    assert np.asarray(short.time)[-1] == _TF, np.asarray(short.time)[-5:]
    assert short.record_stride.shape == (3,) and np.all(short.record_stride > 1), short.record_stride
    assert np.all(full.record_stride == 1), full.record_stride
    assert short.to_simulation_results(1).record_stride == short.record_stride[1]
    np.testing.assert_allclose(np.asarray(short.outputs["x"])[:, -1], np.asarray(full.outputs["x"])[:, -1],
                               rtol=0, atol=1e-12)
