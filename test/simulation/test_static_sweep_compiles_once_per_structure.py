# SPDX-License-Identifier: MIT

"""``simulate_static_sweep`` compiles one kernel per distinct structure.

A first-order loop ``x' = kp (r - x)`` with a step reference is built by a
factory for every grid point. Points that differ only in a dynamic
parameter (the loop gain) run on one compiled kernel; a static parameter
(the step's time) forces a kernel per value, and the sweep says which
argument did and why. Compiles of the simulate kernel are counted from the
XLA backend-compile events JAX reports, by the compiled function's name.
"""

import logging
import warnings

import jax
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework import LeafSystem
from jaxonomy.simulation import ResultsMode, ResultsOptions, SweepKernel, simulate_static_sweep

T_SPAN = (0.0, 1.0)


class _Compiles:
    def __init__(self):
        self.names, self.on = [], False
        jax.monitoring.register_event_duration_secs_listener(self._record)

    def _record(self, event, duration, fun_name="", **_):
        if self.on and event == "/jax/core/compile/backend_compile_duration":
            self.names.append(fun_name)

    def __enter__(self):
        self.names, self.on = [], True
        return self

    def __exit__(self, *exc):
        self.on = False

    @property
    def kernels(self):
        """The XLA compiles of a simulate kernel, by the function's name."""
        return sum("_wrapped_simulate" in name for name in self.names)


COMPILES = _Compiles()


@pytest.fixture(autouse=True)
def _quiet():
    logger = logging.getLogger("jaxonomy")
    level = logger.level
    logger.setLevel(logging.WARNING)
    yield
    logger.setLevel(level)


def _loop(kp=1.0, step_time=0.1, name="loop"):
    b = jaxonomy.DiagramBuilder()
    ref = b.add(lib.Step(0.0, 1.0, step_time, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    k = b.add(lib.Gain(kp, name="kp"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(ref.output_ports[0], err.input_ports[0])
    b.connect(x.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], k.input_ports[0])
    b.connect(k.output_ports[0], x.input_ports[0])
    return b.build(name=name)


def _x(d):
    return {"x": d["x"].output_ports[0]}


def _sweep(factory, grid, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = simulate_static_sweep(factory, T_SPAN, grid, jaxonomy.SimulatorOptions(), _x, **kwargs)
    return res, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_a_sweep_of_a_dynamic_parameter_compiles_one_kernel():
    grid = {"kp": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]}
    jaxonomy.clear_simulate_cache()
    with COMPILES as c:
        res, said = _sweep(lambda kp: _loop(kp=kp), grid)
    assert c.kernels == 1
    assert res.kernels == [SweepKernel(points=(0, 1, 2, 3, 4, 5), values={"kp": 0.5}, reason="the first point")]
    assert not any("kernels" in s for s in said)
    # the same answer as a fresh diagram per point
    jaxonomy.clear_simulate_cache()
    with COMPILES as c:
        fresh, _ = _sweep(lambda kp: _loop(kp=kp), grid, share_kernels=False)
    assert c.kernels == 6 and len(fresh.kernels) == 6
    assert fresh.kernels[1].reason == "kp=1.0: share_kernels=False"
    np.testing.assert_array_equal(np.asarray(res.outputs["x"]), np.asarray(fresh.outputs["x"]))
    assert not np.array_equal(np.asarray(res.outputs["x"])[0], np.asarray(res.outputs["x"])[-1])


def test_a_sweep_of_a_static_parameter_compiles_per_value_and_says_why():
    jaxonomy.clear_simulate_cache()
    with COMPILES as c:
        res, said = _sweep(lambda step_time: _loop(step_time=step_time), {"step_time": [0.1, 0.2, 0.3]})
    assert c.kernels == 3
    assert [k.points for k in res.kernels] == [(0,), (1,), (2,)]
    assert res.kernels[1].reason == (
        "step_time=0.2: changes the static parameter(s) ref.step_time, which are compiled into the program"
    )
    assert len(said) == 1 and "3 points compiled 3 kernels" in said[0] and "ref.step_time" in said[0]


def test_a_mixed_grid_compiles_one_kernel_per_static_value():
    grid = {"step_time": [0.1, 0.3], "kp": [1.0, 2.0, 4.0]}
    jaxonomy.clear_simulate_cache()
    with COMPILES as c:
        res, said = _sweep(lambda step_time, kp: _loop(kp=kp, step_time=step_time), grid, mode="product")
    assert c.kernels == 2
    assert [k.points for k in res.kernels] == [(0, 1, 2), (3, 4, 5)]
    assert res.kernels[1].reason.startswith("step_time=0.3: changes the static parameter(s) ref.step_time")
    assert res.points[4] == {"step_time": 0.3, "kp": 2.0}
    assert len(said) == 1


def test_each_point_is_linked_to_its_run():
    """The manifest of a point that ran on a shared kernel is the one a run
    of that point's own diagram records."""
    grid = {"kp": [1.0, 3.0]}
    opts = jaxonomy.SimulatorOptions(record_provenance=True)
    rows = ResultsOptions(mode=ResultsMode.fixed_interval, fixed_results_interval=0.01)
    res = simulate_static_sweep(lambda kp: _loop(kp=kp), T_SPAN, grid, opts, _x, results_options=rows)
    assert res.kernels[0].points == (0, 1) and len(res.manifests) == 2
    for i, values in enumerate(res.points):
        d = _loop(**values)
        alone = jaxonomy.simulate(d, d.create_context(), T_SPAN, options=opts, recorded_signals=_x(d),
                                  results_options=rows)
        assert alone.provenance.config_hash == res.manifests[i].config_hash
        np.testing.assert_array_equal(np.asarray(alone.outputs["x"]), np.asarray(res.outputs["x"])[i])
    assert res.manifests[0].config_hash != res.manifests[1].config_hash


class _HiddenGain(LeafSystem):
    """A gain kept as a plain attribute, not a parameter."""

    def __init__(self, k, **kwargs):
        super().__init__(**kwargs)
        self._k = float(k)
        self.declare_input_port()
        self.declare_output_port(lambda time, state, u, **p: self._k * u)


def test_a_value_kept_outside_the_parameters_compiles_its_own_kernel():
    def factory(k):
        b = jaxonomy.DiagramBuilder()
        src = b.add(lib.Constant(1.0, name="one"))
        g = b.add(_HiddenGain(k, name="hidden"))
        x = b.add(lib.Integrator(0.0, name="x"))
        b.connect(src.output_ports[0], g.input_ports[0])
        b.connect(g.output_ports[0], x.input_ports[0])
        return b.build(name="hidden_loop")

    res, said = _sweep(factory, {"k": [1.0, 2.0]})
    assert len(res.kernels) == 2 and "changes no parameter of the diagram" in res.kernels[1].reason
    np.testing.assert_allclose(np.asarray(res.outputs["x"])[:, -1], [1.0, 2.0], rtol=1e-6)
    assert len(said) == 1
