# SPDX-License-Identifier: MIT

"""Models shared by the identifiability tests of several optimization modules."""

import numpy as np
import pytest

from jaxonomy import DiagramBuilder, Parameter, SimulatorOptions
from jaxonomy import library as lib
from jaxonomy.optimization import Optimizable


def _gain_pair_fit(product_only):
    """Fit an input gain ``a`` and a sensor gain ``S`` to data made with both 1.

    With ``product_only`` the output is ``S * a * integral(sin)``, so only the
    product ``S a`` is identifiable. Otherwise it is
    ``a * integral(sin) + S * t``, and both are.
    """
    params = {"a": Parameter(np.array(1.3)), "S": Parameter(np.array(1.2))}
    b = DiagramBuilder()
    src = b.add(lib.Sine(name="src"))
    gain_a = b.add(lib.Gain(params["a"], name="gain_a"))
    x = b.add(lib.Integrator(0.0, name="x"))
    ref = b.add(lib.Integrator(0.0, name="ref"))
    err = b.add(lib.Adder(2, operators="+-", name="err"))
    sq = b.add(lib.Power(2.0, name="sq"))
    cost = b.add(lib.Integrator(0.0, name="cost"))
    b.connect(src.output_ports[0], gain_a.input_ports[0])
    b.connect(gain_a.output_ports[0], x.input_ports[0])
    b.connect(src.output_ports[0], ref.input_ports[0])
    gain_s = b.add(lib.Gain(params["S"], name="gain_s"))
    if product_only:
        b.connect(x.output_ports[0], gain_s.input_ports[0])
        b.connect(gain_s.output_ports[0], err.input_ports[0])
        b.connect(ref.output_ports[0], err.input_ports[1])
    else:
        one = b.add(lib.Constant(1.0, name="one"))
        z = b.add(lib.Integrator(0.0, name="z"))
        y = b.add(lib.Adder(2, name="y"))
        z_ref = b.add(lib.Integrator(0.0, name="z_ref"))
        data = b.add(lib.Adder(2, name="data"))
        b.connect(one.output_ports[0], gain_s.input_ports[0])
        b.connect(gain_s.output_ports[0], z.input_ports[0])
        b.connect(x.output_ports[0], y.input_ports[0])
        b.connect(z.output_ports[0], y.input_ports[1])
        b.connect(one.output_ports[0], z_ref.input_ports[0])
        b.connect(ref.output_ports[0], data.input_ports[0])
        b.connect(z_ref.output_ports[0], data.input_ports[1])
        b.connect(y.output_ports[0], err.input_ports[0])
        b.connect(data.output_ports[0], err.input_ports[1])
    b.connect(err.output_ports[0], sq.input_ports[0])
    b.connect(sq.output_ports[0], cost.input_ports[0])
    diagram = b.build(parameters=params)

    class Model(Optimizable):
        def optimizable_params(self, ctx):
            return {"a": ctx.parameters["a"], "S": ctx.parameters["S"]}

        def objective_from_context(self, ctx):
            return cost.output_ports[0].eval(ctx)

        def prepare_context(self, ctx, p):
            return ctx.with_parameters(p)

    return Model(
        diagram,
        diagram.create_context(),
        params_0={"a": 1.3, "S": 1.2},
        sim_t_span=(0.0, 10.0),
        sim_options=SimulatorOptions(max_major_steps=1),
    )


@pytest.fixture
def product_only_gains():
    """Gains ``a`` and ``S`` that the objective sees only as ``S * a``."""
    return _gain_pair_fit(product_only=True)


@pytest.fixture
def separable_gains():
    """Gains ``a`` and ``S`` that the objective sees separately."""
    return _gain_pair_fit(product_only=False)
