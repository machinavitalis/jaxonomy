# SPDX-License-Identifier: MIT

"""A training and a tuning report each iteration as it runs.

``train_policy`` (both the policy-gradient one and the DPC one) and
``tune_parameters`` take an optional ``callback(iteration, loss)``, called
after each iteration with its number, from 1, and the loss it reports for
it, so a caller can show progress while the loop runs.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import train_policy, tune_parameters

pytestmark = pytest.mark.minimal


def test_train_policy_reports_each_iteration():
    seen = []
    result = train_policy(
        lambda p: jnp.sum((p - 3.0) ** 2), jnp.zeros(2), iterations=5,
        learning_rate=0.1, callback=lambda i, loss: seen.append((i, loss)),
    )
    assert [i for i, _ in seen] == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal([loss for _, loss in seen], result.losses)


def test_a_dpc_training_reports_each_iteration():
    from jaxonomy.control.dpc import train_policy as dpc_train_policy

    seen = []
    result = dpc_train_policy(
        lambda p, x0, ref: jnp.sum((p - ref) ** 2), jnp.zeros(()), jnp.zeros(1),
        jnp.ones(1), n_iters=4, callback=lambda i, loss: seen.append((i, loss)),
    )
    assert [i for i, _ in seen] == [1, 2, 3, 4]
    np.testing.assert_array_equal([loss for _, loss in seen], result.loss_history)


def test_tune_parameters_reports_each_iteration_and_keeps_its_history():
    b = jaxonomy.DiagramBuilder()
    k = b.add(lib.Constant(1.0, name="k"))
    x = b.add(lib.Integrator(0.0, name="x"))
    b.connect(k.output_ports[0], x.input_ports[0])
    d = b.build()

    def set_params(ctx, p):
        return ctx.with_subcontext(k.system_id, ctx[k.system_id].with_parameter("value", p["v"]))

    seen = []
    result = tune_parameters(
        d, d.create_context(), (0.0, 1.0), {"v": 0.0}, set_params,
        objective_fn=lambda ctx: (ctx[x.system_id].continuous_state - 2.0) ** 2,
        verbose=False, callback=lambda i, loss: seen.append((i, loss)),
    )
    assert result.history and seen == list(enumerate(result.history, start=1))
    assert [row["iteration"] for row in result.trace] == [i for i, _ in seen]
    assert result.history[-1] < 1e-12
