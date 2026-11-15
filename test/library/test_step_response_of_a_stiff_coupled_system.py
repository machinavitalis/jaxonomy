# SPDX-License-Identifier: MIT

"""``step_response`` and ``impulse_response`` stay finite and exact on a
stable system whose state matrix is strongly coupled.

``A = [[-1, 1e6], [0, -2]]``, ``B = C = ones``, ``D = 0``: the eigenvalues
are -1 and -2, but ``‖A t‖`` reaches 1.5e6 on a 1.5 s grid, beyond the
squarings ``jax.scipy.linalg.expm`` sizes from it (it returned NaN from
0.5 s). With ``x2 = (1 - e^{-2t}) / 2`` and ``x1' = -x1 + 1e6 x2 + 1``, the
step response ``y = x1 + x2`` and the impulse response ``y' `` have closed
forms.
"""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.signal

from jaxonomy.library import LinearizedSystem, impulse_response, step_response

A = np.array([[-1.0, 1e6], [0.0, -2.0]])
B, C, D = np.ones((2, 1)), np.ones((1, 2)), np.zeros((1, 1))
T = np.linspace(0.0, 1.5, 1501)


def _step(t):
    x2 = (1.0 - np.exp(-2 * t)) / 2
    x1 = (1.0 + 5e5) * (1.0 - np.exp(-t)) + 5e5 * (np.exp(-2 * t) - np.exp(-t))
    return x1 + x2


def _impulse(t):
    return (1.0 + 5e5) * np.exp(-t) - 1e6 * np.exp(-2 * t) + 5e5 * np.exp(-t) + np.exp(-2 * t)


def _system(a=A):
    return LinearizedSystem(A=a, B=B, C=C, D=D, operating_point={})


def test_the_step_response_of_a_stiff_coupled_system_is_finite_and_exact():
    y = np.asarray(step_response(_system(), T))[:, 0, 0]
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y[1:], _step(T[1:]), rtol=1e-6)
    _, y_scipy = scipy.signal.step(scipy.signal.lti(A, B, C, D), T=T)
    np.testing.assert_allclose(y[1:], y_scipy[1:], rtol=1e-6)


def test_the_impulse_response_of_a_stiff_coupled_system_is_finite_and_exact():
    y = np.asarray(impulse_response(_system(), T))[:, 0, 0]
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y, _impulse(T), rtol=1e-6, atol=1e-6 * np.max(np.abs(_impulse(T))))


def test_the_stiff_step_response_differentiates_through_A():
    def final(a12):
        a = jnp.asarray(A).at[0, 1].set(a12)
        return step_response(_system(a), 1.5)[0, 0]

    g = float(jax.grad(final)(1e6))
    h = 1e3
    fd = (float(final(1e6 + h)) - float(final(1e6 - h))) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-5)
