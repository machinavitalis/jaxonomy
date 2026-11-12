# SPDX-License-Identifier: MIT

"""``discretize(linsys, dt, method='tustin')`` — bilinear (Tustin)
discretization, with optional frequency prewarping.

Checked against ``scipy.signal.cont2discrete`` ('bilinear' and 'gbt' with
alpha = 0.5) on SISO and MIMO systems; prewarping by its defining property
(the discrete frequency response equals the continuous one at the prewarp
frequency) and against the closed form for a first-order lag.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import cont2discrete, ss2tf

from jaxonomy import discretize
from jaxonomy.library import LinearizedSystem
from jaxonomy.library.linearization_workflow import frequency_response


def _linsys(A, B, C, D) -> LinearizedSystem:
    return LinearizedSystem(
        A=jnp.asarray(A, dtype=jnp.float64),
        B=jnp.asarray(B, dtype=jnp.float64),
        C=jnp.asarray(C, dtype=jnp.float64),
        D=jnp.asarray(D, dtype=jnp.float64),
        operating_point={},
    )


def _first_order(a=1.0):
    """G(s) = a / (s + a)."""
    return np.array([[-a]]), np.array([[a]]), np.array([[1.0]]), np.array([[0.0]])


def _second_order(wn=4.0, zeta=0.1):
    """Lightly damped resonance with a direct feedthrough term."""
    A = np.array([[0.0, 1.0], [-wn**2, -2.0 * zeta * wn]])
    B = np.array([[0.0], [wn**2]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.2]])
    return A, B, C, D


def _mimo():
    """Three states, two inputs, two outputs, full feedthrough."""
    A = np.array([[-1.0, 2.0, 0.0], [-2.0, -1.0, 0.5], [0.0, 0.3, -4.0]])
    B = np.array([[1.0, 0.0], [0.0, 2.0], [0.5, -1.0]])
    C = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -2.0]])
    D = np.array([[0.1, 0.0], [0.3, -0.2]])
    return A, B, C, D


def _assert_matches_scipy(sys, dt, scipy_method, **scipy_kwargs):
    A, B, C, D = sys
    Ad, Bd, Cd, Dd, dt_ref = cont2discrete((A, B, C, D), dt, method=scipy_method, **scipy_kwargs)
    d = discretize(_linsys(A, B, C, D), dt, method="tustin")
    assert d.dt == pytest.approx(dt_ref)
    np.testing.assert_allclose(np.asarray(d.A), Ad, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(d.B), Bd, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(d.C), Cd, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(d.D), Dd, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("make", [_first_order, _second_order], ids=["first_order", "second_order"])
def test_tustin_matches_scipy_bilinear_siso(make):
    _assert_matches_scipy(make(), 0.05, "bilinear")
    _assert_matches_scipy(make(), 0.05, "gbt", alpha=0.5)


def test_tustin_matches_scipy_bilinear_mimo():
    _assert_matches_scipy(_mimo(), 0.02, "bilinear")
    _assert_matches_scipy(_mimo(), 0.02, "gbt", alpha=0.5)


def test_tustin_accepts_the_reported_call():
    lin = LinearizedSystem(
        A=np.array([[-1.0]]),
        B=np.array([[1.0]]),
        C=np.array([[1.0]]),
        D=np.array([[0.0]]),
        operating_point={},
    )
    d = discretize(lin, 0.01, method="tustin")
    # Tustin maps the pole s = -1 to z = (1 - dt/2) / (1 + dt/2).
    np.testing.assert_allclose(float(d.A[0, 0]), (1 - 0.005) / (1 + 0.005), rtol=1e-14)
    assert d.dt == pytest.approx(0.01)


def _response(linsys, w):
    return np.asarray(frequency_response(linsys, jnp.array([w])).response[0])


@pytest.mark.parametrize(
    "make, dt, w0",
    [(_second_order, 0.1, 4.0), (_mimo, 0.05, 20.0)],
    ids=["second_order_at_resonance", "mimo"],
)
def test_tustin_prewarp_matches_continuous_response_at_prewarp_frequency(make, dt, w0):
    lin = _linsys(*make())
    exact = _response(lin, w0)

    warped = discretize(lin, dt, method="tustin", prewarp_frequency=w0)
    # The returned system samples at dt; only the frequency mapping changes.
    assert warped.dt == pytest.approx(dt)
    np.testing.assert_allclose(_response(warped, w0), exact, rtol=1e-10, atol=1e-12)

    # Without prewarping the bilinear map compresses frequencies, so the
    # response at w0 is off — the property above is not vacuous.
    plain = discretize(lin, dt, method="tustin")
    assert np.max(np.abs(_response(plain, w0) - exact)) > 1e-3 * np.max(np.abs(exact))


def test_tustin_prewarp_first_order_matches_closed_form():
    """G(s) = a/(s + a) with s = k (z - 1)/(z + 1), k = w0 / tan(w0 dt / 2):
    G_d(z) = a (z + 1) / ((k + a) z + (a - k))."""
    a, dt, w0 = 3.0, 0.2, 5.0
    k = w0 / np.tan(w0 * dt / 2)
    d = discretize(_linsys(*_first_order(a)), dt, method="tustin", prewarp_frequency=w0)

    num, den = ss2tf(np.asarray(d.A), np.asarray(d.B), np.asarray(d.C), np.asarray(d.D))
    np.testing.assert_allclose(num[0] / den[0], np.array([a, a]) / (k + a), rtol=1e-12)
    np.testing.assert_allclose(den / den[0], [1.0, (a - k) / (k + a)], rtol=1e-12)
    np.testing.assert_allclose(float(d.A[0, 0]), (k - a) / (k + a), rtol=1e-12)


def test_tustin_prewarp_approaches_plain_tustin_as_frequency_goes_to_zero():
    """k = w0 / tan(w0 dt / 2) -> 2 / dt as w0 -> 0."""
    lin = _linsys(*_second_order())
    plain = discretize(lin, 0.1, method="tustin")
    warped = discretize(lin, 0.1, method="tustin", prewarp_frequency=1e-6)
    for name in "ABCD":
        np.testing.assert_allclose(
            np.asarray(getattr(warped, name)), np.asarray(getattr(plain, name)), rtol=1e-9, atol=1e-12
        )


def test_tustin_preserves_stability():
    lin = _linsys(*_mimo())
    assert lin.is_stable
    assert discretize(lin, 0.5, method="tustin").is_stable


def test_tustin_is_differentiable_through_dt_and_prewarp_frequency():
    """For a = 1: A_d = (2 - dt) / (2 + dt) ⇒ dA_d/ddt = -4 / (2 + dt)²."""
    lin = _linsys(*_first_order(1.0))
    dt = 0.1
    grad = float(jax.grad(lambda h: discretize(lin, h, method="tustin").A[0, 0])(jnp.asarray(dt)))
    np.testing.assert_allclose(grad, -4.0 / (2.0 + dt) ** 2, rtol=1e-12)

    def pole(w0):
        return discretize(lin, dt, method="tustin", prewarp_frequency=w0).A[0, 0]

    w0, h = 5.0, 1e-6
    fd = (float(pole(w0 + h)) - float(pole(w0 - h))) / (2 * h)
    np.testing.assert_allclose(float(jax.grad(pole)(jnp.asarray(w0))), fd, rtol=1e-6)


def test_prewarp_frequency_must_lie_below_nyquist():
    lin = _linsys(*_first_order())
    dt = 0.1
    for bad in (0.0, -1.0, np.pi / dt, 2 * np.pi / dt):
        with pytest.raises(ValueError, match="prewarp_frequency"):
            discretize(lin, dt, method="tustin", prewarp_frequency=bad)


def test_prewarp_frequency_is_refused_for_other_methods():
    lin = _linsys(*_first_order())
    for method in ("zoh", "euler"):
        with pytest.raises(ValueError, match="only applies to method='tustin'"):
            discretize(lin, 0.1, method=method, prewarp_frequency=1.0)


def test_unknown_method_error_lists_tustin():
    with pytest.raises(ValueError, match="'zoh', 'euler' or 'tustin'"):
        discretize(_linsys(*_first_order()), 0.1, method="rk4")


def test_tustin_diagram_path_matches_linsys_path():
    """The diagram-level call linearizes first, then routes through Tustin."""
    from jaxonomy import library, linearize

    A, B, C, D = _second_order()
    plant = library.LTISystem(A=A, B=B, C=C, D=D, name="plant")
    plant.input_ports[0].fix_value(jnp.zeros(1))
    ctx = plant.create_context()
    via_diagram = discretize(plant, 0.05, method="tustin", base_context=ctx)
    via_linsys = discretize(linearize(plant, ctx), 0.05, method="tustin")
    for name in "ABCD":
        np.testing.assert_allclose(
            np.asarray(getattr(via_diagram, name)), np.asarray(getattr(via_linsys, name)), rtol=1e-12
        )
