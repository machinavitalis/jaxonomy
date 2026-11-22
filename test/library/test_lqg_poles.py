# SPDX-License-Identifier: MIT

"""An LQG block names its observer's and its regulator's poles.

With the process-noise input ``G`` left as the identity (noise on every
state), a mechanical plant's observer can come out slower than its
regulator; ``observer_poles`` and ``regulator_poles`` let a design check it,
and a ``G`` of the input columns moves the slow pair.
"""

import numpy as np
import pytest

from jaxonomy import library as lib

pytestmark = pytest.mark.minimal

# A double integrator: position and velocity, force in, position measured.
A = np.array([[0.0, 1.0], [0.0, 0.0]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
D = np.zeros((1, 1))


def _lqg(**kw):
    return lib.LinearQuadraticGaussian(
        A, B, C, D, Qn=np.eye(kw.pop("nw", 2)) * 10.0, Rn=np.eye(1) * 1e-4,
        Qc=np.eye(2), Rc=np.eye(1), name="lqg", **kw,
    )


def test_the_block_names_its_observer_and_regulator_poles():
    lqg = _lqg()
    np.testing.assert_allclose(np.sort_complex(lqg.observer_poles),
                               np.sort_complex(np.linalg.eigvals(A - lqg.L @ C)))
    np.testing.assert_allclose(np.sort_complex(lqg.regulator_poles),
                               np.sort_complex(np.linalg.eigvals(A - B @ lqg.K)))
    assert np.all(lqg.observer_poles.real < 0) and np.all(lqg.regulator_poles.real < 0)


def test_noise_through_the_input_moves_the_observer():
    identity, through_b = _lqg(), _lqg(G=B, nw=1)
    assert not np.allclose(np.sort_complex(identity.observer_poles),
                           np.sort_complex(through_b.observer_poles))


# A cart-pole linearised upright: cart position, pole angle and their rates,
# a force on the cart, both positions measured.
_M, _m, _l, _g = 1.0, 0.1, 0.5, 9.81
CP_A = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                 [0, -_m * _g / _M, 0, 0], [0, (_M + _m) * _g / (_M * _l), 0, 0]], dtype=float)
CP_B = np.array([[0.0], [0.0], [1 / _M], [-1 / (_M * _l)]])
CP_C = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


def _cartpole_lqg(**kw):
    return lib.LinearQuadraticGaussian(
        CP_A, CP_B, CP_C, np.zeros((2, 1)), Qn=kw.pop("Qn", 10.0 * np.eye(4)),
        Rn=1e-4 * np.eye(2), Qc=np.diag([1.0, 10.0, 1.0, 1.0]), Rc=0.1 * np.eye(1),
        name="lqg", **kw,
    )


def test_the_identity_noise_default_warns_where_it_leaves_the_observer_slower():
    """With noise on every state the observer's slowest pair sits at -1.0, under
    the regulator's slowest pole at -1.24: the block says so and names G=B."""
    with pytest.warns(UserWarning, match=r"observer.*is slower than the regulator") as caught:
        lqg = _cartpole_lqg()
    text = str(caught[0].message)
    assert "'lqg'" in text and "G=B" in text
    slow_obs = np.min(-lqg.observer_poles.real)
    slow_reg = np.min(-lqg.regulator_poles.real)
    assert slow_obs < slow_reg
    assert f"{-slow_obs:.3g}" in text and f"{-slow_reg:.3g}" in text


def test_a_given_noise_input_is_the_designers_choice_and_does_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        through_b = _cartpole_lqg(G=CP_B, Qn=10.0 * np.eye(1))
        # The identity given explicitly is a choice too, and keeps its gains.
        given = _cartpole_lqg(G=np.eye(4))
    assert np.min(-through_b.observer_poles.real) > np.min(-through_b.regulator_poles.real)
    with pytest.warns(UserWarning):
        default = _cartpole_lqg()
    np.testing.assert_array_equal(given.L, default.L)  # the default's gains are unchanged
    np.testing.assert_array_equal(given.K, default.K)


def test_the_identity_default_warns_where_its_observer_is_not_twice_as_fast():
    """The double integrator's observer, at -1.0, is barely faster than its
    regulator (-0.87): under the usual rule of two to ten times."""
    with pytest.warns(UserWarning, match=r"is not 2 times as fast as the regulator"):
        _lqg()


def test_the_identity_default_stays_quiet_where_its_observer_is_twice_as_fast():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lqg = lib.LinearQuadraticGaussian(
            A, B, C, D, Qn=np.eye(2) * 10.0, Rn=np.eye(1) * 1e-4,
            Qc=0.01 * np.eye(2), Rc=np.eye(1), name="lqg",
        )  # a gentler regulator, at about -0.22
    assert np.min(-lqg.observer_poles.real) >= 2.0 * np.min(-lqg.regulator_poles.real)
