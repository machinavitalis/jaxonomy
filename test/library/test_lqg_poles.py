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
