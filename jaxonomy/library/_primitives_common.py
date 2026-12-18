# SPDX-License-Identifier: MIT

"""Internal helpers shared by all primitive category modules.

These were originally module-level helpers in ``primitives.py``. They are
imported by every split module and re-exported via the ``primitives.py``
re-export hub for backward compatibility.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

from ..logging import logger
from ..framework.error import ErrorCollector
from ..framework import (
    LeafSystem,
    ShapeMismatchError,
    DtypeMismatchError,
    DependencyTicket,
)
from ..backend import numpy_api as npa
from ..lazy_loader import LazyLoader

def prng_key(seed: int):
    """The key ``jax.random.PRNGKey(seed)`` makes with x64 enabled, at any precision.

    ``PRNGKey`` drops the high 32 bits of a seed while ``jax_enable_x64`` is
    off, so one seed would start two different streams depending on the
    precision a run is set to. A seed in ``[0, 2**64)`` is split into its two
    32-bit words here instead; the result is the key ``PRNGKey`` returns with
    x64 on, and the same one with it off. Any other seed goes to ``PRNGKey``.
    """
    import jax
    import jax.numpy as jnp

    seed = int(seed)
    if 0 <= seed < 2**64:
        return jnp.array([seed >> 32, seed & 0xFFFFFFFF], dtype=jnp.uint32)
    return jax.random.PRNGKey(seed)


if TYPE_CHECKING:
    from jax import lax as jax_lax
    from ..framework.port import OutputPort
    from ..backend.typing import Array
else:
    jax_lax = LazyLoader("jax_lax", globals(), "jax.lax")




def _stop_gradient(x):
    """Backend-aware ``lax.stop_gradient``.

    Under the JAX backend this delegates to ``jax.lax.stop_gradient`` so
    JAX's autodiff machinery treats ``x`` as a constant. Under the numpy
    backend (or for any non-JAX array) this is the identity, preserving
    the input dtype/shape exactly so byte-equivalence with the legacy
    numpy code-path is maintained.
    """
    # Avoid an eager jax import on the numpy backend by checking the
    # array's module first.  jax tracers and DeviceArrays both live in
    # the ``jax`` package; numpy arrays do not.
    mod = type(x).__module__
    if mod.startswith("jax") or mod.startswith("jaxlib"):
        return jax_lax.stop_gradient(x)
    return x



def check_state_type(
    sys: LeafSystem,
    inp_data: Array,
    state_data: Array,
    error_collector: ErrorCollector = None,
) -> None:
    """Check that the state type of a block matches the type of an input port."""
    inp_data = npa.asarray(inp_data)
    state_data = npa.asarray(state_data)

    with ErrorCollector.context(error_collector):
        if inp_data.shape != state_data.shape:
            logger.debug(
                "System %s shape mismatch, %s != %s",
                sys.system_id,
                inp_data.shape,
                state_data.shape,
            )
            raise ShapeMismatchError(
                system=sys,
                expected_shape=state_data.shape,
                actual_shape=inp_data.shape,
            )
        if inp_data.dtype != state_data.dtype:
            logger.debug(
                "System %s dtype mismatch, %s != %s",
                sys.system_id,
                inp_data.dtype,
                state_data.dtype,
            )
            raise DtypeMismatchError(
                system=sys,
                expected_dtype=state_data.dtype,
                actual_dtype=inp_data.dtype,
            )


def is_discontinuity(port: OutputPort) -> bool:
    """Does this signal represent a discontinuous input to an ODE?"""
    signal_is_continuous = port.tracker.depends_on(
        [DependencyTicket.time, DependencyTicket.xc]
    )
    if not signal_is_continuous:
        return False
    port_is_ode_rhs = port.tracker.is_prerequisite_of([DependencyTicket.xcdot])
    return signal_is_continuous and port_is_ode_rhs


def require_period_or_steps(block_name, dt, at_steps):
    """The sample time a discrete block needs: ``dt``, or ``at_steps=True``.

    A block with a period of its own updates at it.  A block whose update does
    not read the period may instead update at every major step of the run
    (``at_steps=True``, as ``Memory`` does), for a model whose sample time is
    inherited and has no fixed step.  The two are exclusive, and a block with
    neither has no update time at all.
    """
    from ..framework.error import BlockParameterError

    if at_steps and dt is not None:
        raise BlockParameterError(
            f"{block_name}: at_steps=True and dt={dt!r} are exclusive; the block "
            "updates at every major step, or at its period"
        )
    if not at_steps and dt is None:
        raise BlockParameterError(
            f"{block_name} has no sample time: give a dt, or at_steps=True to "
            "update it at every major step of the run"
        )
