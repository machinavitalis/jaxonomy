# SPDX-License-Identifier: MIT

"""Job-level seeding: one seed reaches every random block.

A random block that is not given a ``seed`` draws one from ``numpy.random``
when its context is created, so two runs of the same model differ. Passing
``seed`` to :func:`~jaxonomy.simulate` (or calling :func:`seed_context`)
replaces the initial random state of each such block with one derived from
the job seed and the block's id, so the run is a function of the model and
that one integer.

* A block's id is the id of its node in the model document: its ``ui_id``
  where it has one, otherwise the id the exporter would write for it
  (derived from the name path). Ids of the blocks inside groups are joined
  with ``/``. Renaming a block that came from a document does not change
  its stream; a diagram built in Python and the same diagram exported and
  reloaded draw the same streams.
* The block seed is the first eight bytes (little-endian) of the BLAKE3
  digest of the canonical JSON ``{"index": <block id>, "scope": "block",
  "seed": <job seed>}``, masked to 63 bits so it is a non-negative
  ``int64``: for job seed 42 and block id ``"Gain_1"`` the hashed bytes
  are ``{"index":"Gain_1","scope":"block","seed":42}``. The digest is
  pinned, not picked by what is importable, because the algorithm decides
  the seed; the blocks turn the seed into a PRNG key through its two
  32-bit words, so the key does not depend on ``jax_enable_x64`` either.
* A block the author seeded (``seed=`` or ``with_key``) keeps its seed:
  the job seed fills in the blocks that would otherwise draw entropy.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp

from ..framework.diagram import Diagram
from ..framework.error import JaxonomyError
from ..framework.port import OutputPort
from ..framework.system_base import UpstreamEvalError
from .canonical import canonical_dumps, digest

if TYPE_CHECKING:
    from ..framework import ContextBase, SystemBase

__all__ = [
    "MAX_JOB_SEED",
    "initial_random_states",
    "UnseededRandomBlockError",
    "derive_block_seed",
    "seed_context",
    "unseeded_random_blocks",
]

MAX_JOB_SEED = 2**63 - 1
"""Largest job seed; a seed is a non-negative integer of at most 63 bits."""

_BLOCK_SCOPE = "block"
_BLOCK_SEED_ALGORITHM = "blake3"
_BLOCK_SEED_BYTES = 8
_BLOCK_SEED_MASK = (1 << 63) - 1


class UnseededRandomBlockError(JaxonomyError):
    """A run that must be reproducible contains a block that draws entropy.

    Raised by ``simulate(..., require_seed=True)`` when no ``seed`` is given
    and a random block was not seeded by its author.
    """


class RandomBlock(NamedTuple):
    system: "SystemBase"
    block_id: str
    name_path: str
    unseeded: bool


def check_job_seed(seed: Any) -> int:
    """``seed`` as an ``int``, or the ``ValueError`` that says what a seed is.

    ``ValueError`` for a wrong type too: ``simulate`` re-wraps any other
    exception type as a ``SimulationError``.
    """
    try:
        if isinstance(seed, bool):
            raise TypeError
        value = operator.index(seed)
    except TypeError:
        raise ValueError(
            f"seed must be an integer, got {type(seed).__name__}: a float, a "
            "bool or a traced value cannot be hashed into a block seed"
        ) from None
    if not 0 <= value <= MAX_JOB_SEED:
        raise ValueError(f"seed must be in [0, 2**63 - 1], got {value}")
    return value


def derive_block_seed(seed: int, block_id: str) -> int:
    """The seed of the block ``block_id`` under the job seed ``seed``.

    A non-negative 63-bit integer that is a pure function of its two
    arguments: the same on every host, process and precision setting.
    """
    document = {"index": block_id, "scope": _BLOCK_SCOPE, "seed": check_job_seed(seed)}
    raw = digest(
        canonical_dumps(document, algorithm=_BLOCK_SEED_ALGORITHM),
        algorithm=_BLOCK_SEED_ALGORITHM,
    )
    return int.from_bytes(raw[:_BLOCK_SEED_BYTES], "little") & _BLOCK_SEED_MASK


def find_random_blocks(system: "SystemBase") -> list[RandomBlock]:
    """The blocks of ``system`` that hold an initial random state.

    Call this on the tree as built: flattening re-parents the leaves and
    changes the name paths the ids are derived from.
    """
    def has_random_block(node: "SystemBase") -> bool:
        if isinstance(node, Diagram):
            return any(has_random_block(child) for child in node.nodes)
        return hasattr(node, "rng_state_for_seed")

    if not has_random_block(system):
        return []

    # The exporter's own derivation, so that an id here is the id of the node
    # the block exports as. Imported late: the serialization package pulls in
    # the whole block library.
    from ..dashboard.serialization.to_model_json import _derive_uuid

    found: list[RandomBlock] = []

    def visit(node: "SystemBase", path: tuple[str, ...], ids: tuple[str, ...]):
        level = node.ui_id or _derive_uuid(*path, node.name)
        if isinstance(node, Diagram):
            for child in node.nodes:
                visit(child, (*path, node.name), (*ids, level))
        elif hasattr(node, "rng_state_for_seed"):
            found.append(
                RandomBlock(
                    system=node,
                    block_id="/".join((*ids, level)),
                    name_path=node.name_path_str,
                    unseeded=bool(getattr(node, "unseeded", False)),
                )
            )

    if isinstance(system, Diagram):
        for child in system.nodes:
            visit(child, (system.name,), ())
    else:
        visit(system, (), ())
    return found


def unseeded_random_blocks(system: "SystemBase") -> list[str]:
    """Name paths of the random blocks that draw their seed from entropy."""
    return [block.name_path for block in find_random_blocks(system) if block.unseeded]


def require_seeded(blocks: list[RandomBlock]) -> None:
    """Raise :class:`UnseededRandomBlockError` if any of ``blocks`` is unseeded."""
    names = [block.name_path for block in blocks if block.unseeded]
    if names:
        raise UnseededRandomBlockError(
            "no seed was given and these random blocks draw theirs from "
            f"numpy.random: {', '.join(names)}. Pass seed= to simulate, or "
            "give each block an explicit seed."
        )


def apply_seed(
    blocks: list[RandomBlock], context: "ContextBase", seed: int
) -> "ContextBase":
    """``context`` with every unseeded block of ``blocks`` started from ``seed``."""
    seed = check_job_seed(seed)
    for block in blocks:
        if not block.unseeded:
            continue
        system_id = block.system.system_id
        leaf_context = context[system_id]
        old = leaf_context.discrete_state
        new = block.system.rng_state_for_seed(derive_block_seed(seed, block.block_id))
        if jax.tree_util.tree_structure(new) != jax.tree_util.tree_structure(old):
            raise TypeError(
                f"the random state of {block.name_path} changed structure when "
                "it was seeded"
            )
        # Keep the dtypes the block's context was created with.
        new = jax.tree_util.tree_map(
            lambda n, o: jnp.asarray(n, dtype=jnp.asarray(o).dtype), new, old
        )
        context = context.with_subcontext(
            system_id, leaf_context.with_discrete_state(new)
        )
        context = _refresh_cached_outputs(block.system, context)
    return context


def _refresh_cached_outputs(system: "SystemBase", context: "ContextBase"):
    """Bring a block's sample-and-hold outputs in line with its new state.

    Creating a context evaluates each held output once, from the state the
    block had then; left alone, the entry would carry the random draw the
    seed replaced into the first step-size estimate of the solver, which is
    enough to move a result in its sixth digit from run to run.
    """
    for callback in system.callbacks:
        index = callback.cache_index
        if index is None:
            continue
        if isinstance(callback, OutputPort):
            if callback.event is None:
                continue
            evaluate = callback.event.callback
        else:
            evaluate = callback.eval
        try:
            fresh = evaluate(context).cache[index]
        except UpstreamEvalError:
            continue
        leaf_context = context[system.system_id]
        fresh = jax.tree_util.tree_map(
            lambda n, o: jnp.asarray(n, dtype=jnp.asarray(o).dtype),
            fresh,
            leaf_context.state.cache[index],
        )
        context = context.with_subcontext(
            system.system_id, leaf_context.with_cached_value(index, fresh)
        )
    return context


def seed_context(
    system: "SystemBase", context: "ContextBase", seed: int
) -> "ContextBase":
    """``context`` with the random blocks of ``system`` seeded from ``seed``.

    What ``simulate(..., seed=seed)`` does before it runs. Use it to seed a
    context for a runner that does not take ``seed`` itself.
    """
    return apply_seed(find_random_blocks(system), context, seed)


def initial_random_states(system: "SystemBase", context: "ContextBase") -> dict:
    """A canonical handle over each random block's initial state, by name
    path: where the run's randomness starts, whether the job seed or the
    block's own seed put it there."""
    import numpy as np

    from .canonical import canonical_handle

    states = {}
    for block in find_random_blocks(system):
        try:
            sub = context if block.system is system else context[block.system.system_id]
            leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(sub.discrete_state)]
            states[block.name_path] = canonical_handle(leaves)
        except (KeyError, TypeError, ValueError):
            continue
    return states
