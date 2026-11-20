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
  the job seed fills in the blocks that would otherwise draw entropy. The
  exception is a block built with ``fold_in_batch_index=True``, which asks
  for a stream of its own in each member of a batch: the job seed is what
  tells one member from another, so it seeds that block too.

Batches (:func:`~jaxonomy.simulation.simulate_batch`):

* Member ``i`` of a batch run with job seed ``N`` runs with the job seed
  :func:`member_seed` ``(N, i)``: ``N`` itself for member 0, otherwise the
  first eight bytes (little-endian, masked to 63 bits) of the BLAKE3 digest
  of the canonical JSON ``{"index": i, "scope": "member", "seed": N}``.
  Each member's seed is computed directly from ``(N, i)``, so
  ``simulate(..., seed=member_seed(N, i))`` with the member's parameter
  values replays that member alone, bit for bit, without drawing the
  others.
* Without a job seed, a block built with ``fold_in_batch_index=True`` and
  a seed ``a`` of its own starts member ``i`` from ``member_seed(a, i)``:
  member 0 draws what the block draws when the model runs alone, and the
  block built with ``seed=member_seed(a, i)`` replays member ``i``. Such a
  block without a seed draws a fresh seed from ``numpy.random`` for each
  member after the first, as it does for itself.
* A manifest (``record_provenance=True``), a batch member's and its replay's
  alike, names in ``random_seeds`` the seed of each random block and where
  it came from: the job seed, the author, the author's seed folded with the
  member index, or entropy (:func:`describe_seeds`).
"""

from __future__ import annotations

import warnings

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
    "describe_seeds",
    "initial_random_states",
    "UnseededRandomBlockError",
    "UnseededRandomWarning",
    "derive_block_seed",
    "member_seed",
    "seed_context",
    "unseeded_random_blocks",
]

MAX_JOB_SEED = 2**63 - 1
"""Largest job seed; a seed is a non-negative integer of at most 63 bits."""

_BLOCK_SCOPE = "block"
_MEMBER_SCOPE = "member"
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
    # Built with ``fold_in_batch_index=True``: a stream per batch member.
    per_member: bool = False

    @property
    def takes_job_seed(self) -> bool:
        return self.unseeded or self.per_member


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


def member_seed(seed: int, index: int) -> int:
    """The job seed of member ``index`` of a batch run with job seed ``seed``.

    ``seed`` itself for member 0, so the first member of a batch is the model
    run alone with that seed; for any other member a non-negative 63-bit
    integer that is a pure function of ``(seed, index)`` (see the module
    docstring for the bytes hashed). Computed per index: replaying member
    ``i`` does not involve any other member.
    """
    seed = check_job_seed(seed)
    try:
        if isinstance(index, bool):
            raise TypeError
        index = operator.index(index)
    except TypeError:
        raise ValueError(
            f"a member index must be an integer, got {type(index).__name__}"
        ) from None
    if index < 0:
        raise ValueError(f"a member index must be non-negative, got {index}")
    if index == 0:
        return seed
    document = {"index": index, "scope": _MEMBER_SCOPE, "seed": seed}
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
                    per_member=bool(getattr(node, "_fold_in_batch_index", False)),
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


class UnseededRandomWarning(UserWarning):
    """A run's random blocks draw their seed from ``numpy.random``, so the run
    cannot be reproduced from its record (``warn_unseeded``)."""


def warn_unseeded(blocks: list[RandomBlock]) -> None:
    """Warn once if any of ``blocks`` is unseeded, naming them and the ways
    to seed them; ``require_seed=True`` makes it an error instead."""
    names = [block.name_path for block in blocks if block.unseeded]
    if names:
        warnings.warn(
            "simulate: this run has no seed and these random blocks draw theirs from "
            f"numpy.random, so it cannot be reproduced from its record: "
            f"{', '.join(names)}. Pass seed= to simulate, give each block a "
            "seed, or pass require_seed=True to refuse such a run.",
            UnseededRandomWarning,
            stacklevel=4,
        )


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
    """``context`` with every block of ``blocks`` that takes the job seed
    (unseeded, or a stream per batch member) started from ``seed``."""
    seed = check_job_seed(seed)
    for block in blocks:
        if block.takes_job_seed:
            context = _start_block(
                block, context, derive_block_seed(seed, block.block_id)
            )
    return context


def _own_seed(block: RandomBlock) -> int | None:
    """The seed ``block`` was built with, or ``None``."""
    param = block.system.static_parameters.get("seed")
    own = None if param is None else param.get()
    return None if own is None else int(own)


def describe_seeds(
    blocks: list[RandomBlock], seed: int | None = None, member: int | None = None
) -> dict:
    """``{name path: {"seed": s, "source": src}}`` for each of ``blocks``: the
    seed its initial state comes from in a run with job seed ``seed`` (as
    member ``member`` of a batch, if one), and where that seed came from.

    ``source`` is ``"job"`` (:func:`derive_block_seed` of the job seed and
    the block's id), ``"author"`` (the block's own seed), ``"fold_in"`` (a
    block with a stream per member, in a batch without a job seed:
    :func:`member_seed` of its own seed and the member index) or
    ``"entropy"`` (drawn from ``numpy.random``; ``s`` is ``None``).
    """
    described = {}
    for block in blocks:
        own = _own_seed(block)
        if seed is not None and block.takes_job_seed:
            source, value = "job", derive_block_seed(seed, block.block_id)
        elif block.per_member and member is not None and own is not None:
            source, value = "fold_in", member_seed(own, member)
        elif block.unseeded or (block.per_member and member is not None):
            source, value = "entropy", None
        else:
            source, value = "author", own
        described[block.name_path] = {"seed": value, "source": source}
    return described


def seed_member(
    blocks: list[RandomBlock], context: "ContextBase", index: int, seed: int | None
) -> "ContextBase":
    """``context`` started as member ``index`` of a batch with job seed ``seed``.

    With a job seed, :func:`apply_seed` under :func:`member_seed`
    ``(seed, index)``. Without one, only the blocks that ask for a stream per
    member move: each from :func:`member_seed` of its own seed.
    """
    if seed is not None:
        return apply_seed(blocks, context, member_seed(seed, index))
    if index == 0:
        return context
    import numpy as np

    for block in blocks:
        if not block.per_member:
            continue
        own = _own_seed(block)
        if own is None:
            block_seed = int(np.random.randint(0, 2**31 - 1, dtype=np.int64))
        else:
            block_seed = member_seed(own, index)
        context = _start_block(block, context, block_seed)
    return context


def _start_block(block: RandomBlock, context: "ContextBase", block_seed: int):
    """``context`` with ``block`` started from ``block_seed``."""
    system_id = block.system.system_id
    leaf_context = context[system_id]
    old = leaf_context.discrete_state
    new = block.system.rng_state_for_seed(block_seed)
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
    return _refresh_cached_outputs(block.system, context)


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
