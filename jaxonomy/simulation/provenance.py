# SPDX-License-Identifier: MIT

"""Provenance / reproducibility manifest (T-110 Phase 1).

Captures a snapshot of the environment, library versions, simulator
options, and a deterministic system fingerprint at the time
:func:`jaxonomy.simulate` is called.  The manifest is meant to be
attached to :class:`~jaxonomy.simulation.types.SimulationResults` so
that a recorded simulation can later be reproduced or its conditions
audited.

Default-off path is byte-equivalent: the manifest is gathered only when
``SimulatorOptions.record_provenance=True``.  Computation runs entirely
in Python before/after the JIT-traced ``_wrapped_simulate`` kernel —
nothing is captured inside the JAX trace.

Public surface:

* :class:`ProvenanceManifest` — frozen dataclass with ``to_dict()`` and
  ``to_json()`` serialisers.
* :func:`compute_provenance` — gather all fields from a system + options
  pair.
* :func:`system_fingerprint_document` — the JSON document whose canonical
  bytes ``manifest.system["hash"]`` digests.

The system fingerprint is a ``blake2b-256:<hex>`` handle over the
canonical bytes (:mod:`jaxonomy.simulation.canonical`) of a document that
holds every block's type and parameter values — dtype, shape and values,
or a digest of the bytes for large arrays — never a ``repr()``.
``ProvenanceManifest.fingerprint_algorithm`` names the form; manifests
written before it load as :data:`FINGERPRINT_ALGORITHM_LEGACY` and can be
recomputed for comparison with
``compute_provenance(..., fingerprint_algorithm=FINGERPRINT_ALGORITHM_LEGACY)``.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import json
import math
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Optional

from .canonical import (
    CANONICAL_FORM_VERSION,
    DEFAULT_ALGORITHM,
    canonical_dumps,
    canonical_handle,
    coerce,
    handle as _handle,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..framework import SystemBase
    from .types import SimulatorOptions


__all__ = [
    "FINGERPRINT_ALGORITHM",
    "FINGERPRINT_ALGORITHM_LEGACY",
    "MovedPart",
    "ProvenanceManifest",
    "ResultsWithProvenance",
    "bundle_results",
    "canonicalize_for_hash",
    "compute_provenance",
    "gather_git_info",
    "moved_parts",
    "system_fingerprint_document",
]


# ---------------------------------------------------------------------
# Canonical PyTree serialiser (T-110-followup-pytree-stable-hash)
# ---------------------------------------------------------------------
#
# ``json.dumps(..., sort_keys=True, default=repr)`` already gave us a
# Python-version-stable hash for primitive option fields, but:
#
# * ``repr(np.ndarray)`` truncates long arrays with ellipses and is not
#   guaranteed byte-stable across numpy releases.
# * ``repr(jax.Array)`` includes a device tag that flips between hosts
#   (``cuda:0`` vs ``cpu``) and across JAX versions.
# * Dataclass / NamedTuple ``repr`` includes the declaration order of
#   fields, so a cosmetic field re-order in a future Jaxonomy version
#   would silently break the hash even when semantics are unchanged.
#
# :func:`canonicalize_for_hash` walks a value and returns a structure
# composed only of ``(None, bool, int, float, str, list, dict)``.  By
# the time ``json.dumps(..., sort_keys=True)`` sees the structure,
# every dict key has been stringified and every container is sorted
# (for sets/frozensets) or ordered by declaration (for sequences),
# so the byte output is identical on Python 3.10 / 3.11 / 3.12 for
# the same input semantics.
#
# Canonical form per type (documented for external verifiers):
#
# * ``None / bool / int / str`` → unchanged.
# * ``float``                   → ``repr(float)`` (handles ``nan`` /
#                                 ``inf`` deterministically, since
#                                 ``json`` rejects them by default).
# * ``bytes / bytearray``       → ``["__bytes__", hex_digest]``.
# * ``list / tuple``            → ``["__seq__", [canon(x), ...]]``.
# * ``set / frozenset``         → ``["__set__", sorted_list_of_canon]``.
# * ``dict``                    → ``["__map__", sorted_kv_pairs]``
#                                 (key coerced to ``str`` first).
# * ``np.ndarray``              → ``["__ndarray__", shape, dtype_str,
#                                    sha256_of_tobytes]``.
# * jax ``Array``               → ``["__jax_array__", shape, dtype_str,
#                                    sha256_of_tobytes]``.
# * PRNG key array              → ``["__jax_prng_key__", shape,
#                                    dtype_str, sha256_of_tobytes]``
#                                 (detected by ``uint32`` dtype + the
#                                  conventional ``(2,)`` shape).
# * np / jax scalar dtype       → ``["__dtype__", str(dtype)]``.
# * Dataclass instance          → ``["__dataclass__", qualname,
#                                    sorted_field_dict]``.
# * NamedTuple instance         → ``["__namedtuple__", qualname,
#                                    sorted_field_dict]``.
# * Anything else               → ``["__repr__", repr(value)]``
#                                 (honest fallback for closures,
#                                 lambdas, JAX tracers, etc.).
#
# The fixed wrapper tags ensure two different value categories never
# collide just because they happen to canonicalise to similar nested
# shapes.

_HASH_TAG_BYTES = "__bytes__"
_HASH_TAG_SEQ = "__seq__"
_HASH_TAG_SET = "__set__"
_HASH_TAG_MAP = "__map__"
_HASH_TAG_NDARRAY = "__ndarray__"
_HASH_TAG_JAX_ARRAY = "__jax_array__"
_HASH_TAG_JAX_PRNG_KEY = "__jax_prng_key__"
_HASH_TAG_DTYPE = "__dtype__"
_HASH_TAG_DATACLASS = "__dataclass__"
_HASH_TAG_NAMEDTUPLE = "__namedtuple__"
_HASH_TAG_REPR = "__repr__"


def _is_namedtuple_instance(value: Any) -> bool:
    """Return ``True`` if ``value`` quacks like a ``typing.NamedTuple``.

    Duck-typing avoids importing ``typing.NamedTuple`` at module load
    time and stays compatible with both ``collections.namedtuple`` and
    ``typing.NamedTuple`` flavours.
    """
    return (
        isinstance(value, tuple)
        and hasattr(value, "_fields")
        and hasattr(value, "_asdict")
    )


def _qualname(value: Any) -> str:
    """Return ``module.qualname`` for a class instance, used as a stable
    identifier in the canonical form for dataclasses / NamedTuples."""
    cls = type(value)
    module = getattr(cls, "__module__", "") or ""
    qualname = getattr(cls, "__qualname__", cls.__name__)
    return f"{module}.{qualname}" if module else str(qualname)


def _array_digest(arr: Any) -> tuple[list[int], str, str]:
    """Return ``(shape_list, dtype_str, sha256_hex_of_bytes)`` for a
    numpy/JAX-like array.

    Falls back gracefully when ``tobytes`` is unavailable (extremely
    rare — every real ndarray-shaped value we care about has it).
    """
    try:
        import numpy as _np
        # ``np.asarray`` materialises JAX arrays without copying when
        # they live on the host, and forces a host copy otherwise — both
        # outcomes give us a deterministic byte stream.
        host = _np.asarray(arr)
        shape = [int(s) for s in host.shape]
        dtype_str = str(host.dtype)
        digest = hashlib.sha256(host.tobytes()).hexdigest()
        return shape, dtype_str, digest
    except Exception as exc:  # pragma: no cover - defensive
        return [], f"<error: {exc!r}>", ""


def canonicalize_for_hash(value: Any) -> Any:
    """Return a JSON-friendly canonical form of ``value`` for hashing.

    The output is composed exclusively of ``None``, ``bool``, ``int``,
    ``float``, ``str``, ``list``, and ``dict``, so ``json.dumps(
    canonicalize_for_hash(v), sort_keys=True)`` is byte-stable across
    Python 3.10 / 3.11 / 3.12 for any input whose runtime types are in
    the documented set above.  See the module-level comment for the
    full type → canonical-form mapping.
    """
    # --- primitives -------------------------------------------------
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        # ``repr(float)`` is byte-stable since 3.1 (PEP 3101 short repr)
        # and survives nan/inf, which raw json.dumps rejects.
        return ["__float__", repr(float(value))]
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return [_HASH_TAG_BYTES, hashlib.sha256(bytes(value)).hexdigest()]

    # --- numpy / jax arrays ----------------------------------------
    # We check arrays before generic sequences because ndarrays satisfy
    # ``__iter__`` but should not be treated as plain lists.
    try:
        import numpy as _np
        if isinstance(value, _np.ndarray):
            shape, dtype_str, digest = _array_digest(value)
            return [_HASH_TAG_NDARRAY, shape, dtype_str, digest]
        if isinstance(value, _np.generic):
            # 0-d numpy scalar — canonicalise its Python value + dtype.
            return [
                "__np_scalar__",
                str(value.dtype),
                canonicalize_for_hash(value.item()),
            ]
        if isinstance(value, _np.dtype):
            return [_HASH_TAG_DTYPE, str(value)]
    except Exception:  # pragma: no cover - numpy import failure shouldn't break the hash
        pass

    try:
        import jax
        if isinstance(value, jax.Array):
            shape, dtype_str, digest = _array_digest(value)
            # PRNG keys conventionally have ``uint32`` dtype + shape (2,)
            # in the legacy key format; we tag them separately so a
            # plain ``jnp.array([0, 0], dtype=uint32)`` doesn't collide
            # with an actual PRNG key (which it semantically is anyway
            # under that representation — the tag is purely for human
            # readability of the canonical form).
            tag = (
                _HASH_TAG_JAX_PRNG_KEY
                if dtype_str == "uint32" and shape == [2]
                else _HASH_TAG_JAX_ARRAY
            )
            return [tag, shape, dtype_str, digest]
    except Exception:  # pragma: no cover - jax import failure shouldn't break the hash
        pass

    # --- dataclasses / NamedTuples ---------------------------------
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # ``sorted(...)`` on field names is what makes the hash
        # robust to dataclass-field re-orderings across jaxonomy
        # minor versions: the declaration order changes but the
        # canonical form does not.
        fields = sorted(dataclasses.fields(value), key=lambda f: f.name)
        return [
            _HASH_TAG_DATACLASS,
            _qualname(value),
            [[f.name, canonicalize_for_hash(getattr(value, f.name))]
             for f in fields],
        ]
    if _is_namedtuple_instance(value):
        # ``_asdict`` is order-preserving in Py3.8+, but we sort
        # anyway so field re-orderings don't perturb the hash.
        items = sorted(value._asdict().items(), key=lambda kv: kv[0])
        return [
            _HASH_TAG_NAMEDTUPLE,
            _qualname(value),
            [[k, canonicalize_for_hash(v)] for k, v in items],
        ]

    # --- sequences / mappings / sets -------------------------------
    if isinstance(value, (list, tuple)):
        return [_HASH_TAG_SEQ, [canonicalize_for_hash(v) for v in value]]
    if isinstance(value, (set, frozenset)):
        # Sets have no insertion order; sort by their canonical JSON
        # form so the hash is invariant to construction order.
        items = [canonicalize_for_hash(v) for v in value]
        items_sorted = sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
        return [_HASH_TAG_SET, items_sorted]
    if isinstance(value, dict):
        # Sort by stringified key — JSON has no notion of non-string
        # keys, and ``sort_keys=True`` on the final ``json.dumps`` only
        # sorts the *top* level of each dict; we want recursive sort
        # for the deterministic-byte guarantee.
        items = sorted(
            ((str(k), canonicalize_for_hash(v)) for k, v in value.items()),
            key=lambda kv: kv[0],
        )
        return [_HASH_TAG_MAP, [[k, v] for k, v in items]]

    # --- honest fallback -------------------------------------------
    # Closures, lambdas, JAX tracers, opaque C extensions: ``repr`` is
    # the best we can do and is documented as such.  This is the only
    # path that's *not* fully byte-stable across Python versions.
    return [_HASH_TAG_REPR, repr(value)]


# Fields of ``SimulatorOptions`` worth recording for reproducibility.
# Excluded: callables (``major_step_callback``), recorded-signal dicts
# (port objects are not JSON-friendly and are recorded separately on
# ``SimulationResults``), and internal underscore-prefixed bookkeeping
# fields (``_explicit_max_major_steps``).
_RECORDED_OPTION_FIELDS: tuple[str, ...] = (
    "math_backend",
    "enable_tracing",
    "enable_autodiff",
    "max_major_steps",
    "max_major_step_length",
    "buffer_length",
    "ode_solver_method",
    "rtol",
    "atol",
    "min_minor_step_size",
    "max_minor_step_size",
    "max_checkpoints",
    "save_time_series",
    "return_context",
    "validate",
    "zc_bisection_loop_count",
    "int_time_scale",
    "lower_triangular_discrete_update",
    "check_rate_transitions",
    "dae_projection_enabled",
    "dae_projection_tol",
    "dae_projection_max_iter",
    "dae_initial_projection",
    "dae_drift_threshold",
    "bdf_condition_warning_threshold",
    "bdf_nonfinite_diagnostics",
    "zeno_protection_enabled",
    "zeno_tolerance",
    "zeno_recovery_period",
    "per_signal_timestamps",
    "per_signal_timestamps_atol",
    "per_signal_timestamps_mode",
    "record_solver_states",
    "record_provenance",
)


def _json_safe(value: Any) -> Any:
    """Coerce ``value`` to a JSON-serialisable Python type.

    Falls back to ``repr(value)`` for anything that doesn't naturally
    round-trip — keeps the manifest informative without exploding on
    exotic types (callables, JAX tracers, etc.).
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _json_safe(getattr(value, f.name))
                for f in dataclasses.fields(value)}
    # Final fallback — string representation always round-trips through json.
    return repr(value)


def _capture_options(options: Optional["SimulatorOptions"]) -> dict[str, Any]:
    if options is None:
        return {}
    captured: dict[str, Any] = {}
    for name in _RECORDED_OPTION_FIELDS:
        if hasattr(options, name):
            captured[name] = _json_safe(getattr(options, name))
    # ResultsMode.fixed_interval changes the recorded rows, so its grid
    # ``(t0_ns, interval_ns, n)`` is part of the run's identity. Recorded only
    # when set, so the snapshot (and ``config_hash``) of every other run is
    # unchanged.
    grid = getattr(options, "_fixed_results_grid", None)
    if grid is not None:
        captured["fixed_results_grid"] = _json_safe(grid)
    return captured


def _capture_precision_info() -> dict[str, Any]:
    try:
        from ..precision import precision_info
        info = precision_info()
        return {
            "x64_enabled": bool(info.x64_enabled),
            "default_float_dtype": str(info.default_float_dtype),
            "machine_eps": float(info.machine_eps),
            "integer_time_dtype": str(info.integer_time_dtype),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": repr(exc)}


def _capture_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    try:
        from ..version import __version__ as jaxonomy_version
        versions["jaxonomy"] = str(jaxonomy_version)
    except Exception as exc:  # pragma: no cover - defensive
        versions["jaxonomy"] = f"<error: {exc!r}>"
    try:
        import jax
        versions["jax"] = str(jax.__version__)
    except Exception as exc:  # pragma: no cover - defensive
        versions["jax"] = f"<error: {exc!r}>"
    try:
        import numpy as _np
        versions["numpy"] = str(_np.__version__)
    except Exception as exc:  # pragma: no cover - defensive
        versions["numpy"] = f"<error: {exc!r}>"
    return versions


_GIT_SUBPROCESS_TIMEOUT_SECONDS = 2.0


def _run_git(args: list[str], cwd: str) -> Optional[str]:
    """Run a git command in ``cwd`` and return stdout (stripped).

    Returns ``None`` if git isn't on PATH, the command fails, or the
    timeout fires.  Centralised so :func:`gather_git_info` can stay
    readable and unit tests have a single seam to mock.
    """
    try:
        result = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            text=True,
            timeout=_GIT_SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def gather_git_info(start: Optional[str] = None) -> dict[str, Any]:
    """Best-effort capture of git HEAD metadata for the repo at ``start``.

    Returns a dict with four keys — ``sha`` (short HEAD SHA, e.g.
    ``"abc1234"``), ``branch`` (current branch name, may be
    ``"HEAD"`` in a detached state), ``dirty`` (``True`` when
    ``git status --porcelain`` is non-empty), and ``commit_time``
    (ISO-8601 UTC timestamp of the HEAD commit).  Every field is
    ``None`` when the corresponding git call fails, when ``git`` is
    unavailable, or when the call times out.  Designed as a single
    seam tests can monkeypatch (``provenance.gather_git_info``).
    """
    cwd = start if start is not None else os.getcwd()
    info: dict[str, Any] = {
        "sha": None,
        "branch": None,
        "dirty": None,
        "commit_time": None,
    }
    sha_raw = _run_git(["rev-parse", "--short", "HEAD"], cwd)
    if sha_raw is None:
        # Not a git checkout / git unavailable — everything stays None.
        return info
    sha = sha_raw.strip()
    info["sha"] = sha or None

    branch_raw = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    if branch_raw is not None:
        branch = branch_raw.strip()
        info["branch"] = branch or None

    status_raw = _run_git(["status", "--porcelain"], cwd)
    if status_raw is not None:
        # Non-empty porcelain output means uncommitted changes.
        info["dirty"] = bool(status_raw.strip())

    time_raw = _run_git(["log", "-1", "--format=%ct", "HEAD"], cwd)
    if time_raw is not None:
        time_str = time_raw.strip()
        if time_str:
            try:
                ts = int(time_str)
                info["commit_time"] = (
                    datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
                    .isoformat()
                )
            except (ValueError, OSError, OverflowError):
                info["commit_time"] = None
    return info


def _capture_git_head(start: Optional[str] = None) -> Optional[str]:
    """Return the short git HEAD SHA for the repo containing ``start``.

    Kept as a thin compatibility wrapper around :func:`gather_git_info`;
    older code (and the original Phase 1 manifest ``git_head`` field)
    only wanted the SHA.  Returns ``None`` when not inside a git
    checkout, when ``git`` is unavailable, or when the call times out.
    """
    return gather_git_info(start).get("sha")


def _structural_fingerprint(system: "SystemBase") -> tuple:
    """Recursive structural fingerprint of ``system`` — the legacy form.

    Only :data:`FINGERPRINT_ALGORITHM_LEGACY` hashes this tuple (through
    ``repr``); new manifests hash :func:`system_fingerprint_document`.

    Returns an immutable, JSON-friendly tuple that captures the
    structural shape of ``system`` *without* dependence on the
    per-process ``system_id`` counter. The key inputs are:

    * ``type(system).__name__`` — the block class name.
    * ``sorted(parameter.keys())`` — the parameter pytree's name set.
    * For diagrams: a tuple of recursive fingerprints over the
      diagram's children, in the order returned by ``system.nodes``
      (registration order, which is stable across rebuilds of the
      same builder script).

    Two structurally-equivalent systems built in different processes
    (or in two ``DiagramBuilder`` invocations within the same process)
    produce equal fingerprints. Used by :func:`_system_fingerprint`
    to derive the ``hash`` field of the provenance manifest.
    """
    # Lazy import to dodge the framework→simulation cycle.
    from ..framework.diagram import Diagram

    type_name = type(system).__name__
    try:
        param_names = tuple(sorted(str(k) for k in system.parameters.keys()))
    except Exception:
        param_names = ()
    if isinstance(system, Diagram):
        try:
            child_fingerprints = tuple(
                _structural_fingerprint(child) for child in system.nodes
            )
        except Exception:
            child_fingerprints = ()
        return (type_name, param_names, child_fingerprints)
    return (type_name, param_names)


# ---------------------------------------------------------------------
# System fingerprint: canonical JSON document + handle
# ---------------------------------------------------------------------

FINGERPRINT_ALGORITHM_LEGACY = "sha256-repr"
"""``system["hash"]`` of manifests written before the canonical form: the
SHA-256 hex digest of ``repr()`` of the ``(type, parameter names,
children)`` tuple from :func:`_structural_fingerprint`. Still readable
and recomputable; never written by a new manifest."""

FINGERPRINT_ALGORITHM = f"canonical-json-v{CANONICAL_FORM_VERSION}/{DEFAULT_ALGORITHM}"
"""``system["hash"]`` of new manifests: a ``<algorithm>:<hex>`` handle over
the canonical bytes of :func:`system_fingerprint_document`."""

FINGERPRINT_DOCUMENT_VERSION = 2
"""Layout version of the fingerprint document (the legacy tuple was v1).
Bump on any change to what :func:`system_fingerprint_document` emits."""


def _nonfinite_or_float(value: float) -> Any:
    """The canonical form rejects NaN/Inf; a document carries them as the
    strings ``"nan"`` / ``"inf"`` / ``"-inf"`` in a field it declares numeric."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _fingerprint_array(array: Any, np: Any) -> Any:
    """An ndarray leaf: numeric kinds go to the canonical form as-is (inlined
    or digested there); other dtypes get a tagged object the form can carry."""
    if array.dtype.kind in "biufc":
        # Already the ``{"$nd": ...}`` form, so the document is plain JSON.
        return coerce(array)
    shape = [int(dim) for dim in array.shape]
    if array.dtype.kind in "OUS":
        # Object / string arrays: the elements, not their (pointer) bytes.
        return {
            "$object_array": {
                "dtype": str(array.dtype),
                "shape": shape,
                "values": _fingerprint_value(array.tolist()),
            }
        }
    # bfloat16, structured, datetime: well-defined bytes, no inline form.
    contiguous = np.ascontiguousarray(array)
    return {
        "$raw": {
            "dtype": str(array.dtype),
            "shape": shape,
            "digest": _handle(contiguous.tobytes(), algorithm=DEFAULT_ALGORITHM),
        }
    }


def _fingerprint_value(value: Any) -> Any:
    """Map one parameter value onto the canonical value model.

    Total: every Python value lands somewhere, and nothing lands in
    ``repr()``. Values the canonical form cannot carry get a tagged
    object that names what was there — ``{"$opaque": {"type": ...}}``
    for a callable or foreign object, ``{"$abstract": ...}`` for a JAX
    tracer — so the fingerprint stays a function of the structure even
    where it cannot be a function of the value.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _nonfinite_or_float(float(value))
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    # Lazy import to dodge the framework→simulation cycle.
    from ..framework.parameter import Parameter

    if isinstance(value, Parameter):
        try:
            resolved = value.get()
        except Exception:
            return {"$opaque": {"type": _qualname(value)}}
        return _fingerprint_value(resolved)
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(value, np.dtype):
            return str(value)
        if isinstance(value, np.generic):
            return _fingerprint_value(value.item())
        if isinstance(value, np.ndarray):
            return _fingerprint_array(value, np)
    jax = sys.modules.get("jax")
    if jax is not None and np is not None and isinstance(value, jax.Array):
        try:
            host = np.asarray(value)
        except Exception:
            # A tracer: the value is abstract; its dtype and shape are not.
            return {
                "$abstract": {
                    "dtype": str(value.dtype),
                    "shape": [int(dim) for dim in value.shape],
                }
            }
        return _fingerprint_array(host, np)
    if isinstance(value, enum.Enum):
        return {"$enum": {"type": _qualname(value), "name": value.name}}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            f.name: _fingerprint_value(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
        return {"$dataclass": {"type": _qualname(value), "fields": fields}}
    if _is_namedtuple_instance(value):
        fields = {k: _fingerprint_value(v) for k, v in value._asdict().items()}
        return {"$namedtuple": {"type": _qualname(value), "fields": fields}}
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_fingerprint_value(item) for item in value]
        return {"$set": sorted(items, key=canonical_dumps)}
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: _fingerprint_value(item) for key, item in value.items()}
        pairs = [[_fingerprint_value(k), _fingerprint_value(v)] for k, v in value.items()]
        return {"$items": sorted(pairs, key=canonical_dumps)}
    return {"$opaque": {"type": _qualname(value)}}


@dataclasses.dataclass(frozen=True)
class ParameterChange:
    """One parameter that differs between two models; see :func:`diff_models`.

    Attributes:
        block: The block's name path (``"plant.spring"``; ``""`` for the
            root diagram).
        parameter: The parameter's name on that block.
        before, after: The values (a number, a nested list for an array,
            a string), ``None`` on the side that lacks the parameter.
        units: Its unit, before and after (``None`` where none is declared).
    """

    block: str
    parameter: str
    before: Any
    after: Any
    units: tuple = (None, None)


@dataclasses.dataclass(frozen=True)
class ModelDiff:
    """What changed from one model to another, by block path and parameter
    name; see :func:`diff_models`.

    Attributes:
        added: Name paths of the blocks only the second model has.
        removed: Name paths of the blocks only the first model has.
        retyped: ``(path, type before, type after)`` of blocks whose class changed.
        changed: A :class:`ParameterChange` per parameter that differs on a
            block both models have.
    """

    added: tuple
    removed: tuple
    retyped: tuple
    changed: tuple

    def __bool__(self) -> bool:
        return bool(self.added or self.removed or self.retyped or self.changed)

    def __str__(self) -> str:
        lines = [f"+ {p}" for p in self.added] + [f"- {p}" for p in self.removed]
        lines += [f"~ {p}: {a} -> {b}" for p, a, b in self.retyped]
        for c in self.changed:
            unit = next((str(u) for u in c.units if u is not None), "")
            unit = f" [{unit}]" if unit else ""
            where = f"{c.block}.{c.parameter}" if c.block else c.parameter
            lines.append(f"~ {where}: {c.before!r} -> {c.after!r}{unit}")
        return "\n".join(lines) if lines else "no change"


def _declared(node):
    """The names of ``node``'s parameters its model document writes, by the
    block's own names, or ``None`` (all of them) where it has no document form."""
    from ..dashboard.serialization.to_model_json import (
        _jaxonomy_to_model_parameters,
        _param_name,
    )

    try:
        written = set(_jaxonomy_to_model_parameters(node))
    except Exception:
        return None
    return {name for name in node.parameters if _param_name(node, name) in written}


def _model_blocks(system, declared_only=False) -> dict:
    """``{name path: (type, {parameter: (canonical value, value, units)})}``."""
    from ..framework.diagram import Diagram
    from ..framework.parameter import Parameter, parameter_units

    out = {}

    def plain(value):
        if isinstance(value, Parameter):
            value = value.get()
        try:
            import numpy as _np

            arr = _np.asarray(value)
            if arr.dtype.kind in "biufc":
                return arr.item() if arr.ndim == 0 else arr.tolist()
        except Exception:
            pass
        return value if isinstance(value, (str, bool, type(None))) else repr(value)

    def visit(node, path):
        try:
            params = dict(node.parameters)
        except Exception:
            params = {}
        declared = _declared(node) if declared_only else None
        entries = {}
        for name, value in params.items():
            if declared is not None and name not in declared:
                continue
            try:
                unit = parameter_units(value) if isinstance(value, Parameter) else None
            except Exception:
                unit = None
            entries[str(name)] = (
                canonical_dumps(_fingerprint_value(value)), plain(value),
                None if unit is None else (getattr(unit, "name", None) or str(unit)),
            )
        out[path] = (type(node).__name__, entries)
        if isinstance(node, Diagram):
            for child in node.nodes:
                visit(child, f"{path}.{child.name}" if path else child.name)

    visit(system, "")
    return out


def diff_models(
    before: "SystemBase", after: "SystemBase", *, declared_only: bool = False
) -> ModelDiff:
    """A semantic diff of two models: the blocks added and removed, by name
    path, and each parameter whose value differs on a block both have, by
    block path and parameter name, with its old and new values and units.

    Values are compared in the canonical form the provenance fingerprint
    hashes (:func:`system_fingerprint_document`), so two models with an
    empty diff have the same fingerprint, parameters included.

    ``declared_only=True`` reports only the parameters a block declares: those
    its model document writes, still by the block's own names (a ``PID``'s
    ``kp``, a ``TransferFunction``'s ``den``). The values a block derives from
    them, such as the ``A``, ``B``, ``C`` and ``D`` of a PID or a transfer
    function, are left out; by default they are reported with the parameter
    that moved them. A block with no document form is compared on all its
    parameters either way. A unit is the parameter's own, which for a loaded
    model is the one its document gave.
    """
    a = _model_blocks(before, declared_only)
    b = _model_blocks(after, declared_only)
    added = tuple(sorted(set(b) - set(a)))
    removed = tuple(sorted(set(a) - set(b)))
    retyped, changed = [], []
    for path in sorted(set(a) & set(b)):
        (type_a, pa), (type_b, pb) = a[path], b[path]
        if type_a != type_b:
            retyped.append((path, type_a, type_b))
        for name in [*pa, *(n for n in pb if n not in pa)]:
            ea, eb = pa.get(name), pb.get(name)
            if ea is not None and eb is not None and ea[0] == eb[0]:
                continue
            changed.append(ParameterChange(
                block=path, parameter=name,
                before=None if ea is None else ea[1], after=None if eb is None else eb[1],
                units=(None if ea is None else ea[2], None if eb is None else eb[2]),
            ))
    return ModelDiff(added=added, removed=removed, retyped=tuple(retyped), changed=tuple(changed))


def system_fingerprint_document(system: "SystemBase") -> dict[str, Any]:
    """The JSON document whose canonical bytes the fingerprint digests.

    ``{"version": 2, "type": <class name>, "parameters": {name: value},
    "children": [...]}`` — ``children`` only for a diagram, in
    registration order; each parameter value per :func:`_fingerprint_value`
    (arrays carry dtype, shape and either their values or a digest of
    their bytes). Independent of the per-process ``system_id`` counter,
    so two builds of the same script in two processes produce the same
    document. Serialisable with ``json.dumps`` for inspection; the hash
    is ``canonical_handle(document)``.
    """
    # Lazy import to dodge the framework→simulation cycle.
    from ..framework.diagram import Diagram

    try:
        parameters = dict(system.parameters)
    except Exception:
        parameters = {}
    document: dict[str, Any] = {
        "version": FINGERPRINT_DOCUMENT_VERSION,
        "type": type(system).__name__,
        "parameters": {
            str(name): _fingerprint_value(value) for name, value in parameters.items()
        },
    }
    if isinstance(system, Diagram):
        try:
            children = list(system.nodes)
        except Exception:
            children = []
        document["children"] = [system_fingerprint_document(child) for child in children]
    return document


def _system_fingerprint(
    system: Optional["SystemBase"],
    *,
    algorithm: str = FINGERPRINT_ALGORITHM,
) -> dict[str, Any]:
    """Deterministic fingerprint of ``system``.

    ``algorithm`` selects the form of the ``hash`` field:
    :data:`FINGERPRINT_ALGORITHM` (default) digests the canonical bytes of
    :func:`system_fingerprint_document`, which carries parameter values;
    :data:`FINGERPRINT_ALGORITHM_LEGACY` reproduces the old SHA-256 of
    ``repr`` over type name + sorted parameter names
    (:func:`_structural_fingerprint`), for comparison with a manifest
    written before the canonical form.

    T-110-followup-stable-fingerprint: ``system_id`` (a per-process
    auto-incrementing counter assigned at ``LeafSystem`` construction
    time) used to be folded into the hash, which made ``config_hash``
    differ across two byte-equivalent runs in different Python
    processes — the opposite of what the "notarized receipt" marketing
    claim implies. The hash now derives from
    :func:`_structural_fingerprint` (recursive type + parameter names),
    which is stable across processes and rebuilds while still
    differentiating genuinely-different diagram structures (different
    leaf set / different parameter names / different leaf order).

    ``system_id`` is preserved in the returned dict as
    informational-only — useful for debugging which leaf instance
    produced a given fingerprint within a single process.
    """
    if system is None:
        return {
            "system_id": None,
            "type": None,
            "parameter_names": [],
            "hash": None,
        }
    try:
        param_names = sorted(str(k) for k in system.parameters.keys())
    except Exception:
        param_names = []
    try:
        system_id = system.system_id
        # ``system_id`` may be an int or a UUID; coerce to string for json.
        system_id_repr: Any = system_id if isinstance(system_id, int) else str(system_id)
    except Exception:
        system_id_repr = None
    type_name = type(system).__name__
    if algorithm == FINGERPRINT_ALGORITHM_LEGACY:
        structural = _structural_fingerprint(system)
        digest = hashlib.sha256(repr(structural).encode("utf-8")).hexdigest()
    elif algorithm == FINGERPRINT_ALGORITHM:
        digest = canonical_handle(system_fingerprint_document(system))
    else:
        raise ValueError(
            f"unknown fingerprint algorithm {algorithm!r}; expected "
            f"{FINGERPRINT_ALGORITHM!r} or {FINGERPRINT_ALGORITHM_LEGACY!r}"
        )
    return {
        # Informational only — NOT folded into ``hash``. Useful for
        # diagnosing which leaf instance produced a given fingerprint
        # within a single process.
        "system_id": system_id_repr,
        "type": type_name,
        "parameter_names": param_names,
        "hash": digest,
    }


def _compute_config_hash(
    *,
    options: dict[str, Any],
    system: dict[str, Any],
    jaxonomy_version: str,
    jax_version: str,
    seed: Optional[int] = None,
    random_states: Optional[dict[str, Any]] = None,
    implicit_loops: Optional[dict[str, Any]] = None,
) -> str:
    """Deterministic SHA-256 over the configuration that defines a run.

    The hash is a stable "run identity": two runs that share a
    ``config_hash`` should produce bit-equivalent numerical results
    (modulo non-determinism that ``SimulatorOptions`` explicitly
    accepts, e.g. asynchronous device dispatch order).

    Included inputs:

    * ``options`` — the :class:`SimulatorOptions` snapshot returned by
      :func:`_capture_options`.  Keys are sorted before hashing so dict
      ordering can't leak into the digest.
    * ``system`` — the system fingerprint returned by
      :func:`_system_fingerprint`. As of T-110-followup-stable-fingerprint
      this fingerprint hashes only ``(type_name, sorted parameter names)``
      so the resulting ``config_hash`` is stable across processes — two
      byte-equivalent runs in different Python processes share the same
      hash, which is the headline T-110 reproducibility contract.
    * ``jaxonomy_version`` and ``jax_version`` — library identity.
    * ``seed`` and ``random_states`` — the run's randomness: the job seed
      passed to ``simulate`` and a handle over each random block's initial
      state. Left out of the payload when the run has neither, so a model
      without random blocks hashes as it did before they were recorded.

    Deliberately excluded:

    * ``timestamp`` — varies on every run.
    * Git HEAD / branch / dirty — tests should reproduce across commits.
    * ``numpy_version`` — orthogonal to the simulator/JAX kernel.

    Byte-stability note (T-110-followup-pytree-stable-hash): all
    inputs are routed through :func:`canonicalize_for_hash`, which
    rewrites numpy/JAX arrays, dataclasses, NamedTuples, sets, and
    dicts into a JSON-friendly form whose ``json.dumps(..., sort_keys
    =True)`` output is byte-identical on Python 3.10 / 3.11 / 3.12
    for the same input semantics.  For exotic values that fall
    outside the documented "POD-shaped" set (closures, lambdas,
    live JAX tracers, opaque C extensions), the canonicaliser falls
    back to ``repr(value)`` and the resulting hash is therefore only
    best-effort byte-stable across interpreter releases.
    """
    # Route everything through ``canonicalize_for_hash`` so the
    # serialised bytes don't depend on dict iteration order, dataclass
    # field declaration order, numpy/JAX array repr formatting, or
    # any other Python-version-sensitive ``repr`` output.
    #
    # T-110-followup-stable-fingerprint: strip ``system_id`` from the
    # system dict before hashing. The fingerprint's ``hash`` field
    # already captures the recursive structural identity in a
    # cross-process-stable way; ``system_id`` itself is informational
    # only (per-process auto-increment counter) and must not leak into
    # the digest.
    system_for_hash = {k: v for k, v in (system or {}).items() if k != "system_id"}
    identity = {
        "jaxonomy_version": jaxonomy_version,
        "jax_version": jax_version,
        "options": options,
        "system": system_for_hash,
    }
    if seed is not None or random_states:
        identity["rng"] = {"seed": seed, "states": dict(random_states or {})}
    if implicit_loops:
        identity["implicit_loops"] = dict(implicit_loops)
    payload = canonicalize_for_hash(identity)
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclasses.dataclass(frozen=True)
class ProvenanceManifest:
    """Reproducibility snapshot for one ``simulate(...)`` call (T-110).

    Phase 1 captures library versions, the resolved precision policy, a
    deterministic system fingerprint, and the relevant
    :class:`SimulatorOptions` field values.  An ISO-8601 UTC timestamp
    is included so the manifest is self-describing; ``git_head`` is
    populated when ``simulate`` is called from inside a git checkout.

    The ``config_hash`` field (T-110-followup-config-hash) is a
    deterministic SHA-256 of the relevant configuration — same options
    + same system + same jaxonomy/jax versions yield the same hash
    across runs and across git commits (timestamp and git HEAD are
    deliberately excluded).

    ``fingerprint_algorithm`` names the form of ``system["hash"]``:
    :data:`FINGERPRINT_ALGORITHM` for a manifest computed by this
    version, :data:`FINGERPRINT_ALGORITHM_LEGACY` for one loaded from a
    file written before the canonical form (the field is absent there).

    The dataclass is frozen so a recorded manifest can't be silently
    mutated downstream.
    """

    jaxonomy_version: str
    jax_version: str
    numpy_version: str
    precision_info: dict[str, Any]
    options: dict[str, Any]
    system: dict[str, Any]
    timestamp: str
    git_head: Optional[str] = None
    # T-110-followup-git-revision: richer git metadata.
    git_head_sha: Optional[str] = None
    git_branch: Optional[str] = None
    git_dirty: Optional[bool] = None
    git_head_commit_time: Optional[str] = None
    # T-110-followup-config-hash: deterministic run-identity hash.
    config_hash: str = ""
    fingerprint_algorithm: str = FINGERPRINT_ALGORITHM
    # The job seed passed to ``simulate`` (``None`` without one) and a
    # canonical handle over each random block's initial state, by name path.
    # Both are folded into ``config_hash``.
    seed: Optional[int] = None
    random_states: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Each random block's seed and where it came from, by name path:
    # ``{"seed": int | None, "source": "job" | "author" | "fold_in" |
    # "entropy"}`` (:func:`jaxonomy.simulation.seeding.describe_seeds`).
    # Read from what ``random_states`` hashes, so not hashed again.
    random_seeds: dict[str, Any] = dataclasses.field(default_factory=dict)
    # How ``ode_solver_method="auto"`` was resolved (the method is also in
    # ``options``): the rule that decided and, for a stiffness estimate, the
    # ratio and the states carrying the fast and slow scales. ``None`` when
    # the method was given explicitly.
    solver_choice: Optional[dict[str, Any]] = None
    # The diagrams built from a registered library part
    # (``ReferenceSubdiagram``), by name path: ``{"ref_id", "version",
    # "pinned", "fingerprint"}``. Labels of what ``system`` already hashes,
    # so not in ``config_hash``; :func:`moved_parts` reads them. ``None`` in
    # a manifest saved before parts were recorded: nothing to compare.
    parts: Optional[dict[str, Any]] = dataclasses.field(default_factory=dict)
    # The algebraic loops solved implicitly, by the name path of the diagram
    # that closes them: ``{"tolerance", "max_iterations", "tears", "loops"}``
    # (``DiagramBuilder.build(implicit_loops=...)``). Empty when none is;
    # in ``config_hash`` when not.
    implicit_loops: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Each block's fingerprint hash (``system["hash"]``'s form, a diagram's
    # over its children), by name path, the root left out: a part held apart
    # (a controller) is found in the run by its own hash. Read from what
    # ``system`` hashes, so not in ``config_hash``. ``None`` in a manifest
    # saved before they were recorded.
    blocks: Optional[dict[str, str]] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dict representation of the manifest."""
        return {
            "jaxonomy_version": self.jaxonomy_version,
            "jax_version": self.jax_version,
            "numpy_version": self.numpy_version,
            "precision_info": dict(self.precision_info),
            "options": dict(self.options),
            "system": dict(self.system),
            "timestamp": self.timestamp,
            "git_head": self.git_head,
            "git_head_sha": self.git_head_sha,
            "git_branch": self.git_branch,
            "git_dirty": self.git_dirty,
            "git_head_commit_time": self.git_head_commit_time,
            "config_hash": self.config_hash,
            "fingerprint_algorithm": self.fingerprint_algorithm,
            "seed": self.seed,
            "random_states": dict(self.random_states),
            "random_seeds": {k: dict(v) for k, v in self.random_seeds.items()},
            "solver_choice": None if self.solver_choice is None else dict(self.solver_choice),
            "parts": None if self.parts is None else {k: dict(v) for k, v in self.parts.items()},
            "implicit_loops": {k: dict(v) for k, v in self.implicit_loops.items()},
            "blocks": None if self.blocks is None else dict(self.blocks),
        }

    def to_json(self, *, indent: Optional[int] = None) -> str:
        """Serialise :meth:`to_dict` via ``json.dumps``."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=repr)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProvenanceManifest":
        """Construct a :class:`ProvenanceManifest` from a dict produced by
        :meth:`to_dict` (round-trip helper for serialisation tests)."""
        git_dirty = data.get("git_dirty")
        if git_dirty is not None:
            git_dirty = bool(git_dirty)
        return cls(
            jaxonomy_version=str(data.get("jaxonomy_version", "")),
            jax_version=str(data.get("jax_version", "")),
            numpy_version=str(data.get("numpy_version", "")),
            precision_info=dict(data.get("precision_info", {}) or {}),
            options=dict(data.get("options", {}) or {}),
            system=dict(data.get("system", {}) or {}),
            timestamp=str(data.get("timestamp", "")),
            git_head=data.get("git_head"),
            git_head_sha=data.get("git_head_sha"),
            git_branch=data.get("git_branch"),
            git_dirty=git_dirty,
            git_head_commit_time=data.get("git_head_commit_time"),
            config_hash=str(data.get("config_hash", "") or ""),
            # Absent in files written before the canonical form.
            fingerprint_algorithm=str(
                data.get("fingerprint_algorithm") or FINGERPRINT_ALGORITHM_LEGACY
            ),
            seed=data.get("seed"),
            random_states=dict(data.get("random_states", {}) or {}),
            random_seeds=dict(data.get("random_seeds", {}) or {}),
            solver_choice=data.get("solver_choice"),
            # Absent in files written before parts were recorded.
            parts=None if data.get("parts") is None else {k: dict(v) for k, v in data["parts"].items()},
            implicit_loops={k: dict(v) for k, v in (data.get("implicit_loops") or {}).items()},
            # Absent in files written before block hashes were recorded.
            blocks=None if data.get("blocks") is None else dict(data["blocks"]),
        )


def compute_provenance(
    system: Optional["SystemBase"],
    options: Optional["SimulatorOptions"] = None,
    *,
    include_git: bool = True,
    timestamp: Optional[str] = None,
    fingerprint_algorithm: str = FINGERPRINT_ALGORITHM,
    solver_choice: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    random_states: Optional[dict[str, Any]] = None,
    random_seeds: Optional[dict[str, Any]] = None,
) -> ProvenanceManifest:
    """Build a :class:`ProvenanceManifest` for ``system`` + ``options``.

    All capture happens in plain Python — no JAX tracing — so the
    function is safe to call before or after a JIT'd simulation kernel.

    Args:
        system: the system being simulated (may be ``None`` for tests
            or pre-built recordings).
        options: the active :class:`SimulatorOptions`; ``None`` records
            an empty options dict.
        include_git: when ``False``, skip the git-HEAD lookup (useful
            when the caller knows it isn't in a git checkout or wants a
            faster path).
        timestamp: optional override (ISO-8601 string).  Defaults to the
            current UTC time.  Override is useful for deterministic
            tests.
        fingerprint_algorithm: form of ``system["hash"]``; pass
            :data:`FINGERPRINT_ALGORITHM_LEGACY` to recompute the old
            ``sha256(repr(...))`` fingerprint for comparison with a
            manifest written before the canonical form.
        solver_choice: how ``ode_solver_method="auto"`` was resolved, if it
            was (see :mod:`jaxonomy.simulation.stiffness`).
        seed: the job seed passed to ``simulate``, if any.
        random_states: a handle over each random block's initial state, by
            name path (:func:`jaxonomy.simulation.seeding.initial_random_states`).
        random_seeds: each random block's seed and its source, by name path
            (:func:`jaxonomy.simulation.seeding.describe_seeds`).

    Returns:
        A populated :class:`ProvenanceManifest`.
    """
    versions = _capture_versions()
    precision = _capture_precision_info()
    options_dict = _capture_options(options)
    sys_fp = _system_fingerprint(system, algorithm=fingerprint_algorithm)
    if timestamp is None:
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    # T-110-followup-git-revision: gather richer git metadata in a single
    # mockable call.  When ``include_git=False`` the entire git capture
    # is skipped (manifest stays None across all git_* fields).
    if include_git:
        git_info = gather_git_info()
    else:
        git_info = {"sha": None, "branch": None, "dirty": None, "commit_time": None}
    # T-110-followup-config-hash: deterministic run-identity hash —
    # excludes timestamp and git metadata so the same config produces
    # the same hash across commits and re-runs.
    implicit_loops = _implicit_loops_used(system)
    config_hash = _compute_config_hash(
        options=options_dict,
        system=sys_fp,
        jaxonomy_version=versions.get("jaxonomy", ""),
        jax_version=versions.get("jax", ""),
        seed=seed,
        random_states=random_states,
        implicit_loops=implicit_loops,
    )
    return ProvenanceManifest(
        jaxonomy_version=versions.get("jaxonomy", ""),
        jax_version=versions.get("jax", ""),
        numpy_version=versions.get("numpy", ""),
        precision_info=precision,
        options=options_dict,
        system=sys_fp,
        timestamp=timestamp,
        git_head=git_info.get("sha"),
        git_head_sha=git_info.get("sha"),
        git_branch=git_info.get("branch"),
        git_dirty=git_info.get("dirty"),
        git_head_commit_time=git_info.get("commit_time"),
        config_hash=config_hash,
        fingerprint_algorithm=fingerprint_algorithm,
        solver_choice=None if solver_choice is None else _json_safe(solver_choice),
        seed=None if seed is None else int(seed),
        random_states=dict(random_states or {}),
        random_seeds=dict(random_seeds or {}),
        parts=_parts_used(system),
        implicit_loops=implicit_loops,
        blocks=_block_hashes(system, fingerprint_algorithm),
    )


def _block_hashes(system: Optional["SystemBase"], algorithm: str) -> dict[str, str]:
    """Each block's fingerprint hash, by name path, the root left out."""
    from ..framework.diagram import Diagram

    hashes: dict[str, str] = {}

    def visit(node):
        if not isinstance(node, Diagram):
            return
        for child in node.nodes:
            path = child.name_path_str or child.name
            hashes[path] = _system_fingerprint(child, algorithm=algorithm)["hash"]
            visit(child)

    visit(system)
    return hashes


def _implicit_loops_used(system: Optional["SystemBase"]) -> dict[str, Any]:
    """The algebraic loops solved implicitly, by the diagram closing them.
    A diagram's loops are torn when its context is created."""
    from ..framework.diagram import Diagram, _port_str

    found: dict[str, Any] = {}

    def visit(node):
        if not isinstance(node, Diagram):
            return
        if node.implicit_loops is not None and node._tears:
            found[node.name_path_str or node.name] = {
                "tolerance": float(node.implicit_loops.tolerance),
                "max_iterations": int(node.implicit_loops.max_iterations),
                "tears": [f"{loc[0].name_path_str}.in[{loc[1]}]" for loc in node._tears],
                "loops": [[_port_str(p) for p in cycle] for cycle in node._tears.values()],
            }
        for child in node.nodes:
            visit(child)

    visit(system)
    return found


def _parts_used(system: Optional["SystemBase"]) -> dict[str, Any]:
    """The diagrams of ``system`` built from a registered part, by name path."""
    from ..framework.diagram import Diagram

    parts: dict[str, Any] = {}

    def visit(node):
        if not isinstance(node, Diagram):
            return
        use = getattr(node, "ref_part", None)
        if use is not None and node.ref_id is not None:
            parts[node.name_path_str or node.name] = {
                "ref_id": str(node.ref_id),
                "version": int(use.version),
                "pinned": bool(use.pinned),
                "fingerprint": str(use.fingerprint),
            }
        for child in node.nodes:
            visit(child)

    visit(system)
    return parts


@dataclasses.dataclass(frozen=True)
class MovedPart:
    """A library part a run used that has moved since (:func:`moved_parts`).

    Attributes:
        ref_id: The part.
        instances: The name paths of the diagrams the run built from it.
        version: The version the run used.
        current_version: The version those diagrams would be built from now
            (the pinned version, or the latest), or ``None`` if it is no
            longer registered.
        reason: ``"version"`` (a different version now), ``"constructor"``
            (the same version, registered again with a different
            constructor or default parameters) or ``"unregistered"``.
    """

    ref_id: str
    instances: tuple[str, ...]
    version: int
    current_version: Optional[int]
    reason: str


def moved_parts(manifest: ProvenanceManifest) -> list[MovedPart]:
    """The library parts a run used that have moved since it ran.

    Compares the parts in ``manifest.parts`` with the parts registered with
    ``ReferenceSubdiagram`` now: a diagram built from the latest version has
    moved when a later version is registered, a pinned one when its version
    is registered again with a different fingerprint, and either when the
    version it would be built from now has a different fingerprint than the
    one it was built from. A part that has not moved is not listed.

    Returns:
        One :class:`MovedPart` per part and version used, in name-path order.
    """
    from ..library.reference_subdiagram import ReferenceSubdiagram

    groups: dict[tuple, list[str]] = {}
    for path, use in sorted((manifest.parts or {}).items()):
        key = (use["ref_id"], use["version"], use["pinned"], use["fingerprint"])
        groups.setdefault(key, []).append(path)
    moved = []
    for (ref_id, version, pinned, fingerprint), instances in groups.items():
        try:
            now = ReferenceSubdiagram.part(ref_id, version if pinned else None)
        except ValueError:
            moved.append(MovedPart(ref_id, tuple(instances), version, None, "unregistered"))
            continue
        if now.version != version:
            reason = "version"
        elif now.fingerprint != fingerprint:
            reason = "constructor"
        else:
            continue
        moved.append(MovedPart(ref_id, tuple(instances), version, now.version, reason))
    return moved


# ---------------------------------------------------------------------
# T-110-followup-results-bundle: ``(results, provenance)`` wrapper
# ---------------------------------------------------------------------
#
# Today provenance is exposed as a *field* on the results object
# (``results.provenance``) — consistent across simulate / simulate_batch
# / simulate_jacfwd, but it mixes "what was simulated" with "how it was
# produced".  ``ResultsWithProvenance`` is a thin, opt-in wrapper that
# keeps the two concerns side by side without hiding either one:
#
#   bundled = bundle_results(results)
#   bundled.results.outputs[...]          # underlying results
#   bundled.provenance.config_hash        # paired manifest
#   bundled.outputs[...]                  # forwarded for ergonomics
#
# The legacy ``results.provenance`` attribute is preserved unchanged —
# this is purely an additive ergonomic helper.  ``bundle_results``
# returns the original ``results`` untouched when no provenance is
# attached, so callers can adopt the helper without conditionals.


@dataclasses.dataclass(frozen=True)
class ResultsWithProvenance:
    """Pair a results object with its :class:`ProvenanceManifest`.

    Attribute access is forwarded to the underlying ``results``
    instance, so ``wrapped.outputs[name]`` works exactly like
    ``results.outputs[name]``.  ``wrapped.results`` and
    ``wrapped.provenance`` give explicit access to either side.

    The wrapper is frozen so the pairing can't be silently mutated.
    Construction does not copy or wrap the underlying results — the
    wrapper holds a reference, nothing else.
    """

    results: Any
    provenance: Any

    # ``__getattr__`` is only invoked when normal attribute lookup
    # fails, so ``self.results`` / ``self.provenance`` always resolve
    # against the dataclass fields (no infinite recursion).
    def __getattr__(self, name: str) -> Any:
        # ``object.__getattribute__`` reaches the dataclass slot
        # directly and raises ``AttributeError`` if (somehow) the field
        # isn't yet set — which is the right signal for ``hasattr``.
        results = object.__getattribute__(self, "results")
        try:
            return getattr(results, name)
        except AttributeError as exc:
            # Re-raise with the wrapper's own type in the message so
            # the user sees that the lookup went through us.
            raise AttributeError(
                f"{type(self).__name__!s} has no attribute {name!r} "
                f"(neither does the wrapped {type(results).__name__})"
            ) from exc

    def __repr__(self) -> str:
        # Show both sides explicitly so the wrapper is self-describing
        # even when the underlying results' ``repr`` is verbose.
        return (
            f"ResultsWithProvenance(results={self.results!r}, "
            f"provenance={self.provenance!r})"
        )


def bundle_results(results: Any) -> Any:
    """Wrap ``results`` in a :class:`ResultsWithProvenance` if applicable.

    When ``results.provenance`` is populated (a non-None manifest), the
    return value is a :class:`ResultsWithProvenance` carrying both the
    original results object and its provenance.  When ``results`` has
    no ``provenance`` attribute or that attribute is ``None``, the
    original ``results`` object is returned unchanged — so callers can
    sprinkle ``bundle_results(...)`` in front of every simulate call
    without breaking byte-equivalent default-off paths.

    This helper is purely ergonomic.  The legacy
    ``results.provenance`` field is left in place; nothing about the
    underlying results object is mutated.
    """
    provenance = getattr(results, "provenance", None)
    if provenance is None:
        return results
    return ResultsWithProvenance(results=results, provenance=provenance)


# ---------------------------------------------------------------------
# T-110 phase 2: persistence + verification helpers
# ---------------------------------------------------------------------
#
# Phase 1 shipped the manifest dataclass and its to_dict / to_json /
# from_dict round-trip.  Phase 2 adds the two pieces a reproducibility
# workflow actually needs in practice:
#
#   * ``manifest.save(path)`` / ``load_manifest(path)`` — pin a
#     manifest to disk so a release tag, a CI artifact, or a notebook
#     can ship "this is the run we promised."
#   * ``compare_manifests(actual, expected)`` /
#     ``verify_manifest(actual, expected)`` — diff two manifests and
#     surface every field that drifted.  ``verify_*`` raises the
#     ``ManifestMismatch`` exception on any drift so it composes
#     naturally with ``pytest`` and assertion-style CI checks.
#
# Default ``ignore_fields={"timestamp"}``: every recompute populates a
# fresh timestamp and that field is never load-bearing for
# reproducibility.  Callers comparing across-machine or across-git can
# extend the ignore set (``ignore_fields={"timestamp", "git_head",
# "git_head_sha", "git_branch", "git_dirty", "git_head_commit_time"}``);
# callers who *want* timestamp drift to surface can pass
# ``ignore_fields=set()``.
#
# The CI piece of phase 2 (a workflow that bumps a published manifest
# per release tag for a small reference corpus) is deferred as
# ``T-110-followup-ci-manifest-bump`` — it depends on the user's CI
# convention and corpus selection rather than on the code surfaced here.


class ManifestMismatch(AssertionError):
    """Raised by :func:`verify_manifest` when two manifests differ.

    Inherits from :class:`AssertionError` so it composes with
    ``pytest`` and standard assertion-style verification flows
    without callers needing to import the exception explicitly.

    The exception instance carries a ``differences`` attribute holding
    the same ``list[tuple[str, Any, Any]]`` that
    :func:`compare_manifests` returns, so programmatic consumers can
    introspect the drift instead of parsing the message.
    """

    def __init__(self, differences: list[tuple[str, Any, Any]]):
        self.differences: list[tuple[str, Any, Any]] = list(differences)
        lines = [f"{len(self.differences)} manifest field(s) drifted:"]
        for path, actual, expected in self.differences:
            lines.append(f"  {path}: actual={actual!r} expected={expected!r}")
        super().__init__("\n".join(lines))


# ``system.system_id`` is the per-process id counter: informational, left out
# of ``config_hash`` too, and different on a replay in another process or on
# a ``with_parameters`` copy.
_DEFAULT_IGNORE_FIELDS = frozenset({"timestamp", "system.system_id"})


def _save_manifest_impl(manifest: "ProvenanceManifest", path, indent: int) -> None:
    """Concrete persistence path used by :meth:`ProvenanceManifest.save`."""
    import pathlib

    target = pathlib.Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest.to_json(indent=indent))


# Attach `save` to the dataclass after class creation so the helper has
# access to `_save_manifest_impl` defined above.  Equivalent to writing
# `def save(self, path, *, indent=2): ...` inside the class body — kept
# out-of-line so the dataclass declaration stays focused on field
# definitions.
def _ProvenanceManifest_save(
    self: "ProvenanceManifest",
    path,
    *,
    indent: Optional[int] = 2,
) -> None:
    """Persist this manifest as JSON at ``path``.

    Parent directories are created on demand.  Pretty-printed by
    default (``indent=2``) so the file is human-readable; pass
    ``indent=None`` for a compact one-line form when diffing-friendly
    JSON isn't needed.

    Args:
        path: filesystem path (str or pathlib.Path).
        indent: JSON indent level, or None for the compact form.
    """
    _save_manifest_impl(self, path, indent=indent)


ProvenanceManifest.save = _ProvenanceManifest_save  # type: ignore[attr-defined]


def load_manifest(path) -> ProvenanceManifest:
    """Load a :class:`ProvenanceManifest` from a JSON file written by
    :meth:`ProvenanceManifest.save`.

    Args:
        path: filesystem path (str or pathlib.Path) of the saved manifest.

    Returns:
        The reconstructed :class:`ProvenanceManifest`.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        json.JSONDecodeError: if the file is not valid JSON.
    """
    import pathlib

    data = json.loads(pathlib.Path(path).read_text())
    return ProvenanceManifest.from_dict(data)


def _diff_value(path: str, actual: Any, expected: Any) -> list[tuple[str, Any, Any]]:
    """Recursive deep-diff for the dict / list / scalar payload shapes
    that show up inside a manifest.  Returns a flat list of
    ``(dotted_path, actual_subtree, expected_subtree)`` triples for
    every leaf that differs.
    """
    if isinstance(actual, dict) and isinstance(expected, dict):
        diffs: list[tuple[str, Any, Any]] = []
        all_keys = set(actual) | set(expected)
        for key in sorted(all_keys, key=str):
            sub_path = f"{path}.{key}" if path else str(key)
            if key not in actual:
                diffs.append((sub_path, "<missing>", expected[key]))
            elif key not in expected:
                diffs.append((sub_path, actual[key], "<missing>"))
            else:
                diffs.extend(_diff_value(sub_path, actual[key], expected[key]))
        return diffs
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return [(f"{path}.length", len(actual), len(expected))]
        diffs = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            diffs.extend(_diff_value(f"{path}[{i}]", a, e))
        return diffs
    if actual != expected:
        return [(path, actual, expected)]
    return []


def compare_manifests(
    actual: ProvenanceManifest,
    expected: ProvenanceManifest,
    *,
    ignore_fields: Optional[set[str]] = None,
) -> list[tuple[str, Any, Any]]:
    """Diff two manifests field-by-field.

    Args:
        actual: the manifest produced by the run being checked.
        expected: the reference manifest (e.g. loaded from a published
            release-tag artifact via :func:`load_manifest`).
        ignore_fields: field names whose drift is acceptable: a top-level
            name, or ``"parent.child"`` for one nested field.  Defaults to
            ``{"timestamp", "system.system_id"}``: the timestamp always
            differs and the system id is a per-process counter, neither
            load-bearing for reproducibility.  Pass ``ignore_fields=set()``
            to compare every field.

    Returns:
        A flat list of ``(dotted_path, actual_value, expected_value)``
        triples — one per differing leaf.  An empty list means the two
        manifests agree on every compared field.
    """
    if ignore_fields is None:
        ignore_fields = set(_DEFAULT_IGNORE_FIELDS)

    actual_dict = actual.to_dict()
    expected_dict = expected.to_dict()
    if actual.parts is None or expected.parts is None:
        # One was saved before parts were recorded.
        actual_dict.pop("parts", None)
        expected_dict.pop("parts", None)
    for field in ignore_fields:
        parent, _, child = field.partition(".")
        for d in (actual_dict, expected_dict):
            if not child:
                d.pop(field, None)
            elif isinstance(d.get(parent), dict):
                d[parent] = {k: v for k, v in d[parent].items() if k != child}
    return _diff_value("", actual_dict, expected_dict)


def verify_manifest(
    actual: ProvenanceManifest,
    expected: ProvenanceManifest,
    *,
    ignore_fields: Optional[set[str]] = None,
) -> None:
    """Assert that ``actual`` matches ``expected`` field-by-field.

    Convenience wrapper around :func:`compare_manifests` that raises
    :class:`ManifestMismatch` (an :class:`AssertionError` subclass) if
    any field drifted.  The exception message lists every differing
    field on its own line; the ``.differences`` attribute carries the
    same data structurally for programmatic introspection.

    Composes naturally with ``pytest`` (``ManifestMismatch`` is an
    ``AssertionError``, so test runners will treat it like any other
    assertion failure).

    Args:
        actual: the manifest produced by the run being checked.
        expected: the reference manifest.
        ignore_fields: see :func:`compare_manifests`; default
            ``{"timestamp"}``.

    Raises:
        ManifestMismatch: if any compared field differs.
    """
    differences = compare_manifests(actual, expected, ignore_fields=ignore_fields)
    if differences:
        raise ManifestMismatch(differences)
