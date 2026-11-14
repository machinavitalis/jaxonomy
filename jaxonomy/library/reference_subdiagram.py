# SPDX-License-Identifier: MIT

import dataclasses
import functools
import operator
import types
import warnings
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Protocol
from uuid import uuid4

from jaxonomy.logging import logger
from jaxonomy.framework import Parameter


if TYPE_CHECKING:
    from jaxonomy.framework import Diagram


class ReferenceSubdiagramProtocol(Protocol):
    def __call__(
        self, *args: Any, instance_name: str, parameters: dict[str, Any], **kwargs: Any
    ) -> "Diagram": ...


@dataclasses.dataclass(frozen=True)
class PartVersion:
    """One registered version of a reference subdiagram (a library part).

    ``fingerprint`` is a handle over the constructor's code, the values its
    closure and defaults hold, the plain values (numbers, strings, arrays)
    of the globals it names, and the part's default parameters: a different
    constructor registered under the same version has a different one. A
    change in a function the constructor calls is not part of it, and the
    code is compiled bytecode, so fingerprints compare within one Python
    version.
    """

    ref_id: str
    version: int
    constructor: Callable
    default_parameters: list
    fingerprint: str


class PartUse(NamedTuple):
    """The version of a part a diagram was built from (``Diagram.ref_part``)."""

    version: int
    pinned: bool  # built from a version asked for, not from the latest
    fingerprint: str


def _value_document(value, seen):
    from jaxonomy.simulation.provenance import _fingerprint_value

    if callable(value) and not isinstance(value, type):
        return _callable_document(value, seen)
    if isinstance(value, (list, tuple)):
        return [_value_document(v, seen) for v in value]
    if isinstance(value, dict):
        return {str(k): _value_document(v, seen) for k, v in value.items()}
    return _fingerprint_value(value)


def _code_document(code: types.CodeType):
    consts = [
        _code_document(c) if isinstance(c, types.CodeType) else _value_document(c, set())
        for c in code.co_consts
    ]
    return {"bytes": code.co_code, "consts": consts, "names": list(code.co_names)}


def _plain(value) -> bool:
    import numpy as np

    if isinstance(value, (bool, int, float, complex, str, bytes, np.ndarray, np.generic)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    return type(value).__module__.startswith("jax") and hasattr(value, "dtype")


def _callable_document(fn, seen):
    if id(fn) in seen:
        return {"$cycle": getattr(fn, "__qualname__", type(fn).__qualname__)}
    seen = seen | {id(fn)}
    if isinstance(fn, functools.partial):
        return {
            "partial": _callable_document(fn.func, seen),
            "args": _value_document(fn.args, seen),
            "keywords": _value_document(fn.keywords, seen),
        }
    if isinstance(fn, types.MethodType):
        return {"method": _callable_document(fn.__func__, seen)}
    if not isinstance(fn, types.FunctionType):
        call = getattr(type(fn), "__call__", None)
        document = {"type": type(fn).__qualname__}
        if isinstance(call, types.FunctionType):
            document["call"] = _callable_document(call, seen)
        return document
    closure = [
        _value_document(cell.cell_contents, seen) for cell in (fn.__closure__ or ())
    ]
    names = fn.__code__.co_names
    plain_globals = {
        name: _value_document(fn.__globals__[name], seen)
        for name in sorted(set(names))
        if name in fn.__globals__ and _plain(fn.__globals__[name])
    }
    return {
        "qualname": fn.__qualname__,
        "code": _code_document(fn.__code__),
        "defaults": _value_document(fn.__defaults__ or (), seen),
        "kwdefaults": _value_document(fn.__kwdefaults__ or {}, seen),
        "closure": closure,
        "globals": plain_globals,
    }


def part_fingerprint(constructor: Callable, default_parameters: list) -> str:
    """The fingerprint a part with this constructor and these default
    parameters is registered with (see :class:`PartVersion`)."""
    from jaxonomy.simulation.canonical import canonical_handle
    from jaxonomy.simulation.provenance import _fingerprint_value

    document = {
        "constructor": _callable_document(constructor, set()),
        "parameters": [[p.name, _fingerprint_value(p)] for p in default_parameters],
    }
    return canonical_handle(document)


def _check_version(version) -> int:
    try:
        if isinstance(version, bool):
            raise TypeError
        version = operator.index(version)
    except TypeError:
        raise TypeError(
            f"a part version is an integer, got {type(version).__name__}"
        ) from None
    if version < 1:
        raise ValueError(f"a part version is a positive integer, got {version}")
    return version


class ReferenceSubdiagram:
    """Registry for reusable diagram templates ("reference subdiagrams").

    A reference subdiagram is a parameterized diagram factory, a library
    part. It is registered via :meth:`register` and can then be
    instantiated multiple times with different parameter values via
    :meth:`create_diagram`.

    Each registration is a numbered version of the part. A diagram built
    from the latest version or from a pinned one (``version=``) records
    which on ``Diagram.ref_part``, a run's provenance manifest lists the
    parts and versions it used, and
    :func:`jaxonomy.simulation.moved_parts` names the parts that moved
    since.

    Example::

        def my_submodel(instance_name, parameters):
            builder = DiagramBuilder()
            gain = parameters["gain"].get()
            ...
            return builder.build(instance_name)

        ref_id = ReferenceSubdiagram.register(
            my_submodel,
            default_parameters=[Parameter("gain", 1.0)],
            ref_id="motor",
        )
        diagram = ReferenceSubdiagram.create_diagram(ref_id, "my_instance")
        pinned = ReferenceSubdiagram.create_diagram(ref_id, "other", version=1)
    """

    # The latest version of each part (constructor, default parameters).
    _registry: dict[str, Callable[[Any], "Diagram"]] = {}
    _default_parameters: dict[str, list[Parameter]] = {}  # noqa: F821
    # Every registered version of each part.
    _versions: dict[str, dict[int, PartVersion]] = {}

    @classmethod
    def create_diagram(
        cls,
        ref_id: str,
        instance_name: str,
        *args,
        instance_parameters: dict[str, Any] = None,
        version: int | None = None,
        **kwargs,
    ) -> "Diagram":
        """Create a diagram based on the given reference ID and parameters.

        Note that for submodels we evaluate all parameters, there is no
        "pure" string parameters.

        Args:
            ref_id (str): The reference ID of the diagram.
            instance_name (str): Name for this specific instance.
            *args: Variable length arguments passed to the constructor.
            instance_parameters (dict[str, Any], optional): Per-instance parameter
                overrides.  Keys must match names declared at registration time.
                Example: ``{"gain": 3.0}``
            version: The version of the part to build (a pin); the latest
                when omitted.
            **kwargs: Keyword arguments passed to the constructor.

        Returns:
            Diagram: The created diagram.

        Raises:
            ValueError: If the reference subdiagram with the given ref_id is not found.
            ValueError: If the part has no such version.
            ValueError: If an instance_parameter key does not match any registered
                parameter.
        """
        part = cls.part(ref_id, version)
        params_def = part.default_parameters

        default_params = {p.name: p for p in params_def}

        # override the default values with any 'modified' values.
        new_instance_parameters = {}
        if instance_parameters:
            for param_name, param in instance_parameters.items():
                if param_name not in default_params:
                    raise ValueError(
                        f"Parameter {param_name} not found in parameter definitions."
                    )
                new_instance_parameters[param_name] = Parameter(
                    name=param_name, value=param
                )

        all_params = {**default_params, **new_instance_parameters}

        diagram = part.constructor(
            *args,
            instance_name=instance_name,
            parameters=all_params,
            **kwargs,
        )

        diagram.ref_id = ref_id
        diagram.ref_part = PartUse(part.version, version is not None, part.fingerprint)
        diagram.instance_parameters = set(new_instance_parameters.keys())

        for param in params_def:
            if param.name in new_instance_parameters:
                diagram.declare_dynamic_parameter(
                    param.name, new_instance_parameters[param.name]
                )
            else:
                diagram.declare_dynamic_parameter(param.name, param)

        return diagram

    @staticmethod
    def register(
        constructor: ReferenceSubdiagramProtocol,
        default_parameters: list[Parameter] = None,  # noqa: F821
        ref_id: str | None = None,
        # Deprecated alias – use default_parameters instead
        parameter_definitions: list[Parameter] = None,  # noqa: F821
        version: int | None = None,
    ) -> str:
        """Register a diagram constructor as a reusable reference subdiagram.

        Args:
            constructor: A callable that builds a :class:`Diagram` given
                ``instance_name`` and ``parameters``.
            default_parameters: Default :class:`Parameter` values for this
                subdiagram.  Instances can override individual parameters at
                creation time via :meth:`create_diagram`.
            ref_id: Optional stable identifier.  A UUID is generated if omitted.
            parameter_definitions: **Deprecated** – use ``default_parameters``.
            version: The version this registers (a positive integer). When
                omitted, the next version after the latest, or the latest
                again when the constructor and default parameters are those
                of the latest (the same fingerprint).

        Registering a version that is registered with a different fingerprint
        replaces it, with a ``UserWarning``: diagrams built from it before
        are then reported by :func:`jaxonomy.simulation.moved_parts`.

        Returns:
            str: The ``ref_id`` that can be passed to :meth:`create_diagram`.
        """
        if parameter_definitions is not None:
            warnings.warn(
                "The 'parameter_definitions' argument is deprecated; "
                "use 'default_parameters' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if default_parameters is None:
                default_parameters = parameter_definitions

        if ref_id is None:
            ref_id = str(uuid4())
        if default_parameters is None:
            default_parameters = []

        fingerprint = part_fingerprint(constructor, default_parameters)
        versions = ReferenceSubdiagram._versions.setdefault(ref_id, {})
        if version is None:
            latest = max(versions, default=0)
            same = latest and versions[latest].fingerprint == fingerprint
            version = latest if same else latest + 1
        else:
            version = _check_version(version)
            old = versions.get(version)
            if old is not None and old.fingerprint != fingerprint:
                warnings.warn(
                    f"ReferenceSubdiagram {ref_id!r}: replacing version {version} "
                    "with a different constructor; diagrams built from the old "
                    "one no longer match it.",
                    UserWarning,
                    stacklevel=2,
                )

        logger.debug(
            "Registering ReferenceSubdiagram %s, version %s", ref_id, version
        )
        versions[version] = PartVersion(
            ref_id, version, constructor, default_parameters, fingerprint
        )
        latest = versions[max(versions)]
        ReferenceSubdiagram._registry[ref_id] = latest.constructor
        ReferenceSubdiagram._default_parameters[ref_id] = latest.default_parameters

        return ref_id

    @staticmethod
    def part(ref_id: str, version: int | None = None) -> PartVersion:
        """The registered ``version`` of a part, or its latest version.

        Raises:
            ValueError: The part, or that version of it, is not registered.
        """
        versions = ReferenceSubdiagram._versions.get(ref_id)
        if not versions or ref_id not in ReferenceSubdiagram._registry:
            raise ValueError(f"ReferenceSubdiagram with ref_id {ref_id} not found.")
        if version is None:
            return versions[max(versions)]
        version = _check_version(version)
        if version not in versions:
            raise ValueError(
                f"ReferenceSubdiagram {ref_id!r} has no version {version}; "
                f"its versions are {sorted(versions)}"
            )
        return versions[version]

    @staticmethod
    def versions(ref_id: str) -> list[int]:
        """The registered versions of a part, in order (empty if none)."""
        return sorted(ReferenceSubdiagram._versions.get(ref_id, {}))

    @staticmethod
    def get_default_parameters(
        ref_id: str,
    ) -> list[Parameter]:  # noqa: F821
        """Return the default parameters for the given reference subdiagram."""
        if ref_id not in ReferenceSubdiagram._default_parameters:
            return []
        return ReferenceSubdiagram._default_parameters[ref_id]

    @staticmethod
    def get_parameter_definitions(
        ref_id: str,
    ) -> list[Parameter]:  # noqa: F821
        """Return the default parameters for the given reference subdiagram.

        .. deprecated::
            Use :meth:`get_default_parameters` instead.
        """
        return ReferenceSubdiagram.get_default_parameters(ref_id)
