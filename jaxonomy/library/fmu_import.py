# SPDX-License-Identifier: MIT

"""
basic FMU import block based on FMPy package and the example:
https://github.com/CATIA-Systems/FMPy/blob/main/fmpy/examples/custom_input.py
"""

import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import warnings
from collections import namedtuple
from math import prod
from typing import TYPE_CHECKING

import numpy as np

import jax

from ..framework.error import BlockRuntimeError
from ..framework import (
    LeafSystem,
    BlockInitializationError,
    DependencyTicket,
    parameters,
)
from ..logging import logger
from ..backend import io_callback, numpy_api as npa
from ..lazy_loader import LazyLoader, LazyModuleAccessor
from .fmu_export import (
    _binary_machine,
    _normalize_machine,
    _wrapper_steps,
    wrapper_diagnostics,
)

if TYPE_CHECKING:
    import fmpy
    from fmpy import fmi1, fmi2, fmi3
    from fmpy.model_description import ScalarVariable
else:
    fmpy = LazyLoader("fmpy", globals(), "fmpy")
    fmi1 = LazyModuleAccessor(fmpy, "fmi1")
    fmi2 = LazyModuleAccessor(fmpy, "fmi2")
    fmi3 = LazyModuleAccessor(fmpy, "fmi3")
    model_description = LazyModuleAccessor(fmpy, "model_description")
    ScalarVariable = LazyModuleAccessor(model_description, "ScalarVariable")


def _is_fmi3(model_description) -> bool:
    """T-026: Detect FMI 3.0 from a parsed fmpy ``model_description``.

    fmpy stores ``fmiVersion`` as a string like ``"2.0"`` or ``"3.0"``.
    """
    return str(getattr(model_description, "fmiVersion", "")).startswith("3.")


def _fmi_call_exception():
    """Lazy resolution of fmpy's ``FMICallException``.

    fmpy defines this once in ``fmpy.fmi1``; both v2 and v3 raise it.
    Older code referenced ``fmi2.FMICallException`` / ``fmi3.FMICallException``
    which never existed and broke at runtime when an FMU error fired.
    """
    try:
        return (fmi1.FMICallException,)
    except Exception:
        return ()


def _fmi3_exceptions():
    """Back-compat alias for T-026's exception-tuple helper.

    Original T-026 logic looked up ``fmi3.FMICallException`` (which
    doesn't exist); T-026a corrected this to ``fmi1.FMICallException``.
    Kept under the original name so prior tests keep importing it.
    """
    return _fmi_call_exception()

ValueReference = int


# T-026a: per-FMI-version typed accessor table.  fmpy exposes typed
# get/set methods on the slave instance; we dispatch through these names
# rather than peppering the body of exec_step with branches.
#
# Keys are the ``ScalarVariable.type`` strings produced by fmpy's
# model_description parser; values are (getter, setter, numpy_dtype).
# A getter takes (vr, nValues) and returns a flat tuple/list; a setter
# takes (vr, values).  ``None`` for either means "unsupported in this
# FMI version".  numpy_dtype is the dtype used for output state arrays
# and for casting input values to a list the C API will accept.

_FMI2_ACCESSORS = {
    "Real":        ("getReal",     "setReal",     np.float64),
    "Integer":     ("getInteger",  "setInteger",  np.int32),
    "Enumeration": ("getInteger",  "setInteger",  np.int32),
    "Boolean":     ("getBoolean",  "setBoolean",  np.bool_),
    "String":      ("getString",   "setString",   object),
}

_FMI3_ACCESSORS = {
    "Float64":     ("getFloat64",  "setFloat64",  np.float64),
    "Float32":     ("getFloat32",  "setFloat32",  np.float32),
    "Real":        ("getFloat64",  "setFloat64",  np.float64),
    "Int8":        ("getInt8",     "setInt8",     np.int8),
    "UInt8":       ("getUInt8",    "setUInt8",    np.uint8),
    "Int16":       ("getInt16",    "setInt16",    np.int16),
    "UInt16":      ("getUInt16",   "setUInt16",   np.uint16),
    "Int32":       ("getInt32",    "setInt32",    np.int32),
    "UInt32":      ("getUInt32",   "setUInt32",   np.uint32),
    "Int64":       ("getInt64",    "setInt64",    np.int64),
    "UInt64":      ("getUInt64",   "setUInt64",   np.uint64),
    "Integer":     ("getInt32",    "setInt32",    np.int32),
    # FMI 3 models Enumeration as Int64 (verified against
    # Reference-FMUs/Feedthrough). T-026 originally dispatched it as
    # Int32 — that was a bug that didn't surface until T-026a
    # exercised it against a real FMU.
    "Enumeration": ("getInt64",    "setInt64",    np.int64),
    "Boolean":     ("getBoolean",  "setBoolean",  np.bool_),
    "String":      ("getString",   "setString",   object),
    "Binary":      ("getBinary",   "setBinary",   object),
}


def _accessor_table(fmi_version: str):
    return _FMI3_ACCESSORS if fmi_version == "3.0" else _FMI2_ACCESSORS


def _variable_n_values(variable) -> int:
    """Total scalar count for a ScalarVariable. 1 for plain scalars, the
    product of dimensions for arrays. fmpy populates ``.shape`` with
    a tuple of ints for resolved dimensions and ``()`` for scalars."""
    shape = getattr(variable, "shape", ()) or ()
    if not shape:
        return 1
    return int(prod(shape))


def _variable_shape(variable) -> tuple:
    return tuple(getattr(variable, "shape", ()) or ())


# ── The FMU's binary for this host: present, built, or explained ─────
#
# fmpy loads ``binaries/<platform>/<modelIdentifier>`` from the extracted
# FMU and, when it is missing, reports only that path. FMI 2.0 names the
# folder by OS and word size (``darwin64``), FMI 3.0 by architecture and
# OS (``aarch64-darwin``); the FMI 2.0 name does not say which instruction
# set the binary is, so an x86-64 ``darwin64`` binary is as unusable on
# Apple silicon as a missing one.

_LANGUAGE_STD = {
    "C89": "c89", "C90": "c90", "C99": "c99", "C11": "c11", "C17": "c17",
    "C++11": "c++11", "C++14": "c++14", "C++17": "c++17", "C++20": "c++20",
}
_CXX_SUFFIXES = (".cc", ".cpp", ".cxx", ".c++")


def _host_binary_dir(fmi_version: str) -> str:
    """The ``binaries/`` folder fmpy loads from on this host."""
    return fmpy.platform_tuple if fmi_version == "3.0" else fmpy.platform


def _fmu_build_cache_dir() -> str:
    """Where binaries built from FMU sources are kept between processes.

    ``JAXONOMY_FMU_CACHE_DIR`` overrides ``~/.cache/jaxonomy/fmu``; delete
    the directory to force a rebuild (after a compiler upgrade, say).
    """
    return os.path.expanduser(
        os.environ.get("JAXONOMY_FMU_CACHE_DIR") or "~/.cache/jaxonomy/fmu"
    )


def _install_binary(source: str, target: str) -> None:
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target)


def _ensure_host_binary(
    file_name, unzipdir, model_description, model_identifier, fmi_version
) -> None:
    """Make ``unzipdir`` hold a binary this host can load, or raise why not.

    Only the temporary extraction is written to, never the user's ``.fmu``.
    In order: a usable binary shipped for this host is left alone; else an
    FMU that ships its C sources is built for this host (once, into the
    build cache); else an FMU exported through PythonFMU, whose binary is
    the generic wrapper around its Python model, gets the wrapper the
    installed pythonfmu has for this host.
    """
    host_dir = _host_binary_dir(fmi_version)
    lib_name = model_identifier + fmpy.sharedLibraryExtension
    lib_path = os.path.join(unzipdir, "binaries", host_dir, lib_name)
    host_machine = _normalize_machine(platform.machine())

    wrong_isa = None
    if os.path.isfile(lib_path):
        machine = _binary_machine(lib_path)
        if machine is None or machine == host_machine:
            return
        wrong_isa = machine

    if model_description.buildConfigurations:
        built = _build_host_binary(
            file_name, unzipdir, model_description, model_identifier, host_dir
        )
        _install_binary(built, lib_path)
        return

    is_pythonfmu = os.path.isfile(
        os.path.join(unzipdir, "resources", "slavemodule.txt")
    )
    if is_pythonfmu and fmi_version != "3.0":
        wrapper = wrapper_diagnostics()
        if wrapper["present"] and wrapper["arch_matches_host"]:
            logger.info(
                "FMU %s: using the installed pythonfmu %s wrapper",
                os.path.basename(str(file_name)), host_dir,
            )
            _install_binary(wrapper["path"], lib_path)
            return

    binaries = os.path.join(unzipdir, "binaries")
    shipped = sorted(
        d for d in (os.listdir(binaries) if os.path.isdir(binaries) else [])
        if os.path.isdir(os.path.join(binaries, d))
        and os.listdir(os.path.join(binaries, d))
    )
    message = (
        f"FMU {os.path.basename(str(file_name))} (FMI {fmi_version}) has no "
        f"binary for this host ({fmpy.system}, {host_machine}). This host "
        f"loads binaries/{host_dir}/{lib_name}, "
        + (
            f"which this FMU ships built for {wrong_isa}. "
            if wrong_isa
            else "which this FMU does not ship. "
        )
        + f"It ships binaries for: {', '.join(shipped) or 'no platform'}. "
    )
    if is_pythonfmu:
        message += (
            "It was exported through PythonFMU, whose binary is a generic "
            "wrapper around the model's Python code, but the installed "
            f"pythonfmu has no {host_dir} wrapper for {host_machine} either. "
            + _wrapper_steps(fmpy.system, host_machine)
        )
    elif os.path.isdir(os.path.join(unzipdir, "sources")):
        message += (
            "It ships a sources/ folder but lists no source files to build, "
            "so it cannot be built here either."
        )
    else:
        message += (
            "It ships no C sources (no sources/ folder), so it cannot be "
            "built here either. Re-export it with a binary for this platform "
            "or with its source code, or run it on a platform it ships."
        )
    raise RuntimeError(message)


def _find_compiler(cxx: bool):
    names = ("c++", "clang++", "g++") if cxx else ("cc", "clang", "gcc")
    for candidate in (os.environ.get("CXX" if cxx else "CC"), *names):
        found = candidate and shutil.which(candidate)
        if found:
            return found
    return None


def _build_host_binary(
    file_name, unzipdir, model_description, model_identifier, host_dir
) -> str:
    """Compile the FMU's sources for this host; return the cached library.

    The cache key is the FMU file's SHA-256, so a changed FMU rebuilds and
    an unchanged one is compiled once. The source list, include folders,
    preprocessor definitions and language come from the model description
    (FMI 2.0 ``SourceFiles``, FMI 3.0 ``buildDescription.xml``); the FMI
    headers, which an FMU may leave to the importer, come from fmpy.
    """
    fmu = os.path.basename(str(file_name))
    digest = hashlib.sha256()
    with open(file_name, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    out_dir = os.path.join(
        _fmu_build_cache_dir(), digest.hexdigest()[:32], host_dir
    )
    out = os.path.join(out_dir, model_identifier + fmpy.sharedLibraryExtension)
    if os.path.isfile(out):
        return out

    if fmpy.system == "windows":
        raise RuntimeError(
            f"FMU {fmu} ships no binary for {host_dir}, only C sources, and "
            "building FMU sources is not supported on Windows hosts."
        )

    configs = model_description.buildConfigurations
    config = next(
        (c for c in configs if c.modelIdentifier == model_identifier), configs[0]
    )
    sources_dir = os.path.join(unzipdir, "sources")
    files, includes, defines, language = [], [sources_dir], [], None
    for file_set in config.sourceFileSets:
        files += [os.path.join(sources_dir, f) for f in file_set.sourceFiles]
        includes += [os.path.join(sources_dir, d) for d in file_set.includeDirectories]
        defines += [
            f"-D{d.name}" if d.value is None else f"-D{d.name}={d.value}"
            for d in file_set.preprocessorDefinitions
        ]
        language = language or file_set.language
    includes.append(os.path.join(os.path.dirname(fmpy.__file__), "c-code"))

    cxx = (language or "").startswith("C++") or any(
        f.lower().endswith(_CXX_SUFFIXES) for f in files
    )
    compiler = _find_compiler(cxx)
    if compiler is None:
        raise RuntimeError(
            f"FMU {fmu} ships no binary for {host_dir} but ships its C "
            f"sources; no {'C++' if cxx else 'C'} compiler was found to build "
            f"them. Install one, or set {'CXX' if cxx else 'CC'}."
        )

    os.makedirs(out_dir, exist_ok=True)
    partial = f"{out}.{os.getpid()}.partial"
    std = _LANGUAGE_STD.get(language)
    command = [
        compiler, "-shared", "-fPIC", "-O2",
        *([f"-std={std}"] if std else []),
        *(f"-I{d}" for d in includes),
        *defines,
        *files,
        "-o", partial,
        "-lm",
    ]
    logger.info("FMU %s: building %s from its sources into %s", fmu, host_dir, out_dir)
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0 or not os.path.isfile(partial):
        if os.path.exists(partial):
            os.remove(partial)
        raise RuntimeError(
            f"FMU {fmu} has no binary for this host, and building it from "
            f"its sources for {host_dir} failed "
            f"({os.path.basename(compiler)} exited with status "
            f"{done.returncode}):\n{(done.stderr or done.stdout).strip()}"
        )
    os.replace(partial, out)
    return out


# FMI names a unit in Modelica's grammar: factors joined by ``.``, each a
# symbol with its integer exponent appended (``kg.m2``, ``m/s2``, ``s-1``).
_MODELICA_SYMBOLS = {"Ohm": "ohm"}


def _modelica_unit_spec(text: str) -> str:
    out = []
    for part in re.split(r"([./()*])", text):
        if part == ".":
            out.append("*")
            continue
        m = re.fullmatch(r"([A-Za-z_]+)(-?\d+)?", part)
        if m is None:
            out.append(part)
            continue
        symbol, exponent = m.groups()
        symbol = _MODELICA_SYMBOLS.get(symbol, symbol)
        out.append(symbol if exponent is None else f"{symbol}**{exponent}")
    return "".join(out)


def fmi_unit(text):
    """The :class:`~jaxonomy.framework.units.Unit` an FMI variable's ``unit``
    names, read as the engine's units are or in Modelica's grammar (``N.m``,
    ``kg.m2``, ``m/s2``, ``s-1``); ``None`` for no unit or the dimensionless
    ``"1"``. Raises ``ValueError`` for a unit neither reads."""
    from ..framework.units import parse_unit

    if text is None:
        return None
    text = str(text).strip()
    if text in ("", "1"):
        return None
    try:
        return parse_unit(text)
    except ValueError:
        return parse_unit(_modelica_unit_spec(text))


def _fmi_port_units(block_name, variables):
    """Each variable's unit (its own, or its declared type's), by name; a
    unit the engine cannot read is left out, named in one warning."""
    units, unread = {}, []
    for variable in variables:
        text = getattr(variable, "unit", None) or getattr(
            getattr(variable, "declaredType", None), "unit", None
        )
        try:
            units[variable.name] = fmi_unit(text)
        except ValueError:
            units[variable.name] = None
            unread.append(f"{variable.name!r} ({text!r})")
    if unread:
        warnings.warn(
            f"FMU block {block_name!r}: the unit of " + ", ".join(unread)
            + " is not one the engine reads, so its port carries no unit.",
            UserWarning,
            stacklevel=3,
        )
    return units


class ModelicaFMU(LeafSystem):
    # Should we pass parameter overrides via kwargs? Sounds like it could conflict
    # in some rare cases (eg. dt, name...). The corresponding definition in
    # block_interface.py is pretty fragile in this regard.
    def __init__(
        self,
        file_name,
        dt,
        name=None,
        input_names: list[str] = None,
        output_names: list[str] = None,
        parameters: dict = None,
        start_time: float = 0.0,
        first_step_at_zero: bool = True,
        **kwargs,
    ):
        """Load and execute an FMU for Co-Simulation.

        .. warning:: **One instance per FMU per process** for FMUs built
            with pythonfmu (e.g. via :func:`jaxonomy.library.build_fmu`).
            The embedded-Python wrapper holds a process-wide
            ``Py_Initialize`` singleton, so instantiating the same
            ``.fmu`` dylib twice in one Python process fails. For
            multi-start or batched co-simulation, isolate each instance
            in its own process (``multiprocessing`` /
            ``concurrent.futures.ProcessPoolExecutor`` with the *spawn*
            start method, or a ``subprocess`` running a small driver
            script) and aggregate results afterwards. This is an
            upstream pythonfmu limitation, not a Jaxonomy one; FMUs from
            other exporters (OpenModelica, Dymola, Reference-FMUs) do
            not carry it.

        .. note:: **Host binaries.** An FMU runs from the binary it ships
            for this host's platform folder (FMI 2.0 ``darwin64`` /
            ``linux64`` / ``win64``; FMI 3.0 ``aarch64-darwin``,
            ``x86_64-linux``, ...). When it ships none for this host, or
            ships one for another instruction set, an FMU with C sources
            is compiled on load with the system C compiler (``CC``, else
            ``cc``) into ``~/.cache/jaxonomy/fmu`` (override with
            ``JAXONOMY_FMU_CACHE_DIR``), once per FMU file content. An FMU
            exported through PythonFMU gets the wrapper the installed
            pythonfmu has for this host. Otherwise loading fails with an
            error naming the platforms the FMU ships and the one this
            host needs.

        Args:
            file_name (str): path to FMU file
            dt (float): stepsize for FMU simulation
            name (str, optional): name of block
            input_names (list[str], optional): if set, only expose these inputs
            output_names (list[str], optional): if set, only expose these outputs
            parameters (dict, optional): dictionary of parameter overrides
            start_time (float, optional): FMU experiment start time.
            first_step_at_zero (bool, optional): Default ``True``. The
                first FMU step fires at ``t=0``: each update reads the
                FMU's outputs at the current communication point, sets
                the inputs, then steps to the next point, so the output
                at ``t = k dt`` is the FMU's output at ``k dt`` — the
                trace an FMI master such as ``fmusim`` records. Pass
                ``False`` to fire the first step at ``t=dt`` instead
                (offset by one sample), which holds the initial outputs
                through ``t=dt`` and records one communication step
                behind that trace.
            kwargs: ignored
        """
        try:
            super().__init__(name=name)
            self._init(
                file_name,
                dt,
                name=name or f"fmu_{self.system_id}",
                input_names=input_names,
                output_names=output_names,
                parameters=parameters,
                start_time=start_time,
                first_step_at_zero=first_step_at_zero,
            )
        except Exception as e:
            logger.error(
                "Failed to initialize FMU block %s (%s): %s", name, self.system_id, e
            )
            raise BlockInitializationError(str(e), system=self)

    @parameters(static=["file_name"])
    def _init(
        self,
        file_name,
        dt,
        name: str,
        input_names: list[str] = None,
        output_names: list[str] = None,
        parameters: dict = None,
        start_time: float = 0.0,
        first_step_at_zero: bool = True,
    ):
        self.dt = dt

        # read the model description
        model_description = fmpy.read_model_description(file_name)

        # extract the FMU
        unzipdir = fmpy.extract(file_name)

        # T-026: dispatch on FMI version.  FMI 3.0 has a different slave
        # class and uses type-specific getters (getFloat64, getInt32, ...)
        # in place of FMI 2.0's untyped getReal / getInteger.
        self._fmi_version = "3.0" if _is_fmi3(model_description) else "2.0"
        if self._fmi_version == "3.0":
            cs = model_description.coSimulation
            if cs is None:
                # Reference-FMUs Clocks.fmu, e.g., is scheduledExecution-only —
                # a different fmpy class (FMU3ScheduledExecution) and a
                # different stepping protocol. Out of scope for the
                # co-simulation block.
                raise BlockInitializationError(
                    f"FMU {file_name} has no co-simulation interface "
                    f"(only modelExchange / scheduledExecution). "
                    f"ModelicaFMU only supports co-simulation FMUs.",
                    system=self,
                )
            _ensure_host_binary(
                file_name, unzipdir, model_description, cs.modelIdentifier, "3.0"
            )
            self.fmu = fmu = fmi3.FMU3Slave(
                guid=model_description.guid,
                unzipDirectory=unzipdir,
                modelIdentifier=cs.modelIdentifier,
                instanceName=name,
            )
            fmu.instantiate()
            # FMI 3.0 collapses setupExperiment into enterInitializationMode
            # via keyword args.
            fmu.enterInitializationMode(startTime=start_time)
        else:
            _ensure_host_binary(
                file_name, unzipdir, model_description,
                model_description.coSimulation.modelIdentifier, "2.0",
            )
            self.fmu = fmu = fmi2.FMU2Slave(
                guid=model_description.guid,
                unzipDirectory=unzipdir,
                modelIdentifier=model_description.coSimulation.modelIdentifier,
                instanceName=name,
            )
            fmu.instantiate()
            # setup and set startTime before entering initialization mode
            # per FMI 2.0.4 section 2.1.6.
            fmu.setupExperiment(startTime=start_time)
            # enter initialization mode before get/set params per FMI 2.0.4 section 4.2.4.
            fmu.enterInitializationMode()

        # collect the value references
        self.fmu_inputs: list[ValueReference] = []
        self.fmu_outputs: list[ValueReference] = []
        # T-026a: parallel ScalarVariable arrays so exec_step can dispatch
        # each port to the right typed getter/setter (mixed-type FMUs)
        # and reshape array I/O.
        self.fmu_input_vars: list = []
        self.fmu_output_vars: list = []

        inputs_by_name: dict[str, ScalarVariable] = {}
        outputs_by_name: dict[str, ScalarVariable] = {}
        variable_by_id: dict[int, ScalarVariable] = {}

        # FIXME: we rely on the XML file here, but jaxonomy uses a similar
        # JSON file with altered variable names.
        # TODO: implement support for parsing that file and mapping from
        # jaxonomy json name to/from xml name properly.
        def _compatible_param_name(name):
            return name.replace(".", "_")

        for variable in model_description.modelVariables:
            if variable.causality == "input":
                variable_by_id[variable.valueReference] = variable
                inputs_by_name[variable.name] = variable
            elif variable.causality == "output":
                variable_by_id[variable.valueReference] = variable
                outputs_by_name[variable.name] = variable
            elif variable.causality == "parameter" and parameters is not None:
                compat_name = _compatible_param_name(variable.name)
                parameter_value = parameters.get(compat_name, None)
                if parameter_value is None:
                    continue

                logger.debug(
                    "Setting parameter #%d '%s' <%s>: %s %s",
                    variable.valueReference,
                    variable.name,
                    variable.type,
                    parameter_value,
                    type(parameter_value),
                )

                # Values at this point have been wrapped into np.ndarray of
                # shape () via jaxonomy's JSON parsing. Enumerations are ints.
                # T-026: dispatch to v3 setter names where applicable.
                self._set_value(fmu, variable, parameter_value, name)

        # If input_names or output_names are set, we filter out the variables
        # exposed as I/O ports to match those. This so that the ports in model.json
        # actually match those in the FMU.
        # NOTE: Maybe this is unnecessarily complicated.
        # T-026a: types we can't represent inside the JAX-traced state.
        # Exclude them from the *default* port set; users who actually want
        # them must opt in via input_names/output_names and handle the
        # object dtype themselves.
        _NON_JAX_TYPES = {"String", "Binary"}

        def _accept_default(variable, role):
            if variable.type in _NON_JAX_TYPES:
                logger.warning(
                    "FMU %s: skipping %s port %r (type %s — not "
                    "representable as a JAX array; pass via "
                    "%s_names to expose it explicitly)",
                    name, role, variable.name, variable.type, role,
                )
                return False
            return True

        if input_names is not None:
            for in_name in input_names:
                if in_name not in inputs_by_name:
                    raise BlockInitializationError(
                        f"Input port {in_name} found on the block { name} "
                        + f"but not found in FMU {file_name}",
                        system=self,
                    )
                variable = inputs_by_name[in_name]
                self.fmu_inputs.append(variable.valueReference)
                self.fmu_input_vars.append(variable)
        else:
            for in_name, variable in inputs_by_name.items():
                if not _accept_default(variable, "input"):
                    continue
                self.fmu_inputs.append(variable.valueReference)
                self.fmu_input_vars.append(variable)

        if output_names is not None:
            for out_name in output_names:
                if out_name not in outputs_by_name:
                    raise BlockInitializationError(
                        f"Input port {out_name} found on the block { name} "
                        + f"but not found in FMU {file_name}",
                        system=self,
                    )
                variable = outputs_by_name[out_name]
                self.fmu_outputs.append(variable.valueReference)
                self.fmu_output_vars.append(variable)
        else:
            for out_name, variable in outputs_by_name.items():
                if not _accept_default(variable, "output"):
                    continue
                self.fmu_outputs.append(variable.valueReference)
                self.fmu_output_vars.append(variable)

        units = _fmi_port_units(name, self.fmu_input_vars + self.fmu_output_vars)
        for variable in self.fmu_input_vars:
            self.declare_input_port(name=variable.name, units=units[variable.name])

        # T-026a: pre-compute per-type read/write groupings so the
        # io_callback at every step can dispatch with one batched call
        # per type instead of one per port.
        self._output_groups = self._build_groups(self.fmu_output_vars, "get")
        self._input_groups = self._build_groups(self.fmu_input_vars, "set")

        # exit initialization mode after get/set params per FMI 2.0.4 section 4.2.4.
        fmu.exitInitializationMode()

        # Declare a discrete state component for each of the output
        # variables. T-026a fix: index by position into fmu_output_vars,
        # not by valueReference — FMI 3 alias variables (e.g. BouncingBall's
        # ``h`` and ``h_ft`` sharing vr=1) collapse a dict-by-vr lookup.
        self.state_names = [v.name for v in self.fmu_output_vars]
        self.DiscreteStateType = namedtuple("DiscreteState", self.state_names)

        # Create the default discrete state values
        default_values = {}
        for variable in self.fmu_output_vars:
            start_value = self._get_value(fmu, variable)
            default_values[variable.name] = start_value

        # Map the default values to array-like types so that they have shape and dtype
        default_state = jax.tree_util.tree_map(
            npa.asarray, self.DiscreteStateType(**default_values)
        )
        self.declare_discrete_state(default_value=default_state, as_array=False)

        # Declare an output port for each of the output variables
        def _make_output_callback(o_port_name):
            def _output(time, state, *inputs, **parameters):
                return getattr(state.discrete_state, o_port_name)

            return _output

        for o_port_name in default_values:
            self.declare_output_port(
                _make_output_callback(o_port_name),
                name=o_port_name,
                prerequisites_of_calc=[DependencyTicket.xd],
                requires_inputs=False,
                units=units.get(o_port_name),
            )

        # The step function acts as a periodic update that will update all components
        # of the discrete state.
        #
        # A5 (jax.grad-through-FMU): an FMU co-simulation step is an opaque
        # external call routed through ``io_callback`` — JAX has no derivative
        # rule for it, and a naive ``jax.grad`` otherwise dies with the generic
        # "IO callbacks do not support JVP". Wrap the step in a ``custom_jvp``
        # whose JVP rule raises a clear, FMU-specific error with concrete
        # workarounds, so the failure names the cause instead of leaving the
        # user to decode a backend message. The forward (primal) path is
        # unchanged — ``custom_jvp`` only intercepts differentiation.
        block_name = self.name

        @jax.custom_jvp
        def _fmu_step(time, state, inputs_tuple):
            return io_callback(
                self.exec_step, default_state, time, state, *inputs_tuple
            )

        @_fmu_step.defjvp
        def _fmu_step_jvp(primals, tangents):
            raise BlockRuntimeError(
                "jax.grad / jax.jvp through a ModelicaFMU block "
                f"({block_name!r}) is not supported: an FMU co-simulation step "
                "is an opaque external call (via io_callback / fmpy) with no "
                "analytic derivative. To obtain sensitivities, either (a) use "
                "finite differences over the FMU inputs/parameters (perturb in "
                "plain numpy outside jax.grad, or use jaxonomy.uq Monte Carlo / "
                "Sobol), or (b) replace the FMU with a native jaxonomy model "
                "for the part of the system you need to differentiate. The "
                "forward simulation (no jax.grad) works fine.",
                system=self,
            )

        def _step(time, state, *inputs):
            # Use the io_callback (wrapped for a clear grad-time error) so that
            # we can call the untraceable FMU object.
            return _fmu_step(time, state, tuple(inputs))

        # ``first_step_at_zero`` (default) fires at 0, dt, ... so the
        # output at ``k dt`` is the FMU's output there, as an FMI master
        # records it; ``offset=dt`` records one communication step behind.
        # See the constructor docstring.
        self._first_step_at_zero = first_step_at_zero
        self.declare_periodic_update(
            _step,
            period=dt,
            offset=0.0 if first_step_at_zero else dt,
        )

    # T-026 / T-026a: type-dispatch helpers covering both FMI 2 and FMI 3.
    def _set_value(self, fmu, variable, value, block_name):
        """Set one variable on the FMU using the right typed setter.

        Supports scalar and array variables. ``value`` may be a scalar,
        a numpy/jax array, or any iterable; it is flattened to length
        ``prod(variable.shape)`` before the C call.
        """
        table = _accessor_table(self._fmi_version)
        vt = variable.type
        if vt not in table or table[vt][1] is None:
            raise BlockInitializationError(
                f"Unsupported FMI {self._fmi_version} variable type "
                f"{vt!r} for parameter {variable.name} in FMU block "
                f"{block_name}",
                system=self,
            )
        _, setter_name, dtype = table[vt]
        ref = [variable.valueReference]
        n = _variable_n_values(variable)
        try:
            if dtype is object:  # String / Binary — pass through as-is
                if n == 1:
                    fmu_values = [value if isinstance(value, (str, bytes))
                                  else str(value)]
                else:
                    fmu_values = list(value)
            elif dtype is np.bool_:
                arr = np.asarray(value).reshape(-1).astype(np.bool_)
                fmu_values = [bool(v) for v in arr]
            else:
                arr = np.asarray(value).reshape(-1).astype(dtype, copy=False)
                fmu_values = arr.tolist()
            if len(fmu_values) != n:
                raise ValueError(
                    f"variable {variable.name} expects {n} values "
                    f"(shape={_variable_shape(variable)}), got {len(fmu_values)}"
                )
            getattr(fmu, setter_name)(ref, fmu_values)
        except Exception as e:
            raise BlockInitializationError(
                f"Failed to set parameter {variable.name}: {e}", system=self,
            ) from e

    def _get_value(self, fmu, variable):
        """Read one variable from the FMU using the version-correct getter.

        Returns a Python scalar for shape-() variables and a numpy
        ndarray of the right dtype/shape for array variables.
        """
        table = _accessor_table(self._fmi_version)
        vt = variable.type
        if vt not in table or table[vt][0] is None:
            raise NotImplementedError(
                f"Unsupported FMI {self._fmi_version} variable type {vt!r} for "
                f"output port {variable.name}"
            )
        getter_name, _, dtype = table[vt]
        ref = [variable.valueReference]
        shape = _variable_shape(variable)
        n = _variable_n_values(variable)
        # FMI 3 typed getters take nValues for arrays. FMI 2 has no array
        # type at the C level, so n is always 1 there.
        if self._fmi_version == "3.0" and n != 1:
            raw = getattr(fmu, getter_name)(ref, n)
        else:
            raw = getattr(fmu, getter_name)(ref)
        if not shape:
            return raw[0]
        if dtype is object:
            return np.asarray(list(raw), dtype=object).reshape(shape)
        return np.asarray(raw, dtype=dtype).reshape(shape)

    def _build_groups(self, variables, mode):
        """T-026a: bucket variables by FMI type for one batched call per
        type. Returns a list of (accessor_name, dtype, port_indices,
        value_refs, n_values_per_ref, shapes).

        ``mode`` selects the column from the type table — ``"get"`` or
        ``"set"``. Per-port reshapes happen in exec_step using the
        recorded shapes; cumulative offsets are recomputed from
        n_values_per_ref to keep the structure light.
        """
        col = 0 if mode == "get" else 1
        table = _accessor_table(self._fmi_version)
        by_type: dict[str, dict] = {}
        for idx, var in enumerate(variables):
            vt = var.type
            if vt not in table or table[vt][col] is None:
                raise BlockInitializationError(
                    f"Unsupported FMI {self._fmi_version} {mode}-port type "
                    f"{vt!r} on variable {var.name}", system=self,
                )
            accessor_name, _setter, dtype = table[vt]
            if mode == "set":
                accessor_name = table[vt][1]
            bucket = by_type.setdefault(vt, {
                "accessor": accessor_name, "dtype": dtype,
                "indices": [], "refs": [], "nvals": [], "shapes": [],
            })
            bucket["indices"].append(idx)
            bucket["refs"].append(var.valueReference)
            bucket["nvals"].append(_variable_n_values(var))
            bucket["shapes"].append(_variable_shape(var))
        return list(by_type.values())

    def _create_discrete_state_type(self, fmu, fmu_outputs, variables):
        self.state_names = [variables[output_ref].name for output_ref in fmu_outputs]
        self.DiscreteStateType = namedtuple("DiscreteState", self.state_names)

    def exec_step(self, time, state, *inputs, **parameters):
        # NOTE: We should get the fmu from the context in order to build a pure
        # function but it is very unlikely this would ever work with FMUs since
        # they have their own internal hidden state. More context here:
        # https://github.com/machinavitalis/jaxonomy/pull/5330/files#r1419062533
        # Also look at that PR to see the previous implementation (it worked with
        # a single I/O port).

        try:
            fmu = self.fmu

            # Note: although it may appear that the order of operations below is
            # backwards, e.g. 1] get_outputs, 2] set_inputs, 3] step, this is
            # actually intentional.
            # Explanation by example assuming 1sec update intervals.
            # The reason get_outputs happens before set_inputs and 'step, is that
            # at t=0, the fmu outputs are already at t=0, so we can just read them.
            # Then, the fmu should get inputs at t=0, and use those to take a step
            # to t=1. The step operation, using inputs at t=0, puts the fmu in a
            # state where it outputs are now at t=1. This we cannot read them until
            # next update interval at t=1.

            # T-026a: read every output type group, then write every input
            # type group. One C call per type. Arrays are reshaped on read
            # and flattened on write.
            xd: dict = {}
            is_v3 = self._fmi_version == "3.0"
            for grp in self._output_groups:
                refs = grp["refs"]
                total_n = sum(grp["nvals"])
                if is_v3 and total_n != len(refs):
                    raw = getattr(fmu, grp["accessor"])(refs, total_n)
                else:
                    raw = getattr(fmu, grp["accessor"])(refs)
                # Walk the flat result and slice per port.
                offset = 0
                for port_idx, n, shape in zip(grp["indices"], grp["nvals"], grp["shapes"]):
                    chunk = raw[offset:offset + n]
                    offset += n
                    name = self.state_names[port_idx]
                    if not shape:
                        xd[name] = chunk[0]
                    elif grp["dtype"] is object:
                        xd[name] = np.asarray(list(chunk), dtype=object).reshape(shape)
                    else:
                        xd[name] = np.asarray(chunk, dtype=grp["dtype"]).reshape(shape)

            # Group inputs by type and flatten each port's value to that
            # type's batched ``set...`` call.
            for grp in self._input_groups:
                values_flat = []
                for port_idx, n, shape in zip(grp["indices"], grp["nvals"], grp["shapes"]):
                    val = inputs[port_idx]
                    if grp["dtype"] is object:
                        if n == 1:
                            values_flat.append(
                                val if isinstance(val, (str, bytes)) else str(val)
                            )
                        else:
                            values_flat.extend(list(val))
                    elif grp["dtype"] is np.bool_:
                        arr = np.asarray(val).reshape(-1).astype(np.bool_)
                        values_flat.extend(bool(v) for v in arr)
                    else:
                        arr = np.asarray(val).reshape(-1).astype(grp["dtype"], copy=False)
                        values_flat.extend(arr.tolist())
                getattr(fmu, grp["accessor"])(grp["refs"], values_flat)

            # Advance the FMU in time. doStep wants currentCommunicationPoint
            # to be the *start* of the step interval — the FMU's own internal
            # time — and strict FMUs (e.g. Reference-FMUs/BouncingBall) error
            # otherwise. That start follows whichever grid the periodic update
            # runs on: firing at dt, 2dt, ... it is one period back, while
            # first_step_at_zero fires at 0, dt, ... and it is the update time
            # itself. Subtracting a period unconditionally would step from -dt
            # on the first call and leave the phase lag the flag exists to
            # remove.
            fmu.doStep(
                currentCommunicationPoint=(
                    float(time)
                    if getattr(self, "_first_step_at_zero", False)
                    else float(time) - self.dt
                ),
                communicationStepSize=self.dt,
            )

        except (*_fmi_call_exception(),) as e:
            logger.error(
                "Failed to run FMU block %s (%s): %s", self.name, self.system_id, e
            )
            raise BlockRuntimeError(str(e), system=self) from e

        xd = jax.tree_util.tree_map(npa.asarray, xd)

        return self.DiscreteStateType(**xd)


class ModelicaFMUME(LeafSystem):
    """Import an FMI **model-exchange** FMU as a continuous-time block.

    Where :class:`ModelicaFMU` imports a co-simulation FMU (the FMU owns
    a solver; this block samples it on a fixed communication grid), a
    model-exchange FMU exposes only its right-hand side and leaves
    integration to the importer. Jaxonomy's solvers take that over, which
    buys two things over the co-simulation path:

    - **No communication-step error.** A co-simulation import holds its
      inputs constant across each step, so agreement with the exporting
      tool is first-order in ``dt``. Here the FMU's derivatives are
      evaluated inside the adaptive solver and accuracy is set by
      ``rtol``/``atol`` instead.
    - **Events resolved by the host.** Each FMI event indicator becomes a
      jaxonomy zero-crossing, so the solver localizes the crossing and
      then runs the FMU's event iteration, rather than stepping over it.

    This is also the interface many tools export: OpenModelica emits
    model exchange, and its own importer accepts nothing else.

    An FMU without a binary for this host is handled as in
    :class:`ModelicaFMU`: built from its C sources when it ships them,
    otherwise refused with the platforms it ships and the one needed.

    Args:
        file_name (str): path to the FMU file.
        name (str, optional): name of the block.
        input_names (list[str], optional): if set, expose only these inputs.
        output_names (list[str], optional): if set, expose only these outputs.
        parameters (dict, optional): parameter overrides applied during
            initialization.
        start_time (float, optional): FMI experiment start time.

    .. warning:: An FMU instance is a stateful C object reached through
        ``io_callback``, so this block is **not** ``vmap``-safe and is not
        differentiable — the same boundary caveats as
        :class:`ModelicaFMU`. Every derivative evaluation re-sends time,
        state, and inputs before reading, which keeps the callback a pure
        function of ``(t, x, u)`` and therefore safe under the rejected
        steps and stage evaluations of an adaptive solver.

    .. note:: ``fmi2CompletedIntegratorStep`` is not called: jaxonomy's
        solvers expose no accepted-step hook to drive it from. FMUs that
        rely on it to flag step events (rather than on event indicators)
        may miss those events.

    .. important:: Every callback here passes ``ordered=True``. An FMU is
        a stateful C object and the event reset *mutates* it (the FMI
        event iteration advances discrete state), so with the default
        unordered ``io_callback`` XLA is free to schedule that mutation
        against the derivative, guard, and output reads in any order.
        The result was nondeterministic — identical inputs produced a
        correct bounce on one run and a ball falling through the floor
        on the next. Reads alone would tolerate reordering, since each
        re-sends ``(t, x, u)`` before reading; the mutation is what makes
        ordering load-bearing. Do not drop it.
    """

    def __init__(
        self,
        file_name,
        name=None,
        input_names: list[str] = None,
        output_names: list[str] = None,
        parameters: dict = None,
        start_time: float = 0.0,
        **kwargs,
    ):
        try:
            super().__init__(name=name)
            self._init_me(
                file_name,
                name=name or f"fmu_me_{self.system_id}",
                input_names=input_names,
                output_names=output_names,
                parameters=parameters,
                start_time=start_time,
            )
        except BlockInitializationError:
            raise
        except Exception as e:
            logger.error(
                "Failed to initialize model-exchange FMU block %s (%s): %s",
                name, self.system_id, e,
            )
            raise BlockInitializationError(str(e), system=self)

    @parameters(static=["file_name"])
    def _init_me(
        self,
        file_name,
        name: str,
        input_names: list[str] = None,
        output_names: list[str] = None,
        parameters: dict = None,
        start_time: float = 0.0,
    ):
        model_description = fmpy.read_model_description(file_name)
        unzipdir = fmpy.extract(file_name)
        self._fmi_version = "3.0" if _is_fmi3(model_description) else "2.0"

        me = model_description.modelExchange
        if me is None:
            raise BlockInitializationError(
                f"FMU {file_name} has no model-exchange interface. Use "
                f"ModelicaFMU for a co-simulation FMU.",
                system=self,
            )
        _ensure_host_binary(
            file_name, unzipdir, model_description, me.modelIdentifier,
            self._fmi_version,
        )

        if self._fmi_version == "3.0":
            self.fmu = fmu = fmi3.FMU3Model(
                guid=model_description.guid,
                unzipDirectory=unzipdir,
                modelIdentifier=me.modelIdentifier,
                instanceName=name,
            )
            fmu.instantiate()
            fmu.enterInitializationMode(startTime=start_time)
        else:
            self.fmu = fmu = fmi2.FMU2Model(
                guid=model_description.guid,
                unzipDirectory=unzipdir,
                modelIdentifier=me.modelIdentifier,
                instanceName=name,
            )
            fmu.instantiate()
            fmu.setupExperiment(startTime=start_time)
            fmu.enterInitializationMode()

        self._in_event_mode = False
        self.fmu_inputs, self.fmu_input_vars = [], []
        self.fmu_outputs, self.fmu_output_vars = [], []
        inputs_by_name, outputs_by_name = {}, {}

        for variable in model_description.modelVariables:
            if variable.causality == "input":
                inputs_by_name[variable.name] = variable
            elif variable.causality == "output":
                outputs_by_name[variable.name] = variable
            elif variable.causality == "parameter" and parameters is not None:
                value = parameters.get(variable.name.replace(".", "_"))
                if value is not None:
                    self._set_value(fmu, variable, value, name)

        _NON_JAX_TYPES = {"String", "Binary"}

        def _selected(by_name, requested, role):
            if requested is None:
                return [
                    (n, v) for n, v in by_name.items()
                    if v.type not in _NON_JAX_TYPES
                ]
            missing = [n for n in requested if n not in by_name]
            if missing:
                raise BlockInitializationError(
                    f"{role} port(s) {missing} not found in FMU {file_name}",
                    system=self,
                )
            return [(n, by_name[n]) for n in requested]

        for in_name, variable in _selected(inputs_by_name, input_names, "Input"):
            self.fmu_inputs.append(variable.valueReference)
            self.fmu_input_vars.append(variable)

        for out_name, variable in _selected(outputs_by_name, output_names, "Output"):
            # FMI 3 alias variables share a valueReference (Reference-FMUs'
            # BouncingBall exposes ``h`` and ``h_ft`` on vr=1). Reading either
            # returns the same underlying value, so a second port would carry
            # a duplicate trace under a name promising different units.
            # Declare the first name and name the alias in a warning.
            if variable.valueReference in self.fmu_outputs:
                existing = self.fmu_output_vars[
                    self.fmu_outputs.index(variable.valueReference)
                ]
                logger.warning(
                    "FMU %s: output %r aliases %r (both valueReference %d); "
                    "exposing only %r, since the FMI accessors cannot "
                    "distinguish them",
                    name, out_name, existing.name,
                    variable.valueReference, existing.name,
                )
                continue
            self.fmu_outputs.append(variable.valueReference)
            self.fmu_output_vars.append(variable)

        units = _fmi_port_units(name, self.fmu_input_vars + self.fmu_output_vars)
        for variable in self.fmu_input_vars:
            self.declare_input_port(name=variable.name, units=units[variable.name])

        fmu.exitInitializationMode()
        # The initial event iteration has to run before the first derivative
        # evaluation is meaningful. FMI 2.0.4 section 3.2.2 requires an
        # explicit enterEventMode after initialization; FMI 3.0 leaves the
        # FMU in event mode already, so entering again is both unnecessary
        # and (for some FMUs) a state-machine violation.
        if self._fmi_version == "2.0":
            fmu.enterEventMode()
        self._iterate_events(fmu)
        fmu.enterContinuousTimeMode()

        self._nx = int(getattr(model_description, "numberOfContinuousStates", 0) or 0)
        self._nz = int(getattr(model_description, "numberOfEventIndicators", 0) or 0)
        if self._nx == 0:
            raise BlockInitializationError(
                f"FMU {file_name} declares no continuous states, so there is "
                f"nothing for a model-exchange import to integrate. Import it "
                f"as co-simulation with ModelicaFMU instead.",
                system=self,
            )

        self._x_buf = (ctypes.c_double * self._nx)()
        self._dx_buf = (ctypes.c_double * self._nx)()
        self._z_buf = (ctypes.c_double * self._nz)() if self._nz else None

        self._get_states(fmu, self._x_buf)
        x0 = np.array(self._x_buf, dtype=np.float64)

        self.declare_continuous_state(
            default_value=npa.asarray(x0),
            ode=self._ode,
            requires_inputs=len(self.fmu_inputs) > 0,
        )

        self._dx_template = jax.ShapeDtypeStruct((self._nx,), np.float64)

        for index, variable in enumerate(self.fmu_output_vars):
            self.declare_output_port(
                self._make_output_callback(index, variable),
                name=variable.name,
                prerequisites_of_calc=[DependencyTicket.xc],
                requires_inputs=len(self.fmu_inputs) > 0,
                units=units[variable.name],
            )

        for index in range(self._nz):
            self.declare_zero_crossing(
                guard=self._make_guard(index),
                reset_map=self._event_reset,
                name=f"{name}_event_{index}",
                direction="crosses_zero",
            )

    # ── FMI-version-dispatched primitives ────────────────────────────

    def _get_states(self, fmu, buf):
        fmu.getContinuousStates(buf, self._nx)

    def _get_derivatives(self, fmu, buf):
        if self._fmi_version == "3.0":
            fmu.getContinuousStateDerivatives(buf, self._nx)
        else:
            fmu.getDerivatives(buf, self._nx)

    def _iterate_events(self, fmu, max_iterations: int = 100):
        """Run the FMU's discrete-state iteration to a fixed point."""
        if self._fmi_version == "3.0":
            for _ in range(max_iterations):
                result = fmu.updateDiscreteStates()
                # fmpy returns a tuple whose first element is
                # discreteStatesNeedUpdate.
                needs_update = result[0] if isinstance(result, tuple) else result
                if not needs_update:
                    return
        else:
            for _ in range(max_iterations):
                event_info = fmu.newDiscreteStates()
                if not getattr(event_info, "newDiscreteStatesNeeded", False):
                    return
        logger.warning(
            "FMU %s: discrete-state iteration did not converge in %d passes",
            self.name, max_iterations,
        )

    # ── numpy-side callbacks (run outside the JAX trace) ─────────────

    def _ensure_continuous_time_mode(self):
        """Leave event mode if we are in it.

        The FMI state machine rejects ``setContinuousStates`` outside
        continuous-time mode, and a solver may evaluate a guard or an
        output between our entering event mode and leaving it. Tracking
        the mode ourselves makes every entry point self-correcting
        instead of order-dependent.
        """
        if self._in_event_mode:
            self.fmu.enterContinuousTimeMode()
            self._in_event_mode = False

    def _sync(self, time, x, inputs):
        """Push (t, x, u) into the FMU before any read.

        Doing this on every call is what makes the callback a pure
        function of its arguments: an adaptive solver evaluates stages
        out of order and discards rejected steps, so the FMU must never
        be assumed to hold the state we last wrote.
        """
        fmu = self.fmu
        fmu.setTime(float(time))
        x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
        for i in range(self._nx):
            self._x_buf[i] = float(x_flat[i])
        fmu.setContinuousStates(self._x_buf, self._nx)
        for variable, value in zip(self.fmu_input_vars, inputs):
            self._set_value(fmu, variable, value, self.name)

    def _exec_derivatives(self, time, x, *inputs):
        try:
            self._sync(time, x, inputs)
            self._get_derivatives(self.fmu, self._dx_buf)
        except (*_fmi_call_exception(),) as e:
            raise BlockRuntimeError(str(e), system=self) from e
        return np.array(self._dx_buf, dtype=np.float64)

    def _exec_output(self, index, time, x, *inputs):
        try:
            self._sync(time, x, inputs)
            value = self._get_value(self.fmu, self.fmu_output_vars[index])
        except (*_fmi_call_exception(),) as e:
            raise BlockRuntimeError(str(e), system=self) from e
        return np.asarray(value, dtype=np.float64)

    def _exec_guard(self, index, time, x, *inputs):
        try:
            self._sync(time, x, inputs)
            self.fmu.getEventIndicators(self._z_buf, self._nz)
        except (*_fmi_call_exception(),) as e:
            raise BlockRuntimeError(str(e), system=self) from e
        return np.float64(self._z_buf[index])

    def _exec_event(self, time, x, *inputs):
        """Run the FMU's event handling and return the reinitialized state."""
        try:
            self._sync(time, x, inputs)
            self.fmu.enterEventMode()
            self._iterate_events(self.fmu)
            self.fmu.enterContinuousTimeMode()
            self._get_states(self.fmu, self._x_buf)
        except (*_fmi_call_exception(),) as e:
            raise BlockRuntimeError(str(e), system=self) from e
        return np.array(self._x_buf, dtype=np.float64)

    # ── JAX-side wiring ──────────────────────────────────────────────

    def _ode(self, time, state, *inputs, **parameters):
        return io_callback(
            self._exec_derivatives,
            self._dx_template,
            time,
            state.continuous_state,
            *inputs,
            ordered=True,
        )

    def _make_output_callback(self, index, variable):
        template = jax.ShapeDtypeStruct(_variable_shape(variable), np.float64)

        def _output(time, state, *inputs, **parameters):
            return io_callback(
                self._exec_output,
                template,
                index,
                time,
                state.continuous_state,
                *inputs,
                ordered=True,
            )

        return _output

    def _make_guard(self, index):
        template = jax.ShapeDtypeStruct((), np.float64)

        def _guard(time, state, *inputs, **parameters):
            return io_callback(
                self._exec_guard,
                template,
                index,
                time,
                state.continuous_state,
                *inputs,
                ordered=True,
            )

        return _guard

    def _event_reset(self, time, state, *inputs, **parameters):
        new_x = io_callback(
            self._exec_event,
            self._dx_template,
            time,
            state.continuous_state,
            *inputs,
            ordered=True,
        )
        return state.with_continuous_state(new_x)

    # Reuse the co-simulation block's typed accessor helpers.
    _set_value = ModelicaFMU._set_value
    _get_value = ModelicaFMU._get_value
