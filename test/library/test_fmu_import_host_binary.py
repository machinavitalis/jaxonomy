# SPDX-License-Identifier: MIT
"""Importing an FMU on a host it ships no binary for.

fmpy loads ``binaries/<platform>/<modelIdentifier>`` from the extracted
FMU and, when that file is missing, reports only the path. These tests pin
what :class:`~jaxonomy.library.ModelicaFMU` and
:class:`~jaxonomy.library.ModelicaFMUME` do instead:

* an FMU without a usable binary for this host fails with an error naming
  the platforms it ships, the folder this host needs (FMI 2.0 and FMI 3.0
  spell it differently), and whether it ships C sources;
* an FMU that ships its C sources is compiled for this host on load, with
  the system C compiler, into a build cache keyed by the FMU's contents;
* an FMU exported by jaxonomy (through PythonFMU) loads back on this host,
  including one exported on another operating system.

Every FMU here is written by the test itself; nothing is downloaded.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import zipfile
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

fmpy = pytest.importorskip("fmpy")

import jaxonomy  # noqa: E402
from jaxonomy.framework import BlockInitializationError  # noqa: E402
from jaxonomy.library import Constant, ModelicaFMU, ModelicaFMUME  # noqa: E402


requires_cc = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="no C compiler (cc) on this host to build an FMU from its sources",
)


def _host_dir(fmi_version: str) -> str:
    """The ``binaries/`` folder fmpy loads from on this host."""
    return fmpy.platform_tuple if fmi_version == "3.0" else fmpy.platform


def _foreign_dir(fmi_version: str) -> str:
    """A ``binaries/`` folder for another operating system than this one."""
    candidates = (
        ["x86_64-linux", "x86_64-windows"] if fmi_version == "3.0"
        else ["linux64", "win64"]
    )
    host_system = fmpy.system
    return next(c for c in candidates if host_system not in c)


def _write_fmu(path: Path, files: dict) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


@pytest.fixture
def fmu_cache(tmp_path, monkeypatch) -> Path:
    """Keep source builds out of the user's cache directory."""
    cache = tmp_path / "fmu-cache"
    monkeypatch.setenv("JAXONOMY_FMU_CACHE_DIR", str(cache))
    return cache


# ── An FMU that ships no binary for this host ─────────────────────────


def _model_description(fmi_version: str, identifier: str) -> str:
    if fmi_version == "3.0":
        return dedent(f"""\
            <?xml version="1.0" encoding="UTF-8"?>
            <fmiModelDescription fmiVersion="3.0" modelName="{identifier}"
                instantiationToken="{{8c4e810f-3df3-4a00-8276-176fa3c9f000}}">
              <ModelExchange modelIdentifier="{identifier}"/>
              <CoSimulation modelIdentifier="{identifier}"/>
              <ModelVariables>
                <Float64 name="time" valueReference="0" causality="independent" variability="continuous"/>
                <Float64 name="y" valueReference="1" causality="output" variability="continuous" initial="exact" start="0"/>
              </ModelVariables>
              <ModelStructure>
                <Output valueReference="1"/>
              </ModelStructure>
            </fmiModelDescription>
            """)
    return dedent(f"""\
        <?xml version="1.0" encoding="UTF-8"?>
        <fmiModelDescription fmiVersion="2.0" modelName="{identifier}"
            guid="{{8c4e810f-3df3-4a00-8276-176fa3c9f000}}">
          <ModelExchange modelIdentifier="{identifier}"/>
          <CoSimulation modelIdentifier="{identifier}"/>
          <ModelVariables>
            <ScalarVariable name="y" valueReference="1" causality="output" variability="continuous" initial="exact">
              <Real start="0"/>
            </ScalarVariable>
          </ModelVariables>
          <ModelStructure>
            <Outputs><Unknown index="1"/></Outputs>
          </ModelStructure>
        </fmiModelDescription>
        """)


def _ext(binary_dir: str) -> str:
    if "win" in binary_dir:
        return ".dll"
    return ".dylib" if "darwin" in binary_dir else ".so"


@pytest.mark.parametrize("fmi_version", ["2.0", "3.0"])
@pytest.mark.parametrize("block", [ModelicaFMU, ModelicaFMUME])
def test_fmu_with_only_foreign_binaries_names_both_platforms(
    tmp_path, fmi_version, block
):
    foreign = _foreign_dir(fmi_version)
    fmu = _write_fmu(tmp_path / "Foreign.fmu", {
        "modelDescription.xml": _model_description(fmi_version, "Foreign"),
        f"binaries/{foreign}/Foreign{_ext(foreign)}": b"not loadable here",
    })
    kwargs = {"dt": 0.1} if block is ModelicaFMU else {}
    with pytest.raises(BlockInitializationError) as info:
        block(str(fmu), name="fmu", **kwargs)
    message = str(info.value)
    host = _host_dir(fmi_version)
    assert foreign in message, message
    assert f"binaries/{host}/Foreign{fmpy.sharedLibraryExtension}" in message, message
    assert "no C sources" in message, message
    assert "Cannot find shared library" not in message, message


@pytest.mark.skipif(
    sys.platform.startswith("linux"),
    reason="the shipped OpenModelica FMU carries a linux64 binary, which loads here",
)
def test_openmodelica_fmu_on_another_os_names_its_platforms():
    """The OpenModelica-exported FMU in the test assets ships ``linux64``
    only and no sources: the error says so, and names this host's folder."""
    fmu = Path(__file__).parents[1] / "app" / "ModelicaFMU" / "thermal_1.fmu"
    with pytest.raises(BlockInitializationError) as info:
        ModelicaFMU(str(fmu), 1.0, name="fmu")
    message = str(info.value)
    assert "linux64" in message, message
    assert f"binaries/{fmpy.platform}/thermal_1" in message, message
    assert "no C sources" in message, message


def _header_for_other_isa() -> bytes | None:
    """A shared-library header in this host's format, for the other ISA."""
    other = "x86-64" if platform.machine().lower() in ("arm64", "aarch64") else "aarch64"
    if sys.platform == "darwin":
        cpu = {"x86-64": 0x01000007, "aarch64": 0x0100000C}[other]
        return (b"\xcf\xfa\xed\xfe" + cpu.to_bytes(4, "little")).ljust(64, b"\0")
    if sys.platform.startswith("linux"):
        machine = {"x86-64": 0x3E, "aarch64": 0xB7}[other]
        head = bytearray(64)
        head[:7] = b"\x7fELF\x02\x01\x01"
        head[18:20] = machine.to_bytes(2, "little")
        return bytes(head)
    return None


def test_fmu_with_host_folder_for_another_isa_says_so(tmp_path):
    """FMI 2.0 folder names give the OS and word size, not the instruction
    set: an x86-64 ``darwin64`` binary cannot load on Apple silicon."""
    header = _header_for_other_isa()
    if header is None:
        pytest.skip("no ISA check for this host's binary format")
    host = _host_dir("2.0")
    fmu = _write_fmu(tmp_path / "OtherIsa.fmu", {
        "modelDescription.xml": _model_description("2.0", "OtherIsa"),
        f"binaries/{host}/OtherIsa{fmpy.sharedLibraryExtension}": header,
    })
    with pytest.raises(BlockInitializationError) as info:
        ModelicaFMU(str(fmu), 0.1, name="fmu")
    message = str(info.value)
    assert f"binaries/{host}/OtherIsa" in message, message
    assert "built for" in message, message


def test_pythonfmu_fmu_without_host_wrapper_says_how_to_get_one(
    tmp_path, monkeypatch
):
    """An FMU exported through PythonFMU has no C sources, but its binary
    is PythonFMU's generic wrapper; when the installed pythonfmu has none
    for this host either, the error says that, and how to build one."""
    import jaxonomy.library.fmu_import as fmu_import

    monkeypatch.setattr(
        fmu_import, "wrapper_diagnostics",
        lambda: {"platform": fmpy.platform, "present": False, "path": None,
                 "machine": None, "arch_matches_host": False},
    )
    foreign = _foreign_dir("2.0")
    fmu = _write_fmu(tmp_path / "PySlave.fmu", {
        "modelDescription.xml": _model_description("2.0", "PySlave"),
        f"binaries/{foreign}/PySlave{_ext(foreign)}": b"not loadable here",
        "resources/slavemodule.txt": "py_slave",
    })
    with pytest.raises(BlockInitializationError) as info:
        ModelicaFMU(str(fmu), 0.1, name="fmu")
    message = str(info.value)
    assert foreign in message and fmpy.platform in message, message
    assert "PythonFMU" in message, message
    # Both steps, in order; where the pythonfmu wheel ships no wrapper for
    # this host (anything but x86-64 Linux and Windows), the extra alone is
    # said not to be enough.
    install, build = message.find('pip install "jaxonomy[fmu]"'), message.find("build_pythonfmu_wrapper.sh")
    assert 0 <= install < build, message
    from jaxonomy.library.fmu_export import _normalize_machine

    wheel_has_one = _normalize_machine(platform.machine()) == "x86-64" and fmpy.system in ("linux", "windows")
    assert ("not enough" in message) != wheel_has_one, message


# ── An FMU that ships its C sources ──────────────────────────────────

# A first-order lag, y' = (u - y) / tau, stepped with its exact
# discretisation so the FMU's output is the analytic solution at every
# communication point (to rounding), whatever the step size.
_LAG_C = r"""
#include <math.h>
#include <stdlib.h>
#include "fmi2Functions.h"

#ifndef LAG_GAIN
#define LAG_GAIN 1.0
#endif

typedef struct { double y, u, tau; } Lag;

const char* fmi2GetTypesPlatform(void) { return fmi2TypesPlatform; }
const char* fmi2GetVersion(void) { return fmi2Version; }
fmi2Status fmi2SetDebugLogging(fmi2Component c, fmi2Boolean on, size_t n,
                               const fmi2String categories[]) { return fmi2OK; }

fmi2Component fmi2Instantiate(fmi2String name, fmi2Type type, fmi2String guid,
                              fmi2String resources,
                              const fmi2CallbackFunctions* functions,
                              fmi2Boolean visible, fmi2Boolean loggingOn) {
    Lag* m = (Lag*)calloc(1, sizeof(Lag));
    if (m) m->tau = 0.5;
    return m;
}
void fmi2FreeInstance(fmi2Component c) { free(c); }
fmi2Status fmi2SetupExperiment(fmi2Component c, fmi2Boolean tolDefined,
                               fmi2Real tol, fmi2Real start,
                               fmi2Boolean stopDefined, fmi2Real stop) { return fmi2OK; }
fmi2Status fmi2EnterInitializationMode(fmi2Component c) { return fmi2OK; }
fmi2Status fmi2ExitInitializationMode(fmi2Component c) { return fmi2OK; }
fmi2Status fmi2Terminate(fmi2Component c) { return fmi2OK; }
fmi2Status fmi2Reset(fmi2Component c) {
    Lag* m = (Lag*)c; m->y = 0.0; m->u = 0.0; m->tau = 0.5; return fmi2OK;
}

fmi2Status fmi2GetReal(fmi2Component c, const fmi2ValueReference vr[],
                       size_t n, fmi2Real value[]) {
    Lag* m = (Lag*)c;
    for (size_t i = 0; i < n; i++) {
        switch (vr[i]) {
            case 0: value[i] = m->y; break;
            case 1: value[i] = m->u; break;
            case 2: value[i] = m->tau; break;
            default: return fmi2Error;
        }
    }
    return fmi2OK;
}
fmi2Status fmi2SetReal(fmi2Component c, const fmi2ValueReference vr[],
                       size_t n, const fmi2Real value[]) {
    Lag* m = (Lag*)c;
    for (size_t i = 0; i < n; i++) {
        switch (vr[i]) {
            case 1: m->u = value[i]; break;
            case 2: m->tau = value[i]; break;
            default: return fmi2Error;
        }
    }
    return fmi2OK;
}
fmi2Status fmi2GetInteger(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                          fmi2Integer value[]) { return n ? fmi2Error : fmi2OK; }
fmi2Status fmi2GetBoolean(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                          fmi2Boolean value[]) { return n ? fmi2Error : fmi2OK; }
fmi2Status fmi2GetString(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                         fmi2String value[]) { return n ? fmi2Error : fmi2OK; }
fmi2Status fmi2SetInteger(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                          const fmi2Integer value[]) { return n ? fmi2Error : fmi2OK; }
fmi2Status fmi2SetBoolean(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                          const fmi2Boolean value[]) { return n ? fmi2Error : fmi2OK; }
fmi2Status fmi2SetString(fmi2Component c, const fmi2ValueReference vr[], size_t n,
                         const fmi2String value[]) { return n ? fmi2Error : fmi2OK; }

fmi2Status fmi2GetFMUstate(fmi2Component c, fmi2FMUstate* s) { return fmi2Error; }
fmi2Status fmi2SetFMUstate(fmi2Component c, fmi2FMUstate s) { return fmi2Error; }
fmi2Status fmi2FreeFMUstate(fmi2Component c, fmi2FMUstate* s) { return fmi2Error; }
fmi2Status fmi2SerializedFMUstateSize(fmi2Component c, fmi2FMUstate s,
                                      size_t* size) { return fmi2Error; }
fmi2Status fmi2SerializeFMUstate(fmi2Component c, fmi2FMUstate s,
                                 fmi2Byte state[], size_t size) { return fmi2Error; }
fmi2Status fmi2DeSerializeFMUstate(fmi2Component c, const fmi2Byte state[],
                                   size_t size, fmi2FMUstate* s) { return fmi2Error; }
fmi2Status fmi2GetDirectionalDerivative(fmi2Component c,
        const fmi2ValueReference unknown[], size_t nUnknown,
        const fmi2ValueReference known[], size_t nKnown,
        const fmi2Real dvKnown[], fmi2Real dvUnknown[]) { return fmi2Error; }

fmi2Status fmi2SetRealInputDerivatives(fmi2Component c, const fmi2ValueReference vr[],
        size_t n, const fmi2Integer order[], const fmi2Real value[]) { return fmi2Error; }
fmi2Status fmi2GetRealOutputDerivatives(fmi2Component c, const fmi2ValueReference vr[],
        size_t n, const fmi2Integer order[], fmi2Real value[]) { return fmi2Error; }
fmi2Status fmi2DoStep(fmi2Component c, fmi2Real t, fmi2Real h,
                      fmi2Boolean noSetFMUStatePriorToCurrentPoint) {
    Lag* m = (Lag*)c;
    double target = LAG_GAIN * m->u;
    m->y = target + (m->y - target) * exp(-h / m->tau);
    return fmi2OK;
}
fmi2Status fmi2CancelStep(fmi2Component c) { return fmi2Error; }
fmi2Status fmi2GetStatus(fmi2Component c, const fmi2StatusKind s,
                         fmi2Status* value) { return fmi2Discard; }
fmi2Status fmi2GetRealStatus(fmi2Component c, const fmi2StatusKind s,
                             fmi2Real* value) { return fmi2Discard; }
fmi2Status fmi2GetIntegerStatus(fmi2Component c, const fmi2StatusKind s,
                                fmi2Integer* value) { return fmi2Discard; }
fmi2Status fmi2GetBooleanStatus(fmi2Component c, const fmi2StatusKind s,
                                fmi2Boolean* value) { return fmi2Discard; }
fmi2Status fmi2GetStringStatus(fmi2Component c, const fmi2StatusKind s,
                               fmi2String* value) { return fmi2Discard; }
"""

_LAG_XML = dedent("""\
    <?xml version="1.0" encoding="UTF-8"?>
    <fmiModelDescription fmiVersion="2.0" modelName="FirstOrderLag"
        guid="{5b0a4f1e-2d3c-4b6a-9e8f-0a1b2c3d4e5f}">
      <CoSimulation modelIdentifier="FirstOrderLag"
          canHandleVariableCommunicationStepSize="true">
        <SourceFiles>
          <File name="lag.c"/>
        </SourceFiles>
      </CoSimulation>
      <ModelVariables>
        <ScalarVariable name="y" valueReference="0" causality="output" variability="continuous" initial="exact">
          <Real start="0"/>
        </ScalarVariable>
        <ScalarVariable name="u" valueReference="1" causality="input" variability="continuous">
          <Real start="0"/>
        </ScalarVariable>
        <ScalarVariable name="tau" valueReference="2" causality="parameter" variability="fixed">
          <Real start="0.5"/>
        </ScalarVariable>
      </ModelVariables>
      <ModelStructure>
        <Outputs><Unknown index="1"/></Outputs>
      </ModelStructure>
    </fmiModelDescription>
    """)

_TAU = 0.5


def _lag_fmu(path: Path, source: str = _LAG_C, foreign_binary: bool = True) -> Path:
    """The lag FMU as a tool would ship it: C sources, plus (by default) a
    binary for another OS only."""
    files = {"modelDescription.xml": _LAG_XML, "sources/lag.c": source}
    if foreign_binary:
        foreign = _foreign_dir("2.0")
        files[f"binaries/{foreign}/FirstOrderLag{_ext(foreign)}"] = b"not loadable here"
    return _write_fmu(path, files)


def _run(fmu: Path, u: float, dt: float, t_end: float, **block_kwargs):
    builder = jaxonomy.DiagramBuilder()
    source = builder.add(Constant(u, name="u"))
    block = builder.add(ModelicaFMU(str(fmu), dt, name="lag", **block_kwargs))
    builder.connect(source.output_ports[0], block.input_ports[0])
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram, diagram.create_context(), (0.0, t_end),
        recorded_signals={"y": block.output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["y"])


@requires_cc
def test_fmu_with_sources_builds_and_runs_on_this_host(tmp_path, fmu_cache):
    fmu = _lag_fmu(tmp_path / "FirstOrderLag.fmu")
    u, dt, t_end = 3.0, 0.1, 2.0
    t, y = _run(fmu, u, dt, t_end, first_step_at_zero=True)
    assert len(t) == round(t_end / dt) + 1
    analytic = u * (1.0 - np.exp(-t / _TAU))
    np.testing.assert_allclose(y, analytic, rtol=0.0, atol=1e-12)
    built = list(fmu_cache.rglob(f"FirstOrderLag{fmpy.sharedLibraryExtension}"))
    assert len(built) == 1, built
    # The build lands in the cache, never inside the user's FMU file.
    with zipfile.ZipFile(fmu) as zf:
        assert not any(n.startswith(f"binaries/{fmpy.platform}/") for n in zf.namelist())


@requires_cc
def test_fmu_source_build_is_cached_and_rebuilt_when_fmu_changes(
    tmp_path, fmu_cache
):
    fmu = _lag_fmu(tmp_path / "FirstOrderLag.fmu")
    ModelicaFMU(str(fmu), 0.1, name="first")
    (built,) = fmu_cache.rglob(f"FirstOrderLag{fmpy.sharedLibraryExtension}")
    stamp = built.stat().st_mtime_ns

    ModelicaFMU(str(fmu), 0.1, name="again")
    assert built.stat().st_mtime_ns == stamp, "an unchanged FMU was rebuilt"
    assert len(list(fmu_cache.rglob(built.name))) == 1

    # The same FMU, same path, with changed sources: the output now
    # settles at 2 u, so the stale build was not reused.
    _lag_fmu(
        fmu, source=_LAG_C.replace("#define LAG_GAIN 1.0", "#define LAG_GAIN 2.0")
    )
    t, y = _run(fmu, 1.0, 0.1, 1.0, first_step_at_zero=True)
    np.testing.assert_allclose(y, 2.0 * (1.0 - np.exp(-t / _TAU)), atol=1e-12)
    assert len(list(fmu_cache.rglob(built.name))) == 2


@requires_cc
def test_fmu_source_build_failure_reports_compiler_message(tmp_path, fmu_cache):
    broken = _LAG_C + "\nthis is not C;\n"
    fmu = _lag_fmu(tmp_path / "FirstOrderLag.fmu", source=broken)
    with pytest.raises(BlockInitializationError) as info:
        ModelicaFMU(str(fmu), 0.1, name="lag")
    message = str(info.value)
    assert "lag.c" in message and "error" in message, message
    assert not list(fmu_cache.rglob(f"FirstOrderLag{fmpy.sharedLibraryExtension}"))


# ── An FMU exported by jaxonomy ──────────────────────────────────────

_RAMP_SLAVE = dedent(
    """
    import jaxonomy
    from jaxonomy.library import Integrator
    from jaxonomy.library.fmu_slave import JaxonomyDiagramSlave

    def _build():
        bld = jaxonomy.DiagramBuilder()
        integ = bld.add(Integrator(0.0, name="integ"))
        bld.export_input(integ.input_ports[0], name="u")
        bld.export_output(integ.output_ports[0], name="x")
        return bld.build()

    class {name}(JaxonomyDiagramSlave):
        DIAGRAM_FACTORY = staticmethod(_build)
        DT = 0.1
    """
).strip()


def _host_wrapper_ok() -> bool:
    try:
        import pythonfmu  # noqa: F401
    except ImportError:
        return False
    from jaxonomy.library.fmu_export import wrapper_diagnostics

    info = wrapper_diagnostics()
    return bool(info["present"] and info["arch_matches_host"])


requires_host_wrapper = pytest.mark.skipif(
    not _host_wrapper_ok(),
    reason="the installed pythonfmu has no wrapper for this host and ISA; "
    "build one with scripts/build_pythonfmu_wrapper.sh",
)


def _export_ramp(tmp_path: Path, name: str) -> Path:
    from jaxonomy.library.fmu_export import build_fmu

    script = tmp_path / f"{name.lower()}.py"
    script.write_text(_RAMP_SLAVE.replace("{name}", name))
    return Path(build_fmu(script, tmp_path / f"{name}.fmu"))


def _check_ramp(fmu: Path):
    u, dt, t_end = 2.0, 0.1, 1.0
    t, x = _run(fmu, u, dt, t_end, first_step_at_zero=True)
    np.testing.assert_allclose(x, u * t, rtol=0.0, atol=1e-9)


@requires_host_wrapper
def test_jaxonomy_exported_fmu_loads_back_on_this_host(tmp_path):
    fmu = _export_ramp(tmp_path, "RampHere")
    with zipfile.ZipFile(fmu) as zf:
        assert any(n.startswith(f"binaries/{fmpy.platform}/") for n in zf.namelist())
    _check_ramp(fmu)


@requires_host_wrapper
def test_jaxonomy_fmu_exported_on_another_os_loads_on_this_host(tmp_path):
    """An FMU jaxonomy exported elsewhere carries that host's PythonFMU
    wrappers only (the published examples: ``linux64`` and ``win64``).
    Its model is Python, so the wrapper installed here stands in."""
    exported = _export_ramp(tmp_path, "RampElsewhere")
    elsewhere = tmp_path / "elsewhere" / "RampElsewhere.fmu"
    elsewhere.parent.mkdir()
    with zipfile.ZipFile(exported) as src, zipfile.ZipFile(elsewhere, "w") as dst:
        for item in src.infolist():
            if not item.filename.startswith(f"binaries/{fmpy.platform}/"):
                dst.writestr(item, src.read(item.filename))
    _check_ramp(elsewhere)
