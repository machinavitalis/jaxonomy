# SPDX-License-Identifier: MIT

"""A notebook that stops for good fails by name, with the step it was in.

``notebook_runner.run_notebook`` bounds a notebook's whole run, its kernel's
start, its cells and its kernel's shutdown, from outside its process: past the
deadline the process, its kernel and their descendants are killed, and the
error names the notebook and the step. The tier then goes on.
"""

from __future__ import annotations

import os
import re
import sys
import time

import pytest

from .notebook_runner import NotebookFailed, NotebookHung, run_notebook

nbformat = pytest.importorskip("nbformat")

_STOPS_IN_A_CELL = r"""
import json, subprocess, sys, threading
progress = open(sys.argv[1], "a")
kernel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print("KERNEL", kernel.pid, flush=True)
for line in ({"step": "kernel"}, {"step": "kernel", "pid": kernel.pid}, {"step": "cell", "index": 2, "of": 5}):
    progress.write(json.dumps(line) + "\n"); progress.flush()
threading.Event().wait()
"""

_FAILS_IN_A_CELL = r"""
import json, sys
progress = open(sys.argv[1], "a")
progress.write(json.dumps({"step": "cell", "index": 0, "of": 1}) + "\n"); progress.flush()
print("ZeroDivisionError: division by zero", file=sys.stderr)
sys.exit(1)
"""


def _gone(pid, within=10.0):
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.timeout(60)
def test_a_notebook_stopped_in_a_cell_fails_naming_the_cell_and_its_kernel_is_killed(tmp_path):
    started = time.monotonic()
    with pytest.raises(NotebookHung) as hung:
        run_notebook(tmp_path / "stops.ipynb", cwd=tmp_path, deadline=3, cell_timeout=3,
                     argv=[sys.executable, "-c", _STOPS_IN_A_CELL, "{progress}"])
    message = str(hung.value)
    assert time.monotonic() - started < 30
    assert "stops.ipynb" in message and "cell 3 of 5" in message, message
    kernel = int(re.search(r"KERNEL (\d+)", message).group(1))
    assert _gone(kernel), f"the stand-in kernel {kernel} outlived the deadline"


@pytest.mark.timeout(60)
def test_a_notebook_that_raises_fails_with_its_error_and_its_step(tmp_path):
    with pytest.raises(NotebookFailed) as failed:
        run_notebook(tmp_path / "raises.ipynb", cwd=tmp_path, deadline=30, cell_timeout=30,
                     argv=[sys.executable, "-c", _FAILS_IN_A_CELL, "{progress}"])
    message = str(failed.value)
    assert "raises.ipynb failed in cell 1 of 1" in message and "ZeroDivisionError" in message, message


@pytest.mark.timeout(60)
def test_a_notebook_stopped_before_any_step_says_so(tmp_path):
    with pytest.raises(NotebookHung, match="before the kernel's start"):
        run_notebook(tmp_path / "silent.ipynb", cwd=tmp_path, deadline=2, cell_timeout=2,
                     argv=[sys.executable, "-c", "import threading; threading.Event().wait()", "{progress}"])


def _tiny(tmp_path):
    path = tmp_path / "tiny.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("print(1 + 1)")]), path)
    return path


@pytest.mark.timeout(120)
def test_the_runner_stopped_at_the_kernels_start_fails_naming_it(tmp_path):
    pytest.importorskip("nbclient")
    env = {**os.environ, "NOTEBOOK_RUNNER_HANG": "kernel"}
    with pytest.raises(NotebookHung, match="tiny.ipynb: no end within 8 s; it was in the kernel's start"):
        run_notebook(_tiny(tmp_path), cwd=tmp_path, deadline=8, cell_timeout=8, env=env)


@pytest.mark.slow
@pytest.mark.timeout(200)
@pytest.mark.parametrize("step, said", [("cell", "cell 1 of 1"), ("shutdown", "the kernel's shutdown")])
def test_the_runner_stopped_with_a_kernel_up_fails_naming_the_step_and_kills_the_kernel(tmp_path, step, said):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    env = {**os.environ, "NOTEBOOK_RUNNER_HANG": step}
    with pytest.raises(NotebookHung, match=re.escape(f"it was in {said}")) as hung:
        run_notebook(_tiny(tmp_path), cwd=tmp_path, deadline=60, cell_timeout=30, env=env)
    kernel = int(re.search(r"kernel \(pid (\d+)\)", str(hung.value)).group(1))
    assert _gone(kernel), f"the kernel {kernel} outlived the deadline"
