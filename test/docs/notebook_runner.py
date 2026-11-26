# SPDX-License-Identifier: MIT

"""Execute one notebook in a process of its own, saying which step it is in.

A kernel is started by forking the process that starts it. After the whole
tier's collection the test process holds TensorFlow, torch, MuJoCo and some
seventy threads, and a fork of such a process can stop for good inside a
library's fork handler: the thread is then in C, where no timeout of the test
reaches it (pytest-timeout's alarm is handled only when the main thread runs
Python again, and nbclient's timeouts only once it has a kernel). So the test
process never starts a kernel itself:

- :func:`run_notebook` starts this file as a script with ``posix_spawn``,
  which copies nothing of the test process, and waits for it with a deadline
  of its own. Past it, the script, its kernel and anything else it started are
  killed, and :class:`NotebookHung` names the notebook and the step it was in.
- The script, a light process that imports nbformat and nbclient alone, starts
  the kernel, runs the cells and shuts the kernel down, writing each step as it
  begins, one JSON line to the progress file: ``{"step": "kernel"}``, then
  ``{"step": "kernel", "pid": N}`` once the kernel is up, ``{"step": "cell",
  "index": i, "of": n}`` per cell, ``{"step": "shutdown"}`` and
  ``{"step": "done"}``.

``NOTEBOOK_RUNNER_HANG=<step>`` makes the script wait for good as that step
begins, for the tests of the deadline.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

RUNNER = Path(__file__).resolve()


class NotebookHung(AssertionError):
    """A notebook's process did not end within its deadline."""


class NotebookFailed(AssertionError):
    """A notebook's process ended with an error."""


def _steps(progress: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def _last_step(progress: Path) -> dict:
    steps = _steps(progress)
    return steps[-1] if steps else {}


def _kernel_pid(progress: Path) -> int | None:
    pids = [step["pid"] for step in _steps(progress) if step.get("pid")]
    return int(pids[-1]) if pids else None


def _describe(step: dict) -> str:
    if not step:
        return "before the kernel's start"
    name = step.get("step")
    if name == "kernel":
        return "the kernel's start" + (f" (kernel pid {step['pid']}, waiting for it to answer)" if "pid" in step else "")
    if name == "cell":
        return f"cell {step['index'] + 1} of {step['of']}"
    if name == "shutdown":
        return "the kernel's shutdown"
    return str(name)


def _descendants(pid: int) -> list[int]:
    """``pid``'s children, theirs, and so on, from ``ps``."""
    ps = shutil.which("ps")
    if ps is None:
        return []
    try:
        # posix_spawn too (an absolute path, close_fds off): this runs in the test process.
        table = subprocess.run([os.path.abspath(ps), "-axo", "pid=,ppid="], capture_output=True, text=True,
                               timeout=30, close_fds=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    children: dict[int, list[int]] = {}
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 2:
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def _kill(pids) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def run_notebook(
    notebook: Path,
    *,
    cwd: Path,
    deadline: float,
    cell_timeout: int,
    startup_timeout: int = 60,
    output: Path | None = None,
    env: dict | None = None,
    argv: list[str] | None = None,
) -> None:
    """Execute ``notebook`` in a process of its own, within ``deadline`` seconds.

    Raises :class:`NotebookHung` past the deadline, with the step the notebook
    was in, after killing its process, its kernel and their descendants, and
    :class:`NotebookFailed` when the notebook raised, with its error. ``argv``
    replaces the script's command line (the tests of the deadline).
    """
    with tempfile.TemporaryDirectory(prefix="notebook-run-") as work:
        progress, log = Path(work) / "progress.jsonl", Path(work) / "log.txt"
        progress.touch()
        command = argv or [
            sys.executable, str(RUNNER), str(notebook), "--cwd", str(cwd), "--timeout", str(cell_timeout),
            "--startup-timeout", str(startup_timeout), "--progress", str(progress),
            *(["--output", str(output)] if output is not None else []),
        ]
        if argv is not None:
            command = [part.replace("{progress}", str(progress)) for part in argv]
        with open(log, "w") as out, open(os.devnull) as nothing:
            # posix_spawn, not fork: an absolute interpreter, no cwd, close_fds
            # off, and the standard streams on descriptors above 2.
            process = subprocess.Popen(command, stdin=nothing, stdout=out, stderr=out, close_fds=False,
                                       env=env if env is not None else dict(os.environ))
            try:
                code = process.wait(timeout=deadline)
            except subprocess.TimeoutExpired:
                step, kernel = _last_step(progress), _kernel_pid(progress)
                pids = [*_descendants(process.pid), process.pid, *([kernel] if kernel else [])]
                _kill(pids)
                process.wait(timeout=30)
                killed = f"its process and kernel (pid {kernel})" if kernel else "its process"
                raise NotebookHung(
                    f"{notebook.name}: no end within {deadline:g} s; it was in {_describe(step)}. "
                    f"Killed {killed}. Its output:\n{log.read_text()[-3000:]}"
                ) from None
        if code != 0:
            raise NotebookFailed(
                f"{notebook.name} failed in {_describe(_last_step(progress))}:\n{log.read_text()[-6000:]}"
            )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook")
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--startup-timeout", type=int, required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    import nbformat
    from nbclient import NotebookClient

    progress = open(args.progress, "a", buffering=1)
    hang = os.environ.get("NOTEBOOK_RUNNER_HANG")

    def step(name, **detail):
        progress.write(json.dumps({"step": name, **detail}) + "\n")
        progress.flush()
        if hang == name and "pid" not in detail:
            threading.Event().wait()

    document = nbformat.read(args.notebook, as_version=4)
    count = len(document.cells)

    class Client(NotebookClient):
        async def async_start_new_kernel(self, **kwargs):
            step("kernel")
            await super().async_start_new_kernel(**kwargs)
            provisioner = getattr(self.km, "provisioner", None)
            pid = getattr(provisioner, "pid", None) or getattr(getattr(provisioner, "process", None), "pid", None)
            if pid:
                step("kernel", pid=int(pid))

        async def _async_cleanup_kernel(self):
            step("shutdown")
            await super()._async_cleanup_kernel()

    client = Client(
        document,
        timeout=args.timeout,
        startup_timeout=args.startup_timeout,
        kernel_name="python3",
        resources={"metadata": {"path": args.cwd}},
        allow_errors=False,
        on_cell_start=lambda cell, cell_index: step("cell", index=cell_index, of=count),
    )
    client.execute()
    if args.output:
        nbformat.write(document, args.output)
    step("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
