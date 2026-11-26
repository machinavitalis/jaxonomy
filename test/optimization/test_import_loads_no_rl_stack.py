# SPDX-License-Identifier: MIT

"""``import jaxonomy.optimization`` loads no reinforcement-learning stack.

The package's RL environment (``RLEnv``, ``PolicyTraining``, ``mlp_policy``,
``train_policy``) is built on Brax, and importing Brax imports MuJoCo and MJX,
which print a warning when ``warp`` is absent and cost every fit their import.
They load on first use of one of those names; the rest of the package never
needs them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _fresh(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=170, env=env,
                          cwd=str(_REPO))
    assert done.returncode == 0, done.stderr[-3000:]
    return done


@pytest.mark.timeout(400)
def test_the_package_imports_without_mujoco_or_brax():
    done = _fresh(
        "import json, sys\n"
        "import jaxonomy.optimization\n"
        "from jaxonomy.optimization import tune_parameters\n"
        "print(json.dumps(sorted(m for m in ('mujoco', 'mujoco.mjx', 'brax') if m in sys.modules)))\n"
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []
    assert "Failed to import warp" not in done.stdout + done.stderr


@pytest.mark.timeout(400)
def test_the_rl_names_load_brax_on_first_use():
    pytest.importorskip("flax", reason="flax not installed")
    pytest.importorskip("brax", reason="brax not installed")
    done = _fresh(
        "import json, sys\n"
        "import jaxonomy.optimization as opt\n"
        "before = 'brax' in sys.modules\n"
        "from jaxonomy.optimization import RLEnv, train_policy\n"
        "from brax.envs.base import Env\n"
        "print(json.dumps([before, 'brax' in sys.modules, issubclass(RLEnv, Env), callable(train_policy),\n"
        "                  opt.mlp_policy is not None, opt.PolicyTraining is not None]))\n"
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [False, True, True, True, True, True]
