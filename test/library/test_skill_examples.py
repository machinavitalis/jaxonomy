# SPDX-License-Identifier: MIT

"""The usage examples of ``SKILL.md`` for these sections run as written."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.minimal

SKILL = Path(__file__).resolve().parents[2] / "SKILL.md"
SECTIONS = [
    "Atmosphere and wind",
    "Signal-processing and indexing blocks",
    "Element-wise, logic and delay blocks",
    "Step-wise, indexing and shape blocks",
    "Electric propulsion",
]


def _examples(heading):
    """The python blocks under ``### heading``, up to the next heading."""
    text = SKILL.read_text(encoding="utf-8")
    section = re.search(
        rf"^### {re.escape(heading)}\n(.*?)(?=^##)", text, re.DOTALL | re.MULTILINE
    )
    assert section, f"SKILL.md has no section {heading!r}"
    return re.findall(r"```python\n(.*?)```", section.group(1), re.DOTALL)


@pytest.mark.parametrize("heading", SECTIONS)
def test_skill_example_runs(heading):
    examples = _examples(heading)
    assert examples, f"{heading!r} has no python example"
    for code in examples:
        exec(compile(code, f"SKILL.md: {heading}", "exec"), {})
