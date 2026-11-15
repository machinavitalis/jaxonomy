# SPDX-License-Identifier: MIT

"""``run_fit_sindy`` says, in its docstring and its help, that it unpickles
its input file and must read only trusted files."""

import pytest

pytestmark = pytest.mark.minimal


def test_the_entry_point_warns_that_it_runs_code_from_its_input_file(capsys, monkeypatch):
    from jaxonomy.cli import run_fit_sindy

    assert "Read only trusted files" in run_fit_sindy.__doc__
    monkeypatch.setattr("sys.argv", ["run_fit_sindy", "--help"])
    with pytest.raises(SystemExit):
        run_fit_sindy._get_args()
    help_text = capsys.readouterr().out
    assert "pickle" in help_text and "trusted files" in help_text
