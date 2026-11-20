# SPDX-License-Identifier: MIT

"""``Model.from_dict`` decodes as ``dataclasses_json`` does, by a plan built
once per dataclass.

Every model document under ``test/`` decodes to the same model, with the
same warnings, through the planned decoder and through
``DataClassJsonMixin.from_dict``. The random ``uuid`` a document without one
gets is the one difference, and is made the same here.
"""

import copy
import itertools
import json
import pathlib
import warnings

import pytest
from dataclasses_json import DataClassJsonMixin

from jaxonomy.dashboard.serialization import model_json

pytestmark = pytest.mark.minimal

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _documents():
    for path in sorted(_ROOT.rglob("*.json")):
        if "workdir" in path.parts:  # written by other tests
            continue
        try:
            doc = json.loads(path.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(doc, dict) and "diagram" in doc:
            yield path, doc


DOCUMENTS = list(_documents())


def _decode(decode, doc, monkeypatch):
    counter = itertools.count()
    monkeypatch.setattr(model_json, "uuid4", lambda: f"uuid-{next(counter)}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = decode(copy.deepcopy(doc))
    return model.to_dict(), sorted(str(w.message) for w in caught)


def test_there_are_documents_to_compare():
    assert len(DOCUMENTS) > 100


@pytest.mark.parametrize(
    "path, doc", DOCUMENTS, ids=[str(p.relative_to(_ROOT)) for p, _ in DOCUMENTS]
)
def test_the_planned_decoder_matches_dataclasses_json(path, doc, monkeypatch):
    if "submodels" in doc and "subdiagrams" not in doc:
        doc = {**doc, "subdiagrams": doc["submodels"]}
        del doc["submodels"]
    reference = _decode(
        lambda d: DataClassJsonMixin.from_dict.__func__(model_json.Model, d),
        doc, monkeypatch,
    )
    assert _decode(model_json.Model.from_dict, doc, monkeypatch) == reference
