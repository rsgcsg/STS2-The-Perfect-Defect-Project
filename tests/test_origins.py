from dataclasses import replace

import pytest

from spire.contracts import Episode
from spire.origins import matches


def model(name, digest):
    return dict(name=name, sha256=name[0] * 64,
                set=dict(metadata=dict(kind="rl6", policy_version=1203),
                         files={key: {"payload": {"sha256": sha}} for key, sha in
                                (("vocab.json", "a" * 64), ("checkpoint.safetensors", digest))}))


class Inventory:
    def __init__(self, *records):
        self.by_name = {r["name"]: r for r in records}

    def names(self):
        return sorted(self.by_name)

    def read(self, name):
        return self.by_name[name]


def test_match_content_not_step_or_first_name():
    recorded = Episode((), "1" * 64, "a" * 64, 1203, 0, "h", "g", False, 28, False)
    library = Inventory(model("a", "2" * 64), model("b", "1" * 64), model("c", "1" * 64))
    found = matches(library, recorded, lineage=True)
    assert [r["name"] for r in found["models"]] == ["b", "c"]
    assert not matches(library, replace(recorded, vocab_sha256="3" * 64), lineage=True)["models"]


def test_recorded_parent_cannot_be_replaced_by_an_alias(monkeypatch):
    episode = Episode((), "1" * 64, "a" * 64, 1203, 0, "h", "g", False, 28, False)
    parent = dict(mode="resume", name="a", set_sha256="a" * 64, checkpoint_sha256="4" * 64,
                  version=1203)
    monkeypatch.setattr("spire.origins._parent", lambda *args: parent.copy())
    library = Inventory(model("b", "1" * 64), model("c", "4" * 64))
    assert matches(library, episode, lineage=True)["models"][0]["recorded_starts"][0]["missing"]
    library.by_name["a"] = model("a", "5" * 64)
    with pytest.raises(ValueError, match="named parent"):
        matches(library, episode, lineage=True)
