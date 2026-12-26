"""Only linked local updates count. Absence of a match cannot prove independence."""
import json
import pytest
from spire.records import exposure


def test_branch_and_missing_parent(tmp_path, monkeypatch):
    run = tmp_path / "run"
    keys = [c * 64 for c in "abcd"]
    for i, key in enumerate(keys[1:], 1):
        folder = run / f"step-{i}"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps(dict(checkpoint_sha256=key)))
    other = tmp_path / "unrelated"
    other.mkdir()
    (other / "result.json").write_text(json.dumps(dict(checkpoint_sha256="f"*64)))

    def read(folder, pin):
        step = keys.index(pin)
        assert folder.name == f"step-{step}"
        return dict(step=step, parent_sha256=keys[step-1], games=[dict(seed=str(step)), dict(seed=None)])

    monkeypatch.setattr(exposure, "_step", read)
    plan = dict(seeds=["1", "3"], players=dict(
        source=dict(version=1, checkpoint_sha256=keys[1]),
        alternative=dict(version=3, checkpoint_sha256=keys[3])))
    data = exposure.training_overlap(plan, [run, other])
    assert not data["proves_unseen"]
    a, b = data["players"].values()
    assert a["matches"] == [dict(seed="1", step=1)]
    assert b["matches"] == [dict(seed="3", step=3), *a["matches"]]
    assert b["fresh_games"] == b["loaded_games"] == 3
    assert a["missing_parent_sha256"] == b["missing_parent_sha256"] == keys[0]
    plan["players"]["source"]["version"] += 1
    with pytest.raises(ValueError, match="nonconsecutive"):
        exposure.training_overlap(plan, [run])


def test_raw_restart_resolves_parent_by_digest_and_version(monkeypatch):
    old, new = "c"*64, "a"*64
    origin = dict(mode="raw", weights="raw", checkpoint_sha256=old, version=4)
    records = {
        new: dict(step=1, parent_sha256=old, origin=origin, games=[dict(seed="new")]),
        old: dict(step=4, parent_sha256="b"*64, games=[dict(seed="old")]),
    }
    monkeypatch.setattr(exposure, "_history", lambda roots: records)
    monkeypatch.setattr(exposure, "_step", lambda data, key: data)
    plan = dict(seeds=["old", "new"], players={"copy": dict(version=1, checkpoint_sha256=new)})
    side = exposure.training_overlap(plan, [])["players"]["copy"]
    assert side["matches"] == [dict(step=1, seed="new"), dict(step=4, seed="old")]
    assert side["checked"][0]["restarted_from"] == dict(step=4, checkpoint_sha256=old)
    assert side["checked"][1]["matched_seeds"] == ["old"]
    origin["version"] = 3
    with pytest.raises(ValueError, match="nonconsecutive"):
        exposure.training_overlap(plan, [])
    origin["checkpoint_sha256"] = "f"*64
    with pytest.raises(ValueError, match="raw origin"):
        exposure.training_overlap(plan, [])
