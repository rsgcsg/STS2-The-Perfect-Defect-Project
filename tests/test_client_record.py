"""Offline only. Exercise the package verifier, game events and controller files."""
import hashlib
import json
from uuid import uuid4

import pytest

from client import build, verify
from spire.records.client import client_cases
from tests.test_client_rooms import _series


def _write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def recording(tmp_path):
    receipt = dict(version="0.7.0", client=build.PIN, executable_sha256="e", game="g", godot="d",
                   observer=hashlib.sha256(b"test").hexdigest(),
                   manifest_sha256=hashlib.sha256(b"{}").hexdigest())
    package = tmp_path / build.package_id(receipt)
    mod = package / build.MOD
    mod.mkdir(parents=True)
    (mod / "SpireObserver.dll").write_bytes(b"test")
    (mod / "SpireObserver.json").write_bytes(b"{}")
    _write(package / "receipt.json", receipt)
    loaded = dict(receipt, control=True, input_capture=False, copied_saves=False)
    for name in ("game", "observer", "godot"):
        loaded[name] = dict(sha256=receipt[name], mvid=str(uuid4()))

    def make(until=None, answered=False):
        session = uuid4()
        window = tmp_path / str(session)
        turns = window / "home/turns"
        turns.mkdir(parents=True)
        actions, scenes = _series(upgrade=True)
        records = [dict(sequence=0, kind="loaded", data=loaded), *actions]
        for seq, name in scenes:
            records.append(dict(sequence=seq, kind="scene", data=dict(
                run=1, local_single_player=True, controller="unknown", visible=name, treasure=None)))
        replies, lines = [], []
        for e in sorted(records, key=lambda r: r["sequence"]):
            data = e["data"]
            if e["kind"] == "offer":
                _write(turns / f'{data["turn"]}.offer', data)
                if answered or data["kind"] != "combat" or until != "offer":
                    reply = next(a["data"] for a in actions
                                 if a["kind"] == "reply" and a["data"]["turn"] == data["turn"])
                    _write(turns / f'{data["turn"]}.choice', dict(index=reply["index"], token=reply["token"]))
                    replies.append(reply)
            lines.append(verify.PREFIX + json.dumps(dict(e, session=str(session), pid=7,
                                                         sequence=len(lines) + 1)))
            if e["kind"] == until and (until not in ("offer", "reply") or data["turn"] == 4):
                break
        (window / "observer.stdout").write_text("\n".join(lines) + "\n")
        report = dict(ok=until is None, session=str(session), package=package.name,
                      route=True, seed="TEST9", rooms=2, combat="rooms",
                      observer=dict(session=str(session), pid=7, requested=True, replies=replies))
        if until is None:
            report["observation"] = verify.verify(package, lines, 7, session)
        _write(window / "report.json", report)
        return window, package

    return make


def test_select_a_client_decision_and_follow_its_real_effect(recording):
    window, package = recording()
    result = client_cases(window, package)
    assert result["ok"] and result["turns"] == result["confirmed"]
    assert result["usage"] == dict(debug=True, training=False, evaluation=False, human_demonstration=False)
    cases = result["cases"]
    assert cases[0]["effect"]["kind"] == "proceed"
    assert cases[1]["effect"]["kind"] == "upgraded"
    assert cases[2]["selected"] == cases[2]["offer"]["options"][1]
    assert cases[3]["effect"]["kind"] == "battle_end"
    reward = next(c for c in cases if "follow_up_turn" in c)
    follow, = client_cases(window, package, turn=reward["follow_up_turn"])["cases"]
    assert follow["offer"]["kind"] == "card_reward" and follow["controller"] == "external_program"
    assert reward["effect"] == follow["effect"] and follow["effect"]["data"]["claimed"]
    for bad in (True, 0, len(cases) + 1):
        with pytest.raises(ValueError):
            client_cases(window, package, turn=bad)


@pytest.mark.parametrize("until,answered,status", [
    ("offer", False, "offered"), ("offer", True, "answered"), ("reply", True, "received"),
    ("submit", True, "submitted"), ("queued", True, "queued"),
])
def test_incomplete_client_delivery_is_not_a_play(recording, until, answered, status):
    window, package = recording(until, answered)
    result = client_cases(window, package, turn=4)
    case, = result["cases"]
    assert not result["ok"] and not result["goal_complete"]
    assert case["status"] == status and case["effect"] is None
    assert (case["choice"] is not None) == answered
    assert result["confirmed"] == 3


def test_lost_publication_cannot_establish_the_controller(recording):
    window, package = recording()
    (window / "home/turns/2.choice").unlink()
    result = client_cases(window, package, turn=2)
    case, = result["cases"]
    assert result["goal_complete"] and not result["ok"]
    assert case["controller"] == "unknown" and case["missing"] == ["2.choice"]
    assert case["effect"]["kind"] == "upgraded"


@pytest.mark.parametrize("change", ["token", "menu", "index", "pid", "reported", "choice", "package"])
def test_filtered_read_still_rejects_contradictory_evidence(recording, change):
    window, package = recording()
    choice = window / "home/turns/3.choice"
    menu = choice.with_suffix(".offer")
    report = window / "report.json"
    if change in ("token", "index", "choice"):
        reply = json.loads(choice.read_bytes())
        reply.update({"token": {"token": uuid4().hex}, "index": {"index": True}, "choice": {"index": 0}}[change])
        _write(choice, reply)
    elif change == "menu":
        offer = json.loads(menu.read_bytes())
        offer["options"].reverse()
        _write(menu, offer)
    elif change == "package":
        (package / build.MOD / "SpireObserver.dll").write_bytes(b"other")
    else:
        data = json.loads(report.read_bytes())
        if change == "pid":
            data["observer"]["pid"] += 1
        else:
            data["observation"]["actions"] = []
        _write(report, data)
    with pytest.raises(ValueError):
        client_cases(window, package, turn=1)


def test_result_is_checked_without_trusting_paths_in_it(recording, tmp_path):
    window, package = recording()
    result = tmp_path / "result"
    report = window / "report.json"
    data = json.loads(report.read_bytes())
    _write(result, dict(data, package="another"))
    with pytest.raises(ValueError, match="window report"):
        client_cases(window, package, result=result)
    report.unlink()
    _write(result, dict(data, work="not-used"))
    assert client_cases(window, package, result=result)["ok"]
    (window / "observer.stdout").unlink()
    with pytest.raises(FileNotFoundError):
        client_cases(window, package, result=result)


def test_unmatched_reply_file_is_not_ignored(recording):
    window, package = recording("offer")
    _write(window / "home/turns/5.choice", dict(token=uuid4().hex, index=0))
    with pytest.raises(ValueError, match="no client event"):
        client_cases(window, package)


def test_move_recording_without_the_installation(recording, tmp_path):
    from spire.archive import retain_client
    from spire.library import Library
    window, package = recording(until="offer", answered=False)
    (window / "game").mkdir()
    (window / "home/personal.txt").write_bytes(b"unrelated")
    original = client_cases(window, package)
    private = Library(tmp_path / "private", create=True)
    saved = retain_client(private, "client/example", window, package)
    assert saved["set"]["metadata"]["goal_ok"] is False
    assert "home/personal.txt" not in saved["set"]["files"]
    returned = tmp_path / "copy"
    private.restore("client/example", returned, expected_sha256=saved["sha256"])
    assert client_cases(returned, returned / "package" / package.name) == original
    with pytest.raises(FileExistsError):
        retain_client(private, "client/example", window, package)


def test_no_publication_from_linked_or_conflicting_files(recording, tmp_path):
    from spire.archive import retain_client
    from spire.library import Library
    window, package = recording()
    private = Library(tmp_path / "private", create=True)
    report = window / "report.json"
    report.rename(window / "original")
    report.symlink_to(window / "original")
    with pytest.raises(ValueError, match="unlinked"):
        retain_client(private, "client/example", window, package)
    report.unlink()
    (window / "original").rename(report)
    (window / "home/turns/1.choice").write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        retain_client(private, "client/example", window, package)
    assert not private.names()


@pytest.mark.parametrize("options", [{}, {"leave": True}, {"upgrade": True}])
def test_nested_event_tracks_original_and_nested_effects(options):
    from tests.test_client_events import _run
    from spire.records.client import _index

    actions = _run(**options)
    cases, boundary = _index(actions)
    assert boundary is None
    assert all(c["submission"] and c["effect"] for c in cases)
    for entry in cases:
        if entry["submission"]["kind"] == "event":
            kind = entry["submission"]["data"]["action"]
            assert entry["effect"]["kind"] == dict(choose="event_resolved", proceed="event_left",
                                                   dialogue="dialogue_advanced")[kind]
        if entry["submission"]["kind"] == "event_grid":
            assert entry["effect"]["kind"] == "grid_added"
    cut = next(i for i, action in enumerate(actions) if action["kind"] == "event_resolved")
    prefix, _ = _index(actions[:cut])
    assert prefix[1]["submission"]["data"]["action"] == "choose"
    assert prefix[1]["effect"] is None and prefix[-1]["effect"] is not None


@pytest.mark.parametrize("field", ["staged", "source", "clone", "restored"])
def test_cannot_mix_staging_or_client_with_another_run(recording, field):
    window, package = recording()
    path = window / "report.json"
    report = json.loads(path.read_bytes())
    report[field] = {"SpireObserver.dll": "0"*64} if field == "staged" else {"sha256": "0"*64}
    _write(path, report)
    with pytest.raises(ValueError, match="staged package|sha256"):
        client_cases(window, package)
