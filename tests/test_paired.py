import copy
import json
from types import SimpleNamespace

import pytest

from spire import paired, selection
from spire.contracts import Choice, Turn
from spire.selection import Player
from spire.records import read_session
from spire.p1 import Vocabulary
from tests.public_frame import VOCAB
from tests.test_session import case, save


def test_intersection_only_with_unsettled_games():
    win = dict(won=True, steps=20, reward=1., status="terminal")
    loss = dict(won=False, steps=10, reward=.2, status="terminal")
    rows = [
        dict(source=win, alternative=dict(win, steps=18), paired=True),
        dict(source=loss, alternative=win, paired=True),
        dict(source=loss, alternative=dict(loss, status="budget_loss"), paired=True),
        dict(source=win, alternative=dict(status="error"), paired=False),
        dict(source=dict(status="max_steps"), alternative=loss, paired=False),
    ]
    summary = paired._summary(rows)
    assert (summary["requested"], summary["paired"], summary["unpaired"]) == (5, 3, 2)
    assert summary["both_won"] == summary["both_lost"] == summary["alternative_only_won"] == 1
    assert summary["source_only_won"] == 0
    assert summary["source"]["wins"] == summary["alternative"]["wins"] == 2
    assert summary["source"]["settled"] == summary["alternative"]["settled"] == 4
    assert summary["source"]["cutoffs"] == summary["alternative"]["errors"] == 1
    assert summary["alternative"]["budget_losses"] == 1
    diff = summary["paired_alternative_minus_source"]
    assert diff["mean_reward"] == pytest.approx(.8 / 3)
    assert diff["win_percentage_points"] == pytest.approx(100 / 3)
    assert diff["mean_steps_when_both_won"] == -2
    empty = paired._summary(rows[-2:])["paired_alternative_minus_source"]
    assert all(value is None for value in empty.values())


def test_first_divergence_requires_shared_inputs():
    a = dict(progress_sha256="same", steps=3)
    row = dict(source=a, alternative=dict(a))
    x = SimpleNamespace(turns=[Turn(b"A", 0), Turn(b"B", 1), Turn(b"C", 0)])
    y = SimpleNamespace(turns=[Turn(b"A", 0), Turn(b"B", 0), Turn(b"D", 1)])
    assert paired._match(row, x, y)["first_change"] == dict(turn=2, source=1, alternative=0)
    y.turns[1] = Turn(b"X", 0)
    assert not paired._match(row, x, y)["paired"]
    row["alternative"]["progress_sha256"] = "other"
    assert not paired._match(row, x, x)["paired"]


@pytest.mark.parametrize("seeds", [[], "two", ["a", "a"], ["a", ""], ["a,b"], [None]])
def test_bad_panel_never_starts(tmp_path, seeds):
    with pytest.raises(ValueError):
        paired.paired(SimpleNamespace(root=tmp_path / "retained"), tmp_path / "out",
                      source=None, alternative=None, host="host", seeds=seeds)
    assert not (tmp_path / "out").exists()


@pytest.fixture
def panel(tmp_path, case, monkeypatch):
    rows, receipt = case
    player = dict(receipt["player"], weights="raw", name="old", set_sha256="4" * 64)
    trained = dict(receipt["player"], weights="raw", checkpoint_sha256="5" * 64)
    older = Player("old", "raw")
    newer = tmp_path / "new"
    rows[0]["runtime"]["sts2_mvid"] = "mvid"
    host = dict(name="host", sha256=receipt["host_pin"], set=dict(metadata=dict(rows[0]["runtime"], kind="host")))
    library = SimpleNamespace(root=tmp_path / "retained", read=lambda *a, **kw: host)
    calls = []
    failure = None

    def load(root, identity):
        root.mkdir()
        (root / "vocab.json").write_bytes(VOCAB)
        action = int(identity == trained and failure == "choice")
        return SimpleNamespace(choose=lambda *a, **kw: Choice(action, (0.,))), identity

    def play(lib, folder, **kw):
        calls.append(kw)
        is_new = kw["player"] == newer
        result = dict(receipt, seed=kw["seed"], player=trained if is_new else player, reward=.25)
        data = copy.deepcopy(rows)
        data[0].update(player=result["player"], progress_sha256="3" * 64, seed=kw["seed"], limit=kw["limit"])
        if kw["budget"]:
            data[0]["budget"] = kw["budget"]
            reward = .5 * (28 / 48) ** 2 + .1
            data[2]["ack"].update(next_flags=16, reward=reward)
            data[-1]["result"].update(status="budget_loss", reward=reward)
            result.update(status="budget_loss", reward=reward)
        if is_new:
            if failure == "error":
                raise RuntimeError("no confirmation")
            if failure == "limit":
                data[2]["ack"].update(terminal=False, next_flags=8, outcome_class=0, reward=0.)
                data[-1]["result"] = dict(type="direct_exit", episode=1, episode_id=1, arm="greedy",
                                          seed=kw["seed"], steps=1, status="max_steps",
                                          save_start=False, problem=False)
                for key in ("reward", "won", "floor", "outcome_class"):
                    del result[key]
                result.update(ok=False, status="max_steps")
            if failure == "player":
                data[0]["player"] = result["player"] = player
            if failure == "host":
                data[0]["runtime"]["sts2_dll_sha256"] = "6" * 64
            if failure == "clock":
                data[0]["budget"] = 10
            if failure == "reward":
                result["reward"] = 1.
        folder.mkdir(parents=True)
        save(folder, data, result)
        return result

    monkeypatch.setattr(paired, "restore_player", lambda lib, root, spec: load(root, player))
    monkeypatch.setattr(paired, "local_player", lambda path, root, **kw: load(root, trained))
    monkeypatch.setattr(selection, "restore_player", paired.restore_player)
    monkeypatch.setattr(selection, "local_player", paired.local_player)
    monkeypatch.setattr(paired, "play", play)
    out = tmp_path / "out"

    def generate(problem=None, seeds=("one",), *, budget=0):
        nonlocal failure
        failure = problem
        limit = 1 if failure == "limit" else 10
        result = paired.paired(library, out, source=older, alternative=newer,
                               host="host", seeds=seeds, budget=budget, limit=None if budget else limit)
        monkeypatch.setattr(paired, "play", lambda *a, **kw: pytest.fail("review started a game"))
        return result

    return SimpleNamespace(generate=generate, library=library, out=out, older=older, newer=newer,
                           player=player, trained=trained, calls=calls,
                           check=lambda: paired.review_paired(library, out, trained=newer))


@pytest.mark.parametrize("failure", [None, "error", "limit", "clock", "host", "reward", "player", "choice"])
def test_pair_reads_actual_session_and_keeps_failed_denominator(panel, failure):
    result = panel.generate(failure)
    out, calls = panel.out, panel.calls
    review = panel.check()
    assert review["summary"] == result["summary"]
    assert review["ok"] == (failure is None)
    # An exception thrown before the first journal entry cannot be reproduced.
    assert review["result_matches"] == (failure != "error")
    if failure != "error":
        assert review["rows"] == result["rows"]
        assert not review["differences"]
    assert result == json.loads((out / "result.json").read_text())
    assert result["plan"] == json.loads((out / "plan.json").read_text())
    assert result["ok"] == (failure is None)
    assert result["summary"]["source"]["settled"] == 1
    assert result["summary"]["paired"] == int(failure is None)
    assert len(calls) == 2
    assert calls[0]["player"].pin == panel.player["set_sha256"]
    assert calls[1]["checkpoint_pin"] == panel.trained["checkpoint_sha256"]
    if failure:
        assert result["rows"][0]["alternative"]["status"] == ("max_steps" if failure == "limit" else "error")
    else:
        assert result["rows"][0]["first_change"] is None
    with pytest.raises(FileExistsError):
        paired.paired(panel.library, out, source=panel.older, alternative=panel.newer,
                      host="host", seeds=["one"])


def test_result_is_checked_not_used_to_recompute(panel):
    original = panel.generate(seeds=["one", "two"])
    path = panel.out / "result.json"
    claimed = copy.deepcopy(original)
    claimed["plan"]["seeds"].reverse()
    claimed["summary"]["paired"] = 2.0
    claimed["rows"][0].update(directory="../../elsewhere", first_change={"turn": 1})
    claimed["rows"][1]["source"]["won"] = 0
    path.write_text(json.dumps(claimed))

    review = panel.check()
    assert not review["ok"] and not review["result_matches"]
    assert review["rows"] == original["rows"] and review["summary"] == original["summary"]
    assert set(review["differences"]) == {
        "result.plan.seeds[0]", "result.plan.seeds[1]", "result.summary.paired",
        "result.rows[0].directory", "result.rows[0].first_change", "result.rows[1].source.won",
    }
    assert json.loads(path.read_text()) == claimed


@pytest.mark.parametrize("bad", [None, b"{", b'{"ok":true,"ok":true}'])
def test_partial_panel_preserves_good_games_and_does_not_replace_result(panel, bad):
    panel.generate(seeds=["one", "two"])
    (panel.out / "1/alternative/receipt.json").unlink()
    path = panel.out / "result.json"
    if bad is None:
        path.unlink()
    else:
        path.write_bytes(bad)
    review = panel.check()
    assert not review["ok"] and not review["result_matches"] and review["differences"]
    assert review["summary"]["requested"] == 2 and review["summary"]["paired"] == 1
    assert review["summary"]["source"]["settled"] == 2
    assert review["summary"]["alternative"]["errors"] == 1
    assert review["rows"][0]["alternative"]["error"] == "FileNotFoundError"
    assert review["rows"][1]["paired"]
    assert not path.exists() if bad is None else path.read_bytes() == bad


@pytest.mark.parametrize("bad", ["digest", "seed", "turn", "false_score"])
def test_unscored_cutoff_requires_complete_evidence(panel, bad):
    panel.generate("limit")
    folder = panel.out / "1/alternative"
    path = folder / "events.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if bad == "digest":
        path.write_bytes(path.read_bytes().replace(b'{', b'{ ', 1))
    else:
        if bad == "seed":
            rows[0]["seed"] = rows[-1]["result"]["seed"] = receipt["seed"] = "other"
        if bad == "turn":
            rows[2]["ack"]["receipt_id"] = 2
        if bad == "false_score":
            receipt["won"] = False
        save(folder, rows, receipt)
    review = panel.check()
    assert not review["ok"] and not review["result_matches"]
    assert review["summary"]["alternative"]["cutoffs"] == 0
    assert review["summary"]["alternative"]["errors"] == 1
    assert review["summary"]["alternative"]["settled"] == 0


def test_review_binds_plan_and_requires_original_training_dir(panel):
    panel.generate()
    with pytest.raises(ValueError, match="--trained"):
        paired.review_paired(panel.library, panel.out)
    with pytest.raises(ValueError, match="retained"):
        paired.review_paired(panel.library, panel.out, from_trained=panel.newer, trained=panel.newer)
    path = panel.out / "plan.json"
    plan = json.loads(path.read_text())
    plan["players"]["source"]["version"] = True
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="source.version"):
        panel.check()


def test_cutoff_is_still_not_an_episode(panel):
    panel.generate("limit")
    with pytest.raises(ValueError, match="unscored cutoff"):
        read_session(panel.out / "1/alternative", Vocabulary.loads(VOCAB))


def test_scored_budget_loss_is_an_episode(panel):
    panel.generate(budget=1)
    review = panel.check()
    assert review["ok"] and review["result_matches"]
    assert review["summary"]["both_lost"] == 1
    for side in ("source", "alternative"):
        assert review["summary"][side]["settled"] == review["summary"][side]["budget_losses"] == 1
        _, episode = read_session(panel.out / "1" / side, Vocabulary.loads(VOCAB))
        assert episode.budget_loss and not episode.won
