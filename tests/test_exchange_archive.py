"""Cross-library handoffs with a controlled socket peer and one-action policy."""
from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace

import pytest

from spire.archive import retain_exchange
from spire.direct import HostError
from spire.exchange import exchange, exchange_cases
from spire.library import Library
from spire.p1 import Vocabulary
from spire.selection import Player
from tests.public_frame import FRAME, VOCAB
from tests.test_direct import commit, pair, request
from tests.test_exchange import Policy


@pytest.fixture
def recording(tmp_path, pair, monkeypatch):
    library = Library(tmp_path / "private", create=True)
    game, peer = pair
    vocab, model = tmp_path / "vocab.json", tmp_path / "checkpoint.safetensors"
    vocab.write_bytes(VOCAB)
    model.write_bytes(b"external model")
    library._retain("player", dict(kind="rl6", policy_version=1),
                    {model.name: model, vocab.name: vocab})
    meta = dict(sts2_mvid="test", sts2_dll_sha256="a"*64, headless_dll_sha256="b"*64)
    host = library._retain("host", meta, {"test": vocab})
    game.start["runtime"].update(meta, direct_input="p1v3-direct-2", vocab_sha256=sha256(VOCAB).hexdigest())
    selected = SimpleNamespace(dll=None, identity=dict(meta, sha256=host["sha256"]))
    policy = Policy()
    policy.vocab = Vocabulary.loads(VOCAB)
    policy.version = 1
    monkeypatch.setattr("spire.selection.load_policy", lambda *a, **kw: policy)
    monkeypatch.setattr("spire.exchange.restore_host", lambda *a, **kw: selected)
    monkeypatch.setattr("spire.exchange.launch", lambda *a, **kw: nullcontext(game))
    folder = tmp_path / "seat"
    run = exchange(library, folder, player=Player("player", "ema"), host="host", seed="seed", limit=5)
    return library, folder, run, peer


@pytest.mark.parametrize("stopped", [True, False])
def test_transfer_preserves_delivery_and_requires_separate_inputs(recording, tmp_path, stopped):
    library, folder, run, peer = recording
    peer.sendall(commit() + request(4, 2, FRAME))
    with (nullcontext() if stopped else pytest.raises(HostError)), run as session:
        second = session.choose(session.view()["token"], 0)
        if not stopped:
            peer.sendall(commit(3, flags=0))
            session.choose(second["token"], 0)
    (folder / "private.txt").write_text("not part of the journal")
    name = "exchange/seat"
    ref = retain_exchange(library, name, folder)
    meta = ref["set"]["metadata"]
    assert meta["sealed"] is stopped
    assert meta["status"] == ("stopped" if stopped else "incomplete")
    assert meta["last_delivery"] == ("no_attempt" if stopped else "unknown")
    assert meta["steps"] == meta["external_steps"] == 1
    assert meta["player"]["weights"] == "ema" and not meta["usage"]["evaluation"]
    with pytest.raises(FileExistsError):
        retain_exchange(library, name, folder)
    target = tmp_path / "second"
    assert library.copy_to(name, target, expected_sha256=ref["sha256"]) == ref
    dest = Library(target)
    assert dest.names() == [name]
    back = tmp_path / "back"
    dest.restore(name, back, expected_sha256=ref["sha256"])
    assert {p.name for p in back.iterdir()} == ({"events.jsonl", "receipt.json"} if stopped
                                               else {"events.jsonl"})
    for dependency in ("host", "player"):
        with pytest.raises(FileNotFoundError):
            exchange_cases(dest, back)
        library.copy_to(dependency, target, expected_sha256=library.read(dependency)["sha256"])
    result = exchange_cases(dest, back)
    assert result == exchange_cases(library, folder)
    assert result["external_choices"] == [dict(step=0, index=0, suggestion=0)]
    assert result["cases"][-1]["actor"] is None and not result["ok"]


def test_reject_conflicting_originals_before_publication(recording):
    library, folder, run, _ = recording
    with run:
        pass
    with pytest.raises(ValueError):
        retain_exchange(library, "step/wrong", folder)
    receipt = folder / "receipt.json"
    receipt.write_bytes(receipt.read_bytes().replace(b"stopped", b"terminal"))
    with pytest.raises(ValueError, match="status"):
        retain_exchange(library, "exchange/bad", folder)
    receipt.unlink()
    receipt.symlink_to("missing")
    with pytest.raises(ValueError, match="unlinked"):
        retain_exchange(library, "exchange/bad", folder)
    receipt.unlink()
    journal = folder / "events.jsonl"
    journal.write_bytes(journal.read_bytes().replace(b'"suggestion":0', b'"suggestion":1'))
    with pytest.raises(ValueError, match="suggestion"):
        retain_exchange(library, "exchange/bad", folder)
    assert library.names() == ["host", "player"]
