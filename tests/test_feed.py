"""Set SPIRE_FEED_LIBRARY to run against retained, sealed CPU captures."""
import json
import os
import struct
import zlib
from pathlib import Path

import pytest

from spire.learning.feed import read_batch
from spire.learning.native import FILES, _read, read_capture
from spire.learning.targets import derive_targets
from spire.library import Library


@pytest.fixture(scope="module")
def library():
    if "SPIRE_FEED_LIBRARY" not in os.environ:
        pytest.skip("requires the private native-8192 CPU trials")
    return Library(Path(os.environ["SPIRE_FEED_LIBRARY"]))


def test_producer_chunks_match_recorded_learner(library, tmp_path):
    groups = []
    for name in ("native-8192-step1", "native-8192-step2"):
        pin = library.read(name)["sha256"]
        source = tmp_path / name
        library.restore(name, source, expected_sha256=pin, files=["learner.json"])
        learner = json.loads((source / "learner.json").read_bytes())
        stats = learner["advantage_stats"]
        retention = learner["advantage"]["action_retention_1000"]
        batch = read_batch(library, name, expected_sha256=pin, retention=retention, stop=2)
        info = batch.summary()
        assert info["rows"] == stats["total_rows"] == len(batch.rows)
        assert info["policy_rows"] == stats["rows"]
        assert info["terminal_rows"] == 0
        assert info["combat_hp_valid_rows"] / info["combat_rows"] == stats["combat_hp_valid_rate"]
        assert info["mean_zero_target"] == pytest.approx(stats["action_cost"]["mean_zero_target"])
        assert info["checkpoint_sha256"] == learner["initial_checkpoint"]["checkpoint_sha256"]
        groups.append(batch.segments)

    # Real independent owner processes reuse the same numeric episode key.
    left, right = groups
    assert left[0].episode[1] == right[0].episode[1]
    assert left[0].episode != right[0].episode
    both = derive_targets(left + right, retention)
    assert both.outcome_soft[len(batch.rows):].equal(batch.targets.outcome_soft)


def test_reject_lost_ack_and_corrupt_boundaries(library, tmp_path):
    name = "native-8192-step1"
    root = tmp_path / "capture"
    library.restore(name, root, expected_sha256=library.read(name)["sha256"], files=FILES)
    trial = json.loads((root / "trial.json").read_bytes())
    model = trial["start"]["model"]
    version, vocab = model["policy_version"], model["vocab_digest"]
    service_path = root / "service.json"
    service = json.loads(service_path.read_bytes())
    service["runtime"]["unanchored_tail_rows_dropped"] = 1
    service_path.write_text(json.dumps(service))
    with pytest.raises(ValueError, match="receipts"):
        read_capture(root, version, vocab)

    blob = bytearray((root / "batch/rollout.shm").read_bytes())
    at = 320 + 896
    for offset, fmt, value, error in [
        (576, "f", .9, "committed successor"),
        (788, "f", .9, "committed successor"),
        (792, "Q", version + 1, "training segment"),
        (40, "Q", 0, "training segment"),
    ]:
        original = blob[at:at+896]
        struct.pack_into("<" + fmt, blob, at + offset, value)
        struct.pack_into("<I", blob, at + 56, 0)
        struct.pack_into("<I", blob, at + 56, zlib.crc32(blob[at:at+800]))
        with pytest.raises(ValueError, match=error):
            _read(blob, trial["episode"], version, trial["native"]["chunks"], vocab,
                  trial["selected"]["rollout.shm"])
        blob[at:at+896] = original


@pytest.mark.parametrize("step", [1, 2])
def test_replay_recorded_cpu_update(library, step):
    import torch
    from spire.learning.reproduce import reproduce
    name = f"native-8192-step{step}"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = reproduce(library, name, expected_sha256=library.read(name)["sha256"])
    finally:
        torch.set_num_threads(threads)
    assert result["step"] == step
    assert result["batch"]["rows"] == 64 and result["batch"]["policy_rows"] == 48
    assert result["choices"]["multi"] == 48
    assert result["metrics"]["lr_actor"]["abs_error"] == 0
    assert result["metrics"]["ema_decay_effective"]["abs_error"] == 0
    assert result["metrics"]["loss"]["abs_error"] < 1.e-5
    for group, count in (("optimizer", 366), ("model", 146), ("ema", 146)):
        diffs = result["differences"][group]
        assert diffs["tensors"] == count
        assert diffs["max_abs"] < 1.e-5
