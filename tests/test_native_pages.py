"""Small ABI 4 layout cases, independent of private checkpoints and the host."""
from struct import pack_into
import zlib

import pytest

from spire.learning.native import read_pages
from spire.p1 import schema


ARENA = 320 + 8 * 896
OWNERS = {1: 13959432856419863907, 2: 16225482475943359328}


def _seal(data, at):
    pack_into("<I", data, at + 56, 0)
    pack_into("<I", data, at + 56, zlib.crc32(data[at:at + 800]))


@pytest.fixture
def capture(tmp_path):
    # Two connections. Global receipts arrive in order 1,2,3, but the
    # publishing thread copies streams to the arena in order 1,3,2.
    data = bytearray(ARENA + 8192)
    pack_into("<QII10Q", data, 0, 0x303252364C525053, 4, 320, schema.SCHEMA_HASH_U64,
              schema.ENCODER_SHA_U64, 1, 0, 0, len(data), 320, 8, ARENA, 8192)
    pack_into("<3Q", data, 144, 3, 3 * 896, 7)
    episodes, hosts = [], []
    for lane, steps in ((1, 2), (2, 1)):
        result = dict(steps=steps, arm="control", problem=False, save_start=False,
                      reward=0., outcome_class=0, ascension=0)
        episodes.append(dict(result, episode_id=f"r20-c{lane:08x}-ep0000000000000001",
                             hp=0., policy_version=7, termination_reason="terminal", won=False))
        birth = dict(type="direct_episode", episode=1, episode_id=1, snapshot=1,
                     control_token=10 + lane, save_start=False, problem=False)
        end = dict(result, type="direct_exit", episode=1, episode_id=1, snapshot=steps + 1,
                   terminal=True, status="terminal", hp_target=0., victory=False,
                   floor=0, bosses_cleared=0)
        hosts.append((birth, end))

    # One visible entity, one legal action, certain class zero.
    payload = bytearray(688)
    payload[56] = payload[384] = 1
    pack_into("<f", payload, 472, 1.)
    for seq, (lane, step, receipt) in enumerate(((1, 0, 1), (2, 0, 3), (1, 1, 2)), 1):
        at = 320 + seq * 896
        offset = (seq - 1) * 896
        final = seq != 1
        pack_into("<6Q2I", data, at, seq, OWNERS[lane], 7, step, 0, 0 if final else 2,
                  1, 1 if final else 6)
        pack_into("<Q", data, at + 64, offset)
        pack_into("<I", data, at + 320, seq)
        pack_into("<I", data, at + 448, 896)
        if not final:
            pack_into("<f", data, at + 576, 1.)
        pack_into("<Q96s", data, at + 792, 7, episodes[lane - 1]["episode_id"].encode())
        _seal(data, at)
        pos = ARENA + offset
        pack_into("<7Q6I4H4B2i5fIf", data, pos, lane, receipt, OWNERS[lane], step + 1,
                  step + 2, 10 + lane, 7, step, 0, seq, len(payload), zlib.crc32(payload),
                  int(not final), 1, 1, 1, 0, 0, 0, 1, 131 if final else 161, 0, 0,
                  0., 0., 0., 0., 1., 0, step / 8192)
        data[pos + 192:pos + 192 + len(payload)] = payload

    path = tmp_path / "rollout.shm"
    options = dict(episodes=episodes, hosts=hosts[::-1], retention=.995, version=7,
                   vocab="01" + "00" * 31)

    def read():
        path.write_bytes(data)
        import hashlib
        pages, checksum = read_pages(path, **options)
        assert checksum == hashlib.sha256(data).hexdigest()
        return pages

    return data, options, read


def test_interleaved_publication_with_host_order_independent_of_connections(capture):
    data, options, read = capture
    pages = read()
    assert [(p.index, p.segment.start) for p in pages] == [(1, 0), (0, 0), (1, 1)]
    assert [p.segment.outcome_class for p in pages] == [None, 0, 0]
    assert pages[0].segment.episode == pages[2].segment.episode != pages[1].segment.episode
    assert all(p.version == 7 and p.behavior_retention == .995 for p in pages)
    options.pop("hosts")
    options["episodes"].reverse()
    assert [p.index for p in read()] == [0, 1, 0]


@pytest.mark.parametrize("error", [
    "duplicate_receipt", "wrong_epoch", "switched_token", "unconfirmed", "clock",
    "crossed_hosts", "ambiguous_token", "different_exit", "missing_episode",
    "extra_episode", "early_stop", "mixed_version", "bootstrap", "same_key_new_name",
])
def test_reject_unbound_or_inconsistent_pages(capture, error):
    data, options, read = capture
    hosts, episodes = options["hosts"], options["episodes"]
    last = ARENA + 2 * 896
    if error == "duplicate_receipt":
        pack_into("<Q", data, last + 8, 3)
    elif error == "wrong_epoch":
        pack_into("<Q", data, last, 2)
    elif error == "switched_token":
        pack_into("<Q", data, last + 40, 12)
    elif error == "unconfirmed":
        data[last + 90] = 3
    elif error == "clock":
        pack_into("<f", data, last + 124, 0.)
    elif error == "crossed_hosts":
        hosts[0][0]["control_token"], hosts[1][0]["control_token"] = 11, 12
    elif error == "ambiguous_token":
        hosts[0][0]["control_token"] = 11
    elif error == "different_exit":
        hosts[0][1]["hp_target"] = 1.
    elif error == "missing_episode":
        episodes.pop()
        hosts.pop(0)
    elif error == "extra_episode":
        episodes.append(episodes[0])
    elif error == "early_stop":
        episodes[0]["termination_reason"] = "max_steps"
    elif error == "mixed_version":
        pack_into("<Q", data, last + 48, 8)
    elif error == "bootstrap":
        pack_into("<f", data, 320 + 896 + 788, .1)
        _seal(data, 320 + 896)
    else:
        episodes[0]["episode_id"] = "x" + episodes[0]["episode_id"][1:]
        for seq in (1, 3):
            data[320 + 896 * seq + 800] = ord("x")
    with pytest.raises(ValueError):
        read()


def test_gateway_receipts_bind_the_host_and_published_rows(capture, tmp_path):
    import json
    from spire.games.target import GAME, DIRECT, PROGRESS, BASELINE
    from spire.learning.gateway import inspect_group

    data, options, read = capture
    read()
    request = dict(seeds=["first", "second"], step=8, host_sha256="h", vocab_sha256="v",
                   vocab_digest=options["vocab"], recipe=dict(gateway=True, parallel=2,
                   budget=8192, temperature=1, action_retention_1000=.995))
    stats = dict(policy_version=7, connections_accepted=2, decides_received=3, decides_delivered=3,
                 decides_refused=0, commit_acks_received=3, commit_acks_delivered=3,
                 commit_acks_rejected=0, trained_commits_acked=3, chunk_rows_published=3,
                 episode_gaps=0, protocol_errors=0, unanchored_tail_rows_dropped=0, episode_log_rows=2,
                 batches_completed=2, batches_dispatched=2, scored_rows=3, chunks_published=3,
                 total_valid_rows_forwarded=3, unknown_text_fallbacks=0)
    gateway = tmp_path / "gateway.json"
    gateway.write_text(json.dumps(stats))
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in options["episodes"]))
    for i, (birth, end) in enumerate(options["hosts"]):
        log = tmp_path / str(i+1) / "worker.log"
        log.parent.mkdir()
        header = dict(type="direct_baseline_verified", baseline=BASELINE, strict_verified=True,
                      progress_sha256=PROGRESS)
        ready = dict(type="direct_ready", character="Defect", ascension=0, arm="control",
                     save_pool=False, save_starts_share=0., save_sampling=None, shadow=False, step_budget=True, max_steps=8192,
                     vocab_digest=options["vocab"], control_token=birth["control_token"], snapshot=1,
                     runtime=dict(direct_input=DIRECT, sts2_mvid=GAME["sts2_mvid"],
                                  sts2_dll_sha256=GAME["game_sha256"], headless_dll_sha256="h",
                                  vocab_sha256="v"))
        events = [header, ready, dict(birth, seed=request["seeds"][i], save_id=None, save_act=None,
                                      save_from_greedy=None, loaded_floor=0), end]
        log.write_text("".join(json.dumps(e)+"\n" for e in events))
    games, pages, hashes, _ = inspect_group(tmp_path, request)
    assert [game["confirmed"] for game in games] == [1, 2]
    assert len(pages) == 3
    for altered in ({**hashes, "rollout.shm": None}, {**hashes, "rollout.shm": "a"*64},
                    {**hashes, "extra": "b"*64}):
        with pytest.raises(ValueError, match="recording differs"):
            inspect_group(tmp_path, request, altered)
    gateway.write_text(json.dumps(dict(stats, commit_acks_rejected=1)))
    with pytest.raises(ValueError, match="recording differs"):
        inspect_group(tmp_path, request, hashes)
    with pytest.raises(ValueError, match="commit_acks_rejected"):
        inspect_group(tmp_path, request)
    log.write_text(log.read_text().replace(PROGRESS, "d" * 64))
    with pytest.raises(ValueError, match="progress_sha256"):
        inspect_group(tmp_path, request)


def _next_game(capture, origin):
    # Append two pages on connection 1, after the earlier interleaved games.
    # Receipt and generation advance, while steps and clock restart at zero.
    data, options, _ = capture
    saved, problem = origin != "fresh", origin == "problem"
    markers = (4 if saved else 0) | (2 if problem else 0)
    name = "r20-c00000001-ep0000000000000002"
    owner = 13959433955931492118
    options["episodes"].append(dict(options["episodes"][0], episode_id=name,
                                    save_start=saved, problem=problem))
    birth, end = options["hosts"][1]
    birth["seed"] = "case"
    second = dict(episode=2, episode_id=2, save_start=saved, problem=problem)
    options["hosts"].append((
        dict(second, type="direct_episode", snapshot=5, control_token=21,
             save_id="0123456789abcdef" if saved else None, save_act=1 if saved else None,
             seed=None if saved else "case1", loaded_floor=0, save_from_greedy=False if saved else None),
        dict(end, **second, snapshot=7)))
    pack_into("<2Q", data, 144, 5, 5 * 896)
    for step, source in enumerate((1, 3)):
        seq = step + 4
        offset = (seq - 1) * 896
        at = 320 + seq * 896
        src = 320 + source * 896
        data[at:at+896] = data[src:src+896]
        pack_into("<2Q", data, at, seq, owner)
        pack_into("<Q", data, at + 40, 0 if step else 6)
        pack_into("<Q", data, at + 64, offset)
        pack_into("<I", data, at + 320, seq)
        pack_into("<96s", data, at + 800, name.encode())
        _seal(data, at)
        pos = ARENA + offset
        src = ARENA + (source - 1) * 896
        data[pos:pos+896] = data[src:src+896]
        pack_into("<5Q", data, pos + 8, seq, owner, 5 + step, 6 + step, 21)
        pack_into("<I", data, pos + 64, seq)
        data[pos + 76] |= markers
        data[pos + 91] |= markers << 2


@pytest.mark.parametrize("origin", ["fresh", "general", "problem"])
def test_repeated_connection_binds_its_own_snapshot_and_markers(capture, origin):
    _next_game(capture, origin)
    _, options, read = capture
    options["episodes"].reverse()
    pages = read()
    assert [p.index for p in pages] == [1, 0, 1, 2, 2]
    assert len({p.segment.episode for p in pages}) == 3
    assert [p.segment.start for p in pages[-2:]] == [0, 1]
    assert pages[-1].segment.outcome_class == 0
    options.pop("hosts")
    with pytest.raises(ValueError):
        read()


@pytest.mark.parametrize("error", [
    "row_marker", "ack_marker", "birth_marker", "exit_marker", "receipt", "loaded_floor",
    "score", "terminal_hp", "new_token", "page_successor", "snapshot",
    "connection", "no_save", "episode", "host_order",
])
def test_reject_false_pool_associations(capture, error):
    _next_game(capture, "problem")
    data, options, read = capture
    birth, end = options["hosts"][-1]
    row = ARENA + 4 * 896
    if error == "row_marker":
        data[row + 91] ^= 8
    elif error == "ack_marker":
        data[row + 76] ^= 4
    elif error == "birth_marker":
        birth["problem"] = False
    elif error == "exit_marker":
        end["save_start"] = False
    elif error == "receipt":
        pack_into("<Q", data, row + 8, 3)
    elif error == "loaded_floor":
        birth["loaded_floor"] = 1
    elif error == "score":
        end["reward"] = options["episodes"][-1]["reward"] = .25
        pack_into("<f", data, row + 108, .25)
    elif error == "terminal_hp":
        end["hp_target"] = options["episodes"][-1]["hp"] = 1.
        pack_into("<f", data, row + 112, 1.)
    elif error == "new_token":
        pack_into("<Q", data, row + 40, 11)
    elif error == "page_successor":
        at = 320 + 4 * 896
        pack_into("<Q", data, at + 40, 2)
        _seal(data, at)
    elif error == "snapshot":
        birth["snapshot"] = 1
        end["snapshot"] = 3
    elif error == "connection":
        pack_into("<Q", data, row, 2)
    elif error == "no_save":
        options["episodes"][-1]["save_start"] = False
    elif error == "episode":
        birth["episode_id"] = 1
    else:
        options["hosts"][:2] = options["hosts"][1::-1]
    with pytest.raises(ValueError):
        read()
