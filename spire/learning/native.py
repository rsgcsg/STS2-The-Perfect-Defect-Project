"""Read sealed, linear R20 ABI 4 training captures in producer page order.

Both archived trials and native training groups require the visible 8192-step clock.
No live shared memory, ring wrap, cuts, budget exhaustion or evaluation rows.
"""
import hashlib
import json
import math
import mmap
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from spire.p1 import schema
from spire.players.actor import ActorConfig, DenseBatch
from spire.records.evidence import _expect, _number

from .collect import BUDGET, _settle
from .live import Page
from .targets import Segment

FILES = ("trial.json", "service.json", "start/checkpoint.safetensors",
         "start/vocab.json", "batch/rollout.shm")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Row:
    inputs: DenseBatch
    action: int
    logp: float
    value: float
    reward: float
    combat: bool


def _inputs(payload: bytes, e: int, a: int, clock: float) -> tuple[DenseBatch, np.ndarray]:
    # Rl6CompactLayout aligns each individual column on eight bytes.
    offset = 0

    def column(dtype, *shape):
        nonlocal offset
        data = np.frombuffer(payload, dtype, math.prod(shape), offset)
        offset = (offset + data.nbytes + 7) & ~7
        out = torch.from_numpy(data.copy().reshape(1, *shape))
        if dtype == 'u1':
            if out.max() > 1:
                raise ValueError("invalid presence bit")
            return out.bool()
        return out if dtype in ('f4', 'i1') else out.long()

    batch = DenseBatch(
        entity_kind=column('u2', e), entity_def=column('u4', e),
        entity_aux_def=column('u4', e), entity_zone=column('u2', e),
        entity_flags=column('u4', e), entity_pos=column('i4', e),
        pos_mask=column('u1', e), scene_valid=column('u1', e),
        entity_nums=column('f4', e, 36), entity_num_mask=column('i1', e, 36),
        global_nums=column('f4', 22), global_mask=column('i1', 22),
        action_kind=column('u2', a), action_src_idx=column('i4', a),
        action_dst_idx=column('i4', a), action_valid=column('u1', a),
        action_nums=column('f4', a, 15), action_num_mask=column('i1', a, 15),
        step_fraction=torch.tensor([clock], dtype=torch.float32))
    probabilities = column('f4', 53)[0].numpy()
    if offset != len(payload):
        raise ValueError("unexpected row layout")
    batch.validate(ActorConfig())
    return batch, probabilities


@dataclass
class _Lane:
    episode: dict
    connection: int
    owner: int
    number: int
    snapshot: int = 1
    token: int | None = None
    receipt: int = 0
    steps: int = 0
    previous: Segment | None = None


def _lane(name: bytes, episode: dict) -> _Lane:
    # Gateway::make_episode_id and shm_arena.cpp use this exact offset basis.
    match = re.search(rb"-c([0-9a-f]{8})-ep([0-9a-f]{16})\Z", name)
    if not match or int(match[2], 16) == 0:
        raise ValueError("invalid native episode id")
    connection = int(match[1], 16)
    owner = 1469598103934665603
    for byte in name:
        owner = ((owner ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return _Lane(episode, connection, owner, int(match[2], 16))


def _host_index(hosts):
    if hosts is None:
        return None
    by_token = {}
    for i, (birth, end) in enumerate(hosts):
        number = _number(birth, "episode", 1)
        _expect(birth, type="direct_episode", episode_id=number)
        _number(birth, "snapshot", 1)
        if number == 1:
            _expect(birth, snapshot=1, problem=False, save_start=False)
        elif not i or number != hosts[i - 1][0]["episode"] + 1:
            raise ValueError("out of order host episodes")
        token = _number(birth, "control_token")
        if token in by_token:
            raise ValueError("ambiguous host control token")
        _expect(end, type="direct_exit", episode=number, episode_id=number, status="terminal",
                terminal=True, arm="control", ascension=0, problem=birth["problem"],
                save_start=birth["save_start"])
        by_token[token] = (i, birth, end)
    return by_token


def _bind(lane, control, hosts, previous):
    # Epoch identifies the connection, token identifies this game. Flattened
    # host order can differ from connection and page publication order.
    if lane.number != (1 if previous is None else previous.number + 1):
        raise ValueError("out of order native episodes")
    if hosts is None:
        if previous is not None:
            raise ValueError("multiple episodes per connection require host logs")
        return
    if control not in hosts:
        raise ValueError("no matching host control token")
    index, birth, result = hosts[control]
    if previous is not None:
        if previous.steps != previous.episode["steps"] or index != hosts[previous.token][0] + 1:
            raise ValueError("host connection changed before next episode")
        lane.receipt = previous.receipt
    episode = lane.episode
    lane.snapshot = birth["snapshot"]
    _expect(birth, episode=lane.number, save_start=episode["save_start"], problem=episode["problem"])
    n = episode["steps"]
    _expect(result, steps=n, snapshot=lane.snapshot + n, outcome_class=episode["outcome_class"],
            victory=episode["won"])
    _settle(result, n)
    if episode["save_start"] and _number(birth, "loaded_floor") > result["floor"]:
        raise ValueError("save loaded beyond the final floor")
    for field, key in (("reward", "reward"), ("hp_target", "hp")):
        value = result[field]
        if type(value) not in (float, int) or not math.isclose(value, episode[key], rel_tol=1e-6):
            raise ValueError(f"host exit disagrees with native {key}")


def read_pages(path: Path, *, version: int, vocab: str, retention: float,
               episodes: list[dict], hosts: list[tuple[dict, dict]] | None = None,
               expected_sha256: str | None = None) -> tuple[list[Page], str]:
    """Return pages and the SHA256 of the frozen rollout.shm, including unused bytes.

    Supply (direct_episode, direct_exit) pairs grouped by host, then game.
    Validate seed and save origin against the sampling request before entry.
    The arena carries the token and save flags, not the save identifier.
    Page.index addresses this list. Without hosts only one fresh game per
    connection is supported and indices are connection numbers minus one.
    The caller verifies closure, raw checkpoint, temperature one and retention
    against service evidence. Those settings are not encoded in the arena.
    """
    if (type(version) is not int or version < 0 or type(retention) not in (float, int)
            or not 0 < retention <= 1 or not episodes):
        raise ValueError("expected a fixed behavior version, retention and completed episodes")
    lanes = {}
    for episode in episodes:
        outcome = _number(episode, "outcome_class")
        _expect(episode, arm="control", ascension=0,
                policy_version=version, termination_reason="terminal", won=outcome == 49)
        if (outcome > 50 or _number(episode, "steps", 1) >= BUDGET
                or type(episode["reward"]) not in (int, float) or not 0 <= episode["reward"] <= 1
                or type(episode["hp"]) not in (int, float) or not math.isfinite(episode["hp"])):
            raise ValueError("invalid native episode result")
        if not isinstance(episode["episode_id"], str):
            raise ValueError("expected a native episode id")
        name = episode["episode_id"].encode()
        lane = _lane(name, episode)
        if hosts is None or lane.number == 1 or episode["save_start"] is not True:
            _expect(episode, problem=False, save_start=False)
        elif type(episode["problem"]) is not bool:
            raise ValueError("invalid native problem flag")
        lanes[name] = lane
    connections = {lane.connection for lane in lanes.values()}
    if (len(lanes) != len(episodes) or len({lane.owner for lane in lanes.values()}) != len(lanes)
            or connections != set(range(1, len(connections) + 1))
            or (hosts is not None and len(hosts) != len(lanes))):
        raise ValueError("missing or duplicate native connections")
    host_index = _host_index(hosts)
    # Producers have closed the file. mmap slices are owned bytes, so no
    # decoded tensors borrow the mapping after it closes.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        checksum = hashlib.sha256(blob).hexdigest()
        if expected_sha256 is not None and checksum != expected_sha256:
            raise ValueError("native recording differs from the checkpoint")
        try:
            pages = _pages(blob, lanes, version, None, vocab, checksum, retention, host_index)
        except struct.error as error:
            raise ValueError("truncated native capture") from error
        return pages, checksum


def _read(blob: bytes, episode: dict, version: int, chunks: int, vocab: str,
          rollout: str) -> tuple[list[Row], list[Segment]]:
    # Archived trial.json has a host outcome but no gateway episode id.
    name = bytes(blob[320+896+800:320+896+896]).split(b"\0", 1)[0]
    pages = _pages(blob, {name: _lane(name, episode)}, version, chunks, vocab, rollout, None, None)
    return [r for page in pages for r in page.rows], [page.segment for page in pages]


def _pages(blob, lanes, version, chunks, vocab, rollout, retention, hosts):
    (magic, abi, header, protocol, encoder, token, _, _, size, ring, capacity,
     arena, arena_size) = struct.unpack_from("<QII10Q", blob)
    count, used, published = struct.unpack_from("<3Q", blob, 144)
    if ((magic, abi, header, protocol, encoder, token) !=
            (0x303252364C525053, 4, 320, schema.SCHEMA_HASH_U64, schema.ENCODER_SHA_U64,
             int.from_bytes(bytes.fromhex(vocab)[:8], "little"))
            or size != len(blob) or ring != header or arena != ring + capacity * 896
            or arena + arena_size != size or (chunks is not None and count != chunks)
            or not 0 < count < capacity or capacity & (capacity - 1)
            or used > arena_size or published != version):
        raise ValueError("unsupported or inconsistent native arena")
    cursor = 0
    pages = []
    receipts = set()
    latest = {}
    expected_rows = sum(lane.episode["steps"] for lane in lanes.values())
    for seq in range(1, count + 1):
        at = ring + seq * 896
        chunk, owner, policy, start, _, successor, length, flags, crc = struct.unpack_from(
            "<6Q3I", blob, at)
        episode_id = bytes(blob[at+800:at+896]).split(b"\0", 1)[0]
        maximum, = struct.unpack_from("<Q", blob, at + 792)
        lane = lanes.get(episode_id)
        if lane is None:
            raise ValueError(f"unexpected episode in training segment {seq}")
        episode = lane.episode
        final = start + length == episode["steps"]
        if (chunk != seq or owner != lane.owner or start + length > episode["steps"]
                or policy != version or maximum != version or start != lane.steps
                or not 1 <= length <= 32 or flags & ~8 != (1 if final else 6)
                or crc != zlib.crc32(blob[at:at+56] + bytes(4) + blob[at+60:at+800])):
            raise ValueError(f"invalid training segment {seq}")
        markers = (4 if episode["save_start"] else 0) | (2 if episode["problem"] else 0)
        rows, health, distributions = [], [], []
        for index in range(length):
            step = start + index
            offset, = struct.unpack_from("<Q", blob, at + 64 + index * 8)
            generation, = struct.unpack_from("<I", blob, at + 320 + index * 4)
            total, = struct.unpack_from("<I", blob, at + 448 + index * 4)
            pos = arena + cursor
            (epoch, receipt, identity, snapshot, following, control, policy, turn, action, gen, n,
             checksum, next_flags, e, a, choices, outcome, arm, ascension, status, bits,
             floor, bosses, logp, value, reward, hp, weight, _, clock) = struct.unpack_from(
                "<7Q6I4H4B2i5fIf", blob, pos)
            if lane.token is None:
                _bind(lane, control, hosts, latest.get(lane.connection))
                latest[lane.connection] = lane
                lane.token = control
            payload = blob[pos+192:pos+192+n]
            end = final and index == length - 1
            boundary = index == length - 1 and not final
            expected = 1 | 128 | (2 if end else 0) | (32 if boundary else 0)
            expected |= markers << 2  # CommitAck bits 1/2 map to row bits 3/4.
            if (offset != cursor or total != (192 + n + 63) & ~63 or cursor + total > used
                    or gen != generation or gen != len(receipts) + 1 or zlib.crc32(payload) != checksum
                    or epoch != lane.connection or control != lane.token
                    or identity != owner or policy != version or turn != step
                    or not lane.receipt < receipt <= expected_rows or receipt in receipts
                    or snapshot != lane.snapshot + step or following != snapshot + 1
                    or arm != 0 or ascension != 0 or status != 1 or bits & ~4 != expected
                    or next_flags != (markers | int(not end)) or clock != step / BUDGET or weight != 1
                    or not math.isfinite(logp) or logp > 0 or not 0 <= value <= 1
                    or outcome != (episode["outcome_class"] if end else 0)
                    or not math.isfinite(hp) or (end and not math.isclose(hp, episode["hp"], rel_tol=1e-6))
                    or not math.isclose(reward, episode["reward"] if end else 0, abs_tol=1e-7)):
                raise ValueError(f"invalid committed training row {step}")
            receipts.add(receipt)
            lane.receipt = receipt
            inputs, probabilities = _inputs(payload, e, a, clock)
            inputs.floor = torch.tensor([floor])
            inputs.bosses_cleared = torch.tensor([bosses])
            inputs.ascension = torch.tensor([ascension])
            if index == 0 and lane.previous is not None:
                if (lane.previous.successor_value != value
                        or not np.array_equal(lane.previous.successor, probabilities)):
                    raise ValueError(f"boundary disagrees with committed successor {step}")
            distributions.append(probabilities)
            health.append(hp)
            if choices != a or not inputs.action_valid.all() or action >= choices:
                raise ValueError(f"inconsistent training catalog {step}")
            rows.append(Row(inputs, action, logp, value, reward, bool(bits & 4)))
            cursor += total
        if successor != (0 if final else following):
            raise ValueError(f"invalid training segment {seq} successor")
        boundary = np.frombuffer(blob, "<f4", 53, at + 576).copy()
        bootstrap, = struct.unpack_from("<f", blob, at + 788)
        lane.previous = Segment(
            (rollout, owner), start, [r.value for r in rows], np.stack(distributions),
            [r.reward for r in rows], [r.combat for r in rows], health,
            [r.inputs.action_valid.shape[1] for r in rows],
            outcome_class=outcome if final else None, successor=None if final else boundary,
            successor_value=None if final else bootstrap)
        lane.steps += length
        position = lane.connection - 1 if hosts is None else hosts[lane.token][0]
        pages.append(Page(position, version, retention, rows, lane.previous))
    if (len(receipts) != expected_rows or cursor != used
            or (hosts is not None and set(hosts) != {lane.token for lane in lanes.values()})):
        raise ValueError("incomplete training episode")
    return pages


def capture(root: Path, version: int, vocab: str) -> tuple[dict, list[Row]]:
    trial, rows, _ = read_capture(root, version, vocab)
    return trial["episode"], rows


def read_capture(root: Path, version: int, vocab: str) -> tuple[dict, list[Row], list[Segment]]:
    trial = json.loads((root / "trial.json").read_bytes())
    service = json.loads((root / "service.json").read_bytes())
    episode = trial["episode"]
    worker = trial["worker"]
    runtime = service["runtime"]
    initial = service["initial_checkpoint"]
    data = (root / "batch/rollout.shm").read_bytes()
    n = episode["steps"]
    if (trial["schema"] != "stpd/rl6-cpu-trial-1" or episode["arm"] != "control"
            or episode["problem"] is not False or episode["save_start"] is not False
            or worker["ascension"] != 0 or episode["ascension"] != 0
            or worker["arm"] != "control" or worker["step_budget"] is not True
            or not 0 < n < BUDGET or worker["max_steps"] != BUDGET
            or trial["native"]["budget"] != BUDGET or not 0 <= episode["reward"] <= 1
            or runtime["owner_simulated_batches"] != 0 or runtime["greedy_commits_acked"] != 0
            or runtime["commit_acks_rejected"] != 0 or runtime["episode_gaps"] != 0
            or runtime["unanchored_tail_rows_dropped"] != 0
            or service["action_retention_1000"] != trial["start"]["model"]["action_retention_1000"]
            or runtime["closed"] is not True or runtime["chunks_published"] != trial["native"]["chunks"]
            or not n == trial["collected_rows"] == runtime["commits_acked"]
            == runtime["chunk_rows_published"] == service["trained_commits_acked"]
            or initial != trial["inference"] or trial["start"]["model"]["policy_version"] != version
            or trial["start"]["model"]["vocab_digest"] != vocab
            or initial["use_ema"] is not False or initial["policy_version"] != version
            or not initial["checkpoint_sha256"] == trial["start"]["checkpoint_sha256"]
            == digest(root / "start/checkpoint.safetensors")
            or digest(root / "start/vocab.json") != trial["start"]["vocab_sha256"]
            or hashlib.sha256(data).hexdigest() != trial["selected"]["rollout.shm"]):
        raise ValueError("inconsistent native training receipts")
    try:
        rows, segments = _read(data, episode, version, runtime["chunks_published"], vocab,
                               trial["selected"]["rollout.shm"])
        return trial, rows, segments
    except struct.error as error:
        raise ValueError("truncated native episode") from error
