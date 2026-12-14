"""R19 pass 2 serving regressions: slotted ``_LiveDraft``, fast binary sidecar,
queue draining, GC pause telemetry/tuning, and ``rl6-r19.toml`` knobs.

CPU-only.  The bit-for-bit sidecar test proves the slotted live draft encoder is
byte-identical to the dict path; the live DHR1 test drives the real asyncio
protocol server + ``Rl6InferenceRuntime(sidecar_format='bin')`` through Decide,
CommitAck, chunk flush and learner-side decoding; the launch tests pin the R19
profile's 256-row cap and backlog aggregation flags while historical profiles
stay unchanged.
"""
from __future__ import annotations

import asyncio
import gc
import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from stpd.p1 import rl6_inference
from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_inference import (
    DEFAULT_SERVING_GC_THRESHOLDS,
    PROBLEM_SAVE_FLAG,
    SAVE_START_FLAG,
    Rl6InferenceRuntime,
    _PendingRow,
    serving_gc_tuning,
)
from stpd.p1.rl6_sidecar import (
    _FLAG_COMBAT,
    _FLAG_HAS_BOOTSTRAP_VALUE,
    _FLAG_HAS_BOUNDARY_PROBS,
    _FLAG_HAS_SNAPSHOT_PAIR,
    _FLAG_PROBLEM,
    _FLAG_TERMINAL,
    RL6_SIDECAR_SCHEMA,
    _LiveDraft,
    decode_binary_sidecar,
    encode_binary_sidecar,
)
from stpd.p1.v3.batch import open_page
from stpd.p1.v3.transport import (
    AsyncDhr1TcpClient,
    CommitAckPayload,
    Dhr1TcpServer,
    DirectReceiptStatus,
    _Dhr1ProtocolServer,
)
from stpd.rl.rl6_runner import Rl6ShardDataset, build_fixture_page

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"


# -- helpers ---------------------------------------------------------------


def _probs(seed: int, *, dtype: Any = np.float32) -> np.ndarray:
    values = np.linspace(1.0 + seed * 0.25, 2.0 + seed * 0.25, 53,
                         dtype=np.float32)
    return (values / values.sum()).astype(dtype)


def _meta() -> dict[str, Any]:
    return {
        "schema": RL6_SIDECAR_SCHEMA,
        "page_id": "live-page-1",
        "page_file": "live-page-1.p1v3page",
        "page_sha256": "11" * 32,
        "vocab_digest": "22" * 32,
        "schema_hash_u64": 0x1234,
        "encoder_sha_u64": 0x5678,
        "policy_version": 5,
        "committed": True,
    }


def _draft_pair(**values: Any) -> tuple[_LiveDraft, dict[str, Any]]:
    live = _LiveDraft(**values)
    mapping = {
        "trajectory_id": live.trajectory_id,
        "episode_id": live.trajectory_id,
        "step": live.step,
        "step_index": live.step,
        "action": live.action,
        "old_logp": live.old_logp,
        "behavior_logp": live.old_logp,
        "outcome_probs": live.outcome_probs,
        "value": live.value,
        "combat": live.combat,
        "ascension": live.ascension,
        "policy_version": live.policy_version,
        "snapshot_id": live.snapshot_id,
        "action_index": live.action_index,
        "row_index": live.row_index,
        "catalog_len": live.catalog_len,
        "arm": live.arm,
        "committed": live.committed,
        "commit_status": live.commit_status,
        "next_snapshot_id": live.next_snapshot_id,
        "next_flags": live.next_flags,
        "terminal": live.terminal,
        "reward": live.reward,
        "outcome_class": live.outcome_class,
        "hp_target": live.hp_target,
        "hp": live.hp_target,
        "weight": live.weight,
        "problem": live.problem,
        "save_start": live.save_start,
        "natural_problem": live.natural_problem,
        "boundary_probs": live.boundary_probs,
        "bootstrap_value": live.bootstrap_value,
        "bootstrap_successor_snapshot_id":
            live.bootstrap_successor_snapshot_id,
        "receipt_id": live.receipt_id,
        "connection_id": live.connection_id,
    }
    return live, mapping


def _runtime(vocabulary: object, **options: Any) -> Rl6InferenceRuntime:
    values: dict[str, Any] = {
        "device": "cpu",
        "vocabulary": vocabulary,
        "require_commit_ack": True,
        "start": False,
        "max_batch_rows": 256,
        "max_wait_ms": 1.0,
    }
    values.update(options)
    return Rl6InferenceRuntime("MFast-192", **values)  # type: ignore[arg-type]


def _load_fastchain() -> tuple[Any, Any]:
    names = ("run_profile", "rl6_launch")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(FASTCHAIN))
    try:
        run_profile = importlib.import_module("run_profile")
        rl6_launch = importlib.import_module("rl6_launch")
    finally:
        sys.path.remove(str(FASTCHAIN))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return run_profile, rl6_launch


# -- 1. bit-for-bit sidecar parity ----------------------------------------


def test_live_draft_binary_sidecar_is_bit_identical_to_dict_rows() -> None:
    p0 = _probs(0)
    p1 = _probs(1)
    p2 = _probs(2).astype(np.float64)
    p3 = _probs(3).tolist()
    boundary = p0[::-1].copy()
    live_rows: list[_LiveDraft] = []
    dict_rows: list[dict[str, Any]] = []

    specs = [
        {
            "trajectory_id": "c1-ep1", "step": 0, "action": 4,
            "old_logp": -1.25, "outcome_probs": p0, "value": 1.5,
            "combat": True, "ascension": 10, "policy_version": 5,
            "snapshot_id": 30, "action_index": 4, "row_index": 0,
            "catalog_len": 12, "arm": "control", "committed": True,
            "commit_status": 1, "next_snapshot_id": 31, "next_flags": 0,
            "terminal": False, "reward": 0.25, "outcome_class": 3,
            "hp_target": 45.0, "weight": 1.5, "problem": False,
            "save_start": False, "natural_problem": None,
            "boundary_probs": boundary, "bootstrap_value": 2.25,
            "bootstrap_successor_snapshot_id": 31, "receipt_id": 100,
            "connection_id": 1,
        },
        {
            "trajectory_id": "c1-ep1", "step": 1, "action": 2,
            "old_logp": -2.5, "outcome_probs": p1, "value": 0.75,
            "combat": False, "ascension": 10, "policy_version": 5,
            "snapshot_id": 31, "action_index": 2, "row_index": 1,
            "catalog_len": 7, "arm": "greedy", "committed": True,
            "commit_status": 1, "next_snapshot_id": 32, "next_flags": 3,
            "terminal": True, "reward": 1.75, "outcome_class": 49,
            "hp_target": 12.0, "weight": 1.0, "problem": True,
            "save_start": True, "natural_problem": "noncombat",
            "boundary_probs": None, "bootstrap_value": None,
            "bootstrap_successor_snapshot_id": None, "receipt_id": 101,
            "connection_id": 1,
        },
        {
            "trajectory_id": "c2-ep9", "step": 0, "action": 0,
            "old_logp": 0.5, "outcome_probs": p2, "value": -0.25,
            "combat": True, "ascension": 4, "policy_version": 5,
            "snapshot_id": 40, "action_index": 0, "row_index": 2,
            "catalog_len": 3, "arm": "control", "committed": True,
            "commit_status": 1, "next_snapshot_id": 41, "next_flags": 0,
            "terminal": False, "reward": 0.0, "outcome_class": 1,
            "hp_target": 30.0, "weight": 2.0, "problem": True,
            "save_start": False, "natural_problem": "noncombat",
            "boundary_probs": p2.tolist(), "bootstrap_value": 0.5,
            "bootstrap_successor_snapshot_id": None, "receipt_id": 102,
            "connection_id": 2,
        },
        {
            "trajectory_id": "c2-ep9", "step": 1, "action": 6,
            "old_logp": -3.0, "outcome_probs": p3, "value": 3.0,
            "combat": True, "ascension": 4, "policy_version": 5,
            "snapshot_id": 41, "action_index": 6, "row_index": 3,
            "catalog_len": 9, "arm": "control", "committed": True,
            "commit_status": 1, "next_snapshot_id": 42, "next_flags": 0,
            "terminal": True, "reward": -0.5, "outcome_class": 8,
            "hp_target": 0.0, "weight": 1.0, "problem": False,
            "save_start": True, "natural_problem": None,
            "boundary_probs": None, "bootstrap_value": None,
            "bootstrap_successor_snapshot_id": None, "receipt_id": 103,
            "connection_id": 2,
        },
    ]
    for spec in specs:
        live, mapping = _draft_pair(**spec)
        live_rows.append(live)
        dict_rows.append(mapping)

    meta = _meta()
    expected = encode_binary_sidecar(meta, dict_rows)
    assert encode_binary_sidecar(meta, live_rows) == expected
    # A mixed page (live first, dict later) also encodes identically.
    mixed = [live_rows[0], dict_rows[1], live_rows[2], dict_rows[3]]
    assert encode_binary_sidecar(meta, mixed) == expected
    # Encoding is read-only for the live draft's probability slice.
    before = live_rows[0].outcome_probs.copy()
    encode_binary_sidecar(meta, live_rows)
    assert np.array_equal(live_rows[0].outcome_probs, before)
    # Header/columns decode cleanly and match the dict page.
    header, columns = decode_binary_sidecar(expected)
    assert header["row_count"] == 4
    assert header["trajectories"] == ["c1-ep1", "c2-ep9"]
    assert header["natural_problems"] == ["noncombat"]
    assert columns["outcome_probs"].shape == (4, 53)
    assert columns["boundary_probs"].shape == (2, 53)

    bad_live = replace(live_rows[0], next_snapshot_id=32)
    bad_dict = dict(dict_rows[0], next_snapshot_id=32)
    for bad in (bad_live, bad_dict):
        with pytest.raises(ValueError, match="rl6_invalid_bootstrap_snapshot_witness"):
            encode_binary_sidecar(meta, [bad])


# -- 2. policy-version boundary anchoring ---------------------------------


def test_successor_annotation_and_policy_boundary_match_dict_rows(
        tmp_path: Path) -> None:
    page, vocabulary = build_fixture_page(4, page_id="rl6-boundary")
    try:
        frame = bytes(page.row(0))
        runtime = _runtime(
            vocabulary, shard_dir=tmp_path / "shards", sidecar_format="bin",
            episode_chunk_steps=2, page_pack_rows=1, seed=11)
        try:
            # Direct annotation parity on a live draft vs its dict equivalent.
            p_prev = _probs(4)
            p_anchor = _probs(5)
            prev_values = dict(
                trajectory_id="traj", step=4, action=1, old_logp=-1.0,
                outcome_probs=p_prev, value=0.5, combat=True, ascension=10,
                policy_version=0, snapshot_id=10, action_index=1, row_index=0,
                catalog_len=5, arm="control", committed=True, commit_status=1,
                next_snapshot_id=11, terminal=False, reward=0.0,
                outcome_class=1, hp_target=10.0, problem=False,
            )
            anchor_values = dict(
                trajectory_id="traj", step=5, action=2, old_logp=-2.0,
                outcome_probs=p_anchor, value=2.5, combat=True, ascension=10,
                policy_version=0, snapshot_id=11, action_index=2, row_index=1,
                catalog_len=5, arm="control", committed=True, commit_status=1,
                next_snapshot_id=12, terminal=False, reward=0.0,
                outcome_class=1, hp_target=10.0, problem=False,
            )
            live_prev, dict_prev = _draft_pair(**prev_values)
            live_anchor, dict_anchor = _draft_pair(**anchor_values)
            live_chunk = [(b"prev", live_prev)]
            dict_chunk = [(b"prev", dict_prev)]
            runtime._annotate_successor_locked(
                live_chunk, (b"anchor", live_anchor))
            runtime._annotate_successor_locked(
                dict_chunk, (b"anchor", dict_anchor))
            live_annotated = live_chunk[-1][1]
            dict_annotated = dict_chunk[-1][1]
            assert isinstance(live_annotated, _LiveDraft)
            assert live_annotated.boundary_probs.tobytes() == (
                dict_annotated["boundary_probs"].tobytes())
            assert live_annotated.bootstrap_value == (
                dict_annotated["bootstrap_value"]) == 2.5
            assert live_annotated.bootstrap_successor_snapshot_id == (
                dict_annotated["bootstrap_successor_snapshot_id"]) == 11
            assert live_prev.boundary_probs is None
            assert encode_binary_sidecar(_meta(), [live_annotated]) == (
                encode_binary_sidecar(_meta(), [dict_annotated]))
            # Non-contiguous step or mismatched snapshot: no witness on either.
            skipped = dict(anchor_values, step=7, snapshot_id=11)
            skipped_live = _draft_pair(**dict(skipped, trajectory_id="traj"))[0]
            skipped_dict = _draft_pair(**skipped)[1]
            for chunk, anchor in (
                    ([(b"prev", _draft_pair(**prev_values)[0])], skipped_live),
                    ([(b"prev", _draft_pair(**prev_values)[1])], skipped_dict)):
                runtime._annotate_successor_locked(chunk, (b"anchor", anchor))
                annotated = chunk[-1][1]
                witness = (
                    annotated.bootstrap_successor_snapshot_id
                    if isinstance(annotated, _LiveDraft)
                    else annotated.get("bootstrap_successor_snapshot_id"))
                assert witness is None

            # Runtime-level policy-version boundary with _LiveDraft rows:
            # v0 step 0 is anchored/emitted when v1 step 1 arrives, and the v1
            # continuation segment carries steps 1..2 under a fresh trajectory.
            decisions: dict[int, int] = {}
            for step, version, terminal in ((0, 0, False), (1, 1, False),
                                            (2, 1, True)):
                runtime.policy_version = version
                row = _PendingRow(
                    frame=frame, snapshot_id=100 + step, control_token=7,
                    episode_id="episode-live", step_index=step,
                    terminal=False, reward=0.0, outcome_class=None,
                    future=None, responder=object(), lightweight=True,
                    connection_id=1)
                decoded = runtime._decode_batch([row])
                assert decoded is not None
                prepared = runtime._forward_compute(decoded[0], decoded[1])
                assert prepared is not None
                runtime._finalize_batch(*prepared)
                draft = decoded[0][0].draft
                assert isinstance(draft, _LiveDraft)
                decisions[step] = prepared[4][0]
                runtime.acknowledge_commit(
                    CommitAckPayload(
                        receipt_id=decisions[step],
                        commit_status=DirectReceiptStatus.Delivered,
                        terminal=terminal, outcome_class=7 if terminal else 3,
                        ascension=10, combat=True, reward=1.0 if terminal else 0.0,
                        hp_target=40.0 - step, episode_id=1, step_index=step,
                        next_flags=PROBLEM_SAVE_FLAG if step == 2 else 0),
                    next_snapshot_id=101 + step, control_token=7,
                    connection_id=1)
        finally:
            runtime.close()

        pages = sorted((tmp_path / "shards").glob("*.p1v3page"))
        sidecars = sorted((tmp_path / "shards").glob("*.p1v3page.rollout.bin"))
        assert pages and len(pages) == len(sidecars)
        by_version: dict[int, list[dict[str, Any]]] = {}
        for sidecar_path in sidecars:
            header, columns = decode_binary_sidecar(sidecar_path.read_bytes())
            assert header["committed"] is True
            for index in range(int(header["row_count"])):
                by_version.setdefault(int(header["policy_version"]), []).append({
                    "trajectory": header["trajectories"][
                        int(columns["traj_idx"][index])],
                    "step": int(columns["step"][index]),
                    "flags": int(columns["flags"][index]),
                    "bootstrap_value": float(columns["bootstrap_value"][index]),
                })
        assert sorted(row["step"] for row in by_version[0]) == [0]
        assert sorted(row["step"] for row in by_version[1]) == [1, 2]
        v0_row = by_version[0][0]
        assert v0_row["trajectory"] == "c00000001-ep0000000000000001"
        assert v0_row["flags"] & _FLAG_HAS_BOUNDARY_PROBS
        assert v0_row["flags"] & _FLAG_HAS_BOOTSTRAP_VALUE
        assert v0_row["flags"] & _FLAG_HAS_SNAPSHOT_PAIR
        v1_rows = sorted(by_version[1], key=lambda row: row["step"])
        assert v1_rows[0]["trajectory"] != v0_row["trajectory"]
        assert v1_rows[1]["flags"] & _FLAG_TERMINAL
    finally:
        page.close()


# -- 3. live DHR1 protocol end-to-end -------------------------------------


def test_live_dhr1_binary_sidecar_live_draft_end_to_end(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page, vocabulary = build_fixture_page(4, page_id="rl6-live-draft")
    frame = bytes(page.row(0))
    shards = tmp_path / "shards"
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary, shard_dir=shards,
        max_batch_rows=4, max_wait_ms=1.0, batch_aggregation="backlog",
        aggregation_target_rows=2, aggregation_max_wait_ms=12.0,
        use_cuda_graph=False, buckets=BucketSpec.tight(),
        sidecar_format="bin", require_commit_ack=True,
        episode_chunk_steps=2, page_pack_rows=8, seed=7)
    encoded_types: list[type] = []
    original_encode = rl6_inference.encode_binary_sidecar

    def spy(meta: Any, rows: Any, **kwargs: Any) -> bytes:
        encoded_types.extend(type(row) for row in rows)
        return original_encode(meta, rows, **kwargs)

    monkeypatch.setattr(rl6_inference, "encode_binary_sidecar", spy)
    actions: dict[int, int] = {}
    try:
        async def scenario() -> None:
            server = Dhr1TcpServer(
                "127.0.0.1", 0, runtime.async_handle_request)
            await server.start()
            try:
                assert isinstance(server._protocol_impl, _Dhr1ProtocolServer)
                assert server.bound_port is not None
                async with AsyncDhr1TcpClient(
                        "127.0.0.1", int(server.bound_port)) as client:
                    control_token = 0x5151
                    for step in range(4):
                        snapshot_id = 100 + step
                        receipt = await asyncio.wait_for(
                            client.exchange(frame, snapshot_id, control_token),
                            timeout=30.0)
                        assert receipt.status is DirectReceiptStatus.Delivered
                        actions[step] = receipt.action_index
                        terminal = step == 3
                        ack = CommitAckPayload(
                            receipt_id=receipt.receipt_id,
                            commit_status=DirectReceiptStatus.Delivered,
                            terminal=terminal,
                            outcome_class=7 if terminal else 3,
                            ascension=10, combat=True,
                            reward=1.5 if terminal else 0.25,
                            hp_target=50.0 - step, episode_id=1,
                            step_index=step,
                            next_flags=(SAVE_START_FLAG if step == 1 else
                                        PROBLEM_SAVE_FLAG if step == 2 else 0))
                        ack_receipt = await asyncio.wait_for(
                            client.send_commit_ack(
                                ack, next_snapshot_id=snapshot_id + 1,
                                control_token=control_token),
                            timeout=30.0)
                        assert ack_receipt.status is DirectReceiptStatus.Delivered
            finally:
                await server.close()

        asyncio.run(scenario())
        report = runtime.close()
        assert report["commits_acked"] == 4
        assert report["trained_commits_acked"] == 4
        assert report["rows"] == 4
        assert report["commit_failures"] == {}
        assert report["rows_refused"] == 0
        assert report["page_write_failures"] == 0
        assert report["flush_error"] is None
        assert encoded_types and all(kind is _LiveDraft for kind in encoded_types)

        pages = sorted(shards.glob("*.p1v3page"))
        sidecars = sorted(shards.glob("*.p1v3page.rollout.bin"))
        assert pages and len(pages) == len(sidecars)
        assert not list(shards.glob("*.rollout.json"))
        decoded_rows: list[dict[str, Any]] = []
        boundary_count = 0
        for page_path, sidecar_path in zip(pages, sidecars, strict=True):
            header, columns = decode_binary_sidecar(sidecar_path.read_bytes())
            assert header["schema"] == RL6_SIDECAR_SCHEMA
            assert header["page_id"] == page_path.name[:-len(".p1v3page")]
            assert header["committed"] is True
            assert header["row_count"] == len(columns["step"])
            boundary_count += int(header["boundary_count"])
            opened = open_page(page_path, vocabulary=vocabulary)
            try:
                assert opened.row_count == header["row_count"]
            finally:
                opened.close()
            for index in range(int(header["row_count"])):
                decoded_rows.append({
                    "step": int(columns["step"][index]),
                    "action": int(columns["action"][index]),
                    "old_logp": float(columns["old_logp"][index]),
                    "flags": int(columns["flags"][index]),
                    "reward": float(columns["reward"][index]),
                    "value": float(columns["value"][index]),
                    "hp_target": float(columns["hp_target"][index]),
                    "outcome_class": int(columns["outcome_class"][index]),
                    "ascension": int(columns["ascension"][index]),
                    "policy_version": int(columns["policy_version"][index]),
                    "trajectory": header["trajectories"][
                        int(columns["traj_idx"][index])],
                    "bootstrap_value": float(
                        columns["bootstrap_value"][index]),
                    "snap_current": int(columns["snap_current"][index]),
                    "snap_successor": int(columns["snap_successor"][index]),
                    "outcome_probs": columns["outcome_probs"][index].copy(),
                })
        assert boundary_count == 1
        decoded_rows.sort(key=lambda row: row["step"])
        assert [row["step"] for row in decoded_rows] == [0, 1, 2, 3]
        for row in decoded_rows:
            step = row["step"]
            assert row["trajectory"] == "c00000001-ep0000000000000001"
            assert row["action"] == actions[step]
            assert math.isfinite(row["old_logp"])
            assert math.isfinite(row["value"])
            assert row["ascension"] == 10
            assert row["policy_version"] == 0
            assert row["flags"] & _FLAG_COMBAT
            assert bool(row["flags"] & _FLAG_TERMINAL) is (step == 3)
            assert bool(row["flags"] & _FLAG_PROBLEM) is (step == 2)
            assert math.isclose(row["reward"], 1.5 if step == 3 else 0.25,
                                rel_tol=1e-5)
            assert math.isclose(row["hp_target"], 50.0 - step, rel_tol=1e-5)
            assert row["outcome_class"] == (7 if step == 3 else 3)
            probs = row["outcome_probs"]
            assert probs.shape == (53,)
            assert bool(np.isfinite(probs).all())
            assert math.isclose(float(probs.sum()), 1.0, abs_tol=1e-4)
            if step == 1:
                assert row["flags"] & _FLAG_HAS_BOUNDARY_PROBS
                assert row["flags"] & _FLAG_HAS_BOOTSTRAP_VALUE
                assert row["flags"] & _FLAG_HAS_SNAPSHOT_PAIR
                assert row["snap_current"] == 101
                assert row["snap_successor"] == 102
                assert math.isfinite(row["bootstrap_value"])

        dataset = Rl6ShardDataset(
            pages, vocabulary=vocabulary, require_committed=True)
        try:
            assert len(dataset) == 4
            rows = sorted(dataset.rows, key=lambda item: item.step)
            assert [row.step for row in rows] == [0, 1, 2, 3]
            for row in rows:
                expected = decoded_rows[row.step]
                assert row.action == expected["action"]
                assert row.outcome_class == expected["outcome_class"]
                assert row.terminal is (row.step == 3)
                assert row.combat is True
                assert row.problem is (row.step == 2)
                assert row.weight == 1.0
                # Combat rows inherit the completed segment's terminal HP.
                assert math.isclose(
                    row.hp_target, decoded_rows[3]["hp_target"], rel_tol=1e-4)
                assert math.isclose(row.old_logp, expected["old_logp"],
                                    rel_tol=1e-5)
            batch = dataset.batch(list(range(len(dataset))))
            assert batch.rows == 4
            assert torch.isfinite(batch.targets.outcome_soft).all()
        finally:
            dataset.close()
    finally:
        runtime.close()
        page.close()


# -- 4. GC telemetry and serving thresholds --------------------------------


def test_gc_pause_telemetry_registers_records_and_unregisters() -> None:
    _page, vocabulary = build_fixture_page(1, page_id="rl6-gc-vocab")
    before_callbacks = list(gc.callbacks)
    before_thresholds = gc.get_threshold()
    runtime = _runtime(vocabulary)
    callback = runtime._gc_callback
    try:
        assert callback in gc.callbacks
        assert len(gc.callbacks) == len(before_callbacks) + 1
        assert gc.get_threshold() == before_thresholds
        baseline = runtime.stats()
        assert baseline["gc_collections"] >= 0
        assert baseline["gc_pause_ms"] >= 0.0
        assert baseline["gc_max_pause_ms"] >= 0.0
        gc.collect()
        [[0] * 100 for _ in range(200)]
        gc.collect()
        stats = runtime.stats()
        assert stats["gc_collections"] >= baseline["gc_collections"] + 2
        assert stats["gc_pause_ms"] > 0.0
        assert stats["gc_max_pause_ms"] > 0.0
        assert stats["gc_max_pause_ms"] <= stats["gc_pause_ms"] + 1e-9
        assert gc.get_threshold() == before_thresholds
    finally:
        runtime.close()
    assert callback not in gc.callbacks
    assert len(gc.callbacks) == len(before_callbacks)
    assert gc.get_threshold() == before_thresholds
    # close() is idempotent and never leaks a second callback.
    runtime.close()
    assert callback not in gc.callbacks
    assert len(gc.callbacks) == len(before_callbacks)


def test_serving_gc_tuning_context_and_entrypoint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    previous = gc.get_threshold()
    with serving_gc_tuning():
        assert gc.get_threshold() == DEFAULT_SERVING_GC_THRESHOLDS
    assert gc.get_threshold() == previous
    with pytest.raises(RuntimeError, match="boom"), serving_gc_tuning():
        raise RuntimeError("boom")
    assert gc.get_threshold() == previous

    from stpd.p1 import inference_service

    args = inference_service.rl6_dhr1_parser().parse_args([
        "--socket", str(tmp_path / "dhr1.sock"),
        "--shard-dir", str(tmp_path / "shards"), "--device", "cpu"])
    observed: dict[str, Any] = {}

    class _FakeRuntime:
        def __init__(self, model: object, **kwargs: object) -> None:
            observed["model"] = model
            observed["thresholds"] = gc.get_threshold()
            observed["batch_aggregation"] = kwargs.get("batch_aggregation")
            observed["aggregation_target_rows"] = kwargs.get(
                "aggregation_target_rows")
            observed["aggregation_max_wait_ms"] = kwargs.get(
                "aggregation_max_wait_ms")
            self.policy_version = int(kwargs.get("policy_version", 0))

        def warmup_graphs(self) -> dict[str, object]:
            return {}

        def close(self) -> dict[str, object]:
            return {}

    def fake_run(coroutine: object) -> dict[str, object]:
        coroutine.close()  # type: ignore[attr-defined]
        return {"fake": True}

    monkeypatch.setattr(
        "stpd.p1.rl6_inference.Rl6InferenceRuntime", _FakeRuntime)
    monkeypatch.setattr(inference_service.asyncio, "run", fake_run)
    try:
        report = inference_service.serve_rl6_dhr1(args)
        assert observed["thresholds"] == DEFAULT_SERVING_GC_THRESHOLDS
        assert observed["batch_aggregation"] == "inline"
        assert observed["aggregation_target_rows"] == 128
        assert observed["aggregation_max_wait_ms"] == 24.0
        assert report["runtime"] == {}
        configured = inference_service.rl6_dhr1_parser().parse_args([
            "--socket", str(tmp_path / "dhr1.sock"),
            "--shard-dir", str(tmp_path / "shards"), "--device", "cpu",
            "--batch-aggregation", "backlog",
            "--aggregation-target-rows", "192",
            "--aggregation-max-wait-ms", "12.0"])
        assert inference_service.serve_rl6_dhr1(configured)["runtime"] == {}
        assert observed["batch_aggregation"] == "backlog"
        assert observed["aggregation_target_rows"] == 192
        assert observed["aggregation_max_wait_ms"] == 12.0
    finally:
        assert gc.get_threshold() == previous


# -- 5. rl6-r19.toml aggregation knobs and historical profile compat -------


def test_rl19_toml_wires_backlog_aggregation_and_keeps_legacy_profiles(
        tmp_path: Path) -> None:
    run_profile, rl6_launch = _load_fastchain()
    site = json.loads(json.dumps(run_profile.load_site(FASTCHAIN / "site.example.toml")))
    site["work_root"] = str(tmp_path / "runs")
    site["src_dir"] = str(ROOT)

    def plan_for(name: str) -> tuple[Any, dict[str, Any], list[str]]:
        profile = run_profile.load_profile(FASTCHAIN / name)
        plan = rl6_launch.build_rl6_launch_plan(
            profile, site, Path(site["work_root"]) / f"run-{name[:-5]}",
            runtag=name[:-5], dry_run=True)
        inference = next(item for item in plan["roles"]
                         if item["role"] == rl6_launch.RL6_ROLE_INFERENCE)
        return profile, plan, inference["commands"][0]

    profile, plan, command = plan_for("rl6-r19.toml")
    values = profile["rl6"]["value"]
    assert values["max_batch_rows"] == 256
    assert values["max_wait_ms"] == 3.0
    assert values["batch_aggregation"] == "backlog"
    assert values["aggregation_target_rows"] == 192
    assert values["aggregation_max_wait_ms"] == 12.0
    assert all(check["ok"] for check in plan["checks"]
               if not check.get("warn"))
    assert command[command.index("--max-batch-rows") + 1] == "256"
    assert command[command.index("--max-wait-ms") + 1] == "3"
    assert command[command.index("--batch-aggregation") + 1] == "backlog"
    assert command[command.index("--aggregation-target-rows") + 1] == "192"
    assert command[command.index("--aggregation-max-wait-ms") + 1] == "12.0"
    assert command.count("--batch-aggregation") == 1
    env = rl6_launch.job_env(plan)
    assert "export FC_RL6_MAX_BATCH_ROWS=256" in env
    assert "export FC_RL6_BATCH_AGGREGATION=backlog" in env
    assert "export FC_RL6_AGGREGATION_TARGET_ROWS=192" in env
    assert "export FC_RL6_AGGREGATION_MAX_WAIT_MS=12.0" in env

    for name, expected_rows in (
            ("rl6-100m.toml", "256"), ("rl6-stage3.toml", "512"),
            ("rl6-r18plus.toml", "512")):
        legacy_profile, legacy_plan, legacy_command = plan_for(name)
        legacy_values = legacy_profile["rl6"]["value"]
        for key in ("batch_aggregation", "aggregation_target_rows",
                    "aggregation_max_wait_ms"):
            assert key not in legacy_values, (name, key)
        assert legacy_command[
            legacy_command.index("--max-batch-rows") + 1] == expected_rows
        for flag in ("--batch-aggregation", "--aggregation-target-rows",
                     "--aggregation-max-wait-ms"):
            assert flag not in legacy_command, (name, flag)
        legacy_env = rl6_launch.job_env(legacy_plan)
        for key in ("FC_RL6_BATCH_AGGREGATION", "FC_RL6_AGGREGATION_TARGET_ROWS",
                    "FC_RL6_AGGREGATION_MAX_WAIT_MS"):
            assert key not in legacy_env, (name, key)

    with pytest.raises(run_profile.ProfileError):
        run_profile.load_profile(
            FASTCHAIN / "rl6-r19.toml", ["rl6.batch_aggregation=invalid"])
    with pytest.raises(rl6_launch.Rl6PlanError):
        rl6_launch.batch_aggregation_flags({"batch_aggregation": "invalid"})
    with pytest.raises(rl6_launch.Rl6PlanError):
        rl6_launch.batch_aggregation_flags({"aggregation_target_rows": 0})
    with pytest.raises(rl6_launch.Rl6PlanError):
        rl6_launch.batch_aggregation_flags({"aggregation_max_wait_ms": -1})


def test_roles_inference_passes_aggregation_env_overrides(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "effective-profile.json").write_text(json.dumps({"knobs": {}}))
    for name, value in {
        "FC_RL6_SOCKET": str(tmp_path / "dhr1.sock"),
        "FC_RL6_SHARD_DIR": str(tmp_path / "shards"),
        "FC_RL6_PUBLISH_DIR": str(tmp_path / "published"),
        "FC_RL6_VOCAB_PATH": str(tmp_path / "vocab.json"),
        "FC_RL6_SERVICE_MODEL": "MFast-192",
        "FC_RL6_CONFIG": json.dumps({
            "batch_aggregation": "inline",
            "aggregation_target_rows": 64,
            "aggregation_max_wait_ms": 24.0,
        }),
        "FC_RL6_BATCH_AGGREGATION": "backlog",
        "FC_RL6_AGGREGATION_TARGET_ROWS": "192",
        "FC_RL6_AGGREGATION_MAX_WAIT_MS": "12.0",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["roles.py", "inference", str(run)])
    spec = importlib.util.spec_from_file_location(
        "roles_pass2_under_test", FASTCHAIN / "roles.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured: list[list[str]] = []

    def capture(argv: list[str], _rc_path: Path) -> int:
        captured.append(list(argv))
        return 0

    monkeypatch.setattr(module, "rl6_forwarded", capture)
    assert module.rl6_inference() == 0
    argv = captured[0]
    assert argv[argv.index("--batch-aggregation") + 1] == "backlog"
    assert argv[argv.index("--aggregation-target-rows") + 1] == "192"
    assert argv[argv.index("--aggregation-max-wait-ms") + 1] == "12.0"
    assert argv.count("--batch-aggregation") == 1
