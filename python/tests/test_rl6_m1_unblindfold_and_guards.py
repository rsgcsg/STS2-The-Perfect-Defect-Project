"""Hard unit & integration tests for RL6 M1:
  1. Un-blindfolding bit-exact parity (Python batch.py == C99 _p1v3_fast.c ==
     C++ p1v3_compact.cpp == MFast-192 forward/backward) across statuses,
     shop/offers, event/options, select/candidates, map DAG BFS, card upgraded/block,
     and run bosses.
  2. RL6_NEXT_FLAG_TRUNCATED (max_steps) lifecycle in C++ gateway & episode_state.
  3. Behavioral stop-guards in tools/friday/fastchain/rl6_watch_guard.py.
  4. 3D Build Manifest & 8-site MVID patcher in python/tools/sts2_build_manifest.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools" / "friday" / "fastchain"))

from stpd.p1.rl6_model import Rl6GpuBatch, Rl6MFast, Rl6ModelConfig
from stpd.p1.v3 import schema, transport as T, wire
from stpd.p1.v3.batch import BucketSpec, wire_rows_to_gpu_batch
from stpd.p1.v3.vocab import Vocabulary
from stpd.rl6_native import _bridge as bridge
import rl6_watch_guard as wg
from tools import sts2_build_manifest as bm

VOCAB_PATH = REPO / "components/direct-host/fixtures/p1v3_vocab_sts2_v01110.json"


@pytest.fixture(scope="module")
def full_vocab() -> Vocabulary:
    return Vocabulary.loads(VOCAB_PATH.read_bytes())


def _build_rich_unblindfolded_frame(vocab: Vocabulary) -> bytes:
    """Build one P1v3 wire frame exercising EVERY un-blindfolded M1 table."""
    texts = [""]

    def add_text(s: str) -> int:
        if not s:
            return 0
        texts.append(s)
        return len(texts) - 1

    # Entities:
    # 0: Player
    # 1: Enemy 1
    # 2: Enemy 2
    # 3: Card (upgraded, block=8, cost=1)
    # 4: ShopOffer (card offer -> linked to entity 3)
    # 5: ShopOffer (relic offer)
    # 6: EventOption (enabled, normal)
    # 7: EventOption (will_kill_player=1, proceed=1)
    # 8..11: MapNodes (diamond DAG: 8 -> 9, 8 -> 10, 9 -> 11, 10 -> 11)
    entities = [
        {"entity_kind": 3},   # 0: Player
        {"entity_kind": 2},   # 1: Enemy
        {"entity_kind": 2},   # 2: Enemy
        {"entity_kind": 1},   # 3: Card
        {"entity_kind": 10},  # 4: Offer (card)
        {"entity_kind": 10},  # 5: Offer (relic)
        {"entity_kind": 8},   # 6: Option 1
        {"entity_kind": 8},   # 7: Option 2
        {"entity_kind": 9},   # 8: MapNode root (monster)
        {"entity_kind": 9},   # 9: MapNode left (elite)
        {"entity_kind": 9},   # 10: MapNode right (rest)
        {"entity_kind": 9},   # 11: MapNode merge (shop)
    ]

    char_id = vocab.def_id("character", "DEFECT")
    card_id = vocab.def_id("card", "DEFEND_DEFECT")
    relic_id = vocab.def_id("relic", "CRACKED_CORE")
    enemy_id = vocab.def_id("enemy", "JAW_WORM") or 1
    focus_id = vocab.def_id("status", "FOCUS_POWER")
    vuln_id = vocab.def_id("status", "VULNERABLE_POWER")
    weak_id = vocab.def_id("status", "WEAK_POWER")
    event_id = vocab.def_id("event", "TRIAL") or 1
    opt_heal = vocab.def_id("option", "REST_HEAL")
    opt_hash = vocab.def_id("option", "OPT_HASH_042")
    act_pick = vocab.def_id("action", "select.pick")
    act_decline = vocab.def_id("action", "reward.decline_group")

    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in schema.TABLE_NAMES}
    tables["entities"] = entities
    tables["scene"] = [{"family": 3, "family_ref": add_text("shop"), "native_kind_ref": 0, "text_ref": 0}]
    tables["run"] = [{
        "act_state": 2, "act": 1, "floor_state": 2, "floor": 7,
        "ascension_state": 2, "ascension": 0,
        "act_def_id": vocab.def_id("character", "OVERGROWTH") or 1, "act_known": 1,
        "name_ref": 0, "text_ref": 0,
    }]
    tables["run_bosses"] = [{
        "def_id": enemy_id, "def_known": 1, "order_index": 1, "name_ref": 0,
    }]
    tables["player"] = [{
        "entity_idx": 0, "public_key": 100, "character_def_id": char_id, "character_known": 1,
        "hp_state": 2, "hp": 60, "max_hp_state": 2, "max_hp": 75,
        "gold_state": 2, "gold": 250, "max_potions_state": 2, "max_potions": 3,
        "name_ref": 0, "text_ref": 0,
    }]
    tables["enemies"] = [
        {
            "entity_idx": 1, "public_key": 101, "def_id": enemy_id, "def_known": 1,
            "hp_state": 2, "hp": 40, "max_hp_state": 2, "max_hp": 44,
            "block_state": 2, "block": 5, "intent_kind": 1, "intent_def_id": 1,
            "intent_known": 1, "incoming_state": 2, "incoming": 12.0,
            "incoming_hits_state": 2, "incoming_hits": 1, "name_ref": 0, "text_ref": 0,
        },
        {
            "entity_idx": 2, "public_key": 102, "def_id": enemy_id, "def_known": 1,
            "hp_state": 2, "hp": 30, "max_hp_state": 2, "max_hp": 44,
            "block_state": 2, "block": 0, "intent_kind": 2, "intent_def_id": 1,
            "intent_known": 1, "incoming_state": 1, "incoming": 0.0,
            "incoming_hits_state": 1, "incoming_hits": 0, "name_ref": 0, "text_ref": 0,
        },
    ]
    # 3 distinct statuses on 3 distinct owners!
    tables["statuses"] = [
        {"owner_entity_idx": 0, "def_id": focus_id, "def_known": 1, "stacks_state": 2, "stacks": 4, "text_ref": 0},
        {"owner_entity_idx": 1, "def_id": vuln_id, "def_known": 1, "stacks_state": 2, "stacks": 2, "text_ref": 0},
        {"owner_entity_idx": 2, "def_id": weak_id, "def_known": 1, "stacks_state": 2, "stacks": 3, "text_ref": 0},
    ]
    tables["cards"] = [{
        "entity_idx": 3, "public_key": 103, "def_id": card_id, "def_known": 1,
        "upgraded": 1, "flags": 1 << 5,
        "cost_state": 2, "cost": 1,
        "damage_state": 1, "damage": 0.0,
        "block_state": 2, "block": 8.0,
        "hits_state": 1, "hits": 0,
        "enchant_def_id": 0, "enchant_known": 0,
        "enchant_amount_state": 0, "enchant_amount": 0,
        "name_ref": 0, "text_ref": 0,
    }]
    tables["shop"] = [{"purge_cost_state": 2, "purge_cost": 75, "available": 1, "text_ref": 0}]
    tables["shop_offers"] = [
        {
            "entity_idx": 4, "card_entity_idx": 3, "kind": 1,
            "def_id": card_id, "def_known": 1,
            "price_state": 2, "price": 65, "stock_state": 2, "stock": 1,
            "purchasable": 1, "text_ref": 0,
        },
        {
            "entity_idx": 5, "card_entity_idx": wire.NONE_ENTITY, "kind": 2,
            "def_id": relic_id, "def_known": 1,
            "price_state": 2, "price": 150, "stock_state": 2, "stock": 1,
            "purchasable": 1, "text_ref": 0,
        },
    ]
    tables["event"] = [{
        "event_def_id": event_id, "def_known": 1, "phase": 1, "continued": 0,
        "name_ref": 0, "text_ref": 0,
    }]
    tables["event_options"] = [
        {
            "entity_idx": 6, "def_id": opt_heal, "def_known": 1,
            "enabled": 1, "locked": 0, "consequence_def_id": 0, "continue_phase": 0,
            "name_ref": 0, "text_ref": 0,
        },
        {
            "entity_idx": 7, "def_id": opt_hash, "def_known": 1,
            "enabled": 1, "locked": 0, "consequence_def_id": 0, "continue_phase": 3,
            "name_ref": 0, "text_ref": 0,
        },
    ]
    tables["select"] = [{
        "min_state": 2, "min": 1, "max_state": 2, "max": 2,
        "selected_count": 1, "can_confirm": 1, "can_skip": 0, "mode": 2, "text_ref": 0,
    }]
    tables["select_candidates"] = [{
        "entity_idx": 3, "selected": 1, "available": 1, "order_index": 0,
    }]
    tables["map"] = [{
        "current_entity_idx": 8, "boots_state": 2, "boots": 0,
        "act_state": 2, "act": 1, "text_ref": 0,
    }]
    tables["map_nodes"] = [
        {"entity_idx": 8, "public_key": 8, "kind": 1, "x_state": 2, "x": 2, "y_state": 2, "y": 0, "floor_state": 2, "floor": 0, "visited": 1, "available": 0, "text_ref": 0},
        {"entity_idx": 9, "public_key": 9, "kind": 2, "x_state": 2, "x": 1, "y_state": 2, "y": 1, "floor_state": 2, "floor": 1, "visited": 0, "available": 1, "text_ref": 0},
        {"entity_idx": 10, "public_key": 10, "kind": 4, "x_state": 2, "x": 3, "y_state": 2, "y": 1, "floor_state": 2, "floor": 1, "visited": 0, "available": 1, "text_ref": 0},
        {"entity_idx": 11, "public_key": 11, "kind": 5, "x_state": 2, "x": 2, "y_state": 2, "y": 2, "floor_state": 2, "floor": 2, "visited": 0, "available": 0, "text_ref": 0},
    ]
    tables["map_edges"] = [
        {"from_entity_idx": 8, "to_entity_idx": 9, "kind": 1},
        {"from_entity_idx": 8, "to_entity_idx": 10, "kind": 1},
        {"from_entity_idx": 9, "to_entity_idx": 11, "kind": 1},
        {"from_entity_idx": 10, "to_entity_idx": 11, "kind": 1},
    ]
    tables["actions"] = [
        {"kind_id": act_pick, "kind_known": 1, "mapped": 1, "label_ref": 0, "kind_ref": 0, "operand_count": 1, "preview_count": 0, "extra_ref": 0},
        {"kind_id": act_decline, "kind_known": 1, "mapped": 1, "label_ref": 0, "kind_ref": 0, "operand_count": 1, "preview_count": 0, "extra_ref": 0},
    ]
    tables["operands"] = [
        {"role": 3, "entity_idx": 3},
        {"role": 5, "entity_idx": 6},
    ]
    tables["views"] = [
        {"role": 7, "entity_idx": 4, "order_index": 0},
        {"role": 7, "entity_idx": 5, "order_index": 1},
        {"role": 9, "entity_idx": 3, "order_index": 0},
    ]
    import dataclasses

    row_fields = {f.name: f.type for f in dataclasses.fields(wire.P1v3Row)}
    ns = vars(schema)
    built: dict[str, Any] = {}
    for spec in schema.TABLES:
        if spec.name == "texts":
            continue
        cls_name = row_fields[spec.name]
        cls = ns[cls_name]
        rows = tables[spec.name]
        cols = {
            col.name: np.asarray([r[col.name] for r in rows], dtype=col.dtype)
            for col in spec.columns
        }
        built[spec.name] = cls(**cols)
    offsets = [0]
    chunks: list[bytes] = []
    for s in texts:
        b = s.encode("utf-8")
        chunks.append(b)
        offsets.append(offsets[-1] + len(b))
    tt = wire.TextTable(offsets=np.asarray(offsets, dtype=np.uint32), blob=b"".join(chunks))
    row = wire.P1v3Row(
        header=wire.Header(vocab_version=vocab.version_token),
        texts=tt,
        **built,
    )
    _, raw = wire.seal(row)
    return raw


def test_unblindfolded_python_c99_cpp_and_model_bit_exact(
    full_vocab: Vocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _build_rich_unblindfolded_frame(full_vocab)
    cfg = Rl6ModelConfig(d_model=192, n_heads=6, n_layers=4)
    spec = BucketSpec(scene=(31, 64), action=(8, 16))

    # 1. Python reference vs C99 fast decoder
    monkeypatch.setenv("RL6_DISABLE_FAST_DECODE", "1")
    py_batch = wire_rows_to_gpu_batch(
        [frame], config=cfg, vocabulary=full_vocab, bucket_spec=spec,
    )
    monkeypatch.delenv("RL6_DISABLE_FAST_DECODE")
    c99_batch = wire_rows_to_gpu_batch(
        [frame], config=cfg, vocabulary=full_vocab, bucket_spec=spec,
    )
    for field in (
        "entity_kind", "entity_def", "entity_zone", "entity_flags",
        "entity_nums", "entity_num_mask", "scene_valid", "entity_pos",
        "pos_mask", "global_nums", "global_mask", "action_kind",
        "action_src_idx", "action_dst_idx", "action_nums",
        "action_num_mask", "action_valid",
    ):
        a = getattr(py_batch, field).numpy()
        b = getattr(c99_batch, field).numpy()
        assert np.array_equal(a, b), f"Python vs C99 mismatch on {field}"

    # 2. C++ p1v3_compact.cpp decode parity (zero unknown_text!)
    compact = bridge.parse_compact_row(
        bridge.decode_one_compact(frame, vocabulary=full_vocab)
    )
    # 12 wire entities + 3 statuses + 1 boss + 1 event = 17 dense entities
    assert compact["meta"].entity_count == 17
    assert compact["meta"].action_count == 2
    assert np.array_equal(compact["entity_kind"], c99_batch.entity_kind[0, :17].numpy())
    assert np.array_equal(compact["entity_def"], c99_batch.entity_def[0, :17].numpy())
    assert np.array_equal(compact["entity_zone"], c99_batch.entity_zone[0, :17].numpy())
    assert np.array_equal(compact["entity_flags"], c99_batch.entity_flags[0, :17].numpy())
    assert np.array_equal(compact["entity_nums"], c99_batch.entity_nums[0, :17].numpy())
    assert np.array_equal(compact["global_nums"], c99_batch.global_nums[0].numpy())

    # 3. Verify semantic feature correctness!
    # Card 3: upgraded bit 8 set, block=8.0 in num[2], select candidate selected bit 4 + avail bit 9
    assert (int(compact["entity_flags"][3]) & (1 << 8)) != 0
    assert (int(compact["entity_flags"][3]) & (1 << 4)) != 0
    assert (int(compact["entity_flags"][3]) & (1 << 9)) != 0
    assert compact["entity_nums"][3, 2] == pytest.approx(8.0)

    # ShopOffer 4 (card): price=65, stock=1, copied upgraded bit 8 & block=8 from Card 3!
    assert compact["entity_nums"][4, 9] == pytest.approx(65.0)
    assert compact["entity_nums"][4, 10] == pytest.approx(1.0)
    assert compact["entity_nums"][4, 2] == pytest.approx(8.0)
    assert (int(compact["entity_flags"][4]) & (1 << 8)) != 0
    # ShopOffer 5 (relic): price=150, distinct def_id from Card offer
    assert compact["entity_nums"][5, 9] == pytest.approx(150.0)
    assert int(compact["entity_def"][5]) == full_vocab.def_id("relic", "CRACKED_CORE")

    # Shop global_nums[14..15] & Select global_nums[16..21]
    assert compact["global_nums"][14] == pytest.approx(75.0)
    assert compact["global_nums"][15] == pytest.approx(1.0)
    assert compact["global_nums"][16] == pytest.approx(1.0)  # min
    assert compact["global_nums"][17] == pytest.approx(2.0)  # max
    assert compact["global_nums"][18] == pytest.approx(1.0)  # selected_count
    assert compact["global_nums"][19] == pytest.approx(2.0)  # mode
    assert compact["global_nums"][20] == pytest.approx(1.0)  # can_confirm

    # EventOption 6 vs 7: distinct closed-vocab defs + will_kill bit 3 on option 7
    assert int(compact["entity_def"][6]) != int(compact["entity_def"][7])
    assert (int(compact["entity_flags"][7]) & (1 << 3)) != 0
    assert (int(compact["entity_flags"][6]) & (1 << 3)) == 0

    # Map diamond DAG BFS on root node 8:
    # Reachable descendants = {9(elite), 10(rest), 11(shop)} -> NO double count of 11!
    assert compact["entity_nums"][8, 31] == pytest.approx(1.0)  # elites reachable
    assert compact["entity_nums"][8, 32] == pytest.approx(1.0)  # rests reachable
    assert compact["entity_nums"][8, 33] == pytest.approx(1.0)  # shops reachable (NOT 2!)

    # Synthetic entities 12, 13, 14 = 3 distinct Statuses with exact owner_slot bindings!
    assert list(compact["entity_kind"][12:15]) == [13, 13, 13]
    assert len(set(int(x) for x in compact["entity_def"][12:15])) == 3
    # Player owner_slot == 0, Enemy 1 == 1, Enemy 2 == 2
    assert ((int(compact["entity_flags"][12]) >> 12) & 0xF) == ((int(compact["entity_flags"][0]) >> 12) & 0xF)
    assert ((int(compact["entity_flags"][13]) >> 12) & 0xF) == ((int(compact["entity_flags"][1]) >> 12) & 0xF)
    assert ((int(compact["entity_flags"][14]) >> 12) & 0xF) == ((int(compact["entity_flags"][2]) >> 12) & 0xF)
    assert list(compact["entity_nums"][12:15, 15]) == [4.0, 2.0, 3.0]

    # Synthetic entity 15 = BOSS (kind=14), entity 16 = EVENT (kind=15)
    assert int(compact["entity_kind"][15]) == 14
    assert int(compact["entity_kind"][16]) == 15

    # 4. Real MFast-192 forward + backward pass (no NaNs!)
    model = Rl6MFast(cfg)
    out = model(c99_batch)
    assert torch.isfinite(out.scores[c99_batch.action_valid]).all()
    assert torch.isfinite(out.hp).all()
    finite_outcomes = out.outcome_logits[torch.isfinite(out.outcome_logits)]
    assert finite_outcomes.numel() > 0
    loss = out.scores[c99_batch.action_valid].sum() + finite_outcomes.sum() + out.hp.sum()
    loss.backward()
    assert torch.isfinite(loss).item()


def test_truncated_commit_ack_logs_max_steps_and_flushes_buffer(
    tmp_path: Path, full_vocab: Vocabulary,
) -> None:
    import contextlib
    import socket
    import threading
    import time

    frame = _build_rich_unblindfolded_frame(full_vocab)
    shm_path = tmp_path / "trunc.shm"
    log_path = tmp_path / "episodes.jsonl"
    bundle = bridge.build_gateway_config(
        shm_name=shm_path,
        episode_log_path=log_path,
        bind_host="127.0.0.1",
        bind_port=0,
        vocabulary=full_vocab,
        greedy_worker_fraction=0.0,
        num_io_shards=1,
        num_decode_workers=1,
        max_batch_rows=16,
        hot_target_rows=1,
        hot_max_wait_ms=2.0,
        cold_max_wait_ms=2.0,
        episode_chunk_steps=32,
        page_prefix="m1t",
    )
    gw = bridge.Gateway(bundle, staging_slots=2, max_rows=16, max_scene=64, max_action=16)
    gw.start()
    stop_ev = threading.Event()

    def scorer() -> None:
        while not stop_ev.is_set():
            ready = gw.poll_batch(10)
            if ready is None:
                continue
            scores = np.zeros((ready.padded_rows, ready.action_len), dtype=np.float32)
            outcome = np.zeros((ready.padded_rows, 53), dtype=np.float32)
            hp = np.ones(ready.padded_rows, dtype=np.float32)
            gw.complete_batch(ready.batch_id, scores, outcome, hp, ready.action_len)

    t = threading.Thread(target=scorer, daemon=True)
    t.start()
    try:
        sock = socket.create_connection(("127.0.0.1", gw.bound_port()), timeout=3.0)
        file = sock.makefile("rb")
        try:
            for step in range(5):
                sock.sendall(T.encode_request(frame, snapshot_id=100 + step, control_token=7))
                dec = T.read_response(file)
                assert dec.status is T.DirectReceiptStatus.Delivered
                is_trunc = (step == 4)
                ack = T.CommitAckPayload(
                    receipt_id=dec.receipt_id,
                    commit_status=T.DirectReceiptStatus.Delivered,
                    terminal=False,
                    outcome_class=9 if is_trunc else 0,
                    ascension=0,
                    combat=True,
                    reward=0.0,
                    hp_target=42.0,
                    episode_id=777,
                    step_index=step,
                    next_flags=(T.COMMIT_ACK_TRUNCATED_FLAG if is_trunc else T.COMMIT_ACK_HAS_SUCCESSOR_FLAG),
                )
                sock.sendall(T.encode_commit_ack_request(ack, 101 + step, control_token=7))
                ack_r = T.read_response(file)
                assert ack_r.status is T.DirectReceiptStatus.Delivered
        finally:
            file.close()
            sock.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not log_path.exists():
            time.sleep(0.02)
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        assert len(records) == 1
        assert records[0]["termination_reason"] == "max_steps"
        assert records[0]["won"] is False
        assert records[0]["steps"] == 5
        stats = gw.stats_dict()
        # Steps 0..3 flushed with bootstrap from step 4; unanchored step 4 dropped cleanly
        assert stats["chunks_published"] == 1
        assert stats["chunk_rows_published"] == 4
        assert stats["unanchored_tail_rows_dropped"] == 1
    finally:
        stop_ev.set()
        t.join(timeout=2.0)
        with contextlib.suppress(Exception):
            gw.drain_and_stop(500)
        with contextlib.suppress(Exception):
            gw.destroy()


def test_watch_guards_catch_long1_failure_modes() -> None:
    # 1. Healthy run -> OK
    ok_steps = [{"kl_gate_triggered": False, "entropy_ratio": 0.52} for _ in range(1000)]
    ok_eps = (
        [{"arm": "control", "t": 1000.0 + i, "steps": 220, "won": False, "termination_reason": "terminal", "save_start": (i % 2 == 0)}
         for i in range(200)]
        + [{"arm": "greedy", "t": 1190.0 + i, "steps": 180, "won": False, "termination_reason": "terminal"}
           for i in range(30)]
    )
    rep = wg.evaluate_training_health(
        ok_steps, ok_eps,
        worker_stats={"commit_acks_ok": 100000, "decides_refused": 10, "session_errors": 0, "oom_kills": 0},
        config=wg.WatchGuardConfig(expect_save_starts=True),
        now_epoch_seconds=1250.0,
    )
    assert rep.verdict == "OK"
    assert rep.triggers == []

    # 2. Entropy collapse (like long1 step 5548-5900) -> STOP
    ent_steps = [{"kl_gate_triggered": False, "entropy_ratio": 0.50}] * 600 + [
        {"kl_gate_triggered": False, "entropy_ratio": 0.15}
    ] * 400
    rep_ent = wg.evaluate_training_health(ent_steps, ok_eps, now_epoch_seconds=1250.0)
    assert rep_ent.verdict == "STOP"
    assert any(t.guard == "entropy_collapse_guard" and t.severity == "STOP" for t in rep_ent.triggers)

    # 3. Control max_steps explosion -> STOP
    loop_eps = [
        {"arm": "control", "t": 1000.0 + i, "steps": 4096 if i < 60 else 200, "won": False,
         "termination_reason": "max_steps" if i < 60 else "terminal"}
        for i in range(200)
    ] + ok_eps[200:]
    rep_loop = wg.evaluate_training_health(ok_steps, loop_eps, now_epoch_seconds=1250.0)
    assert rep_loop.verdict == "STOP"
    assert any(t.guard == "max_steps_rate_guard" and t.severity == "STOP" for t in rep_loop.triggers)

    # 4. Greedy stall blackout -> STOP
    rep_stall = wg.evaluate_training_health(ok_steps, ok_eps, now_epoch_seconds=3000.0)
    assert rep_stall.verdict == "STOP"
    assert any(t.guard == "greedy_stall_guard" and t.severity == "STOP" for t in rep_stall.triggers)

    # 5. Worker OOM spike -> STOP
    rep_oom = wg.evaluate_training_health(
        ok_steps, ok_eps,
        worker_stats={"commit_acks_ok": 100000, "decides_refused": 0, "session_errors": 0, "oom_kills": 250},
        now_epoch_seconds=1250.0,
    )
    assert rep_oom.verdict == "STOP"
    assert any(t.guard == "worker_crash_guard" and t.severity == "STOP" for t in rep_oom.triggers)


def test_3d_build_manifest_and_mvid_patcher(tmp_path: Path) -> None:
    manifest = bm.build_manifest(sts2_dll=None, game_version="v0.111.0", repo_root=REPO)
    mpath = tmp_path / "build-manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    # Fail-closed when --sts2-dll is omitted without explicit local-only flag!
    errs_no_dll = bm.verify_manifest(mpath, repo_root=REPO)
    assert any("sts2_dll is required" in e for e in errs_no_dll)
    assert bm.verify_manifest(mpath, allow_no_dll_local_only=True, repo_root=REPO) == []

    # Mutate ABI version -> must fail closed!
    bad = json.loads(mpath.read_text(encoding="utf-8"))
    bad["adapter"]["native_abi_version"] = 999
    mpath.write_text(json.dumps(bad), encoding="utf-8")
    errs = bm.verify_manifest(mpath, allow_no_dll_local_only=True, repo_root=REPO)
    assert any("native_abi_version" in e for e in errs)

    # Synthetic 8-site MVID patch test
    src_dir = tmp_path / "Sts2Headless"
    src_dir.mkdir()
    for fname, count in bm.AUDITED_MVID_SITES.items():
        (src_dir / fname).write_text(
            "\n".join([f'Guid g{i} = new("{bm.DEFAULT_SOURCE_MVID}");' for i in range(count)]),
            encoding="utf-8",
        )
    new_mvid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    counts = bm.patch_headless_mvid(src_dir, target_mvid=new_mvid)
    assert sum(counts.values()) == 8
    for fname, count in bm.AUDITED_MVID_SITES.items():
        txt = (src_dir / fname).read_text(encoding="utf-8")
        assert txt.count(new_mvid) == count
        assert bm.DEFAULT_SOURCE_MVID not in txt
    # Running again with old source_mvid must fail closed!
    with pytest.raises(RuntimeError, match="MVID pin mismatch"):
        bm.patch_headless_mvid(src_dir, target_mvid=new_mvid)


def test_codex_p0_01_04_05_p1_08_09_12_regressions(tmp_path: Path) -> None:
    """Pin every critical P0/P1 finding from the Codex wide-angle M1 audit."""
    import os
    import rl6_eval
    import run_profile
    from stpd.p1.v3 import _fast_bridge
    from stpd.rl6_native import _bridge as bridge

    # P0-01: rl6-r25.toml binds direct_baseline & rl6_eval passes STS2_HEADLESS_DIRECT_BASELINE
    loaded = run_profile.load_profile(REPO / "tools/friday/fastchain/rl6-r25.toml")
    assert loaded["rl6"]["value"]["direct_baseline"] == "normal-sp-all-unlocked-v1"
    env = rl6_eval._worker_env(
        tmp_path / "s.sock", VOCAB_PATH, ["L1DEV000001"],
        ascension=0, character="Defect", timeout_ms=30000,
        direct_baseline="normal-sp-all-unlocked-v1",
    )
    assert env["STS2_HEADLESS_DIRECT_BASELINE"] == "normal-sp-all-unlocked-v1"

    # P0-04: Codex counterexample — truncated episode with outcome_class=0, won=False
    # MUST NOT enter natural completed/wins/losses in rolling, eval summary, or paired bootstrap!
    trunc_rec = {
        "seed": "L1DEV000004",
        "arm": "control",
        "t": 1000.0,
        "outcome_class": 0,
        "won": False,
        "steps": 4096,
        "termination_reason": "max_steps",
        "reward": 0.0,
    }
    roll = rl6_eval.summarize_rolling([trunc_rec], now=1010.0)
    ctrl = roll["arms"]["control"]
    assert ctrl["games"] == 1
    assert ctrl["completed"] == 0
    assert ctrl["max_steps"] == 1
    assert ctrl["wins"] == 0
    assert ctrl["win_rate"] is None
    assert ctrl["confirmed_win_rate_all_games"] == 0.0
    ev = rl6_eval.summarize_episodes([trunc_rec])
    assert ev["completed"] == 0 and ev["max_steps"] == 1 and ev["unknown"] == 1
    assert rl6_eval._record_won(trunc_rec) is None

    # P0-05: Empty/missing inputs MUST return DATA_MISSING (never OK!), dual stall stops
    # against wall clock, and evaluate_run_directory merges multi-shard episodes & writes STOP.
    empty_rep = wg.evaluate_training_health([], [])
    assert empty_rep.verdict == "DATA_MISSING"
    run_dir = tmp_path / "live-run"
    run_dir.mkdir()
    (run_dir / "rl6-steps-rank0.jsonl").write_text(
        "\n".join(json.dumps({"kl_gate_triggered": False, "entropy_ratio": 0.50}) for _ in range(600)) + "\n",
        encoding="utf-8",
    )
    (run_dir / "rl6-episodes.jsonl").write_text(
        json.dumps({"arm": "control", "t": 100.0, "steps": 200, "won": False, "termination_reason": "terminal"}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "rl6-episodes-w0.jsonl").write_text(
        json.dumps({"arm": "greedy", "t": 105.0, "steps": 180, "won": False, "termination_reason": "terminal"}) + "\n",
        encoding="utf-8",
    )
    stall_rep = wg.evaluate_run_directory(
        run_dir,
        wg.WatchGuardConfig(dual_stall_stop_seconds=300.0, greedy_stall_stop_seconds=300.0),
        now_epoch_seconds=1000.0,
        enforce_stop=True,
    )
    assert stall_rep.verdict == "STOP"
    assert stall_rep.metrics["episodes_seen"] == 2
    assert any(t.guard == "dual_stream_stall_guard" for t in stall_rep.triggers)
    stop_file = run_dir / "STOP"
    assert stop_file.is_file()
    assert "rl6_watch_guard" in stop_file.read_text(encoding="utf-8")

    # P1-08: Native gateway fails closed on episode_chunk_steps > 32
    full_vocab = Vocabulary.loads(VOCAB_PATH.read_bytes())
    with pytest.raises(ValueError, match="rl6_native_chunk_steps_out_of_range"):
        bridge.build_gateway_config(
            shm_name=tmp_path / "bad.shm",
            episode_log_path=tmp_path / "bad.jsonl",
            bind_host="127.0.0.1",
            bind_port=0,
            vocabulary=full_vocab,
            episode_chunk_steps=64,
        )

    # P1-09: reward.decline_group is append-only at slot 57 (zero legacy IDs 1..56 shifted!)
    assert full_vocab.def_id("action", "reward.decline_group") == 57
    assert full_vocab.def_id("action", "shop.buy") == 6
    assert full_vocab.def_id("action", "native.treasure_skip") == 56

    # P1-12: Exact bucket boundary parity (31, 32, 48, 49, 96, 97 dense entities) with
    # C99 fast path explicitly verified active (no silent Python fallback).
    from stpd.p1.v3 import encode_observation
    from stpd.p1.v3.batch import scan_wire_frames, wire_rows_to_gpu_batch

    assert _fast_bridge.fast_bridge_available()
    for target_dense in (31, 32, 48, 49, 96, 97):
        # 1 player + 2 enemies + 3 synthetic statuses = 6 baseline dense entities;
        # add (target_dense - 6) cards in hand so exact dense count == target_dense!
        n_cards = target_dense - 6
        hand = [
            {
                "entity_id": f"c{i}", "def_id": "ZAP", "name": "Zap", "cost": 1,
                "upgraded": (i % 2 == 0), "block": i % 5, "damage": 3 + (i % 4),
                "playable": True,
            }
            for i in range(n_cards)
        ]
        obs = {
            "protocol_version": "stpd/p1-v3-wire-1",
            "scene": {
                "kind": "combat", "turn": 1, "in_combat": True,
                "content": {
                    "player": {
                        "entity_id": "p0", "def_id": "DEFECT", "hp": 70, "max_hp": 75,
                        "block": 0, "energy": 3,
                        "statuses": [{"def_id": "FOCUS", "stacks": 2}],
                    },
                    "enemies": [
                        {
                            "entity_id": "e0", "def_id": "CULTIST", "hp": 40, "max_hp": 40,
                            "block": 0, "intent": "BUFF", "intent_damage": 0, "intent_hits": 0,
                            "statuses": [{"def_id": "RITUAL", "stacks": 3}],
                        },
                        {
                            "entity_id": "e1", "def_id": "CULTIST", "hp": 38, "max_hp": 40,
                            "block": 0, "intent": "ATTACK", "intent_damage": 6, "intent_hits": 1,
                            "statuses": [{"def_id": "VULNERABLE", "stacks": 1}],
                        },
                    ],
                    "hand": hand, "draw": [], "discard": [], "exhaust": [],
                    "orbs": [], "companions": [], "relics": [], "potions": [],
                },
            },
            "run": {"floor": 5, "ascension": 0, "gold": 99, "bosses": ["HEXAGHOST"]},
            "event": {"def_id": "NEOW", "phase": 1},
            "catalog": [{"choice_id": "end", "kind": "combat.end_turn", "label": "End", "mapped": True}],
        }
        encoded = encode_observation(obs, vocabulary=full_vocab)
        counts, actions, _ = scan_wire_frames([encoded.wire])
        assert int(counts[0]) == target_dense
        fast_b = wire_rows_to_gpu_batch([encoded.wire], vocabulary=full_vocab, device="cpu")
        os.environ["RL6_DISABLE_FAST_DECODE"] = "1"
        try:
            py_b = wire_rows_to_gpu_batch([encoded.wire], vocabulary=full_vocab, device="cpu")
        finally:
            os.environ.pop("RL6_DISABLE_FAST_DECODE", None)
        assert int(fast_b.scene_valid.sum()) == target_dense
        assert torch.equal(fast_b.entity_kind, py_b.entity_kind)
        assert torch.equal(fast_b.entity_def, py_b.entity_def)
        assert torch.equal(fast_b.entity_flags, py_b.entity_flags)
        assert torch.equal(fast_b.entity_nums, py_b.entity_nums)
        assert torch.equal(fast_b.entity_num_mask, py_b.entity_num_mask)
        assert torch.equal(fast_b.global_nums, py_b.global_nums)
        assert torch.equal(fast_b.global_mask, py_b.global_mask)


def test_c0_independent_identity_and_runtime(tmp_path, monkeypatch):
    import runpy

    monkeypatch.setattr(sys, "argv", ["roles.py", "rl6-watch-guard", str(tmp_path)])
    resolve = runpy.run_module("roles")["resolve_direct_baseline"]
    pinned = bm.training_baseline(REPO)
    config = {"direct_baseline": pinned}
    assert resolve(config, {}) == pinned
    with pytest.raises(ValueError, match="direct_baseline"):
        resolve(config, {"STS2_HEADLESS_DIRECT_BASELINE_JSON": "unplanned.json"})
    for key in ("FC_RL6_DIRECT_BASELINE", "STS2_HEADLESS_DIRECT_BASELINE"):
        assert resolve(config, {key: pinned}) == pinned
        with pytest.raises(ValueError, match="direct_baseline"):
            resolve(config, {key: "fresh"})
    with pytest.raises(ValueError, match="direct_baseline"):
        bm.build_manifest(sts2_dll=None, direct_baseline="wrong")
    with pytest.raises(ValueError, match="game_version"):
        bm.build_manifest(sts2_dll=None, game_version="unqualified")

    for platform_name, machine in [("linux", "x86_64"), ("darwin", "arm64")]:
        monkeypatch.setattr(sys, "platform", platform_name)
        monkeypatch.setattr(bm.platform, "machine", lambda arch=machine: arch)
        doc = bm.build_manifest(sts2_dll=None)
        assert doc["game"]["platform"] == platform_name
        manifest = tmp_path / "manifest.json"
        for section, key in [("adapter", "direct_baseline"), ("game", "platform"),
                             ("game", "game_version"), ("game", "sts2_mvid")]:
            bad = json.loads(json.dumps(doc))
            bad[section][key] = "wrong"
            manifest.write_text(json.dumps(bad))
            assert any(key in error for error in bm.verify_manifest(
                manifest, allow_no_dll_local_only=True))
        fake = tmp_path / "other.dll"
        fake.write_bytes(b"wrong")
        with pytest.raises(ValueError, match="sts2_dll_sha256"):
            bm.build_manifest(sts2_dll=fake)
