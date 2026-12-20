"""R23 alignment tests: refusal breakdown, explicit DHR1 arm flags, CPU cap,
true RL5-E2 recipe (weight_decay=0.0), B3 Clip-Higher, and B4 Soft Cooling."""
from __future__ import annotations

import copy
import socket
import struct
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rl6_launch
import run_profile
import torch
from test_rl6_live_trainer import _config, _consistent_batch, write_fixture_run
from test_rl6_r20_native_gateway import VOCAB_PATH, _clean_frame

from stpd.p1.v3.vocab import Vocabulary
from stpd.rl.rl6_heads import outcome_reward_table
from stpd.rl.rl6_runner import Rl6LiveTrainer, live_config_from_learner
from stpd.rl.rl6_trainer import (
    Rl6TrainConfig,
    rl6_ppo_step,
    rl6_ppo_step_accumulated,
)
from stpd.rl6_native import _bridge as bridge
from stpd.rl6_native._bridge import (
    RL6_DHR1_FLAG_CONTROL_ARM,
    RL6_DHR1_FLAG_GREEDY_ARM,
)

FASTCHAIN = Path(run_profile.__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Native gateway: 6-category refusal breakdown + explicit client arm flags


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed early")
        buf.extend(chunk)
    return bytes(buf)


def _send_commit_ack(sock: socket.socket, *, receipt_id: int, snapshot_id: int,
                     control_token: int, episode_id: int, step_index: int,
                     terminal: bool, flags: int = 1) -> int:
    payload = struct.pack(
        "<QBBHBBHffQQII",
        int(receipt_id), 1, 1 if terminal else 0, 0, 0, 1, 0,
        0.0, 1.0, int(episode_id), int(step_index), 0, 0,
    )
    header = struct.pack(
        "<4sHHIQQI", b"DHR1", 1, int(flags), len(payload),
        int(snapshot_id), int(control_token), 0)
    sock.sendall(header + payload)
    resp = _recv_exact(sock, 24)
    magic, _ver, status, _pad, _act, _pad2, _rid, detail_len = struct.unpack(
        "<4sHBBHHQI", resp)
    assert magic == b"DHR1"
    if detail_len:
        _recv_exact(sock, detail_len)
    return int(status)


def _send_decide_with_flags(sock: socket.socket, frame: bytes, *,
                            snapshot_id: int, control_token: int,
                            flags: int) -> tuple[int, int, int]:
    header = struct.pack(
        "<4sHHIQQI", b"DHR1", 1, int(flags), len(frame),
        int(snapshot_id), int(control_token), 0)
    sock.sendall(header + frame)
    resp = _recv_exact(sock, 24)
    magic, _ver, status, _pad, action_idx, _pad2, receipt_id, detail_len = struct.unpack(
        "<4sHBBHHQI", resp)
    assert magic == b"DHR1"
    if detail_len:
        _recv_exact(sock, detail_len)
    return int(status), int(action_idx), int(receipt_id)


def test_native_gateway_refusal_breakdown_and_explicit_arm_flags(tmp_path: Path) -> None:
    vocab = Vocabulary.loads(VOCAB_PATH.read_bytes())
    reward_table = outcome_reward_table(dtype=torch.float32).numpy().copy()
    shm_path = tmp_path / "r23-test.shm"
    cfg = bridge.build_gateway_config(
        bind_host="127.0.0.1",
        bind_port=0,
        shm_name=shm_path,
        shm_arena_bytes=4 << 20,
        chunk_ring_capacity=64,
        vocabulary=vocab,
        num_io_shards=2,
        num_decode_workers=0,
        max_batch_rows=32,
        hot_target_rows=1,
        hot_max_wait_ms=1.0,
        cold_max_wait_ms=2.0,
        greedy_worker_fraction=0.05,
        reward_table_11x53=reward_table,
    )
    gw = bridge.Gateway(cfg, staging_slots=2, max_rows=32, max_scene=96, max_action=16)
    gw.start()
    port = gw.bound_port()
    try:
        frame = _clean_frame(vocab, cards=4, actions=4, ascension=0, enemies=2)

        # Serve batches in a helper thread (fail one batch to exercise refused_scorer).
        stop = threading.Event()
        fail_next = threading.Event()

        def serve() -> None:
            while not stop.is_set():
                batch = gw.poll_batch(50)
                if batch is None:
                    continue
                if fail_next.is_set():
                    fail_next.clear()
                    gw.fail_batch(batch.batch_id, "injected_test_failure")
                    continue
                scores = np.zeros((batch.valid_rows, batch.action_len), dtype=np.float32)
                scores[:, 1] = 5.0  # clear argmax = action 1
                logits = np.zeros((batch.valid_rows, 53), dtype=np.float32)
                hp = np.full((batch.valid_rows,), 0.8, dtype=np.float32)
                gw.complete_batch(batch.batch_id, scores, logits, hp)

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        try:
            # Connection A: explicitly declares GREEDY arm via flag 0x0004.
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_greedy:
                status, action_idx, receipt_id = _send_decide_with_flags(
                    s_greedy, frame, snapshot_id=101, control_token=7001,
                    flags=RL6_DHR1_FLAG_GREEDY_ARM)
                assert status == 1
                assert action_idx == 1
                ack_status = _send_commit_ack(
                    s_greedy, receipt_id=receipt_id, snapshot_id=102,
                    control_token=7001, episode_id=1, step_index=0, terminal=True,
                    flags=1 | RL6_DHR1_FLAG_GREEDY_ARM)
                assert ack_status == 1

            # Connection B: explicitly declares CONTROL arm via flag 0x0008.
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_ctrl:
                status, _action_idx, receipt_id = _send_decide_with_flags(
                    s_ctrl, frame, snapshot_id=201, control_token=7002,
                    flags=RL6_DHR1_FLAG_CONTROL_ARM)
                assert status == 1
                ack_status = _send_commit_ack(
                    s_ctrl, receipt_id=receipt_id, snapshot_id=202,
                    control_token=7002, episode_id=2, step_index=0, terminal=True,
                    flags=1 | RL6_DHR1_FLAG_CONTROL_ARM)
                assert ack_status == 1

            # Trigger refused_scorer via fail_batch.
            fail_next.set()
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_fail:
                status, _action_idx, _receipt_id = _send_decide_with_flags(
                    s_fail, frame, snapshot_id=301, control_token=7003,
                    flags=RL6_DHR1_FLAG_CONTROL_ARM)
                assert status == 4  # EnvCrash

            # Trigger refused_protocol via bad magic header and conflicting arm flags.
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_bad:
                s_bad.sendall(b"NOPE" + b"\x00" * 28)
                resp = _recv_exact(s_bad, 24)
                assert resp[:4] == b"DHR1"

            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_conf:
                status, _act, _rid = _send_decide_with_flags(
                    s_conf, frame, snapshot_id=401, control_token=7004,
                    flags=RL6_DHR1_FLAG_GREEDY_ARM | RL6_DHR1_FLAG_CONTROL_ARM)
                assert status == 4  # EnvCrash

            time.sleep(0.05)
            stats = gw.stats_dict()
            assert stats["greedy_commits_acked"] == 1
            assert stats["trained_commits_acked"] == 1
            assert stats["refused_scorer"] == 1
            assert stats["refused_protocol"] == 2
            breakdown_sum = (
                stats["refused_protocol"]
                + stats["refused_unknown_text"]
                + stats["refused_oversize"]
                + stats["refused_backpressure"]
                + stats["refused_scheduler"]
                + stats["refused_scorer"]
            )
            assert breakdown_sum == stats["decides_refused"]
        finally:
            stop.set()
            worker.join(timeout=2.0)
    finally:
        gw.close()
        if shm_path.exists():
            shm_path.unlink()


def test_explicit_greedy_arm_never_enters_shm_even_when_fraction_zero(tmp_path: Path) -> None:
    """P1-1 regression: explicit GREEDY flag with greedy_worker_fraction=0.0 stays observation."""
    vocab = Vocabulary.loads(VOCAB_PATH.read_bytes())
    reward_table = outcome_reward_table(dtype=torch.float32).numpy().copy()
    shm_path = tmp_path / "r23-frac0.shm"
    cfg = bridge.build_gateway_config(
        bind_host="127.0.0.1",
        bind_port=0,
        shm_name=shm_path,
        shm_arena_bytes=4 << 20,
        chunk_ring_capacity=64,
        vocabulary=vocab,
        num_io_shards=2,
        num_decode_workers=0,
        max_batch_rows=32,
        hot_target_rows=1,
        hot_max_wait_ms=1.0,
        cold_max_wait_ms=2.0,
        greedy_worker_fraction=0.0,
        reward_table_11x53=reward_table,
    )
    gw = bridge.Gateway(cfg, staging_slots=2, max_rows=32, max_scene=96, max_action=16)
    gw.start()
    port = gw.bound_port()
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            batch = gw.poll_batch(50)
            if batch is None:
                continue
            scores = np.zeros((batch.valid_rows, batch.action_len), dtype=np.float32)
            scores[:, 0] = 3.0
            logits = np.zeros((batch.valid_rows, 53), dtype=np.float32)
            hp = np.full((batch.valid_rows,), 0.5, dtype=np.float32)
            gw.complete_batch(batch.batch_id, scores, logits, hp)

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        frame = _clean_frame(vocab, cards=4, actions=4, ascension=0, enemies=2)
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            status, _act, rid = _send_decide_with_flags(
                s, frame, snapshot_id=501, control_token=8001,
                flags=RL6_DHR1_FLAG_GREEDY_ARM)
            assert status == 1
            assert _send_commit_ack(
                s, receipt_id=rid, snapshot_id=502, control_token=8001,
                episode_id=10, step_index=0, terminal=True,
                flags=1 | RL6_DHR1_FLAG_GREEDY_ARM) == 1
        time.sleep(0.05)
        stats = gw.stats_dict()
        assert stats["greedy_commits_acked"] == 1
        assert stats["trained_commits_acked"] == 0
        assert stats["chunks_published"] == 0
    finally:
        stop.set()
        worker.join(timeout=2.0)
        gw.close()
        if shm_path.exists():
            shm_path.unlink()


# ---------------------------------------------------------------------------
# 2. Trainer / Runner: weight_decay=0.0, B3 Clip-Higher, B4 Soft Cooling


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rl6-r23")
    return write_fixture_run(root, rows=32, page_size=32, trajectory_rows=4)


def test_weight_decay_defaults_to_zero_not_pytorch_0_01(fixture_run) -> None:
    cfg = _config(fixture_run)
    trainer = Rl6LiveTrainer(cfg, vocabulary=fixture_run.vocabulary)
    for group in trainer.optimizer.param_groups:
        assert group["weight_decay"] == 0.0
    prepared = _consistent_batch(trainer, fixture_run.dataset(), list(range(8)))
    tel = trainer.step_ppo(prepared)
    assert tel["weight_decay"] == 0.0


def test_b3_clip_high_asymmetric_behavior_and_rare_diagnostics(fixture_run) -> None:
    ds = fixture_run.dataset()
    try:
        base_cfg = _config(fixture_run, target_kl=0.0)
        sym_cfg = replace(base_cfg, train=replace(base_cfg.train, clip=0.20, clip_high=0.0))
        hi_cfg = replace(base_cfg, train=replace(base_cfg.train, clip=0.20, clip_high=0.28))

        t_sym = Rl6LiveTrainer(sym_cfg, vocabulary=fixture_run.vocabulary)
        t_hi = Rl6LiveTrainer(hi_cfg, vocabulary=fixture_run.vocabulary)
        t_hi.module.load_state_dict(t_sym.module.state_dict())

        prepared = _consistent_batch(t_sym, ds, list(range(8)))
        # Force ratio = exp(logp_cur - old_logp) = 1.24 (> 1.20, < 1.28) with positive adv
        # and old_prob < 0.10 on row 0 to test both asymmetric clip and rare-action metric.
        with torch.no_grad():
            scores = t_sym.module(prepared.batch).scores
            masked = scores.float().masked_fill(~prepared.batch.action_valid, -torch.inf)
            logp = masked.log_softmax(-1)
            chosen_logp = logp.gather(1, prepared.targets.actions.long()[:, None])[:, 0]
        shifted_old = chosen_logp - float(np.log(1.24))
        targets = replace(
            prepared.targets,
            old_logp=shifted_old,
            advantages=torch.ones_like(prepared.targets.advantages),
        )
        d_sym = rl6_ppo_step(
            t_sym.module, t_sym.optimizer, None, prepared.batch, targets,
            t_sym.train_config, validate_targets=False)
        d_hi = rl6_ppo_step(
            t_hi.module, t_hi.optimizer, None, prepared.batch, targets,
            t_hi.train_config, validate_targets=False)

        assert d_sym["clip_high_fraction"] == pytest.approx(1.0)
        assert d_hi["clip_high_fraction"] == pytest.approx(0.0)
        assert d_hi["policy_loss"] < d_sym["policy_loss"]  # unclipped positive surrogate is larger
        assert "rare_clip_high_fraction" in d_sym
        assert "rare_policy_rows" in d_sym
    finally:
        ds.close()


def test_b3_and_b4_conflict_redline_refused() -> None:
    with pytest.raises(ValueError, match="rl6_clip_high_conflicts_with_ema_kl"):
        Rl6TrainConfig(clip=0.20, clip_high=0.26, ema_kl_coef=0.02)

    with pytest.raises(run_profile.ProfileError, match="conflicts with rl6.ema_kl"):
        run_profile.load_profile(
            FASTCHAIN / "rl6-stage3.toml",
            overrides=["rl6.ema_kl=0.02", "rl6.clip_high=0.26"],
        )


def test_b4_soft_cooling_fork_init_from_ema_reset_optimizer_and_ema_kl(fixture_run) -> None:
    ds = fixture_run.dataset()
    try:
        main_cfg = _config(fixture_run, target_kl=0.0)
        main_cfg = replace(main_cfg, train=replace(
            main_cfg.train, learning_rate=5e-3, head_lr=5e-3, ema_decay=0.5))
        main = Rl6LiveTrainer(main_cfg, vocabulary=fixture_run.vocabulary)
        prepared = _consistent_batch(main, ds, list(range(8)))
        main.step_ppo(prepared)
        main.step_ppo(prepared)
        ckpt = main.snapshot()
        # Verify online weights and EMA genuinely diverged before the fork.
        diff = sum(
            (ckpt.model_state[k] - ckpt.ema_state[k]).abs().sum().item()
            for k in ckpt.model_state
            if ckpt.model_state[k].is_floating_point()
        )
        assert diff > 0.0
        assert len(ckpt.optimizer_state["state"]) > 0

        cool_train = replace(
            main_cfg.train,
            learning_rate=1.2e-4,
            head_lr=3.0e-4,
            warmup_steps=4,
            entropy_coef=0.0,
            noncombat_log_barrier_coef=0.0,
            ema_kl_coef=0.02,
            clip=0.20,
            clip_high=0.20,
            decay_mode="steps",
            decay_start_fraction=0.0,
            decay_min_ratio=0.1,
            decay_steps=100,
        )
        cool_cfg = replace(
            main_cfg, train=cool_train, init_from_ema=True, reset_optimizer=True)
        cool = Rl6LiveTrainer(cool_cfg, vocabulary=fixture_run.vocabulary)
        cool.restore(ckpt)

        # Online weights initialized from checkpoint EMA, Adam moments freshly reset.
        for name, param in cool.module.state_dict().items():
            assert torch.equal(param.cpu(), ckpt.ema_state[name])
        assert len(cool.optimizer.state) == 0
        assert cool._warmup_anchor_step == ckpt.optimizer_step

        # First cooling step: LR warmup anchored at fork step (1/4 of 1.2e-4 = 3e-5)
        # and ema_kl starts at ~0 because module == ema before the first step.
        t1 = cool.step_ppo(prepared)
        assert t1["stepped"] is True
        assert t1["lr_actor"] == pytest.approx(1.2e-4 * 0.25, rel=1e-5)
        assert t1["ema_kl"] == pytest.approx(0.0, abs=1e-6)

        # Second cooling step: module moved away from ema -> ema_kl > 0 and LR follows schedule(1).
        t2 = cool.step_ppo(prepared)
        assert t2["stepped"] is True
        assert t2["lr_actor"] == pytest.approx(cool_train.learning_rates(1)[0], rel=1e-5)
        assert t2["ema_kl"] > 0.0

        # P0-1 regression: auto-resuming an already-forked cooling checkpoint MUST NOT
        # overwrite online weights with EMA, MUST NOT wipe AdamW moments, and MUST keep
        # the original warmup anchor step.
        cool_ckpt = cool.snapshot()
        assert cool_ckpt.cooling_state.get("cooling_fork_initialized") is True
        cool_resumed = Rl6LiveTrainer(cool_cfg, vocabulary=fixture_run.vocabulary)
        cool_resumed.restore(cool_ckpt)
        for name, param in cool_resumed.module.state_dict().items():
            assert torch.equal(param.cpu(), cool_ckpt.model_state[name])
        assert len(cool_resumed.optimizer.state) > 0
        assert cool_resumed._warmup_anchor_step == ckpt.optimizer_step
        t3 = cool_resumed.step_ppo(prepared)
        assert t3["stepped"] is True
        assert t3["lr_actor"] == pytest.approx(cool_train.learning_rates(2)[0], rel=1e-5)

        # Single vs accumulated microbatch parity with ema_kl > 0.
        m1 = copy.deepcopy(cool.module)
        m2 = copy.deepcopy(cool.module)
        ema_ref = copy.deepcopy(cool.ema)
        opt1 = torch.optim.AdamW(m1.parameter_groups(1e-4, 3e-4), weight_decay=0.0)
        opt2 = torch.optim.AdamW(m2.parameter_groups(1e-4, 3e-4), weight_decay=0.0)
        b_full = prepared
        half_a = _consistent_batch(cool, ds, list(range(4)))
        half_b = _consistent_batch(cool, ds, list(range(4, 8)))
        # Ensure identical targets on concatenated vs split by slicing b_full
        def _cut(t, sl):
            return None if t is None else t[sl]

        def _slice_batch(p, sl):
            return (
                replace(
                    p.batch,
                    entity_kind=p.batch.entity_kind[sl],
                    entity_def=p.batch.entity_def[sl],
                    entity_aux_def=_cut(p.batch.entity_aux_def, sl),
                    entity_zone=p.batch.entity_zone[sl],
                    entity_flags=p.batch.entity_flags[sl],
                    entity_nums=p.batch.entity_nums[sl],
                    entity_num_mask=p.batch.entity_num_mask[sl],
                    scene_valid=p.batch.scene_valid[sl],
                    entity_pos=_cut(p.batch.entity_pos, sl),
                    pos_mask=_cut(p.batch.pos_mask, sl),
                    global_nums=p.batch.global_nums[sl],
                    global_mask=p.batch.global_mask[sl],
                    action_kind=p.batch.action_kind[sl],
                    action_src_idx=p.batch.action_src_idx[sl],
                    action_dst_idx=p.batch.action_dst_idx[sl],
                    action_nums=p.batch.action_nums[sl],
                    action_num_mask=p.batch.action_num_mask[sl],
                    action_valid=p.batch.action_valid[sl],
                    floor=_cut(p.batch.floor, sl),
                    bosses_cleared=_cut(p.batch.bosses_cleared, sl),
                    ascension=_cut(p.batch.ascension, sl),
                ),
                replace(
                    p.targets,
                    actions=p.targets.actions[sl],
                    old_logp=p.targets.old_logp[sl],
                    advantages=p.targets.advantages[sl],
                    outcome_classes=p.targets.outcome_classes[sl],
                    hp_targets=p.targets.hp_targets[sl],
                    policy_mask=_cut(p.targets.policy_mask, sl),
                    terminal_mask=_cut(p.targets.terminal_mask, sl),
                    td_mask=_cut(p.targets.td_mask, sl),
                    hp_mask=_cut(p.targets.hp_mask, sl),
                    outcome_soft=_cut(p.targets.outcome_soft, sl),
                    sample_weights=_cut(p.targets.sample_weights, sl),
                    noncombat=_cut(p.targets.noncombat, sl),
                ),
            )
        del half_a, half_b
        d_single = rl6_ppo_step(
            m1, opt1, None, b_full.batch, b_full.targets, cool_train,
            ema_anchor=ema_ref, validate_targets=False)
        d_accum = rl6_ppo_step_accumulated(
            m2, opt2, None, [_slice_batch(b_full, slice(0, 4)), _slice_batch(b_full, slice(4, 8))],
            cool_train, ema_anchor=ema_ref, validate_targets=False)
        assert d_accum["ema_kl"] == pytest.approx(d_single["ema_kl"], rel=1e-5, abs=1e-6)
        assert d_accum["loss"] == pytest.approx(d_single["loss"], rel=1e-5, abs=1e-6)
    finally:
        ds.close()


# ---------------------------------------------------------------------------
# 3. Profiles & 544-576 legal CPU core cap planning


def test_profiles_e2_b3_b4_and_576_core_cap(tmp_path: Path) -> None:
    site = run_profile.load_site(FASTCHAIN / "site.example.toml")
    site["rl6_transport"] = "tcp"
    site["rl6_tcp_bind"] = "0.0.0.0"
    site["rl6_tcp_port"] = 35000
    site["rl6_tcp_host"] = "127.0.0.1"

    r20 = run_profile.load_profile(FASTCHAIN / "rl6-r20.toml")
    rl6 = r20["rl6"]["value"]
    assert rl6["weight_decay"] == 0.0
    assert rl6["ema_decay"] == pytest.approx(0.997)
    assert rl6["head_lr"] == pytest.approx(8.0e-4)
    assert rl6["problem_replay_weight"] == pytest.approx(1.0)
    assert rl6["clip"] == pytest.approx(0.20)
    assert rl6["clip_high"] == pytest.approx(0.26)
    assert rl6["greedy_worker_fraction"] == pytest.approx(0.02)
    assert rl6["greedy_max_steps_per_episode"] == 4096
    assert rl6["env_cores"] == 544
    assert rl6["shm_arena_gib"] == 10
    assert r20["core_cap"]["value"]["3"] == 660

    plan_576 = rl6_launch.build_rl6_launch_plan(
        r20, site, tmp_path / "run-576", cards=3, env_cores=576, dry_run=True)
    assert plan_576["env_cores"] == 576
    learner_cmd = next(
        role["command"] for role in plan_576["roles"]
        if role["role"] == "rl6-learner"
    )
    assert "--clip-high" in learner_cmd
    assert "--weight-decay" in learner_cmd
    assert "--entropy-normalization" in learner_cmd

    cool = run_profile.load_profile(FASTCHAIN / "rl6-stage3-cool.toml")
    cool_rl6 = cool["rl6"]["value"]
    assert cool_rl6["init_from_ema"] is True
    assert cool_rl6["reset_optimizer"] is True
    assert cool_rl6["ema_kl"] == pytest.approx(0.02)
    assert cool_rl6["entropy_coef"] == pytest.approx(0.0)
    assert cool_rl6["noncombat_log_barrier"] == pytest.approx(0.0)
    assert cool_rl6["clip_high"] == pytest.approx(0.20)
    plan_cool = rl6_launch.build_rl6_launch_plan(
        cool, site, tmp_path / "run-cool", cards=3, env_cores=544, dry_run=True)
    cool_cmd = next(
        role["command"] for role in plan_cool["roles"]
        if role["role"] == "rl6-learner"
    )
    assert "--init-from-ema" in cool_cmd
    assert "--reset-optimizer" in cool_cmd
    assert "--ema-kl" in cool_cmd


def test_live_config_from_learner_preserves_r23_knobs(tmp_path: Path) -> None:
    """P1-6 regression: SegmentLearner dispatch bridge keeps all R23 training knobs."""
    from types import SimpleNamespace

    dummy = SimpleNamespace(lr=3e-4, device="cpu", seed=7, threads=1)
    live = live_config_from_learner(dummy, tmp_path, {
        "rl6": {
            "model_arch": "mfast_192",
            "clip": 0.20,
            "clip_high": 0.26,
            "weight_decay": 0.0,
            "entropy_normalization": "ln_k",
            "ema_kl": 0.0,
            "init_from_ema": True,
            "reset_optimizer": True,
        },
    })
    assert live.train.clip_high == pytest.approx(0.26)
    assert live.train.weight_decay == pytest.approx(0.0)
    assert live.train.entropy_normalization == "ln_k"
    assert live.train.ema_kl_coef == pytest.approx(0.0)
    assert live.init_from_ema is True
    assert live.reset_optimizer is True
