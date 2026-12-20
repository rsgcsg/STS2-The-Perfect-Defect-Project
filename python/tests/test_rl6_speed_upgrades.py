"""Round 6 speed-upgrade regressions: binary sidecars, double-buffered serving,
fused MFast input GEMM + hoisted RoPE, tight buckets, parallel C99 decode,
and the honest A100 PCIe 40GB physical Roofline ruler.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from stpd.p1.rl6_forward import BucketSpec
from stpd.p1.rl6_inference import Rl6InferenceRuntime
from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig, _attention_mask
from stpd.p1.rl6_sidecar import (
    RL6_BINARY_SIDECAR_MAGIC,
    RL6_SIDECAR_SCHEMA,
    decode_binary_sidecar,
    encode_binary_sidecar,
    read_binary_sidecar_header,
    write_binary_sidecar_atomic,
)
from stpd.p1.v3.batch import wire_rows_to_gpu_batch
from stpd.p1.v3.transport import CommitAckPayload, DirectReceiptStatus
from stpd.rl.rl6_heads import legal_outcome_mask_batch
from stpd.rl.rl6_runner import (
    A100_HBM_BYTES_PER_S,
    A100_HBM_DELIVERABLE_BYTES_PER_S,
    Rl6AdvantageConfig,
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6RolloutRow,
    Rl6RolloutSidecar,
    Rl6ShardDataset,
    Rl6TrainConfig,
    build_fixture_page,
    fixture_outcome_distribution,
    write_fixture_run,
)

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"


def test_binary_sidecar_round_trip_header_scan_and_dataset_parity(tmp_path):
    """Binary .rollout.bin sidecar must match .rollout.json bit-for-bit on every
    supervision field and support O(1) header-only scans without parsing rows."""
    fixture = write_fixture_run(tmp_path / "json_run", rows=24, page_size=24,
                                trajectory_rows=6, policy_version=3)
    page_path = fixture.pages[0]
    json_sidecar_path = fixture.sidecars[0]
    payload = json.loads(json_sidecar_path.read_text(encoding="utf-8"))

    # Copy page + emit binary sidecar in a sibling directory.
    bin_dir = tmp_path / "bin_run"
    bin_dir.mkdir()
    bin_page = bin_dir / page_path.name
    bin_page.write_bytes(page_path.read_bytes())
    bin_sidecar = bin_page.with_name(bin_page.name + ".rollout.bin")
    meta = {k: v for k, v in payload.items() if k != "rows"}
    write_binary_sidecar_atomic(bin_sidecar, encode_binary_sidecar(meta, payload["rows"]))

    raw = bin_sidecar.read_bytes()
    assert raw[:4] == RL6_BINARY_SIDECAR_MAGIC
    assert len(raw) < len(json_sidecar_path.read_bytes())

    header = read_binary_sidecar_header(bin_sidecar)
    assert header["schema"] == RL6_SIDECAR_SCHEMA
    assert header["page_id"] == payload["page_id"]
    assert header["page_sha256"] == payload["page_sha256"]
    assert header["row_count"] == 24
    assert header["policy_version"] == 3
    assert header["committed"] is True

    # Rl6RolloutSidecar.read_header must do an O(1) header-only scan on .rollout.bin.
    assert Rl6RolloutSidecar.read_header(bin_sidecar) == (
        payload["page_id"], 24, None)

    decoded_meta, decoded_cols = decode_binary_sidecar(raw)
    assert decoded_meta["row_count"] == payload["row_count"]
    assert len(decoded_cols["action"]) == len(payload["rows"])

    ds_json = Rl6ShardDataset([page_path], vocabulary=fixture.vocabulary)
    ds_bin = Rl6ShardDataset([bin_page], vocabulary=fixture.vocabulary)
    try:
        assert len(ds_json) == len(ds_bin) == 24
        batch_json = ds_json.batch(list(range(24)))
        batch_bin = ds_bin.batch(list(range(24)))
        for field_name, expected_val in batch_json.targets.__dict__.items():
            actual_val = getattr(batch_bin.targets, field_name)
            if expected_val is None:
                assert actual_val is None, field_name
            elif expected_val.is_floating_point():
                assert torch.allclose(expected_val, actual_val, atol=1e-5), field_name
            else:
                assert torch.equal(expected_val, actual_val), field_name
        # O(1) header-based row_bucket must match decoded frame counts.
        for idx in range(len(ds_bin)):
            row = ds_bin.rows[idx]
            decoded_row = ds_bin.decoded_row(row.page_index, row.page_row)
            expected_bucket = ds_bin.bucket_spec.bucket_for(
                decoded_row.entities.count, decoded_row.actions.count)
            assert ds_bin.row_bucket(idx) == expected_bucket
    finally:
        ds_json.close()
        ds_bin.close()


def test_mfast_fused_input_gemm_and_hoisted_rope_match_unfused_reference():
    """Fused scene/action input GEMM and hoisted RoPE must be numerically
    identical to unfused F.embedding + per-layer RoPE and preserve state_dict."""
    torch.manual_seed(1234)
    config = Rl6ModelConfig.mfast_192()
    model = Rl6MFast(config).eval()
    page, vocabulary = build_fixture_page(8, page_id="rl6-parity")
    frames = [page.row(i) for i in range(8)]
    batch = wire_rows_to_gpu_batch(
        frames, BucketSpec.tight(), config=config, vocabulary=vocabulary,
        verify_digests=False, validate=False)

    # Verify exact expected parameter names (zero state_dict schema drift).
    keys = set(model.state_dict().keys())
    assert "entity_kind.weight" in keys
    assert "entity_zone.weight" in keys
    assert "action_kind.weight" in keys
    assert "entity_numbers.bias.weight" in keys
    assert "flag_bits.weight" in keys
    assert "action_numbers.bias.weight" in keys

    # Reference unfused forward using the exact same weights & per-layer RoPE.
    def unfused_forward(m: Rl6MFast, b):
        cfg = m.config
        device = m.entity_def.weight.device
        batch_size, length = b.entity_kind.shape
        actions = b.action_kind.shape[1]
        shifts = torch.arange(cfg.num_flag_bits, device=device,
                              dtype=b.entity_flags.dtype)
        bits = (b.entity_flags.unsqueeze(-1) >> shifts) & 1
        flags = bits.to(m.flag_bits.weight.dtype) @ m.flag_bits.weight
        tokens = (
            m.entity_def(b.entity_def)
            + m.entity_kind(b.entity_kind)
            + m.entity_zone(b.entity_zone)
            + m.entity_numbers(b.entity_nums, b.entity_num_mask)
            + flags
        )
        if b.entity_aux_def is not None:
            tokens = tokens + (
                m.entity_def(b.entity_aux_def) * m.aux_def_scale.to(tokens.dtype)
            )
        else:
            tokens = tokens + m.aux_def_scale.to(tokens.dtype) * 0.0
        global_token = m.global_base + m.global_numbers(
            b.global_nums, b.global_mask)
        hidden = torch.cat((global_token[:, None], tokens), dim=1)
        scene_valid = torch.cat((
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
            b.scene_valid), dim=1)
        positions = (m._default_positions(batch_size, length, device=device)
                     if b.entity_pos is None
                     else b.entity_pos.to(device=device, dtype=torch.long))
        ordered = (torch.ones(batch_size, length, dtype=torch.bool, device=device)
                   if b.pos_mask is None else b.pos_mask.to(device=device))
        ordered = ordered & b.scene_valid
        positions = torch.cat((
            torch.zeros(batch_size, 1, dtype=torch.long, device=device), positions), dim=1)
        ordered = torch.cat((
            torch.zeros(batch_size, 1, dtype=torch.bool, device=device), ordered), dim=1)
        attention_mask = _attention_mask(scene_valid, hidden.dtype)
        for layer in m.layers:
            # Explicit rope_cos_sin=None forces per-layer RoPE computation.
            hidden = layer(hidden, scene_valid, positions, ordered,
                           attention_mask, rope_cos_sin=None)
        entity_hidden = hidden[:, 1:]
        denominator = scene_valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (hidden * scene_valid.unsqueeze(-1)).sum(1) / denominator
        action = (
            m.action_kind(b.action_kind)
            + m.action_numbers(b.action_nums, b.action_num_mask)
            + m._gather_roles(entity_hidden, b.action_src_idx, m.absent_source)
            * m.source_role_scale.to(entity_hidden.dtype)
            + m._gather_roles(entity_hidden, b.action_dst_idx, m.absent_target)
            * m.target_role_scale.to(entity_hidden.dtype)
        )
        for layer in m.cross_layers:
            action = layer(action, hidden, scene_valid, attention_mask)
        features = torch.cat((
            action, pooled[:, None, :].expand(-1, actions, -1)), dim=-1)
        scores = m.score_actions(features).masked_fill(~b.action_valid, -torch.inf)
        logits, hp = m.outcome_hp(hidden, scene_valid, pooled, None)
        ascension, floor, bosses = m._progress(b, batch_size, device)
        legal = legal_outcome_mask_batch(
            ascension, floor, bosses, device=device,
            class_floors=m.outcome_hp._outcome_floor,
            class_witnesses=m.outcome_hp._outcome_clears,
            boss_totals=m.outcome_hp._outcome_boss_totals)
        logits = logits.masked_fill(~legal, -torch.inf)
        return scores, logits, hp

    with torch.no_grad():
        actual = model(batch)
        exp_scores, exp_logits, exp_hp = unfused_forward(model, batch)

    valid = batch.action_valid
    assert torch.allclose(actual.scores[valid], exp_scores[valid], atol=1e-5, rtol=1e-5)
    legal_out = torch.isfinite(exp_logits)
    assert torch.allclose(actual.outcome_logits[legal_out], exp_logits[legal_out],
                          atol=1e-5, rtol=1e-5)
    assert torch.allclose(actual.hp, exp_hp, atol=1e-5, rtol=1e-5)

    # Gradient parity on the fused embeddings.
    model.train()
    model.zero_grad()
    out1 = model(batch)
    loss1 = (out1.scores[valid].pow(2).mean()
             + out1.outcome_logits[legal_out].pow(2).mean()
             + out1.hp.pow(2).mean())
    loss1.backward()
    grads1 = {k: v.grad.detach().clone()
              for k, v in model.named_parameters() if v.grad is not None}

    model.zero_grad()
    s2, l2, h2 = unfused_forward(model, batch)
    loss2 = (s2[valid].pow(2).mean()
             + l2[legal_out].pow(2).mean()
             + h2.pow(2).mean())
    loss2.backward()
    for name, grad in grads1.items():
        ref_grad = model.get_parameter(name).grad
        assert ref_grad is not None, name
        assert torch.allclose(grad, ref_grad, atol=1e-5, rtol=1e-5), name


def test_parallel_c99_fast_decode_matches_python_reference():
    """Parallel GIL-free C99 batch decode (batch >= 64) must match the Python
    reference decoder on every tensor."""
    page, vocabulary = build_fixture_page(96, page_id="rl6-c99-parallel")
    frames = [page.row(i) for i in range(96)]
    decoded_rows = [page.decode(i, vocabulary=vocabulary) for i in range(96)]
    fast = wire_rows_to_gpu_batch(
        frames, BucketSpec.tight(), vocabulary=vocabulary,
        verify_digests=False, validate=False)
    slow = wire_rows_to_gpu_batch(
        decoded_rows, BucketSpec.tight(), vocabulary=vocabulary,
        verify_digests=True, validate=False)
    assert fast.batch_size == 96
    assert fast.scene_len <= 64  # tight bucket saves 2x+ padding over 128
    for field_name, value in fast.__dict__.items():
        reference = getattr(slow, field_name)
        if value is None:
            assert reference is None, field_name
        else:
            assert torch.equal(value, reference), field_name


def test_double_buffered_inference_binary_sidecar_and_live_trainer_loop(tmp_path):
    """End-to-end closed loop: Rl6InferenceRuntime(sidecar_format='bin',
    tight_buckets) -> .rollout.bin shards -> Rl6LiveShardSource ->
    Rl6LiveTrainer.run_live(tight_buckets=True, warmup_steps=4)."""
    page, vocabulary = build_fixture_page(16, page_id="rl6-e2e-bin")
    shard_dir = tmp_path / "shards"
    publish_dir = tmp_path / "published"
    shard_dir.mkdir()
    publish_dir.mkdir()

    runtime = Rl6InferenceRuntime(
        model="MFast-192",
        vocabulary=vocabulary,
        shard_dir=shard_dir,
        device="cpu",
        max_batch_rows=8,
        page_pack_rows=8,
        episode_chunk_steps=4,
        use_cuda_graph=False,
        buckets=BucketSpec.tight(),
        sidecar_format="bin",
        require_commit_ack=True,
    )
    try:
        for idx in range(16):
            frame = bytes(page.row(idx))
            episode_id = (idx // 4) + 1
            step_index = idx % 4
            terminal = step_index == 3
            decided = runtime.submit(
                frame,
                episode_id=f"ep-{episode_id}",
                step_index=step_index,
                snapshot_id=idx + 1,
                control_token=episode_id,
            ).result(timeout=10.0)
            ack = CommitAckPayload(
                receipt_id=decided.receipt_id,
                commit_status=DirectReceiptStatus.Delivered,
                terminal=terminal,
                outcome_class=52,
                ascension=0,
                combat=True,
                reward=1.0 if terminal else 0.1,
                hp_target=0.0,
                episode_id=episode_id,
                step_index=step_index,
            )
            runtime.acknowledge_commit(
                ack,
                next_snapshot_id=0 if terminal else idx + 2,
                control_token=decided.control_token,
            )
    finally:
        runtime.close()

    pages = sorted(shard_dir.glob("*.p1v3page"))
    bin_sidecars = sorted(shard_dir.glob("*.p1v3page.rollout.bin"))
    json_sidecars = sorted(shard_dir.glob("*.p1v3page.rollout.json"))
    assert len(pages) >= 1
    assert len(bin_sidecars) == len(pages)
    assert len(json_sidecars) == 0

    source = Rl6LiveShardSource(
        shard_dir, vocabulary=vocabulary, require_committed=True, min_new_rows=8)
    ds, new_indices = source.refresh()
    assert ds is not None and len(new_indices) == 16
    ds.close()

    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(
            dataset_rows=8192, microbatch_rows=4, target_kl=0.0,
            learning_rate=3e-4, head_lr=1e-3, warmup_steps=4,
        ),
        device="cpu",
        seed=5,
        publish_dir=publish_dir,
        publish_every=1,
        grad_accum_steps=1,
        prefetch_workers=2,
        tight_buckets=True,
        async_publish=False,
    )
    trainer = Rl6LiveTrainer(config, vocabulary=vocabulary)
    summary = trainer.run_live(
        shard_root=shard_dir, vocabulary=vocabulary, steps=2,
        wall_seconds=30.0, poll_seconds=0.01, seed=5,
        fresh_only=True, min_new_rows=8, no_wrap=True)
    assert summary["steps"] == 2
    assert summary["rows"] == 8
    assert summary["policy_version"] >= 2
    assert trainer.optimizer_step == 2
    assert trainer.config.tight_buckets is True
    # Tail/stale/cleanup accounting is always present, even when zero.
    assert summary["dropped_tail_rows"] == 0
    assert summary["stale_pages_skipped"] == 0
    assert summary["stale_rows_skipped"] == 0
    assert summary["pages_cleaned"] == 0
    assert summary["live_shards"]["pages_cleaned"] == 0
    assert summary["bf16_allreduce_active"] is False


def test_live_static_rounds_account_for_dropped_tail_rows(tmp_path: Path):
    """A fixed-shape compiled round may only train whole rows_per_step slices;
    the unconsumed remainder must be reported, not silently lost."""
    from stpd.rl.rl6_runner import Rl6LiveConfig, Rl6LiveTrainer, Rl6TrainConfig

    fixture = write_fixture_run(tmp_path / "tail", rows=20, page_size=20,
                                trajectory_rows=4)
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(dataset_rows=8192, microbatch_rows=8,
                             target_kl=0.0, learning_rate=3e-4, head_lr=1e-3),
        device="cpu", seed=3, grad_accum_steps=1)
    trainer = Rl6LiveTrainer(config, vocabulary=fixture.vocabulary)
    # Force the torch.compile static-round branch without CUDA: 20 fresh rows
    # at rows_per_step=8 train two full rounds and leave a four-row tail.
    trainer.compiled = True
    summary = trainer.run_live(
        shard_root=fixture.root, vocabulary=fixture.vocabulary, steps=2,
        poll_seconds=0.01, seed=3, fresh_only=True, min_new_rows=1, no_wrap=True)
    assert summary["rows"] == 16
    assert summary["dropped_tail_rows"] == 4
    assert summary["live_shards"]["dropped_tail_rows"] == 4


def test_honest_pcie_40gb_roofline_ruler_and_tight_buckets_profile():
    """rl6-100m.toml and rl6_benchmark.py must report the real A100 PCIe 40GB
    HBM ceiling (1,555.2 / 1,377 GB/s) and support --tight-buckets."""
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_benchmark
        import run_profile
    finally:
        sys.path.remove(str(FASTCHAIN))

    assert float(A100_HBM_BYTES_PER_S) == pytest.approx(1.5552e12)
    assert float(A100_HBM_DELIVERABLE_BYTES_PER_S) == pytest.approx(1.377e12)

    loaded = run_profile.load_profile(FASTCHAIN / "rl6-100m.toml")
    rl6 = loaded["rl6"]["value"]
    assert rl6["a100_hbm_bytes_per_second"] == pytest.approx(1.5552e12)
    assert rl6["a100_hbm_deliverable_bytes_per_second"] == pytest.approx(1.377e12)
    assert rl6["sidecar_format"] == "bin"
    assert rl6["tight_buckets"] is True
    assert rl6["warmup_steps"] == 16
    assert rl6["prefetch_workers"] == 4
    assert rl6["direct_timeout_ms"] == 60000

    # Gate 1/2 with --tight-buckets shrinks the fixture bucket from 128x32 -> 48x16.
    gate1 = rl6_benchmark.run_inference_gate(
        model_arch="mfast_192", device_name="cpu", rows=4, microbatch=2,
        queue_depth=2, target_pct=80.0, tight_buckets=True)
    assert gate1["tight_buckets"] is True
    assert gate1["projected_hardware"] == "a100"
    assert gate1["scene_len"] < 128
    assert gate1["analytical_hbm_deliverable_util_pct"] > gate1["analytical_hbm_util_pct"]

    gate2 = rl6_benchmark.run_training_gate(
        model_arch="mfast_192", device_name="cpu", rows=8, microbatch=4,
        steps=1, world_size=1, rank=0, target_pct=80.0, ddp_requested=False,
        tight_buckets=True)
    assert gate2["tight_buckets"] is True
    assert gate2["scene_len"] < 128

    # Gate 3 reports physical A100 PCIe 40GB Roofline alongside ERR_NVGPUCTRPERM.
    gate3 = rl6_benchmark.run_system_gate(
        inference=gate1, training=gate2, profile=rl6,
        ncu_unavailable_reason="ERR_NVGPUCTRPERM")
    assert gate3["gpu_hbm_ncu_util_pct"] is None
    assert gate3["hbm_peak_bytes_per_s"] == pytest.approx(1.5552e12)
    assert gate3["hbm_deliverable_bytes_per_s"] == pytest.approx(1.377e12)
    assert gate3["physical_roofline_deliverable_util_pct"] >= gate3["physical_roofline_util_pct"]
    assert gate3["physical_roofline_capacity_rows_per_hour"] > 0.0
    assert (gate3["physical_roofline_deliverable_capacity_rows_per_hour"]
            < gate3["physical_roofline_capacity_rows_per_hour"])


def test_vectorized_derive_matches_reference_gae_and_discrete_lambda(tmp_path: Path):
    """Vectorized NumPy _derive() must match compute_gae_advantages + discrete_lambda_targets
    bit-for-bit across multi-chunk (>64 step) terminal trajectories."""
    from stpd.rl.rl6_heads import discrete_lambda_targets
    from stpd.rl.rl6_runner import (
        Rl6AdvantageConfig,
        Rl6ShardDataset,
        compute_gae_advantages,
        normalize_advantages,
        write_fixture_run,
    )

    fixture = write_fixture_run(tmp_path / "derive-parity", rows=80, page_size=40)
    adv_cfg = Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.99, combat_end_kappa=0.5)
    dataset = Rl6ShardDataset.from_directory(
        fixture.root, vocabulary=fixture.vocabulary, advantage=adv_cfg,
        require_committed=True)
    try:
        assert len(dataset.rows) == 80
        # Recompute reference GAE and discrete lambda targets per trajectory.
        grouped: dict[str, list[tuple[int, object]]] = {}
        for idx, row in enumerate(dataset.rows):
            grouped.setdefault(row.trajectory_id, []).append((idx, row))
        # Verify soft targets match discrete_lambda_targets for every trajectory.
        for sidecar in dataset.sidecars:
            for s_row in sidecar.rows:
                assert s_row.outcome_probs is not None
        ref_blended = torch.zeros(len(dataset.rows), dtype=torch.float32)
        ref_combat = torch.zeros(len(dataset.rows), dtype=torch.bool)
        for items in grouped.values():
            raw_rows = [
                dataset.sidecars[r.page_index].rows[r.page_row]
                for _, r in items
            ]
            rewards = torch.tensor([r.reward for r in raw_rows], dtype=torch.float32)
            values = torch.tensor([r.value for r in raw_rows], dtype=torch.float32)
            terms = torch.tensor([r.terminal for r in raw_rows], dtype=torch.bool)
            combats = torch.tensor([r.combat for r in raw_rows], dtype=torch.bool)
            last = raw_rows[-1]
            boot = 0.0 if last.terminal else dataset._tail_bootstrap_value(last, last.ascension)
            _, blended = compute_gae_advantages(
                rewards, values, terms, combats, config=adv_cfg, bootstrap_value=boot)
            raw_probs = torch.tensor([r.outcome_probs for r in raw_rows], dtype=torch.float32)
            for pos, (ds_idx, _) in enumerate(items):
                ref_blended[ds_idx] = blended[pos]
                ref_combat[ds_idx] = combats[pos]
            ds_hp = [dataset.rows[ds_idx].hp_target for ds_idx, _ in items]
            if raw_rows[0].combat:
                # Every row of one contiguous combat segment predicts the HP
                # after that fight: the segment's last row target.
                assert ds_hp == [raw_rows[-1].hp_target] * len(raw_rows)
            else:
                assert ds_hp == [row.hp_target for row in raw_rows]
            # Reconstruct the whole-episode soft TD with the frozen <=64-row
            # primitive, carrying each suffix's computed target as the next
            # segment's boundary.  This is equivalent to one continuous
            # recursion and proves the >64-step horizon is not truncated.
            soft = torch.empty_like(raw_probs)
            end = len(raw_rows)
            while end > 0:
                start = max(0, end - 64)
                if end == len(raw_rows):
                    if last.terminal:
                        b_prob, t_cls = None, last.outcome_class
                    else:
                        b_prob, t_cls = torch.tensor(last.boundary_probs), None
                else:
                    b_prob, t_cls = soft[end], None
                w_soft, w_adv = discrete_lambda_targets(
                    raw_probs[start:end], b_prob, terminal_class=t_cls,
                    gae_lambda=adv_cfg.gae_lambda, ascension=last.ascension)
                soft[start:end] = w_soft
                for offset in range(end - start):
                    ds_idx = items[start + offset][0]
                    assert torch.allclose(
                        torch.from_numpy(dataset._arr_outcome_soft[ds_idx]),
                        w_soft[offset], atol=1e-6)
                    assert dataset.outcome_advantage[ds_idx] == pytest.approx(
                        float(w_adv[offset]), abs=1e-6)
                end = start
        ref_norm, _ = normalize_advantages(ref_blended, ref_combat, adv_cfg)
        assert torch.allclose(
            torch.from_numpy(dataset._arr_advantages), ref_norm, atol=1e-6)
    finally:
        dataset.close()


def test_soft_td_target_carries_a_terminal_past_step_64(tmp_path: Path):
    """One real 80-row trajectory: row 0's soft TD target must still see the
    terminal at step 79, proving the old 64-row chunk boundary is gone."""
    from stpd.rl.rl6_heads import discrete_lambda_targets

    fixture = write_fixture_run(tmp_path / "long-episode", rows=80,
                                page_size=80, trajectory_rows=80)
    advantage = Rl6AdvantageConfig(norm="by_combat", gae_lambda=0.99,
                                   combat_end_kappa=0.5)
    dataset = Rl6ShardDataset.from_directory(
        fixture.root, vocabulary=fixture.vocabulary, advantage=advantage,
        require_committed=True)
    try:
        assert len(dataset.rows) == 80
        assert {row.trajectory_id for row in dataset.rows} == {
            "p000-t0"}
        raw_rows = dataset.sidecars[0].rows
        assert len(raw_rows) == 80 and raw_rows[-1].terminal
        soft = torch.from_numpy(dataset._arr_outcome_soft[0].copy())
        # The terminal class signal decays by 0.99**79 ~= 0.452, never zero.
        assert soft[raw_rows[-1].outcome_class] > 0.1
        assert not torch.allclose(
            soft, torch.tensor(raw_rows[0].outcome_probs, dtype=torch.float32))
        # The frozen primitive accepts at most 64 rows, so compose the exact
        # full-episode recursion in two segments: row 64's target is the
        # confirmed boundary for rows 0..63.  The old code restarted at each
        # chunk and lost exactly this signal.
        probs = torch.tensor([row.outcome_probs for row in raw_rows],
                             dtype=torch.float32)
        future, _ = discrete_lambda_targets(
            probs[64:], None, terminal_class=raw_rows[-1].outcome_class,
            gae_lambda=advantage.gae_lambda, ascension=raw_rows[-1].ascension)
        # The primitive sets its last row to the boundary; the live recursion
        # instead mixes r_{t+1}: q_63 = (1-lambda) p_64 + lambda q_64.
        tail = (1.0 - advantage.gae_lambda) * probs[64] \
            + advantage.gae_lambda * future[0]
        expected, expected_adv = discrete_lambda_targets(
            probs[:64], tail, gae_lambda=advantage.gae_lambda,
            ascension=raw_rows[-1].ascension)
        assert torch.allclose(soft, expected[0], atol=1e-6)
        assert dataset.outcome_advantage[0] == pytest.approx(
            float(expected_adv[0]), abs=1e-6)
    finally:
        dataset.close()


def test_hp_mask_rejects_a_combat_segment_cut_mid_fight(tmp_path: Path):
    """A completed combat segment propagates its post-fight HP (mask 1); a
    segment truncated at a non-terminal trajectory tail carries mask 0."""
    from stpd.p1.v3.batch import write_page

    page, vocabulary = build_fixture_page(
        10, ascension=10, floor=5, page_id="hp-segments")
    outcomes = fixture_outcome_distribution(ascension=10, floor=5)
    boundary = fixture_outcome_distribution(ascension=10, floor=5, bias=1)

    def row(trajectory: str, step: int, *, combat: bool, terminal: bool,
            boundary_probs: tuple[float, ...] | None = None) -> Rl6RolloutRow:
        return Rl6RolloutRow(
            trajectory_id=trajectory, step=step, action=step % 4,
            old_logp=-1.0, reward=0.25 if terminal else 0.0, value=0.0,
            terminal=terminal, combat=combat,
            outcome_class=49 if terminal else 0,
            hp_target=10.0 + step, outcome_probs=outcomes,
            boundary_probs=boundary_probs, natural_problem=None,
            problem=False, weight=1.0, policy_version=1, ascension=10)

    rows = [
        row("t0", 0, combat=True, terminal=False),
        row("t0", 1, combat=True, terminal=False),
        row("t0", 2, combat=True, terminal=False),
        row("t0", 3, combat=False, terminal=False),
        row("t0", 4, combat=True, terminal=False),
        row("t0", 5, combat=True, terminal=False),
        row("t0", 6, combat=True, terminal=False, boundary_probs=boundary),
        row("t1", 0, combat=True, terminal=False),
        row("t1", 1, combat=True, terminal=False),
        row("t1", 2, combat=True, terminal=True),
    ]
    sidecar = Rl6RolloutSidecar(
        page_id=page.page_id, page_sha256=page.page_sha256.hex(),
        vocab_digest=vocabulary.digest, policy_version=1, rows=rows)
    directory = tmp_path / "hp-shards"
    directory.mkdir()
    page_path = write_page(page, directory / "page-hp.p1v3")
    page_path.with_suffix(".rollout.json").write_text(
        json.dumps(sidecar.to_json(), sort_keys=True))
    dataset = Rl6ShardDataset.from_directory(
        directory, vocabulary=vocabulary, require_committed=True)
    try:
        dataset_rows = dataset.rows
        # t0's first combat segment ends before non-combat step 3.
        assert [row.hp_target for row in dataset_rows[0:3]] == [12.0] * 3
        assert [row.hp_valid for row in dataset_rows[0:3]] == [True] * 3
        assert dataset_rows[3].hp_valid is True
        # t0's last combat segment is cut by the non-terminal tail.
        assert [row.hp_valid for row in dataset_rows[4:7]] == [False] * 3
        # t1 terminates on its combat row: the segment is complete.
        assert [row.hp_valid for row in dataset_rows[7:10]] == [True] * 3
        assert [row.hp_target for row in dataset_rows[7:10]] == [12.0] * 3
        prepared = dataset.batch(list(range(10)))
        assert prepared.targets.hp_mask.tolist() == [
            True, True, True, True, False, False, False, True, True, True]
    finally:
        dataset.close()


def test_live_source_drops_stale_pages_and_fast_forwards_backlog(tmp_path: Path):
    """drop_stale_pages and fast_forward_backlog must skip old policy_version
    pages without losing fresh pages or breaking page_id deduplication."""
    from stpd.p1.rl6_inference import Rl6InferenceRuntime
    from stpd.p1.v3.transport import CommitAckPayload, DirectReceiptStatus
    from stpd.rl.rl6_runner import Rl6LiveShardSource, build_fixture_page

    shard_dir = tmp_path / "stale-shards"
    page, vocabulary = build_fixture_page(8, page_id="stale-seed")
    frames = [page.row(i) for i in range(8)]
    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        shard_dir=shard_dir, require_commit_ack=True,
        max_batch_rows=4, max_wait_ms=1.0,
        episode_chunk_steps=4, sidecar_format="bin",
        policy_version=0,
    )
    try:
        # Emit 4 pages across policy versions 0, 0, 2, 4 (4 rows each = 16 rows).
        versions = (0, 0, 2, 4)
        for ep, ver in enumerate(versions, start=1):
            runtime.policy_version = ver
            for step in range(4):
                terminal = step == 3
                dec = runtime.process(
                    frames[step], snapshot_id=ep * 10 + step + 1,
                    control_token=ep, episode_id=f"ep-{ep}", step_index=step)
                ack = CommitAckPayload(
                    receipt_id=dec.receipt_id,
                    commit_status=DirectReceiptStatus.Delivered,
                    terminal=terminal, outcome_class=0, ascension=0,
                    combat=True, reward=1.0 if terminal else 0.0,
                    hp_target=0.0, episode_id=ep, step_index=step)
                runtime.acknowledge_commit(
                    ack, next_snapshot_id=0 if terminal else ep * 10 + step + 2,
                    control_token=dec.control_token)
            runtime.flush()
    finally:
        runtime.close()

    # 1. drop_stale_pages(min_policy_version=2) skips the two v0 pages (8 rows).
    source = Rl6LiveShardSource(
        shard_dir, vocabulary=vocabulary, require_committed=True, min_new_rows=1)
    skipped_pages, skipped_rows = source.drop_stale_pages(2)
    assert skipped_pages == 2
    assert skipped_rows == 8
    ds, new_idx = source.refresh()
    assert ds is not None and len(new_idx) == 8
    assert all(row.policy_version >= 2 for row in ds.rows)
    ds.close()

    # 2. fast_forward_backlog(keep_rows=4) drops the oldest 3 pages, keeping freshest 4 rows.
    source2 = Rl6LiveShardSource(
        shard_dir, vocabulary=vocabulary, require_committed=True, min_new_rows=1)
    ff_pages, ff_rows = source2.fast_forward_backlog(keep_rows=4)
    assert ff_pages == 3
    assert ff_rows == 12
    ds2, new_idx2 = source2.refresh()
    assert ds2 is not None and len(new_idx2) == 4
    assert all(row.policy_version == 4 for row in ds2.rows)
    ds2.close()


def test_workers_per_core_launch_plan_and_benchmark_shape_override(tmp_path: Path):
    """workers_per_core=4 must oversubscribe C# workers onto physical cores while
    keeping Slurm --cpus-per-task at physical cores_per_node and scaling max_connections."""
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_benchmark
        import rl6_launch
        import run_profile
    finally:
        sys.path.remove(str(FASTCHAIN))

    loaded = run_profile.load_profile(
        FASTCHAIN / "rl6-100m.toml",
        overrides=["rl6.workers_per_node=16", "rl6.workers_per_core=4",
                   "rl6.env_cores=416", "rl6.max_wait_ms=5.0",
                   "rl6.max_policy_lag=2"])
    rl6 = loaded["rl6"]["value"]
    assert rl6["workers_per_core"] == 4
    assert rl6["max_wait_ms"] == pytest.approx(5.0)
    assert rl6["poll_seconds"] == pytest.approx(0.25)
    assert rl6["max_policy_lag"] == 2

    site = {
        "work_root": str(tmp_path / "runs"),
        "src_dir": str(ROOT),
        "python": sys.executable,
        "env_partition": "cpu-fast",
        "gpu_types": {"A100-40": {"partition": "gpu", "gres": "a100"}},
    }
    plan = rl6_launch.build_rl6_launch_plan(
        loaded, site, tmp_path / "run-wpc4", runtag="wpc4",
        card_type="A100-40", cards=3, env_cores=416, dry_run=True)
    assert plan["env_nodes"] == 26
    assert plan["env_cores"] == 416
    assert plan["env_cores_per_node"] == 16
    assert plan["env_workers_per_core"] == 4
    assert plan["env_workers_per_node"] == 64
    assert plan["env_workers"] == 1664
    assert plan["seed_stride"] == 1664
    assert "--cpus-per-task=16" in plan["commands"]["env"]
    inf_cmd = plan["roles_by_name"]["rl6-inference"]["command"]
    assert "--max-wait-ms" in inf_cmd and "5" in inf_cmd
    assert "--max-connections" in inf_cmd and "3328" in inf_cmd
    lrn_cmd = plan["roles_by_name"]["rl6-learner"]["command"]
    assert "--max-policy-lag" in lrn_cmd and "2" in lrn_cmd
    env_text = rl6_launch.job_env(plan)
    assert "FC_RL6_MAX_CONNECTIONS=3328" in env_text
    assert "FC_RL6_ENV_WORKERS_PER_NODE=64" in env_text
    assert "FC_RL6_ENV_WORKERS_PER_CORE=4" in env_text

    # Benchmark --scene-len / --action-len overrides align Gate 1/2 to real 96x16.
    gate1 = rl6_benchmark.run_inference_gate(
        model_arch="mfast_192", device_name="cpu", rows=4, microbatch=2,
        queue_depth=2, target_pct=80.0, tight_buckets=True,
        scene_len_override=96, action_len_override=16)
    assert gate1["scene_len"] == 96
    assert gate1["action_len"] == 16
    gate2 = rl6_benchmark.run_training_gate(
        model_arch="mfast_192", device_name="cpu", rows=8, microbatch=4,
        steps=1, world_size=1, rank=0, target_pct=80.0, ddp_requested=False,
        tight_buckets=True, scene_len_override=96, action_len_override=16)
    assert gate2["scene_len"] == 96
    assert gate2["action_len"] == 16


def test_rope_table_lookup_exact_parity_and_state_dict_unchanged():
    """Pre-computed RoPE lookup tables must match _rope_cos_sin to <= 1e-6 and
    never leak into state_dict (checkpoint compatibility frozen)."""
    from stpd.p1.rl6_model import Rl6MFast, Rl6ModelConfig, _rope_cos_sin

    model = Rl6MFast(Rl6ModelConfig.mfast_192())
    state_keys = set(model.state_dict().keys())
    assert "rope_cos_table" not in state_keys
    assert "rope_sin_table" not in state_keys

    positions = torch.tensor([[0, 1, 5, 17, 128, 999], [0, 0, 3, 42, 255, 2048]])
    pos_mask = torch.tensor([[False, True, True, False, True, True],
                             [False, True, False, True, True, True]])
    ref_cos, ref_sin = _rope_cos_sin(
        positions, pos_mask, model.layers[0].rope_inverse, torch.float32)
    lut_cos, lut_sin = model._rope_table_lookup(positions, pos_mask, torch.float32)
    assert torch.allclose(lut_cos, ref_cos, atol=1e-6, rtol=0.0)
    assert torch.allclose(lut_sin, ref_sin, atol=1e-6, rtol=0.0)
    # Masked tokens (pos_mask=False) get exact identity rotation (cos=1, sin=0).
    assert torch.equal(lut_cos[0, 0], torch.ones_like(lut_cos[0, 0]))
    assert torch.equal(lut_sin[0, 0], torch.zeros_like(lut_sin[0, 0]))
    assert torch.equal(lut_cos[0, 3], torch.ones_like(lut_cos[0, 3]))
    assert torch.equal(lut_sin[0, 3], torch.zeros_like(lut_sin[0, 3]))


def test_stage3_65k_profile_episode_chunk_and_launch_plumbing(tmp_path: Path):
    """The approved 65,536-row sweet spot round-trips through the profile,
    the DHR1 CLI, the learner CLI and the generated job environment."""
    from stpd.p1.inference_service import rl6_dhr1_parser
    from stpd.rl.rl6_runner import build_parser
    from stpd.rl.rl6_trainer import Rl6TrainConfig

    cfg = Rl6TrainConfig(
        dataset_rows=65536, microbatch_rows=2048, learning_rate=3.0e-4,
        head_lr=8.0e-4, warmup_steps=64, decay_mode="none")
    assert cfg.dataset_rows == 65536

    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_launch
        import run_profile
    finally:
        sys.path.remove(str(FASTCHAIN))

    loaded = run_profile.load_profile(FASTCHAIN / "rl6-stage3.toml")
    rl6 = loaded["rl6"]["value"]
    assert rl6["model"] == "mfast_192"
    assert rl6["character"] == "Defect" and rl6["ascensions"] == "A0"
    assert rl6["batch_rows"] == 65536
    assert rl6["microbatch_rows"] == 2048
    assert rl6["grad_accum_steps"] == 16
    assert rl6["min_batch_rows"] == 65536
    assert rl6["episode_chunk_steps"] == 32
    assert rl6["env_cores"] == 416 and rl6["workers_per_core"] == 4
    assert rl6["max_batch_rows"] == 512
    assert rl6["max_wait_ms"] == pytest.approx(8.0)
    assert rl6["poll_seconds"] == pytest.approx(0.15)
    assert rl6["max_policy_lag"] == 6
    assert rl6["learning_rate"] == pytest.approx(3.0e-4)
    assert rl6["head_lr"] == pytest.approx(8.0e-4)
    assert rl6["warmup_steps"] == 64
    assert rl6["decay_mode"] == "none"
    assert rl6["ema_decay"] == pytest.approx(0.997)
    assert rl6["noncombat_log_barrier"] == pytest.approx(0.005)
    assert rl6["local_shards"] is True
    assert rl6["cleanup_consumed_shards"] is True
    assert rl6["local_publish"] is True
    assert rl6["bf16_allreduce"] is True
    assert rl6["distillation_enabled"] is False
    assert rl6["replay_problem_weight"] == pytest.approx(2.0)
    assert rl6["problem_replay_weight"] == pytest.approx(1.0)
    assert rl6["save_starts_share"] == pytest.approx(0.5)
    assert rl6["died_later_weight"] == pytest.approx(0.5)
    assert rl6["uses_per_save"] == 8
    assert rl6["greedy_worker_fraction"] == pytest.approx(0.02)
    assert rl6["episode_log"] == "rl6-episodes.jsonl"
    assert rl6["milestone_every"] == 500
    assert rl6["keep_recent"] == 8

    site = {
        "work_root": str(tmp_path / "runs"),
        "src_dir": str(ROOT),
        "python": sys.executable,
        "env_partition": "cpu-fast",
        "gpu_types": {"A100-40": {"partition": "gpu", "gres": "a100"}},
    }
    plan = rl6_launch.build_rl6_launch_plan(
        loaded, site, tmp_path / "run-stage3", runtag="stage3",
        card_type="A100-40", cards=3, env_cores=416, dry_run=True)
    inf_cmd = plan["roles_by_name"]["rl6-inference"]["command"]
    lrn_cmd = plan["roles_by_name"]["rl6-learner"]["command"]
    assert inf_cmd[inf_cmd.index("--episode-chunk-steps") + 1] == "32"
    assert inf_cmd[inf_cmd.index("--model") + 1] == "MFast-192"
    assert lrn_cmd[lrn_cmd.index("--dataset-rows") + 1] == "65536"
    assert lrn_cmd[lrn_cmd.index("--microbatch-rows") + 1] == "2048"
    assert lrn_cmd[lrn_cmd.index("--grad-accum-steps") + 1] == "16"
    assert "--ema-warmup" in lrn_cmd
    env_text = rl6_launch.job_env(plan)
    assert "FC_RL6_LOCAL_SHARDS=1" in env_text
    assert "FC_RL6_CLEANUP_CONSUMED_SHARDS=1" in env_text
    assert "FC_RL6_LOCAL_PUBLISH=1" in env_text
    assert "FC_RL6_EPISODE_CHUNK_STEPS=32" in env_text

    # Every emitted inference/learner flag must be accepted by its real parser.
    assert rl6_dhr1_parser().parse_args(
        ["--shard-dir", str(tmp_path / "shards"), "--episode-chunk-steps", "32"]
    ).episode_chunk_steps == 32
    parser = build_parser()
    idx = lrn_cmd.index("stpd.rl.rl6_runner") + 1
    parsed = parser.parse_args(lrn_cmd[idx:])
    assert parsed.dataset_rows == 65536
    assert parsed.microbatch_rows == 2048
    assert parsed.grad_accum_steps == 16
    assert parsed.ema_warmup is True
    assert parsed.milestone_every == 500
    # The post-window benchmark pins the profile's actual model.
    bench = rl6_launch.benchmark_command(
        FASTCHAIN / "rl6-stage3.toml", tmp_path / "bench",
        tmp_path / "evidence.json", device="cpu", rows=4,
        model_arch="mfast_192")
    assert bench[bench.index("--model") + 1] == "mfast_192"


def test_health_reads_the_gpu_job_active_shard_and_publish_dirs(tmp_path: Path):
    """gpu.sh relocates shards/weights per job; health must read the recorded
    effective roots, not the empty persistent profile directories."""
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_launch
    finally:
        sys.path.remove(str(FASTCHAIN))

    run = tmp_path / "run"
    run.mkdir()
    shards = tmp_path / "shm-shards"
    shards.mkdir()
    (shards / "page-000.p1v3page").write_bytes(b"page")
    publish = tmp_path / "shm-publish"
    publish.mkdir()
    (publish / "latest.json").write_text(json.dumps({"policy_version": 7}))
    (run / "rl6-active-shard-dir").write_text(str(shards) + "\n")
    (run / "rl6-active-publish-dir").write_text(str(publish) + "\n")
    config = {"shard_dir": str(run / "shards"),
              "publish_dir": str(run / "published"),
              "socket_path": str(run / "dhr1.sock")}
    status = rl6_launch.health(run, config)
    assert status["shards"]["pages"] == 1
    assert status["policy"]["version"] == 7

    # A missing marker keeps the exact profile/default behaviour.
    (run / "rl6-active-shard-dir").unlink()
    (run / "rl6-active-publish-dir").unlink()
    fallback = rl6_launch.health(run, config)
    assert fallback["shards"]["pages"] == 0
    assert fallback["policy"]["version"] is None


def test_milestone_dir_receives_full_checkpoints_and_bf16_summary(tmp_path: Path):
    """A persistent --milestone-dir keeps the milestone flag; the hot root gets
    the same full weights but stays prunable (no MILESTONE lock file)."""
    from stpd.rl.rl6_runner import Rl6LiveConfig, Rl6LiveTrainer, Rl6TrainConfig

    fixture = write_fixture_run(tmp_path / "milestone", rows=8, page_size=8,
                                trajectory_rows=4)
    hot = tmp_path / "published-hot"
    milestone = tmp_path / "published-milestone"
    config = Rl6LiveConfig(
        model_arch="mfast_192",
        train=Rl6TrainConfig(
            dataset_rows=8192, microbatch_rows=4, target_kl=0.0,
            learning_rate=3e-4, head_lr=1e-3),
        device="cpu", publish_dir=str(hot), milestone_dir=str(milestone),
        publish_every=1, milestone_every=1, async_publish=False)
    trainer = Rl6LiveTrainer(config, vocabulary=fixture.vocabulary)
    dataset = fixture.dataset()
    try:
        summary = trainer.run(dataset=dataset, rows=8, steps=1)
    finally:
        dataset.close()
    assert summary["milestone_dir"] == str(milestone)
    assert summary["bf16_allreduce_active"] is False
    version = summary["published_version"]
    assert version >= 1
    hot_dir = hot / "versions" / f"rl6-{version:08d}"
    assert (hot_dir / "checkpoint.safetensors").is_file()
    assert not (hot_dir / "MILESTONE").is_file()
    milestone_dir = milestone / "versions" / f"rl6-{version:08d}"
    assert (milestone_dir / "checkpoint.safetensors").is_file()
    assert (milestone_dir / "MILESTONE").is_file()
    # The hot directory's latest record still points at the same weights.
    latest = json.loads((hot / "latest.json").read_text())
    assert latest["policy_version"] == version
    assert latest["milestone"] is False


def test_cleanup_consumed_shards_unlinks_retired_pages_safely(tmp_path: Path):
    """cleanup_consumed=True must keep active round pages on disk and only unlink
    prior-round (already closed) pages + sidecars when unlink_retired() runs."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    page, vocabulary = build_fixture_page(4, page_id="rl6-clean-vocab")
    frames = [page.row(i) for i in range(4)]

    runtime = Rl6InferenceRuntime(
        "MFast-192", device="cpu", vocabulary=vocabulary,
        shard_dir=shard_dir, require_commit_ack=True,
        max_batch_rows=4, max_wait_ms=1.0,
        episode_chunk_steps=4, sidecar_format="bin",
        policy_version=1,
    )

    def emit_episode(ep: int) -> list[Path]:
        runtime.policy_version = ep
        for step in range(4):
            terminal = step == 3
            dec = runtime.process(
                frames[step], snapshot_id=ep * 10 + step + 1,
                control_token=ep, episode_id=f"ep-{ep}", step_index=step)
            ack = CommitAckPayload(
                receipt_id=dec.receipt_id,
                commit_status=DirectReceiptStatus.Delivered,
                terminal=terminal, outcome_class=0, ascension=0,
                combat=True, reward=1.0 if terminal else 0.0,
                hp_target=0.0, episode_id=ep, step_index=step)
            runtime.acknowledge_commit(
                ack, next_snapshot_id=0 if terminal else ep * 10 + step + 2,
                control_token=dec.control_token)
        runtime.flush()
        return sorted(shard_dir.glob("*.p1v3page"))

    try:
        pages1 = emit_episode(1)
        assert len(pages1) == 1
        p1 = pages1[0]
        s1 = Path(f"{p1}.rollout.bin")
        assert p1.exists() and s1.exists()

        source = Rl6LiveShardSource(
            shard_dir, vocabulary=vocabulary, require_committed=True,
            min_new_rows=1, cleanup_consumed=True)
        ds1, new1 = source.refresh()
        assert ds1 is not None and len(new1) == 4
        # Round 1 is still active: unlink_retired() must NOT delete p1/s1 yet.
        assert source.unlink_retired() == 0
        assert p1.exists() and s1.exists()

        # Round 2 ingests p2, closing ds1 and queueing p1/s1 for retirement.
        pages2 = emit_episode(2)
        p2 = next(p for p in pages2 if p != p1)
        s2 = Path(f"{p2}.rollout.bin")
        ds2, new2 = source.refresh()
        assert ds2 is not None and len(new2) == 4
        assert source.unlink_retired() == 1
        assert not p1.exists() and not s1.exists()
        assert p2.exists() and s2.exists()
        assert source.pages_cleaned == 1
        ds2.close()
    finally:
        runtime.close()


def test_operator_floor_is_an_honest_eighty_percent_gate_with_ncu_denied():
    """With ERR_NVGPUCTRPERM, a real CUDA operator floor is the measured ruler:
    passing means >=80% of the card's physical floor and >=100M rows/h, not a
    fabricated HBM percentage."""
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_benchmark
    finally:
        sys.path.remove(str(FASTCHAIN))

    rate = 100_000_000.0 / 3600.0
    capacity = rate / 0.60
    inference = {
        "model_arch": "mfast_192", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0,
        "computing_flops_per_row": 312.0e12 / capacity,
        "inference_bytes_per_row": 1.0e6,
        "admitted_bytes_per_row": 1.0e6,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "analytical_estimate", "admitted": False},
    }
    training = {
        "model_arch": "mfast_192", "rows_per_second": rate,
        "rows_per_hour": rate * 3600.0, "world_size": 2, "ddp_active": True,
        "computing_flops_per_row": 2 * 312.0e12 / capacity,
        "training_bytes_per_row": 1.0e7,
        "admitted_bytes_per_row": 1.0e7,
        "evidence_kind": "measured_cuda",
        "hbm_evidence": {"kind": "analytical_estimate", "admitted": False},
    }
    evidence = {
        "kind": "measured_concurrent_1i2t", "window_seconds": 3600.0,
        "successful_optimizer_td_rows": 100_000_000,
        "commit_ack_delivered": 100_000_000,
        "env_core_ms": 0.5, "env_cpu_source": "proc_stat_worker_cpu",
        "env_cores": 416, "nic_counter_source": "sysfs_delta",
        "nic_peak_dir_bytes_per_s": rate * 4096.0 * 1.1,
        "training_rows_per_second": rate,
    }
    profile = {
        "target_roofline_pct": 80.0, "reference_rows_per_hour": 1e8,
        "env_cores": 416.0, "target_env_core_ms": 5.0,
        "wire_bytes_per_row": 4096.0,
    }
    floor = {
        "device": "cuda:0", "measured_step_ms": 5.0,
        "two_card_floor_rows_per_hour": 120_000_000.0,
    }
    report = rl6_benchmark.run_system_gate(
        inference=inference, training=training, profile=profile,
        evidence=evidence, ncu_unavailable_reason="ERR_NVGPUCTRPERM",
        operator_floor=floor)
    expected = 100.0 * 100_000_000.0 / 120_000_000.0
    assert report["operator_floor_util_pct"] == pytest.approx(expected)
    assert report["operator_floor_source"] == "measured_operator_floor_cuda"
    assert report["hardware_roofline_util_pct"] == pytest.approx(expected)
    assert report["hardware_tightest_bound"] == "operator_floor_pct"
    assert report["reference_cleared"] is True
    assert report["verdict"] == "ADMITTED" and report["passed"] is True

    # Without the permission waiver, the same floor can never admit the gate.
    no_waiver = rl6_benchmark.run_system_gate(
        inference=inference, training=training, profile=profile,
        evidence=evidence, operator_floor=floor)
    assert no_waiver["operator_floor_util_pct"] is None
    assert no_waiver["passed"] is False


def test_collision_free_worker_seed_stream_and_operator_floor():
    """Worker seeds must be strictly injective across (seed_start, worker_slot,
    attempt, episode_index) and operator_floor must report valid hardware metrics."""
    sys.path.insert(0, str(FASTCHAIN))
    try:
        import rl6_benchmark
        import rl6_launch
    finally:
        sys.path.remove(str(FASTCHAIN))

    seen: set[str] = set()
    for seed_start in (0, 1, 10):
        for slot in (0, 1, 2, 10, 11, 100, 101, 1663):
            for attempt in (1, 2, 10):
                base = rl6_launch.format_rl6_worker_seed(seed_start, slot, attempt)
                assert base.isalnum() and base == base.upper()
                for ep in (0, 1, 2, 10, 11, 100):
                    full = base if ep == 0 else f"{base}{ep}"
                    assert full not in seen, f"seed collision: {full}"
                    seen.add(full)

    floor = rl6_benchmark.measure_operator_floor(
        model_arch="mfast_192", device_name="cpu", microbatch=4,
        scene_len=48, action_len=16, iters=2, warmup=1, measured_step_ms=10.0)
    assert floor["stream_hbm_gbps"] > 0.0
    assert floor["hardware_floor_ms"] > 0.0
    assert floor["two_card_floor_rows_per_hour"] > 0.0
    assert floor["hardware_floor_efficiency_pct"] > 0.0
