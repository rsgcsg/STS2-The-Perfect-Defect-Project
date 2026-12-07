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
    Rl6LiveConfig,
    Rl6LiveShardSource,
    Rl6LiveTrainer,
    Rl6RolloutSidecar,
    Rl6ShardDataset,
    Rl6TrainConfig,
    build_fixture_page,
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
            + m._gather_roles(entity_hidden, b.action_dst_idx, m.absent_target)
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
    assert gate1["projected_hardware"] == "A100-PCIe-40GB-BF16"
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
