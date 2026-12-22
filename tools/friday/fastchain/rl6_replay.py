"""Independent mixed-shape PPO calibration. Fixtures never enter live training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from stpd.p1.rl6_forward import BucketSpec
from stpd.rl.rl6_hardware import current
from stpd.rl.rl6_runner import (
    Rl6LiveTrainer,
    build_parser,
    ppo_live_config,
    write_fixture_run,
)
from stpd.rl6_native.learner_source import WIDE_TAIL_ROWS, eager_row_limit
from stpd.rl6_native.service import NATIVE_ACTION_CAPACITY, NATIVE_SCENE_CAPACITY


def trace(root: Path):
    ranks = [
        [
            json.loads(line)
            for line in (root / f"rl6-steps-rank{rank}.jsonl").read_text().splitlines()
        ]
        for rank in range(2)
    ]
    buckets = BucketSpec.tight(short_scenes=True, action_bucket_8=True)
    paired = []
    last = 0
    for index, (a, b) in enumerate(zip(*ranks, strict=True), 1):
        if any(
            type(r["stepped"]) is not bool
            or type(r["kl_gate_triggered"]) is not bool
            or r["stepped"] == r["kl_gate_triggered"]
            for r in (a, b)
        ):
            raise ValueError("invalid optimizer outcome")
        if a["step"] != index or any(
            a[k] != b[k]
            for k in ("step", "policy_version", "stepped", "kl_gate_triggered")
        ):
            raise ValueError(f"unpaired step {index}")
        if any(not math.isfinite(rec["t"]) for rec in (a, b)):
            raise ValueError("nonfinite timestamp")
        end = max(a["t"], b["t"])
        if not math.isfinite(end) or end <= last:
            raise ValueError("invalid completion time")
        last = end
        if index == 1:
            warm = end + 120
        if end < warm:
            continue
        if not paired:
            start = end
        pair = []
        for rec in (a, b):
            shapes = [
                tuple(map(int, label.split("x")))
                for label in rec["shm_microbatch_shapes"]
            ]
            if (
                rec["rows"] != 32768
                or any(
                    (s not in buckets.scene and not buckets.scene[-1] < s <= NATIVE_SCENE_CAPACITY)
                    or (n not in buckets.action
                        and not buckets.action[-1] < n <= NATIVE_ACTION_CAPACITY)
                    for s, n in shapes
                )
            ):
                raise ValueError("unexpected bucket or accumulation")
            # Older traces had exactly 16 full groups. Preserve their digest.
            sizes = rec.get("shm_microbatch_rows", [2048] * 16)
            if (not isinstance(sizes, list) or len(sizes) != len(shapes)
                    or any(type(n) is not int for n in sizes) or sum(sizes) != rec["rows"]):
                raise ValueError("unexpected group sizes")
            entries = []
            offset = 0
            tile = []
            regular = False
            for (s, a), rows in zip(shapes, sizes, strict=True):
                if not 0 < rows <= 2048 - offset % 2048:
                    raise ValueError("invalid group size")
                # Preserve historical unsplit traces up to the old capacities.
                legacy = rows == 2048 and s <= 384 and a <= 256
                narrow = s <= 256 and a <= 64
                if regular and narrow and rows >= WIDE_TAIL_ROWS:
                    raise ValueError("invalid group size")
                if rows >= WIDE_TAIL_ROWS:
                    if tile or rows % WIDE_TAIL_ROWS or (
                            not legacy and not narrow and rows > eager_row_limit(s, a)):
                        raise ValueError("invalid group size")
                else:
                    tile.append((s, a, rows))
                    if (offset + rows) % WIDE_TAIL_ROWS == 0:
                        limit = eager_row_limit(max(x for x, _, _ in tile),
                                                max(y for _, y, _ in tile))
                        if any(n != limit for _, _, n in tile):
                            raise ValueError("invalid group size")
                        tile.clear()
                offset += rows
                regular = narrow and rows >= WIDE_TAIL_ROWS and offset % 2048 != 0
                entries.append((s, a) if rows == 2048 else (s, a, rows))
            pair.append(entries)
        paired.append(pair)
    if len(paired) < 2 or last - start < 720:
        raise ValueError("need 720 seconds after warm-up")
    return paired[1:]


def recipe(plan):
    (learner,) = (role for role in plan["roles"] if role["role"] == "rl6-learner")
    command = learner["command"]
    args = build_parser().parse_args(command[command.index("stpd.rl.rl6_runner") + 1 :])
    cfg = ppo_live_config(args)
    if (cfg.train.microbatch_rows, cfg.grad_accum_steps, cfg.model_arch) != (
        2048,
        16,
        "mfast_192",
    ):
        raise ValueError("trace requires 2048 x 16 x 2 MFast-192")
    return replace(cfg, publish_dir=None, milestone_dir=None)


def fixture_config(plan):
    # Synthetic old_logp is unrelated to the actor. Like Gate 2, time full
    # optimizer work, never a series of cheap KL skips. No publisher exists.
    cfg = recipe(plan)
    return replace(cfg, train=replace(cfg.train, target_kl=0.0))


def fixture_batches(dataset, indices, pairs, rank, *, pin_memory):
    # The fixture uses the same CPU rows throughout. Keep immutable host
    # tensors outside the reusable slot pool. Each use still performs H2D.
    result = {}
    for shape in sorted({shape for pair in pairs for shape in pair[rank]}):
        s, n = shape[:2]
        selected = indices if len(shape) == 2 else indices[:shape[2]]
        if len(shape) == 3 and len(selected) != shape[2]:
            raise ValueError("incomplete fixture group")
        dataset.bucket_spec = BucketSpec(scene=(s,), action=(n,))
        batch = dataset.batch(selected, pin_memory=pin_memory)
        if (batch.batch.scene_len, batch.batch.action_len) != (s, n):
            raise ValueError("fixture shape mismatch")
        result[shape] = batch
    return result


def run(plan, pairs, root):
    began = time.monotonic()
    cfg = fixture_config(plan)

    def progress(phase, completed=0, timed_seconds=0.0):
        print(
            json.dumps(
                {
                    "phase": phase,
                    "rank": cfg.rank,
                    "completed": completed,
                    "total": len(pairs),
                    "timed_seconds": timed_seconds,
                    "wall_seconds": time.monotonic() - began,
                    "evidence": "incomplete",
                    "phase2_released": False,
                }
            ),
            flush=True,
        )

    if cfg.world_size != 2 or torch.cuda.device_count() != 2:
        raise ValueError("expose only the two learner GPUs to torchrun")
    gpu = torch.cuda.get_device_properties(cfg.rank)
    current().check(gpu.name, gpu.total_memory)
    fixture = write_fixture_run(root, rows=4096, page_size=64)
    dataset = fixture.dataset()
    indices = dataset.rank_indices(cfg.rank, 2)[:2048]
    if len(indices) != 2048:
        raise ValueError("incomplete fixture")
    trainer = Rl6LiveTrainer(cfg, vocabulary=fixture.vocabulary)
    try:
        progress("building_host_batches")
        cached = fixture_batches(dataset, indices, pairs, cfg.rank, pin_memory=True)
        progress("compile")
        if cfg.compile_model:
            trainer.warmup_compile()
        elapsed = 0.0
        updates = 0
        seen = set()
        # First exposure of every paired shape sequence that adds a new bucket
        # is warm-up only. Both ranks use the same global sequence of calls.
        warm = []
        for pair in pairs:
            keys = {(r, shape) for r in (0, 1) for shape in pair[r]}
            if keys - seen:
                warm.append(pair)
                seen.update(keys)
        for i, pair in enumerate(warm + pairs):
            if i == 0:
                progress("warmup")
            if i == len(warm):
                progress("timing")
            batches = [cached[shape] for shape in pair[cfg.rank]]
            torch.cuda.synchronize(trainer.device)
            torch.distributed.barrier()
            start = time.perf_counter()
            stats = trainer.step_ppo(batches, publish=False)
            torch.cuda.synchronize(trainer.device)
            dt = torch.tensor(
                time.perf_counter() - start, device=trainer.device, dtype=torch.float64
            )
            torch.distributed.all_reduce(dt, op=torch.distributed.ReduceOp.MAX)
            if i >= len(warm):
                elapsed += dt.item()
                updates += int(stats["stepped"])
                completed = i - len(warm) + 1
                if completed == 1 or completed % 20 == 0:
                    progress("timing", completed, elapsed)
        if updates != len(pairs) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("incomplete optimizer timing")
        return {
            "seconds": elapsed,
            "warmup_steps": len(warm),
            "device_name": gpu.name,
            "total_bytes": gpu.total_memory,
            "successful_updates": updates,
            "fixture_optimizer_rows_h": updates * 65536 * 3600 / elapsed,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(trainer.device),
        }
    finally:
        trainer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    pairs = trace(args.source)
    plan = json.loads(args.plan.read_text())
    cfg = recipe(plan)
    os.environ.setdefault("FC_RL6_HARDWARE", plan["rl6"]["hardware"])
    if (
        plan["rl6"]["hardware"] != current().name
        or not plan["checks"]
        or not all(c["ok"] for c in plan["checks"])
    ):
        raise ValueError("invalid target plan")
    counts = Counter("x".join(map(str, shape)) for p in pairs for shapes in p for shape in shapes)
    result = {
        "device": current().name,
        "model": cfg.model_arch,
        "steps": len(pairs),
        "buckets": counts,
        "trace_sha256": hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
        "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "evidence": "trace_only",
        "live_target_kl": cfg.train.target_kl,
        "fixture_target_kl": fixture_config(plan).train.target_kl,
        "phase2_released": False,
    }
    if args.execute:
        with tempfile.TemporaryDirectory() as tmp:
            result.update(
                run(plan, pairs, Path(tmp)),
                evidence="fixture_h2d_and_update",
                rank=int(os.environ["RANK"]),
            )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
