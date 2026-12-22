"""Production R20 single-GPU-owner native inference service entrypoint.

Wires Track A's C++17 multi-shard DHR1 gateway (:class:`Gateway`) directly to
Track B's single GPU owner (:class:`Rl6NativeGpuOwner`) over one shared
pre-allocated pinned :class:`Rl6StagingPool` — zero extra copies between C++
gather and CUDA H2D, zero Python GIL contention on TCP/decode/CommitAck/SHM.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import threading
from pathlib import Path
from typing import Any

import torch

from stpd.p1.rl6_inference import DEFAULT_VOCABULARY_PATH
from stpd.p1.v3 import schema
from stpd.p1.v3.transport import parse_dhr1_endpoint
from stpd.p1.v3.vocab import Vocabulary

from ._bridge import Gateway, build_gateway_config
from .inference_owner import (
    Rl6NativeGpuOwner,
    Rl6ReadyBatch,
    Rl6StagingPool,
)


class NativeGatewayBackend:
    """Zero-copy adapter from :class:`Gateway` to :class:`GatewayBackend`."""

    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway
        self._action_strides: dict[int, int] = {}

    def bound_port(self) -> int:
        return self.gateway.bound_port()

    def start(self) -> None:
        self.gateway.start()

    def poll_batch(self, timeout_ms: int) -> Rl6ReadyBatch | None:
        raw = self.gateway.poll_batch(timeout_ms=int(timeout_ms))
        if raw is None:
            return None
        bid = int(raw.batch_id)
        action_len = int(raw.action_len)
        self._action_strides[bid] = action_len
        return Rl6ReadyBatch(
            batch_id=bid,
            slot_index=int(raw.slot_index),
            scene_len=int(raw.scene_len),
            action_len=action_len,
            padded_rows=int(raw.padded_rows),
            valid_rows=int(raw.valid_rows),
            policy_version=int(raw.policy_version),
        )

    def complete_batch(
        self,
        batch_id: int,
        scores_ptr: int,
        outcome_logits_ptr: int,
        hp_ptr: int,
    ) -> None:
        stride = self._action_strides.pop(int(batch_id), 0)
        if stride <= 0:
            raise RuntimeError(f"rl6_native_unknown_batch_id:{batch_id}")
        rc = self.gateway.complete_batch_ptrs(
            int(batch_id), int(scores_ptr), int(outcome_logits_ptr),
            int(hp_ptr), stride)
        if rc != 0:
            raise RuntimeError(f"rl6_native_complete_batch_failed:{rc}")

    def fail_batch(self, batch_id: int, reason: str) -> None:
        self._action_strides.pop(int(batch_id), None)
        self.gateway.fail_batch(int(batch_id), reason)

    def set_policy_version(self, policy_version: int) -> None:
        self.gateway.set_policy_version(int(policy_version))

    def get_stats(self) -> dict[str, Any]:
        return self.gateway.stats_dict()

    def drain_and_stop(self, timeout_ms: int) -> None:
        self.gateway.drain_and_stop(drain_timeout_ms=int(timeout_ms))

    def destroy(self) -> None:
        self.gateway.destroy()


# The 11 x 11 crystal board exposes two choices per tile. Exact widths
# beyond the graph buckets use the existing eager path.
NATIVE_ACTION_CAPACITY = 256
# Combat frames reached 336 rows including synthetic statuses and bosses.
# Keep static graphs unchanged and admit the long tail at exact width.
NATIVE_SCENE_CAPACITY = 384


def create_native_inference_stack(
    *,
    shm_name: str,
    bind_host: str | None = "127.0.0.1",
    bind_port: int = 0,
    unix_path: str | None = None,
    model_arch: str = "MFast-192",
    device: str | torch.device | None = None,
    vocabulary_path: str | os.PathLike[str] | None = None,
    vocabulary: Any | None = None,
    graph_preset: str = "r20_native",
    action_bucket_8: bool = True,
    compile_inference: bool = False,
    compile_mode: str = "default",
    use_bf16: bool = True,
    reuse_graph_shapes: bool = True,
    share_graph_pool: bool = True,
    max_batch_rows: int = 256,
    max_scene: int = NATIVE_SCENE_CAPACITY,
    max_action: int = NATIVE_ACTION_CAPACITY,
    num_slots: int = 4,
    max_inflight_gpu_batches: int = 3,
    num_io_shards: int = 8,
    num_decode_workers: int = 6,
    hot_target_rows: int = 192,
    hot_max_wait_ms: float = 2.5,
    cold_max_wait_ms: float = 5.0,
    shm_arena_bytes: int = 128 * 1024 * 1024,
    chunk_ring_capacity: int = 65536,
    episode_chunk_steps: int = 32,
    max_policy_lag: int = 6,
    temperature: float = 1.0,
    greedy_worker_fraction: float = 0.05,
    all_greedy: bool = False,
    sampling_seed: int = 0,
    page_prefix: str = "r20",
    publish_dir: str | os.PathLike[str] | None = None,
    poll_interval_s: float = 0.15,
    episode_log_path: str | os.PathLike[str] | None = None,
    audit_sample_modulus: int = 256,
    simulated_forward_ms: float | None = None,
    warmup: bool = True,
    verify_crc: bool = True,
    verify_digests: bool = True,
) -> tuple[Rl6NativeGpuOwner, NativeGatewayBackend, Rl6StagingPool]:
    """Allocate ONE shared pinned staging pool and wire Gateway + GPU Owner."""
    resolved_device = torch.device(
        device if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = (
        vocabulary if vocabulary is not None
        else Vocabulary.loads(
            Path(vocabulary_path or DEFAULT_VOCABULARY_PATH).read_bytes())
    )
    pool = Rl6StagingPool(
        num_slots=num_slots,
        max_batch_rows=max_batch_rows,
        max_scene=max_scene,
        max_action=max_action,
        device=resolved_device,
    )
    cfg = build_gateway_config(
        bind_host=bind_host,
        bind_port=bind_port,
        unix_path=unix_path,
        shm_name=str(shm_name),
        shm_arena_bytes=int(shm_arena_bytes),
        chunk_ring_capacity=int(chunk_ring_capacity),
        schema_hash_u64=int(schema.SCHEMA_HASH_U64),
        encoder_sha_u64=int(getattr(schema, "ENCODER_SHA_U64", 0)),
        vocabulary=vocab,
        num_io_shards=int(num_io_shards),
        num_decode_workers=int(num_decode_workers),
        max_batch_rows=int(max_batch_rows),
        hot_target_rows=int(hot_target_rows),
        hot_max_wait_ms=float(hot_max_wait_ms),
        cold_max_wait_ms=float(cold_max_wait_ms),
        action_bucket_8=bool(action_bucket_8),
        episode_chunk_steps=int(episode_chunk_steps),
        max_policy_lag=int(max_policy_lag),
        temperature=float(temperature),
        greedy_worker_fraction=float(greedy_worker_fraction),
        all_greedy=bool(all_greedy),
        sampling_seed=int(sampling_seed),
        page_prefix=str(page_prefix),
        verify_crc=bool(verify_crc),
        verify_digests=bool(verify_digests),
        audit_sample_modulus=int(audit_sample_modulus),
        episode_log_path=None if episode_log_path is None else str(episode_log_path),
    )
    gateway = Gateway(
        cfg,
        max_rows=max_batch_rows,
        max_scene=max_scene,
        max_action=max_action,
        external_slot_ptrs=pool.ptrs(),
    )
    backend = NativeGatewayBackend(gateway)
    effective_preset = graph_preset
    if effective_preset == "r20_native" and not action_bucket_8:
        effective_preset = "r20_native_a16"
    owner = Rl6NativeGpuOwner(
        backend=backend,
        device=resolved_device,
        model_arch=model_arch,
        graph_preset=effective_preset,
        max_batch_rows=max_batch_rows,
        max_scene=max_scene,
        max_action=max_action,
        num_slots=num_slots,
        max_inflight_gpu_batches=max_inflight_gpu_batches,
        use_bf16=use_bf16,
        compile_inference=compile_inference,
        compile_mode=compile_mode,
        share_graph_pool=share_graph_pool,
        reuse_graph_shapes=reuse_graph_shapes,
        publish_dir=publish_dir,
        poll_interval_s=poll_interval_s,
        simulated_forward_ms=simulated_forward_ms,
        warmup=warmup,
        vocab_digest=str(getattr(vocab, "digest", "")),
        staging_pool=pool,
    )
    return owner, backend, pool


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RL6 R20 native single-GPU-owner DHR1 service")
    p.add_argument("--r20-native", action="store_true", default=True,
                   help="Explicit R20 native mode marker (accepted for launcher parity)")
    p.add_argument("--endpoint", "--socket", dest="endpoint", required=True,
                   help="tcp://host:port or unix:///path")
    p.add_argument("--shm-name", "--r20-shm-name", dest="shm_name", required=True,
                   help="POSIX SHM name or /dev/shm path")
    p.add_argument("--model", default="MFast-192")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--vocabulary", default=str(DEFAULT_VOCABULARY_PATH))
    p.add_argument("--graph-preset", default="r20_native")
    p.add_argument("--action-bucket-8", action="store_true", default=True)
    p.add_argument("--no-action-bucket-8", dest="action_bucket_8", action="store_false")
    p.add_argument("--compact-graphs", action="store_true", default=True)
    p.add_argument("--reuse-graph-shapes", action="store_true", default=True)
    p.add_argument("--no-reuse-graph-shapes", dest="reuse_graph_shapes", action="store_false")
    p.add_argument("--tight-buckets", action="store_true", default=True)
    p.add_argument("--compile-inference", action="store_true", default=False)
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--max-batch-rows", type=int, default=256)
    p.add_argument("--max-wait-ms", type=float, default=None,
                   help="Fallback hot wait ms when --hot-max-wait-ms is omitted")
    p.add_argument("--max-connections", type=int, default=65536,
                   help="Accepted for launcher parity (native epoll/kqueue scales dynamically)")
    p.add_argument("--io-shards", type=int, default=8)
    p.add_argument("--decode-workers", type=int, default=6)
    p.add_argument("--hot-target-rows", type=int, default=192)
    p.add_argument("--hot-max-wait-ms", type=float, default=None)
    p.add_argument("--cold-max-wait-ms", type=float, default=5.0)
    p.add_argument("--shm-arena-bytes", type=int, default=None)
    p.add_argument("--shm-arena-gib", type=float, default=None)
    p.add_argument("--chunk-ring-capacity", type=int, default=65536)
    p.add_argument("--episode-chunk-steps", type=int, default=32)
    p.add_argument("--max-policy-lag", type=int, default=6)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--greedy-worker-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--page-prefix", default="r20")
    p.add_argument("--shard-dir", default=None,
                   help="Optional audit/compatibility shard directory")
    p.add_argument("--publish-dir", default=None)
    p.add_argument("--checkpoint", default=None,
                   help="Initial complete checkpoint to restore before serving")
    p.add_argument("--weights", default=None,
                   help="Initial raw state-dict weights to load before serving")
    p.add_argument("--poll-interval-s", type=float, default=0.15)
    p.add_argument("--episode-log", default=None)
    p.add_argument("--audit-sample-modulus", type=int, default=256)
    p.add_argument("--sample-metrics", action="store_true", default=False)
    p.add_argument("--listening-file", "--ready-file", dest="listening_file", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--report-interval-s", type=float, default=2.0)
    p.add_argument("--simulated-forward-ms", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ep = parse_dhr1_endpoint(args.endpoint)
    bind_host = ep.host if ep.is_tcp else None
    bind_port = ep.port if ep.is_tcp else 0
    unix_path = str(ep.path) if ep.is_unix else None

    if args.shm_arena_bytes is not None:
        arena_bytes = int(args.shm_arena_bytes)
    elif args.shm_arena_gib is not None:
        arena_bytes = int(round(float(args.shm_arena_gib) * (1024 ** 3)))
    else:
        arena_bytes = 6 * 1024 * 1024 * 1024

    hot_wait_ms = (
        float(args.hot_max_wait_ms) if args.hot_max_wait_ms is not None
        else (float(args.max_wait_ms) if args.max_wait_ms is not None else 2.5)
    )

    owner, backend, _pool = create_native_inference_stack(
        shm_name=args.shm_name,
        bind_host=bind_host,
        bind_port=bind_port,
        unix_path=unix_path,
        model_arch=args.model,
        device=args.device,
        vocabulary_path=args.vocabulary,
        graph_preset=args.graph_preset,
        action_bucket_8=bool(args.action_bucket_8),
        compile_inference=bool(args.compile_inference),
        compile_mode=args.compile_mode,
        use_bf16=bool(args.use_bf16),
        reuse_graph_shapes=bool(args.reuse_graph_shapes),
        max_batch_rows=args.max_batch_rows,
        num_io_shards=args.io_shards,
        num_decode_workers=args.decode_workers,
        hot_target_rows=args.hot_target_rows,
        hot_max_wait_ms=hot_wait_ms,
        cold_max_wait_ms=args.cold_max_wait_ms,
        shm_arena_bytes=arena_bytes,
        chunk_ring_capacity=args.chunk_ring_capacity,
        episode_chunk_steps=args.episode_chunk_steps,
        max_policy_lag=args.max_policy_lag,
        temperature=args.temperature,
        greedy_worker_fraction=args.greedy_worker_fraction,
        sampling_seed=args.seed,
        page_prefix=args.page_prefix,
        publish_dir=args.publish_dir,
        poll_interval_s=args.poll_interval_s,
        episode_log_path=args.episode_log,
        audit_sample_modulus=args.audit_sample_modulus,
        simulated_forward_ms=args.simulated_forward_ms,
    )

    if args.checkpoint:
        from stpd.rl.rl6_checkpoint import load_checkpoint
        ckpt = load_checkpoint(
            Path(args.checkpoint), expected=owner._checkpoint_contract())
        state = (
            ckpt.model_state if hasattr(ckpt, "model_state")
            else (ckpt.get("model") if isinstance(ckpt, dict) else None)
        )
        if not isinstance(state, dict):
            raise RuntimeError(f"rl6_native_invalid_checkpoint:{args.checkpoint}")
        ver = int(
            getattr(ckpt, "policy_version", 0) if not isinstance(ckpt, dict)
            else ckpt.get("policy_version", 0)
        )
        if ver > owner.policy_version:
            owner.reload_weights_in_place(state, ver)
        else:
            assert owner.model is not None
            owner.model.load_state_dict(state, strict=True)
            owner.policy_version = ver
            backend.set_policy_version(ver)
    elif args.weights:
        payload = torch.load(args.weights, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
            state = payload["model"]
            ver = int(payload.get("policy_version", 0))
        elif isinstance(payload, dict) and isinstance(payload.get("model_state"), dict):
            state = payload["model_state"]
            ver = int(payload.get("policy_version", 0))
        elif isinstance(payload, dict):
            ver = int(payload.get("policy_version", 0)) if "policy_version" in payload else 0
            state = {k: v for k, v in payload.items() if isinstance(v, torch.Tensor)}
        else:
            raise RuntimeError(f"rl6_native_invalid_weights:{args.weights}")
        if ver > owner.policy_version:
            owner.reload_weights_in_place(state, ver)
        else:
            assert owner.model is not None
            owner.model.load_state_dict(state, strict=True)
            owner.policy_version = ver
            backend.set_policy_version(ver)

    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        owner._stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    report_path = Path(args.report) if args.report else None
    report_thread: threading.Thread | None = None

    def _report_loop() -> None:
        assert report_path is not None
        while not stop_event.wait(max(0.5, float(args.report_interval_s))):
            with contextlib.suppress(Exception):
                _atomic_write_text(
                    report_path,
                    json.dumps(owner.report(), sort_keys=True))

    owner.start(background=True)
    try:
        actual_endpoint = (
            f"tcp://{bind_host}:{backend.bound_port()}" if ep.is_tcp
            else f"unix://{unix_path}")
        if args.listening_file:
            _atomic_write_text(Path(args.listening_file), actual_endpoint + "\n")
        if report_path is not None:
            report_thread = threading.Thread(
                target=_report_loop, daemon=True, name="r20-report-writer")
            report_thread.start()
        while not stop_event.wait(0.25):
            if owner.closed:
                break
    finally:
        stop_event.set()
        if report_thread is not None:
            report_thread.join(timeout=3.0)
        final_report = owner.close()
        if report_path is not None:
            with contextlib.suppress(Exception):
                _atomic_write_text(
                    report_path,
                    json.dumps(final_report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
