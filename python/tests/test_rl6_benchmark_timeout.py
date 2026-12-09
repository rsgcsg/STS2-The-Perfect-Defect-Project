"""Post-window benchmark command defaults and the real DDP comm-hook signature.

Round 7's two-card CUDA benchmark timed out (``rc=124`` at 321 s) because the
launcher kept ``train_steps=8`` with a synchronous, single-threaded decode of
``9 x 16 x 2048 = 294,912`` rows and no prefetch overlap.  These tests pin the
corrected production command and prove that the reducer hook shape the runner
registers is accepted by PyTorch's real ``DistributedDataParallel`` validation
on a real two-rank gloo CPU process group (and that the old ``-> Any`` return
annotation is rejected by that same validation).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FASTCHAIN = ROOT / "tools" / "friday" / "fastchain"


def _launch():
    sys.path.insert(0, str(FASTCHAIN))
    try:
        return __import__("rl6_launch")
    finally:
        sys.path.remove(str(FASTCHAIN))


def _command(tmp_path: Path, **kwargs):
    launch = _launch()
    argv = launch.benchmark_command(
        None, tmp_path / "bench", tmp_path / "evidence.json", **kwargs)
    if "--standalone" in argv:
        argv = argv[argv.index("--standalone") + 1:]
    return argv


def _value(argv, flag):
    return argv[argv.index(flag) + 1]


def test_cuda_benchmark_defaults_prefetch_and_steps(tmp_path):
    argv = _command(tmp_path, device="cuda", rows=2048,
                    microbatch_rows=2048, grad_accum_steps=16)
    # 1 warm-up + 3 timed steps at 65,536 accumulated rows = 196,608 rows,
    # not the old 9 x 16 x 2048 = 294,912 synchronous decodes.
    assert _value(argv, "--train-steps") == "3"
    assert _value(argv, "--prefetch-workers") == "4"
    assert "--pin-memory" in argv
    assert _value(argv, "--grad-accum-steps") == "16"


def test_cuda_benchmark_small_accumulation_keeps_eight_steps(tmp_path):
    argv = _command(tmp_path, device="cuda", rows=256, microbatch_rows=256,
                    grad_accum_steps=4)
    assert _value(argv, "--train-steps") == "8"
    assert _value(argv, "--prefetch-workers") == "4"


def test_cuda_benchmark_explicit_values_win(tmp_path):
    argv = _command(tmp_path, device="cuda", rows=2048,
                    microbatch_rows=2048, grad_accum_steps=16,
                    train_steps=5, prefetch_workers=0, pin_memory=False)
    assert _value(argv, "--train-steps") == "5"
    assert "--prefetch-workers" not in argv
    assert "--pin-memory" not in argv
    argv = _command(tmp_path, device="cuda", rows=2048,
                    microbatch_rows=2048, grad_accum_steps=16,
                    prefetch_workers=2)
    assert _value(argv, "--prefetch-workers") == "2"


def test_cpu_benchmark_has_no_cuda_only_flags(tmp_path):
    argv = _command(tmp_path, device="cpu", rows=8)
    assert _value(argv, "--train-steps") == "2"
    assert "--prefetch-workers" not in argv
    assert "--pin-memory" not in argv
    assert "--operator-floor" not in argv


def test_cuda_benchmark_ddp_wrapper_keeps_the_same_flags(tmp_path):
    argv = _launch().benchmark_command(
        None, tmp_path / "bench", tmp_path / "evidence.json",
        device="cuda", rows=2048, microbatch_rows=2048,
        grad_accum_steps=16, ddp=True)
    assert argv[:2] == [sys.executable, "-m"]
    assert "--nproc_per_node=2" in argv
    assert _value(argv, "--train-steps") == "3"
    assert _value(argv, "--prefetch-workers") == "4"
    assert "--pin-memory" in argv


_WORKER = r'''
import json
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.environ["RL6_PYTHON_ROOT"])
from stpd.rl.rl6_runner import _rl6_bucket_hook


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.score_head = torch.nn.Linear(4, 2, bias=False)

    def forward(self, x):
        return self.score_head(x)


def worker(rank, world, out, init_file):
    dist.init_process_group("gloo", init_method="file://" + init_file,
                            rank=rank, world_size=world)
    torch.manual_seed(7)
    model = Tiny()
    ddp = DDP(model, broadcast_buffers=False, find_unused_parameters=False)
    state = frozenset(id(parameter) for name, parameter in model.named_parameters()
                      if name.split(".", 1)[0] == "score_head")

    # The exact production hook shape passes PyTorch's own validation.
    ddp._check_comm_hook(_rl6_bucket_hook)

    # The round-7 shape (a non-Future return annotation) is rejected; this is
    # why b45c316e0 had to drop it.
    def annotated(state, bucket) -> object:
        return None

    rejected = False
    try:
        ddp._check_comm_hook(annotated)
    except ValueError:
        rejected = True

    ddp.register_comm_hook(state=state, hook=_rl6_bucket_hook)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(2):
        optimizer.zero_grad()
        loss = ddp(torch.full((8, 4), 0.25 + 0.01 * rank + 0.001 * step))
        loss.sum().backward()
        grads = torch.cat([parameter.grad.reshape(-1) for parameter
                           in model.parameters()]).detach()
        gathered = [torch.empty_like(grads) for _ in range(world)]
        dist.all_gather(gathered, grads)
        if not all(torch.equal(gathered[0], item) for item in gathered):
            raise SystemExit("the FP32 all-reduce hook did not synchronise grads")
        optimizer.step()
        weights = torch.cat([parameter.detach().reshape(-1)
                             for parameter in model.parameters()])
        gathered_w = [torch.empty_like(weights) for _ in range(world)]
        dist.all_gather(gathered_w, weights)
        if not all(torch.equal(gathered_w[0], item) for item in gathered_w):
            raise SystemExit("ranks diverged after the optimizer step")
    if hasattr(ddp, "_comm_hooks") and not ddp._comm_hooks:
        raise SystemExit("hook was not registered on the real DDP reducer")
    if rank == 0:
        import inspect
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"ok": True, "rejected_annotated": rejected,
                       "world_size": world,
                       "hook": _rl6_bucket_hook.__name__,
                       "return_annotation": str(
                           inspect.signature(_rl6_bucket_hook).return_annotation)},
                      handle)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    path = tempfile.mktemp(prefix="rl6-gloo-init-")
    mp.spawn(worker, args=(2, sys.argv[1], path), nprocs=2, join=True)
'''


def test_rl6_bucket_hook_registers_on_a_real_two_rank_gloo_ddp(tmp_path):
    script = tmp_path / "hook_worker.py"
    script.write_text(_WORKER)
    out = tmp_path / "hook.json"
    env = os.environ.copy()
    env["RL6_PYTHON_ROOT"] = str(ROOT / "python")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), env.get("PYTHONPATH", "")])
    env["OMP_NUM_THREADS"] = "1"
    # torchrun's elastic TCPStore rendezvous hangs in this host's process
    # sandbox (a bare hello-world never leaves the store constructor), so the
    # real two-process gloo group is created with torch.multiprocessing.spawn
    # and a file store; DDP, the reducer hook and all-reduce are the real ones.
    completed = subprocess.run(
        [sys.executable, str(script), str(out)],
        capture_output=True, text=True, env=env, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr[-4000:]
    report = json.loads(out.read_text())
    assert report["ok"] is True
    assert report["rejected_annotated"] is True
    assert report["world_size"] == 2
    assert report["hook"] == "_rl6_bucket_hook"
    assert report["return_annotation"] in ("Signature.empty",
                                          "<class 'inspect._empty'>")
