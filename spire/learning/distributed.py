"""Single-machine gradient reduction for a fixed, already committed cohort.

Players and the optimizer live in the coordinator. Each rank sees the same
ordered rows and global targets, but only differentiates its own microbatches.
Never retry a failed rank or publish a subset of the gradients.
"""
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from multiprocessing.connection import wait
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

from spire.players.actor import Actor
from .objective import microbatch_size
from .critic import Critic
from .schedule import parameters


def check_workers(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive learner count")
    if n > 1:
        if not dist.is_available() or not dist.is_gloo_available():
            raise ValueError("multiple learners require Torch distributed with Gloo")
        if n > (os.cpu_count() or 1):
            raise ValueError("more learners than local CPUs")


def _reduce(named, root, rank, *, measure=False):
    # A missing gradient is not the same as a zero gradient for Adam.
    # Sum participation in the same collective as the flattened gradients.
    flags = torch.tensor([p.grad is not None for p in named.values()], dtype=torch.float32)
    parts = [p.grad.detach().flatten() if p.grad is not None else p.new_zeros(p.numel())
             for p in named.values()]
    flat = torch.cat([flags, *parts])
    # Measure the worker's contribution before the in-place SUM. Flags are
    # bookkeeping, not gradients. A local zero can be valid on a short tail.
    norm = float(flat[len(named):].double().norm()) if measure else None
    dist.reduce(flat, dst=0, op=dist.ReduceOp.SUM)
    if rank == 0:
        save_file({"sum": flat}, root / "gradient")
    return norm


def _contribution(actor, critic, root, directory, request, hashes, rank, count):
    from .gateway import inspect_group
    from .multibatch import _single, device_for, prepare_segments
    from .objective import Loss
    from .pipeline import behavior, load_sampler, objective_settings

    named = dict(parameters(actor, critic))
    initial = load_file(root / "weights")
    if list(named) != json.loads((root / "order").read_text()) or named.keys() != initial.keys():
        raise ValueError("worker model does not match coordinator")
    with torch.no_grad():
        for key, value in named.items():
            value.grad = None
            value.copy_(initial[key])
    del initial
    _, pages, _, _ = inspect_group(directory, request, hashes)
    retention = request["recipe"]["action_retention_1000"]
    rows, targets, recorded = prepare_segments(pages, behavior(request), retention)
    device = device_for(request["recipe"], require_available=True, rank=rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    # Keep the CPU copy for Gloo and the coordinator's single optimizer.
    metrics = _single(actor, critic, device, rows, targets, retention, recorded=recorded,
                      rank=rank, world_size=count, ppo=objective_settings(request),
                      coefficients=Loss.from_recipe(request["recipe"]),
                      sampler=load_sampler(directory, request, actor, critic))
    norm = _reduce(named, root, rank, measure=device.type == "cuda")
    if norm is not None:
        metrics.update(device=str(device), local_gradient_norm=norm)
    return metrics


def _rank(rank, channels, store_path, threads):
    # Gloo writes status to stdout. The command's stdout is a single JSON result.
    os.dup2(2, 1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    count = len(channels)
    link = channels[rank]
    for peer in channels:
        if peer is not link:
            peer.close()
    try:
        torch.set_num_threads(threads)
        actor, critic = Actor().eval(), Critic().eval()
        # FileStore takes a path, not a URI (TMPDIR can include spaces).
        store = dist.FileStore(str(store_path), count)
        dist.init_process_group("gloo", store=store, rank=rank, world_size=count,
                                timeout=timedelta(minutes=3))
        while (job := link.recv()) is not None:
            root, directory, request, hashes = job
            try:
                metrics = _contribution(actor, critic, root, directory, request, hashes, rank, count)
                payload = json.dumps(metrics, allow_nan=False)
            except Exception:
                link.send((None, traceback.format_exc()))
                return
            link.send((root, payload))
    except EOFError:
        return  # Coordinator gone.
    finally:
        link.close()
        if dist.is_initialized():
            dist.destroy_process_group()


class _Group:
    def __init__(self, links, threads):
        self.links = links
        self.threads = threads
        self.ready = True

    def run(self, root, directory, request, hashes):
        if not self.ready:
            raise RuntimeError("learner group unavailable after failure or close")
        if len(self.links) != request["recipe"]["learners"] or self.threads != torch.get_num_threads():
            raise ValueError("learner group differs from request")
        self.ready = False
        parts = [None] * len(self.links)
        pending = {link: i for i, link in enumerate(self.links)}
        try:
            for link in self.links:
                link.send((root, directory, request, hashes))
            # Read the first failure even when another rank is waiting in Gloo.
            while pending:
                for link in wait(pending):
                    rank = pending.pop(link)
                    token, reply = link.recv()
                    if token != root:
                        raise RuntimeError(f"learner {rank} failed before update: {reply}")
                    parts[rank] = json.loads(reply)
        except (EOFError, OSError) as exc:
            raise RuntimeError("lost learner before update") from exc
        self.ready = True
        return parts


def learner_group(count):
    """Bind a synchronous training loop to one local Gloo group, or None for serial."""
    check_workers(count)
    return nullcontext(None) if count == 1 else _launch(count)


@contextmanager
def _launch(count):
    with tempfile.TemporaryDirectory() as scratch:
        threads = torch.get_num_threads()
        links, children = zip(*(mp.Pipe() for _ in range(count)))
        group = _Group(links, threads)
        context = None
        try:
            context = mp.spawn(_rank, args=(children, Path(scratch).resolve() / "group", threads),
                               nprocs=count, join=False)
            for link in children:
                link.close()
            yield group
            if group.ready:
                for link in links:
                    link.send(None)
                while not context.join():
                    pass
        except (mp.ProcessRaisedException, mp.ProcessExitedException) as exc:
            raise RuntimeError(f"learner failed before update: {exc}") from exc
        finally:
            group.ready = False
            for link in (*links, *children):
                link.close()
            if context:
                for process in context.processes:
                    if process.is_alive():
                        process.kill()
                    process.join()


def _combine(parts, targets):
    counts = dict(rows=len(targets.terminal), terminal_rows=int(targets.terminal.sum()),
                  policy_rows=int(targets.policy_mask.sum()), hp_valid_rows=int(targets.hp_valid.sum()))
    if any(sum(p[k] for p in parts) != v for k, v in counts.items()):
        raise ValueError("worker counts differ from the global batch")
    result = dict(counts, ranks=parts)
    if "kl_sum" in parts[0]:
        for name in ("kl_sum", "clipped_low", "clipped_high"):
            result[name] = sum(p[name] for p in parts)
    for name in ("policy", "td", "terminal", "hp"):
        result[name] = sum(p[name] for p in parts)
    for name in ("behavior_logp_max_error", "behavior_value_max_error", "behavior_probabilities_max_error"):
        result[name] = max(p[name] for p in parts)
    return result


def reduce_gradients(actor, critic, targets, directory, request, hashes, workers=None):
    """Reduce once by default. Pass the active learner_group to reuse rank processes."""
    count = request["recipe"]["learners"]
    check_workers(count)
    from .multibatch import device_for
    device = device_for(request["recipe"], require_available=True)
    if (count - 1) * microbatch_size(device) >= len(targets.terminal):
        raise ValueError("not enough microbatches for every rank")
    named = dict(parameters(actor, critic))
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        save_file(named, root / "weights")
        (root / "order").write_text(json.dumps(list(named)))
        with (_launch(count) if workers is None else nullcontext(workers)) as group:
            parts = group.run(root, directory, request, hashes)
        metrics = _combine(parts, targets)
        flat = load_file(root / "gradient")["sum"]
        flags = flat[:len(named)].tolist()
        gradients = flat[len(named):].split([p.numel() for p in named.values()])
        for used, p, g in zip(flags, named.values(), gradients, strict=True):
            p.grad = g.view_as(p) if used else None
    return metrics
