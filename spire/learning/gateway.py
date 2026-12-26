"""One fixed-policy cohort on an isolated socket. No retry, no ring reuse.

Close the producers before reading. DirectHost's control token links a
worker to its committed rows, independent of connection or completion order.
"""
from contextlib import ExitStack
import json
import subprocess
import tempfile
import time

from spire.direct import Sampling, episode_origin, worker_env
from spire.games.target import BASELINE, DIRECT, GAME, PROGRESS
from spire.p1 import schema
from spire.records.evidence import _expect, _load
from .collect import BUDGET
from .native import digest
from .pipeline import behavior
from .state import same_request


def native_build(expected=None):
    from spire.gateway.build import load_native_library, native_library_path
    load_native_library()
    sha = digest(native_library_path())
    if expected is not None and sha != expected:
        raise ValueError("resume requires the original native library")
    return sha


def files(count, request=None):
    extra = []
    if request is not None and "pipeline" in request["recipe"]:
        extra.append("sampling.json")
        if behavior(request) != request["step"] - 1:
            extra.append("sampler.safetensors")
    return [*extra, "episodes.jsonl", "rollout.shm", "gateway.json",
            *(f"{i+1}/worker.log" for i in range(count))]


def _sampling(request):
    value = request["recipe"].get("sampling")
    if value is None:
        return Sampling(1)
    return Sampling(**dict(value, act_weights=tuple(value["act_weights"])))


def _worker(log, seed, runtime, *, finished):
    settings = _sampling(runtime)
    events = {}
    journal = []
    with log.open("rb") as stream:
        for line in stream:
            if not line.startswith(b"{"):
                continue
            if not line.endswith(b"\n"):
                if finished:
                    raise ValueError("truncated worker event")
                continue
            event = _load(line)
            name = event["type"]
            if name in ("direct_episode", "direct_exit"):
                journal.append(event)
                continue
            if name in events:
                raise ValueError(f"duplicate {name} in {log.name}")
            events[name] = event
    if not finished and not journal:
        return None
    _expect(events["direct_baseline_verified"], baseline=BASELINE,
            strict_verified=True, progress_sha256=PROGRESS)
    start = events["direct_ready"]
    _expect(start, character="Defect", ascension=0, arm="control", save_pool=bool(settings.save_share),
            shadow=False, step_budget=True, max_steps=BUDGET, vocab_digest=runtime["vocab_digest"])
    _expect(start["runtime"], direct_input=DIRECT, sts2_mvid=GAME["sts2_mvid"],
            sts2_dll_sha256=GAME["game_sha256"], headless_dll_sha256=runtime["host_sha256"],
            vocab_sha256=runtime["vocab_sha256"])
    if not settings.matches(start):
        raise ValueError("sampling settings not confirmed by host")
    _expect(journal[0], type="direct_episode", episode=1, episode_id=1, seed=seed,
            problem=False, save_start=False, control_token=start["control_token"], snapshot=start["snapshot"])
    if not finished:
        return journal[0]
    if len(journal) != 2 * settings.episodes:
        raise ValueError("incomplete native episodes")
    pairs = []
    for index in range(settings.episodes):
        game, end = journal[2*index:2*index+2]
        number = index+1
        _expect(game, type="direct_episode", episode=number, episode_id=number)
        episode_origin(game, number, seed, settings)
        _expect(end, type="direct_exit", arm="control", episode=number, episode_id=number,
                ascension=0, problem=game["problem"], save_start=game["save_start"])
        pairs.append((game, end))
    return pairs


def inspect_group(directory, request, expected=None):
    from .native import read_pages
    seeds = request["seeds"]
    arena = "rollout.shm"
    names = files(len(seeds), request)
    hashes = {key: digest(directory / key) for key in names if key != arena}
    if expected is not None and (
            not isinstance(expected, dict) or expected.keys() != set(names)
            or not isinstance(expected[arena], str)
            or any(expected[k] != value for k, value in hashes.items())):
        raise ValueError("native recording differs from the checkpoint")
    _expect(request["recipe"], parallel=len(seeds), gateway=True, temperature=1, budget=BUDGET)
    version = behavior(request)
    if "pipeline" in request["recipe"]:
        original = _load((directory / "sampling.json").read_bytes())
        sampled = {k: v for k, v in request.items() if k not in ("parent_sha256", "input_sha256")}
        if not same_request(original, sampled):
            raise ValueError("sampling request differs from the learner request")
        if hashes.get("sampler.safetensors", request["behavior_sha256"]) != request["behavior_sha256"]:
            raise ValueError("changed sampler weights")
    hosts = [pair for i, seed in enumerate(seeds)
             for pair in _worker(directory / str(i+1) / "worker.log", seed, request, finished=True)]
    episodes = [_load(line) for line in (directory / "episodes.jsonl").read_bytes().splitlines()]
    stats = _load((directory / "gateway.json").read_bytes())
    total = sum(end["steps"] for _, end in hosts)
    _expect(stats, policy_version=version, connections_accepted=len(seeds),
            decides_received=total, decides_delivered=total, decides_refused=0,
            commit_acks_received=total, commit_acks_delivered=total, commit_acks_rejected=0,
            trained_commits_acked=total, chunk_rows_published=total, episode_gaps=0,
            protocol_errors=0, unanchored_tail_rows_dropped=0, episode_log_rows=len(hosts),
            batches_completed=stats["batches_dispatched"], scored_rows=total,
            total_valid_rows_forwarded=total, unknown_text_fallbacks=0)
    pages, hashes[arena] = read_pages(
        directory / arena, version=version, vocab=request["vocab_digest"],
        retention=request["recipe"]["action_retention_1000"], episodes=episodes, hosts=hosts,
        expected_sha256=None if expected is None else expected[arena])
    _expect(stats, chunks_published=len(pages))
    games = [dict(seed=game["seed"], confirmed=end["steps"], settled=True, status=end["status"],
                  won=end["victory"], floor=end["floor"]) for game, end in hosts]
    if "sampling" in request["recipe"]:
        per_worker = _sampling(request).episodes
        decisions = [0] * len(hosts)
        for page in pages:
            decisions[page.index] += sum(n > 1 for n in page.segment.action_counts)
        for i, (game, (birth, end)) in enumerate(zip(games, hosts)):
            game.update(worker=i//per_worker+1, episode=birth["episode"], policy_rows=decisions[i],
                        origin="problem" if birth["problem"] else "general" if birth["save_start"] else "fresh",
                        save_id=birth["save_id"], act=birth["save_act"], loaded_floor=birth["loaded_floor"],
                        load_failures=end["save_load_failures"], target_errors=end["save_target_read_errors"])
    return games, pages, hashes, stats


def composition(games):
    """Account for every settled training game, including empty source categories."""
    result = {}
    for origin in ("fresh", "general", "problem"):
        members = [game for game in games if game["origin"] == origin]
        result[origin] = dict(games=len(members), rows=sum(g["confirmed"] for g in members),
                              policy_rows=sum(g["policy_rows"] for g in members),
                              wins=sum(g["won"] for g in members))
    return result


def _stop(process):
    if process.poll() is None:
        process.kill()
    process.wait()


def _serve(gateway, directory, address, dll, vocab, request, player, critic):
    from spire.players.gateway import serve_batch
    hosts = []
    with ExitStack() as stack:
        for i, seed in enumerate(request["seeds"], 1):
            folder = directory / str(i)
            folder.mkdir()
            path = folder / "worker.log"
            log = stack.enter_context(path.open("xb"))
            env = worker_env(address, vocab, seed, BUDGET, BUDGET, _sampling(request))
            process = subprocess.Popen(["dotnet", str(dll)], cwd=folder, env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(_stop, process)
            hosts.append((process, path, seed))

        # Never answer a decision before every producer has attested its inputs.
        deadline = time.monotonic() + 60
        for process, log, seed in hosts:
            while not _worker(log, seed, request, finished=False):
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"missing host start, inspect {log}")
                time.sleep(.02)

        scored = 0
        deadline = time.monotonic() + 60
        while True:
            codes = [p.poll() for p, _, _ in hosts]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"host exit codes {codes}, inspect worker logs")
            if None not in codes:
                return scored
            batch = gateway.poll_batch(20)
            if batch is None:
                if time.monotonic() >= deadline:
                    raise RuntimeError("no progress on the native gateway for 60 seconds")
                continue
            try:
                scored += serve_batch(gateway, batch, player, critic,
                                      retention=request["recipe"]["action_retention_1000"],
                                      compact=request["recipe"].get("cpu_dispatch") == "eager")
            except BaseException:
                gateway.fail_batch(batch)
                raise
            deadline = time.monotonic() + 60


def learn_group(directory, request, hashes, player, critic, training, pages, *, workers=None):
    from .multibatch import optimize_segments
    recipe = request["recipe"]
    from .pipeline import check_lineage
    check_lineage(request, player.experiment)
    cohort = (directory, request, hashes, workers)
    return optimize_segments(player, critic, training.optimizer, pages, scheduled=training.scheduled,
                             retention=recipe["action_retention_1000"], cohort=cohort)


def collect_group(directory, dll, vocab, request, player, critic, weights=None):
    from spire.gateway._bridge import Gateway
    start = time.perf_counter()
    directory.mkdir(mode=0o700)
    if "pipeline" in request["recipe"]:
        (directory / "sampling.json").write_text(json.dumps(request, allow_nan=False))
        if weights is not None:
            (directory / "sampler.safetensors").write_bytes(weights)
    lanes = len(request["seeds"])
    arena = directory / "collecting.shm"
    # Dispatch whatever is ready when the CPU returns, including during
    # the tail where only one producer can still be active. The scheduler
    # disables oldest-first priority at zero. Use a 1 us deadline so a
    # busy common shape cannot indefinitely preempt other shapes.
    eager = request["recipe"].get("cpu_dispatch") == "eager"
    waits = dict(hot_max_wait_ms=.001, cold_max_wait_ms=.001) if eager else {}
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        address = tmp + "/dhr1"
        with Gateway(unix_path=address, shm_name=arena, shm_arena_bytes=lanes * (32 << 20),
                     chunk_ring_capacity=512 << (lanes-1).bit_length(), vocabulary=player.vocab,
                     encoder_sha_u64=schema.ENCODER_SHA_U64, schema_hash_u64=schema.SCHEMA_HASH_U64,
                     num_io_shards=1, num_decode_workers=0, max_rows=lanes, max_batch_rows=lanes,
                     max_scene=8192, max_action=2048, hot_target_rows=lanes, step_budget=BUDGET,
                     episode_log_path=str(directory / "episodes.jsonl"), episode_chunk_steps=32,
                     sampling_seed=request["sampling_seed"], temperature=1., greedy_worker_fraction=0.,
                     **waits) as gw:
            if gw.set_policy_version(player.version):
                raise RuntimeError("could not set gateway policy version")
            gw.start()
            scored = None
            try:
                scored = _serve(gw, directory, address, dll, vocab, request, player, critic)
            finally:
                rc = gw.drain_and_stop()
                stats = gw.stats_dict()
                (directory / "gateway.json").write_text(json.dumps(dict(stats, scored_rows=scored)))
            if rc:
                raise RuntimeError("gateway drain failed")
            arena.rename(directory / "rollout.shm")
    return inspect_group(directory, request), start, time.perf_counter()
