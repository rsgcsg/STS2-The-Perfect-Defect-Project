"""Fast-chain GPU-side roles (port of the private fc_gpu.py; started by gpu.sh).

learner  the real SegmentLearner (binary dataplane, fast_chain, sgd_process), warm from
         the start package, local peer only (the gate's archive subtree is dropped: no R2),
         its control/get_mu listener on this node, and a Unix-socket Listener whose
         connections become `attach_fast_handoff` readers.
service  the real FastInferenceService + FastSegmentAssembler + SegmentHandoff
         (DurableSegmentWriter + ShmSegmentSender to the learner + instance labels), and
         the FastMuFollower on NodeMuSource(learner attachment).

Glue and counters only; every decision stays in the production components. Every
setting comes from RUN/effective-profile.json (the run profile) and RUN/job-env.sh
(site paths, layout); nothing here has a default of its own. With
`producer_identity = "placeholder"` the CPs carry a scratch producer and are void (probe
only); "checkout" uses the real source identity.

Fixed here, not knobs: device "cuda" for the services, the gate's learner-base.json and
dataplane.json as the base (minus gil_probe/lock_timing and the archive peer), the
local peer, R2 off, and `exit_code_on_failure=70` passed only when the source's
FastInferenceService accepts it (older builds: the service failure still writes STOP).

argv: learner|service RUN
"""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout
import learner_config

MODE = sys.argv[1]
RUN = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
STOP = RUN / "STOP"
_profile_file = RUN / "effective-profile.json"
if MODE in ("rl6-watch-guard", "rl6_watch_guard") and not _profile_file.is_file():
    K: dict[str, Any] = {}
else:
    K = {name: knob["value"] for name, knob in
         json.loads(_profile_file.read_text())["knobs"].items()}
SITE = os.environ  # FC_SITE_* from job-env.sh
CANDIDATE_DLL = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


def site(key: str) -> str:
    return SITE["FC_SITE_" + key.upper()]


def check_learner_cards() -> None:
    """The learner sees exactly its planned cards (c2a: it once landed on the inference card)."""
    seen = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    planned, service = os.environ["FC_LEARNER_GPUS"], os.environ["FC_SERVICE_GPU"]
    shared = os.environ["FC_SHARED_CARD"] == "1"
    if seen != planned or (not shared and int(os.environ["FC_RANKS"]) == 1
                           and service in seen.split(",")):
        raise SystemExit(f"learner placement refused: sees {seen!r}, planned {planned!r}, "
                         f"inference card {service} (shared={shared})")
    print(f"learner placement ok: CUDA_VISIBLE_DEVICES={seen} device "
          f"{os.environ['FC_LEARNER_DEVICE']} ranks {os.environ['FC_RANKS']}", flush=True)


def check_prep_env(own: str, hosts: int) -> None:
    """Every prep host runs the same python env as this learner (python_env_sha256)."""
    shas = {f.name: f.read_text().strip() for f in (RUN / "prep-env").glob("*")} \
        if (RUN / "prep-env").exists() else {}
    bad = {name: sha for name, sha in shas.items() if sha != own}
    if len(shas) < hosts or bad:
        raise SystemExit(f"prep host env refused: {len(shas)}/{hosts} reported, "
                         f"different from {own[:12]}: {sorted(bad)}")


def event_capture(original, put):  # type: ignore[no-untyped-def]
    """The learner's `_event` wrapped: every event also becomes one learner-events.jsonl
    line (`put`). An event with `_build` (fields the learner computes on its telemetry
    thread: first-use row age, policy_by_arm) is written there, with those fields (V6
    smoke attempt 2: they were dropped and the readout's row_age block stayed empty)."""
    def capture(kind: str, _build=None, **fields) -> None:  # type: ignore[no-untyped-def]
        record = {"t": time.time(), "kind": kind, **fields}
        if _build is None:
            put(json.dumps(record, default=str) + "\n")
            original(kind, **fields)
            return

        def build() -> dict:
            built = _build()
            put(json.dumps({**record, **built}, default=str) + "\n")
            return built
        original(kind, _build=build, **fields)
    return capture


def stop_once(text: str) -> bool:
    """Write STOP only if no STOP exists: the first reason (a failure) is never overwritten
    by a later "learner ended" (review B2). True when this call wrote it."""
    try:
        with open(STOP, "x") as handle:
            handle.write(text)
        return True
    except FileExistsError:
        return False


def jline(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def clock(owner: Any, started: float) -> dict[str, Any]:
    """Training and wall seconds of this generation, and the chain's training total from
    the operating budget the learner restored (consumed at start + this generation's
    training window; #603). The CPs carry the same count: a resume continues it."""
    budget = getattr(owner.config, "operating_budget", None)
    began = owner.active_training_began  # set while the training window runs
    active = (time.monotonic() - began if began is not None
              else float(owner.active_training_seconds))
    return {"training_seconds": active, "wall_seconds": time.time() - started,
            "chain_training_seconds": (budget["consumed_seconds"] + active
                                       if budget is not None else None),
            "chain_training_budget_seconds": (budget["total_seconds"]
                                              if budget is not None else None)}


LEARNER_DRAIN_RESERVE_SECONDS = 600  # SegmentLearner stops training deadline_at - 600


def service_drain_at(ready: dict[str, Any], drain_seconds: float) -> float:
    """When the services drain: `drain_seconds` before the learner's own window end, read
    from learner.ready (#604 M1). The learner wrote its effective window there after its
    restore: `wall_seconds` already min(FC_WALL, budget left), so a training-time target
    that ends hours before the job's wall drains the services with it; `deadline_at` (None
    with a target) ends training 600 s before it. The learner's window starts after
    learner.ready, so this is never after its end."""
    end = ready["at"] + ready["wall_seconds"]
    if ready["deadline_at"] is not None:
        end = min(end, ready["deadline_at"] - LEARNER_DRAIN_RESERVE_SECONDS)
    return end - drain_seconds


def learner() -> None:
    import multiprocessing.connection as mpc

    import stpd.rl.segment_learner as module
    from spireagent.artifact_contracts import Producer
    from spireagent.workbench.global_evidence_store import publish_detached_p1_model
    from stpd.rl.learner import LearnerConfig
    from stpd.rl.segment_learner import SegmentLearner, SegmentLearnerIO

    started = time.time()  # the generation's learner wall clock (report "clock")
    check_learner_cards()
    # A git-archive source has no checkout: "placeholder" = a scratch producer identity
    # (CPs of these runs are void, probe only; preflight allows it only for --smoke or
    # --probe-only). "checkout" keeps the real source_identity (clean git checkout).
    if K["producer_identity"] == "placeholder":
        producer = Producer("fastchain-scratch", "a" * 40, "b" * 64)
        module.source_identity = lambda _root: producer
    jline(RUN / "learner-events.jsonl", {"t": time.time(), "kind": "harness_producer_identity",
                                         "mode": K["producer_identity"],
                                         "checkpoints_void": K["producer_identity"]
                                         == "placeholder"})
    gate = Path(site("gate_dir"))
    resume = os.environ.get("FC_RESUME_CHECKPOINT") or None
    resume_source = json.loads(os.environ.get("FC_RESUME_SOURCE") or "null")
    serve = K["eval_only"] and resume is not None
    restored_config = None
    if resume:
        # The CP's own config: its deadline/budget decide which window the learner accepts
        # and its start fields are the start a resume records (learner_config.start_fields).
        # Inside the CP payload only, read with the learner's own reader.
        from types import SimpleNamespace

        from spireagent.rl_exchange import Exchange
        exchange = Exchange({"kind": "local", "directory": site("peer_dir")}, site("run_name"))
        restored = SegmentLearner._read_checkpoint(
            SimpleNamespace(exchange=exchange), resume, **({"serving": True} if serve else {}))
        restored_config = restored.config
        del restored
    window = None
    if os.environ.get("FC_CHAIN_ID"):  # a generation of a resume chain (supervise.py)
        cp_config = (None if restored_config is None or serve else
                     {k: restored_config.get(k) for k in ("deadline_at", "operating_budget")})
        window = learner_config.window(
            os.environ["FC_CHAIN_ID"], int(os.environ["FC_CHAIN_TOTAL_SECONDS"]),
            float(os.environ["FC_CHAIN_DEADLINE"]) if os.environ["FC_CHAIN_DEADLINE"] else None,
            None if serve else resume, cp_config)
        jline(RUN / "learner-events.jsonl", {"t": time.time(), "kind": "harness_window",
                                             "chain": os.environ["FC_CHAIN_ID"],
                                             "resume_checkpoint": resume,
                                             "checkpoint_window": cp_config, **window})
    # Use the same gate recipe and knob/declaration checks as preflight (A9 frozen_recipe).
    base, filled = learner_config.learner_base(
        json.loads((gate / "learner-base.json").read_bytes()),
        json.loads((Path(site("src_dir")) / K["frozen_learner_config"]).read_bytes()), K, {
        "run_name": site("run_name"), "peer_dir": site("peer_dir"),
        **learner_config.start_fields(site("start_package"), restored_config),
        "wall_seconds": os.environ["FC_WALL"],
        "device": os.environ["FC_LEARNER_DEVICE"], "generation": os.environ["FC_GENERATION"],
        # "" = no fitted heads (a random-init start; preflight check_warmup_artifact)
        "warmup_artifact_id": (Path(site("warmup_file")).read_text().strip()
                               if site("warmup_file") else None),
        "rendezvous_path": str(RUN / "inference.json"), "ranks": int(os.environ["FC_RANKS"]),
        # A resumed generation (supervisor): the newest valid CP of the previous one.
        "resume_checkpoint": resume, "resume_source": resume_source,
        "window": window, "served_config": restored_config})
    if filled:
        jline(RUN / "learner-events.jsonl", {"t": time.time(), "kind": "harness_gate_filled",
                                             "loss": filled})
    ranks = int(os.environ["FC_RANKS"])
    work = RUN / "learner"
    work.mkdir(parents=True)
    (work / "learner.json").write_text(json.dumps(base))
    config = LearnerConfig.read(work / "learner.json")
    dataplane = json.loads((gate / "dataplane.json").read_bytes())
    for key in ("gil_probe", "lock_timing"):
        dataplane.pop(key, None)
    if K["prefetch_referenced_only"]:  # PR #520
        dataplane["prefetch_referenced_only"] = True
    if K["fast_batched_apply"]:  # PR #522
        dataplane["fast_batched_apply"] = True
    if K["shards"]:  # PR #523 data-plane shards
        dataplane["shards"] = K["shards"]
    if K["lock_timing"]:
        dataplane["lock_timing"] = True
    LIVE = Path(os.environ["TMPDIR"]) / "learner-live"  # node-local (gpu.sh checked the fs)
    source_bytes = K["source_gb"] * 1024**3
    dataplane.update({"lanes": K["lanes"], "root": str(LIVE), "source_slots": K["source_slots"],
                      "source_bytes": source_bytes, "prepare_source_bytes": source_bytes,
                      "wal_max_bytes": K["wal_max_gib"] * 1024**3, "fast_chain": True,
                      "sgd_process": True,
                      "preparation_workers": K["preparation_workers"],
                      "assembly_workers": K["assembly_workers"],
                      "prepared_batches": K["prepared_batches"],
                      "prepare_slots": K["prepare_slots"],
                      "persistent_pools": K["persistent_pools"],
                      "ahead_while_waiting": K["ahead_while_waiting"],
                      "sgd_stage_thread": K["sgd_stage_thread"],
                      "prepare_dispatch_workers": K["dispatch_workers"],
                      **({"fast_verify_workers": K["fast_verify_workers"],
                          "fast_verify_arena_slots": K["fast_verify_arena_slots"],
                          "fast_verify_slot_bytes": K["fast_verify_slot_bytes"]}
                         if K["fast_verify_workers"] else {}),
                      "sgd_start_seconds": float(K["sgd_start_seconds"])})
    # PR #525 staging options (preflight checked the build has them when any is on).
    for key in ("sgd_stage_stream_reuse", "sgd_stage_lean_tree"):
        if K[key]:
            dataplane[key] = True
    if K["sgd_verify_split"] and ranks > 1:  # only data-parallel ranks split the hash
        dataplane["sgd_verify_split"] = True
    if K["sgd_verify_threads"] != 4:  # 4 = sgd_process.VERIFY_THREADS
        dataplane["sgd_verify_threads"] = K["sgd_verify_threads"]
    if K["sgd_switch_interval_seconds"]:
        dataplane["sgd_switch_interval_seconds"] = float(K["sgd_switch_interval_seconds"])
    # Compile warm-up (#526 warmup-cover picks the dumps; preflight checked they exist):
    # every graph the run will need compiles before the first online step.
    if K["levers"] and K["compile_warmup"]:
        dataplane["sgd_compile"] = {
            "warmup": json.loads(site("compile_warmup_dumps")),
            "recompile_limit": K["compile_recompile_limit"]}
    if K["release_trained_segments"]:  # #529: delete trained originals once a CP covers them
        dataplane["release_trained_segments"] = True
    if K["learner_local_keep_models"]:  # #558: GPU-node copies of mu publications
        dataplane["local_keep_models"] = K["learner_local_keep_models"]
    if K["learner_local_keep_checkpoints"]:  # #558: GPU-node copies of CPs
        dataplane["local_keep_checkpoints"] = K["learner_local_keep_checkpoints"]
    dataplane.update(learner_config.sgd_gc_dataplane(K))  # #525, RL5-METHODS F
    if K["sgd_step_probe"]:  # #525: gc seconds/collections per step (diagnostics)
        dataplane["sgd_step_probe"] = True
    if K["sgd_async_snapshot"]:  # rank 0 writes mu snapshot file on background thread
        from stpd.rl.sgd_process import sgd_options as _sgd_options

        if not getattr(_sgd_options({"sgd_process": True, "sgd_async_snapshot": True}),
                       "async_snapshot", False):
            raise SystemExit(
                "sgd_async_snapshot=true requires a build whose sgd_process supports it"
            )
        dataplane["sgd_async_snapshot"] = True
    if K["shards_adopt_unsharded_checkpoint"]:  # #523 a437612d, first sharded start only
        dataplane["shards_adopt_unsharded_checkpoint"] = True
    if ranks > 1:
        dataplane["sgd_data_parallel"] = {"world": ranks, "backend": "nccl",
                                          "timeout_seconds": K["data_parallel_timeout_seconds"]}
        dataplane["sgd_cpus"] = sorted(os.sched_getaffinity(0))[:K["sgd_cpus"]]
    # Remote preparation hosts (PR #491/#496): every prep host runs before this GPU job
    # starts (its --dependency=after), so wait here for every host's RUN/prep-ready/ready-<n>
    # (host start only), all of them, never fewer; a refusing host ends the wait.
    if K["remote_prepare"]:
        from stpd.p1.inference_service import python_env_sha256

        want, ready = int(os.environ["FC_PREP_HOSTS"]), RUN / "prep-ready"
        deadline = time.time() + float(K["remote_prepare_wait_seconds"])
        while len(list(ready.glob("ready-*"))) < want:
            refused = sorted(f for f in (RUN / "prep-refused").glob("*")
                             if not f.name.endswith(".tmp"))
            if refused:
                raise SystemExit("remote prepare host refused: "
                                 + "; ".join(f.read_text().strip() for f in refused))
            if time.time() > deadline:
                raise SystemExit("remote prepare hosts not ready: "
                                 f"{len(list(ready.glob('ready-*')))}/{want}")
            time.sleep(2)
        check_prep_env(python_env_sha256(), want)
        endpoints = sorted(f.read_text().strip() for f in ready.glob("ready-*"))
        dataplane["remote_prepare"] = {
            "endpoints": endpoints, "connections": K["remote_prepare_connections"],
            "codec": K["remote_prepare_codec"],
            "timeout_seconds": float(K["remote_prepare_timeout_seconds"]),
            **({"client_processes": K["remote_prepare_client_processes"]}
               if K["remote_prepare_client_processes"] else {})}
        jline(RUN / "learner-events.jsonl", {"t": time.time(), "kind": "harness_remote_prepare",
                                             **dataplane["remote_prepare"]})
    # h100i (playbook 11.4 item 2): the actual speed switches this learner runs with.
    perf = json.loads((work / "learner.json").read_bytes()).get("performance") or {}
    eff = {"t": time.time(), "kind": "harness_effective_config",
           "device": json.loads((work / "learner.json").read_bytes()).get("device"),
           "threads": json.loads((work / "learner.json").read_bytes()).get("threads"),
           "performance": perf,
           "dataplane": {k: dataplane.get(k) for k in (
               "sgd_process", "sgd_stage_thread", "sgd_data_parallel", "sgd_cpus", "fast_chain",
               "prepared_batches", "fast_verify_workers", "preparation_workers",
               "assembly_workers", "persistent_pools", "shards", "prefetch_referenced_only",
               "fast_batched_apply", "source_bytes", "ahead_while_waiting",
               "sgd_stage_stream_reuse", "sgd_stage_lean_tree", "sgd_verify_split",
               "sgd_verify_threads", "sgd_switch_interval_seconds",
               "shards_adopt_unsharded_checkpoint", "sgd_compile", "sgd_gc_freeze",
               "sgd_gc_refreeze_objects", "sgd_step_probe", "sgd_async_snapshot",
               "release_trained_segments",
               "local_keep_models", "local_keep_checkpoints")},
           "diagnostics_every": K["diagnostics_every"],
           "remote_prepare": dataplane.get("remote_prepare"),
           "python_path": os.environ.get("PYTHONPATH")}
    jline(RUN / "learner-events.jsonl", eff)
    print(json.dumps({"harness_effective_config": eff}), flush=True)
    # Playbook §11.4 item 2 as code: the switches the learner actually reads must be the
    # profile's (a gate default must not silently win over the profile).
    want = {"prepared_compile": True, "prepared_kernels": K["prepared_kernels"],
            "prepared_bucket_rows": K["prepared_bucket_rows"]} if K["levers"] else {}
    diff = {key: (perf.get(key), value) for key, value in want.items() if perf.get(key) != value}
    if eff["device"] != os.environ["FC_LEARNER_DEVICE"]:
        diff["device"] = (eff["device"], os.environ["FC_LEARNER_DEVICE"])
    if diff:
        raise SystemExit(f"effective speed switches differ from the profile: {diff}")
    LIVE.mkdir(parents=True)  # node-local: the binary dataplane refuses NFS
    owner = SegmentLearner(config, work / "owner", SegmentLearnerIO(
        None, publish_detached_p1_model, dataplane=dataplane))
    events = RUN / "learner-events.jsonl"
    if getattr(owner, "restored_checkpoint", None) is not None:
        # The CP the learner actually restored, and any declared recipe change (RL5-METHODS
        # C): the run record checks it against the plan's resume CP.
        jline(events, {"t": time.time(), "kind": "checkpoint_restored",
                       **owner.restored_checkpoint})
    if K["eval_only"]:
        loaded = {"kind": "evaluation_model_loaded", "checkpoint_artifact_id": resume,
                  "weight_source": owner.eval_weight_source}
        jline(events, {"t": time.time(), **loaded})
        print(json.dumps(loaded), flush=True)
    original = owner._event

    # c3c17: the event log no longer opens/appends/closes an NFS file on the learner
    # main thread per step (each syscall gave up the GIL into the convoy). The record
    # is serialised here (same content, same moment) and written by one thread.
    import queue as _queue
    event_lines: _queue.SimpleQueue[str | None] = _queue.SimpleQueue()

    def event_writer() -> None:
        with events.open("a", buffering=1 << 20) as handle:
            while True:
                line = event_lines.get()
                if line is None:
                    return
                handle.write(line)
                while True:
                    try:
                        line = event_lines.get_nowait()
                    except _queue.Empty:
                        break
                    if line is None:
                        return
                    handle.write(line)
                handle.flush()

    threading.Thread(target=event_writer, name="harness-event-writer", daemon=True).start()

    capture = event_capture(original, event_lines.put)

    owner._event = capture  # type: ignore[method-assign]
    auth = bytes.fromhex(os.environ["STPD_P1_LOCAL_INFERENCE_AUTH"])
    listener = mpc.Listener(str(RUN / "handoff.sock"), family="AF_UNIX", authkey=auth)
    attached: list = []

    def accept() -> None:
        while True:
            try:
                connection = listener.accept()
            except OSError:
                return
            attached.append(connection)  # kept open until the learner stopped
            owner.attach_fast_handoff(connection)
            jline(events, {"t": time.time(), "kind": "harness_handoff_attached",
                           "count": len(attached)})

    threading.Thread(target=accept, daemon=True).start()

    def status() -> None:
        while not STOP.exists():
            time.sleep(10)
            if STOP.exists() and STOP.read_text().startswith(("service", "disk stop")):
                # The service failed (or the disk watermark drained the env side): the
                # learner stops now, never waits for data until its deadline. A service's
                # hand-off EOF also fences input.
                (work / "owner" / "STOP").write_text("service stopped")
            try:
                jline(RUN / "learner-status.jsonl", {
                    "t": time.time(), "version": owner.version, "updates": owner.updates,
                    "queued_rows": owner.queue.occupied, "timing": dict(owner.timing),
                    "fenced": owner.input_fenced, **owner.fast_status(),
                    **({"control_lock_timing": owner.control_lock.snapshot()}
                       if hasattr(owner.control_lock, "snapshot") else {})})
            except Exception as error:  # noqa: BLE001 - a status read never stops the run
                jline(RUN / "learner-status.jsonl", {"t": time.time(), "error": repr(error)})

    threading.Thread(target=status, daemon=True).start()
    def profile() -> None:
        # Stack sampling of every learner thread, in-process: ptrace is blocked on
        # Friday and faulthandler sampling crashed processes (h100e/h100f).
        # sys._current_frames under the GIL is safe; 5 Hz, top stacks every 60 s.
        import collections
        import traceback
        counts: dict = collections.defaultdict(collections.Counter)
        last = time.time()
        tick = os.sysconf("SC_CLK_TCK")

        def thread_cpu() -> dict:
            # Per-thread CPU seconds from /proc (utime+stime), keyed by Python name.
            out: dict = collections.Counter()
            for t in threading.enumerate():
                try:
                    f = Path(f"/proc/self/task/{t.native_id}/stat").read_text()
                    v = f[f.rindex(")") + 2:].split()
                    out[t.name] += (int(v[11]) + int(v[12])) / tick
                except (OSError, ValueError, TypeError):
                    pass
            return out
        cpu_last = thread_cpu()
        while not STOP.exists():
            time.sleep(0.2)
            names = {t.ident: t.name for t in threading.enumerate()}
            for ident, frame in sys._current_frames().items():
                name = names.get(ident, str(ident))
                if name == "rl-profile":
                    continue
                stack = traceback.extract_stack(frame)[-6:]
                counts[name][" < ".join(f"{Path(f.filename).name}:{f.name}:{f.lineno}"
                                        for f in reversed(stack))] += 1
            if time.time() - last >= 60:
                last = time.time()
                top = {name: c.most_common(6) for name, c in counts.items()
                       if name == "MainThread" or sum(c.values()) >= 50}
                cpu_now = thread_cpu()
                cpu = {n: round(cpu_now[n] - cpu_last.get(n, 0.0), 2) for n in cpu_now
                       if cpu_now[n] - cpu_last.get(n, 0.0) >= 0.05}
                cpu_last = cpu_now
                jline(RUN / "learner-profile.jsonl", {"t": last, "samples": {
                    name: sum(c.values()) for name, c in counts.items()}, "top": top,
                    "thread_cpu_s": cpu})
                counts.clear()

    threading.Thread(target=profile, daemon=True, name="rl-profile").start()
    # #604 M1: the window after the restore, which the services drain by
    ready = RUN / ".learner.ready.tmp"
    ready.write_text(json.dumps({"generation": owner.generation, "at": time.time(),
                                 "wall_seconds": owner.config.wall_seconds,
                                 "deadline_at": owner.deadline_at}))
    ready.replace(RUN / "learner.ready")
    failure = summary = trace = None
    try:
        summary = owner.run()
    except BaseException as error:  # noqa: BLE001 - reported
        failure = f"{type(error).__name__}: {getattr(error, 'code', '')} {error}"
        import traceback
        trace = "".join(traceback.format_exception(error))  # keeps the __cause__ chain
        print(trace, file=sys.stderr, flush=True)
    finally:
        report = {"failure": failure, "summary": summary, "timing": dict(owner.timing),
                  "input_failure": owner.input_failure,
                  "failure_trace": trace if failure else None,
                  "version": owner.version, "updates": owner.updates,
                  "fast": owner.fast_status(), "attached": len(attached),
                  "clock": clock(owner, started)}
        try:
            owner.close()
        except BaseException as error:  # noqa: BLE001
            report["close_failure"] = repr(error)
        (RUN / "learner-report.json").write_text(json.dumps(report, default=str, indent=1))
        cause = learner_config.input_cause(owner.input_failure)
        reason = f"learner failure {failure}" if failure else "learner ended"
        if not stop_once(reason + (f"; input_failure {cause}" if cause else "")) and cause:
            # The first reason stays the first line (readers match its start); a service's
            # downstream failure often wins the race, so the learner's input failure is
            # added below it (V4 smoke-h1c: STOP said only ConnectionRefusedError).
            with open(STOP, "a") as handle:
                handle.write(f"\nlearner input_failure {cause}")
        listener.close()
    return failure


def service() -> None:
    import multiprocessing.connection as mpc

    import torch
    from stpd.p1.fast_mu_follower import FastMuFollower
    from stpd.p1.frame_compiler import FrameCompiler
    from stpd.p1.inference_service import (
        FastInferenceService,
        NodeMuSource,
        python_env_sha256,
    )
    from stpd.p1.input import V2_R19_INPUT_SPEC
    from stpd.p1.vocabulary import public_vocabulary
    from stpd.rl.fast_assembly import FastSegmentAssembler
    from stpd.rl.fast_handoff import (
        DurableSegmentWriter,
        SegmentHandoff,
        ShmSegmentSender,
    )
    from stpd.rl.fast_source import build_instance_labels

    index = int(os.environ.get("SVC_INDEX", "0"))  # s1d: K services on one card (MPS)
    tag = f"-{index}"
    while not (RUN / "learner.ready").exists():
        if STOP.exists():
            return
        time.sleep(1)
    vocabulary = public_vocabulary(V2_R19_INPUT_SPEC)
    compiler = FrameCompiler(vocabulary)
    # s1f: the node mu cache takes flock locks on every read (refresh.lock, readers.lock);
    # NodeMuCache assumes node-local scratch, so keep it off NFS ($TMPDIR is node-local).
    # s1g/h100a: NodeMuSource._cache() re-reads the learner attachment on every latest()
    # and load(); with it on NFS a follower thread sat in D state in nfs open
    # (nfs_set_open_stateid_locked) for > 120 s -> MU_FOLLOWER_STALLED (stage load; s1f's
    # stall was the same open, before read.lock). The attachment is written once per run
    # (it is replaced only on a learner restore, which this harness never does: a fence
    # fails the run), so give each service a node-local copy taken after learner.ready.
    local = Path(os.environ["TMPDIR"]) / f"inference{tag}.json"
    pending = local.with_suffix(".pending")
    pending.write_bytes((RUN / "inference.json").read_bytes())
    pending.replace(local)
    source = NodeMuSource(local, Path(os.environ["TMPDIR"]) / f"mu-cache{tag}", interval=2)
    first = source.latest()
    holder: dict = {}
    kwargs = dict(K["service_kwargs"])
    # #632: the learner's performance.score_head_fp32 (learner_config), passed only when on
    if K["score_head_fp32"]:
        kwargs["score_head_fp32"] = True
    # #529 R7 audit games: every mu such a game's segments bind is archived by sha256
    # (run dir, `mu_archive_gb` split over the services; full = that row refused loudly),
    # read from this node's mu cache under its reader lock.
    audit: dict = {}
    if K["r7_games_per_hour"] > 0:
        from stpd.rl.fast_mu_pack import local_mu_archive, node_cache_weights

        audit["mu_archive"] = local_mu_archive(
            RUN / f"mu-archive{tag}",
            max_bytes=int(K["mu_archive_gb"] * 1e9 / K["services"]))
    # RL5-METHODS A2: passed only when not 1 / 1 / 1 (preflight then needs the feature),
    # so the default runs on any source as before.
    combat_weights = K["hp_combat_weights"]
    hp = {"hp_weights": combat_weights} if any(w != 1 for w in combat_weights.values()) else {}
    # Ticket H: passed only off the default (preflight then needs the feature).
    if K["hp_potion_mode"] != "points":
        hp["hp_potion_mode"] = K["hp_potion_mode"]
    assembler = FastSegmentAssembler(
        assembler_id=f"fc{tag}", compiler_identity=compiler.identity,
        segment_format=K["segment_format"], **hp, **audit,
        emit=lambda segment: holder["h"].submit(segment),
        on_closed=lambda item: holder["h"].submit_closed(item))
    auth = bytes.fromhex(os.environ["STPD_P1_LOCAL_INFERENCE_AUTH"])
    connection = mpc.Client(str(RUN / "handoff.sock"), family="AF_UNIX", authkey=auth)
    sender = ShmSegmentSender(connection, assembler_id=assembler.instance_id)
    holder["h"] = SegmentHandoff(
        DurableSegmentWriter(RUN / f"segments{tag}", instance_id=assembler.instance_id), sender,
        labeler=build_instance_labels,
        write_workers=K["handoff_write_workers"])
    workers = K["service_prepare_workers"]
    cpus = sorted(os.sched_getaffinity(0))
    mine = layout.service_cpus(cpus, workers, index)
    import inspect
    exit_option = ({"exit_code_on_failure": 70} if "exit_code_on_failure" in
                   inspect.signature(FastInferenceService).parameters else {})
    # RL5-METHODS A3: passed only below 1, so the default runs on a pre-A3 source too.
    low = float(K["sampling_temperature_min"])
    sampling_floor = {"temperature_min": low} if low != 1 else {}
    service = FastInferenceService(
        vocabulary, compiler.identity, assembler,
        training_generation=first["training_generation"], prepare_workers=workers,
        prepare_cpus=mine, max_rows=K["service_max_rows"], device="cuda",
        failure_dir=str(RUN / f"failures{tag}"),
        **sampling_floor,
        **{"window_ms": float(K["service_window_ms"]),
           "max_job_rows": K["service_max_job_rows"],
           "compile": K["service_compile"], **kwargs}, **exit_option)
    weights = ({"weights": lambda identity: node_cache_weights(source._cache(refresh=False),
                                                               identity)} if audit else {})
    follower = FastMuFollower(source, service, interval=float(K["mu_poll_seconds"]), **weights)
    if not follower.step():
        raise SystemExit("first mu refused")
    follower.start()
    # s1g: service 4's mu load (normally 0.2-0.6 s) passed the 120 s limit, service 1's
    # took 18.6 s. Diagnostics only: once a stage is held > STALL_DUMP_S, dump every
    # thread's stack into this service's log (one dump per stage episode), so the next
    # stall names the blocking call. Limits and the watchdog stay as merged (#488).
    def stall_dumper() -> None:
        import faulthandler
        limit, dumped = float(K["stall_dump_seconds"]), None
        while not follower.stopped():
            stage, began = follower.mark
            held = time.monotonic() - began if began is not None else 0.0
            if stage and began is not None and held > limit and dumped != (stage, began):
                dumped = (stage, began)
                print(json.dumps({"stall_dump": stage, "held_seconds": round(held, 1),
                                  "loadavg": os.getloadavg()}), flush=True)
                faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                sys.stdout.flush()
            time.sleep(2)
    threading.Thread(target=stall_dumper, name="stall-dumper", daemon=True).start()
    info = {"host": service.address[0], "port": service.address[1],
            "authkey_hex": service.auth.hex(), "env_mark": python_env_sha256(),
            "compiler_identity": compiler.identity}
    temporary = RUN / f".service{tag}.json.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(info, handle)
    os.rename(temporary, RUN / f"service{tag}.json")
    print(json.dumps({"ready": True, "index": index, "device": torch.cuda.get_device_name(0),
                      "mu": follower.offered, "kwargs": kwargs}), flush=True)
    log = RUN / f"service-status{tag}.jsonl"
    error = None
    # Orderly end: the services drain (finish(), end message, follower stopped) before the
    # learner's window closes the mu source; otherwise the follower sees the source gone
    # and the service fails loud (smoke2). The window is the learner's own (#604 M1).
    drain_at = service_drain_at(json.loads((RUN / "learner.ready").read_text()),
                                float(K["drain_seconds"]))
    # s1f: env nodes join and leave on their own; DRAIN tells them to stop their drivers
    # cleanly ENV_DRAIN_S before the services drain, so a late node ends with the GPU.
    env_drain_at = drain_at - float(K["env_drain_seconds"])
    if os.environ.get("SVC_INDEX", "0") == "0" and not (RUN / "env-drain-at").exists():
        (RUN / "env-drain-at").write_text(f"{env_drain_at:.0f}\n")  # launcher: late env join check
    while not STOP.exists() and time.time() < drain_at:
        time.sleep(5)
        if time.time() >= env_drain_at and not (RUN / "DRAIN").exists():
            (RUN / "DRAIN").write_text(f"{time.time()}\n")
        try:
            follower.check()
            handoff_error = holder["h"].error
            if handoff_error is not None:
                raise handoff_error
        except BaseException as caught:  # noqa: BLE001 - stops the chain loudly
            error = repr(caught)
            stop_once("service failure " + error)
        jline(log, {"t": time.time(), "service": {k: v for k, v in service.stats.items()
                                                  if isinstance(v, (int, float))},
                    "follower": follower.status(), "handoff": dict(holder["h"].counters),
                    "handoff_q": holder["h"].queue.qsize(),  # c3c: SegmentHandoff queue depth
                    "assembler": {k: v for k, v in assembler.report().items()
                                  if k not in ("referenced_mu",)}})
    follower.stop()
    report = {"error": error, "service": {k: v for k, v in service.stats.items()
                                          if isinstance(v, (int, float, str, dict))},
              "follower": follower.status(), "mu_history": follower.history,
              "assembler": assembler.report()}
    closed = service.close()
    report["close"] = closed if isinstance(closed, dict) else repr(closed)
    # #482: only a clean run says the orderly end; a failure releases only (learner fences).
    if error is None:
        holder["h"].finish()
    else:
        holder["h"].close()
    report["handoff"] = holder["h"].counters
    (RUN / f"service-report{tag}.json").write_text(json.dumps(report, default=str, indent=1))
    if error is not None:
        raise SystemExit(70)  # a failed service never exits 0 (review B2)


# ---------------------------------------------------------------------------
# RL6 roles (opt-in: [rl6] profile + FC_RL6=1).  Nothing below runs for an RL5
# job, and every path/knob comes from job-env.sh (never a host or credential).


def rl6_config() -> dict[str, Any]:
    raw = os.environ.get("FC_RL6_CONFIG")
    if raw:
        try:
            value = json.loads(raw)
        except ValueError as error:
            raise SystemExit(f"FC_RL6_CONFIG is not JSON: {error!r}") from None
        if not isinstance(value, dict):
            raise SystemExit("FC_RL6_CONFIG must be a JSON object")
        return value
    value = K.get("rl6")
    if not isinstance(value, dict):
        raise SystemExit("RL6 role without an [rl6] profile section")
    return value


def rl6_number(name: str, default: float = 0.0) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        raise SystemExit(f"{name} is not a number") from None


def rl6_int(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        raise SystemExit(f"{name} is not an integer") from None


def rl6_extra_option(flag: str, default: str | None = None) -> str | None:
    """Optional extra CLI option after ``roles.py ROLE RUN`` (R20 launcher)."""
    args = sys.argv[3:]
    for index, arg in enumerate(args):
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
    return default


def rl6_write(path: Path, value: Any) -> None:
    try:
        path.write_text(json.dumps(value, indent=1, default=str) + "\n")
    except OSError as error:
        print(f"cannot write {path}: {error!r}", file=sys.stderr, flush=True)


def rl6_forwarded(argv: list[str], rc_path: Path,
                  log_path: Path | None = None) -> int:
    """Run one role child, forwarding TERM/INT; the rc file is its only exit fact.

    With `log_path`, the child's merged stdout/stderr is tee'd there as well, so
    the learner's per-rank JSON summaries stay readable after torchrun exits.
    """
    print(json.dumps({"rl6_argv": argv}), flush=True)
    child = subprocess.Popen(
        argv, stdout=subprocess.PIPE if log_path else None,
        stderr=subprocess.STDOUT if log_path else None)
    previous: dict[int, Any] = {}

    def forward(signum: int, _frame: Any) -> None:
        with contextlib.suppress(ProcessLookupError):
            child.send_signal(signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            previous[signum] = signal.signal(signum, forward)
    try:
        if log_path is not None and child.stdout is not None:
            with log_path.open("wb") as log:
                for line in child.stdout:
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                    log.write(line)
        code = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    rl6_write(rc_path, code)
    return code


def rl6_inference() -> int:
    """GPU 0: one DHR1 binary inference server (CommitAck live mode).

    ``FC_RL6_INFERENCE_WORKERS`` workers share the card.  Each worker gets a
    deterministic endpoint (``base_port + w`` or ``{socket}.{w}``), its own
    listening/report/log/episode file and a unique ``inf{w}`` page prefix; the
    single-worker case keeps every historical name and command byte-identical.
    """
    rl6_launch = importlib.import_module("rl6_launch")

    config = rl6_config()
    workers = rl6_int("FC_RL6_INFERENCE_WORKERS",
                      int(config.get("inference_workers", 1)))
    worker = rl6_int("FC_RL6_WORKER_INDEX", 0)
    if not 1 <= workers <= rl6_launch.RL6_MAX_INFERENCE_WORKERS:
        raise SystemExit(f"FC_RL6_INFERENCE_WORKERS out of range: {workers}")
    if not 0 <= worker < workers:
        raise SystemExit(f"FC_RL6_WORKER_INDEX out of range: {worker}/{workers}")
    artifacts = rl6_launch.inference_worker_artifacts(
        RUN, workers, episode_log=config.get("episode_log"))
    artifact = artifacts[worker]
    transport = str(os.environ.get("FC_RL6_TRANSPORT")
                    or config.get("transport", "unix"))
    endpoint = rl6_launch.inference_worker_endpoint(
        rl6_launch.allocated_endpoint(os.environ["FC_RL6_SOCKET"], RUN, owner=True),
        worker, transport=transport)
    listening = (os.environ.get("FC_RL6_LISTENING_FILE")
                 or str(artifact["listening_file"]))
    report = (os.environ.get("FC_RL6_REPORT_FILE")
              or str(artifact["report"]))
    if (bool(config.get("r20_native", False))
            or os.environ.get("FC_RL6_R20_NATIVE", "0") == "1"):
        shm_name = (rl6_extra_option("--r20-shm-name")
                    or os.environ.get("FC_RL6_SHM_NAME")
                    or str(config.get("shm_name") or "")
                    or f"/dev/shm/rl6-r20-{os.environ.get('SLURM_JOB_ID', 'local')}")
        argv = [sys.executable, "-m", "stpd.rl6_native.inference_owner",
                "--r20-native",
                "--r20-shm-name", shm_name,
                "--socket", endpoint,
                "--ready-file", listening,
                "--shard-dir", os.environ["FC_RL6_SHARD_DIR"],
                "--publish-dir", os.environ["FC_RL6_PUBLISH_DIR"],
                "--vocabulary", os.environ["FC_RL6_VOCAB_PATH"],
                "--model", os.environ["FC_RL6_SERVICE_MODEL"],
                "--max-batch-rows", str(rl6_int("FC_RL6_MAX_BATCH_ROWS", 256)),
                "--max-wait-ms", str(rl6_number("FC_RL6_MAX_WAIT_MS", 2.0)),
                "--episode-chunk-steps", str(rl6_int(
                    "FC_RL6_EPISODE_CHUNK_STEPS",
                    int(config.get("episode_chunk_steps", 32)))),
                "--max-connections", str(rl6_int("FC_RL6_MAX_CONNECTIONS", 256)),
                "--poll-interval-s", str(rl6_number("FC_RL6_POLL_INTERVAL_S", 2.0)),
                "--seed", str(rl6_int("FC_RL6_SEED", 1)),
                "--device", "cuda:0",
                "--report", report,
                "--graph-preset", str(config.get("graph_preset") or "r20_native")]
        action_b8 = bool(rl6_int(
            "FC_RL6_ACTION_BUCKET_8",
            int(bool(config.get("action_bucket_8", True)))))
        argv.append("--action-bucket-8" if action_b8 else "--no-action-bucket-8")
        for env_name, key, flag in (
                ("FC_RL6_IO_SHARDS", "io_shards", "--io-shards"),
                ("FC_RL6_DECODE_WORKERS", "decode_workers", "--decode-workers"),
                ("FC_RL6_HOT_TARGET_ROWS", "hot_target_rows", "--hot-target-rows"),
                ("FC_RL6_HOT_MAX_WAIT_MS", "hot_max_wait_ms", "--hot-max-wait-ms"),
                ("FC_RL6_COLD_MAX_WAIT_MS", "cold_max_wait_ms", "--cold-max-wait-ms"),
                ("FC_RL6_SHM_ARENA_GIB", "shm_arena_gib", "--shm-arena-gib"),
                ("FC_RL6_CHUNK_RING_CAPACITY", "chunk_ring_capacity",
                 "--chunk-ring-capacity"),
                ("FC_RL6_AUDIT_SAMPLE_MODULUS", "audit_sample_modulus",
                 "--audit-sample-modulus")):
            raw = os.environ.get(env_name)
            if raw in (None, ""):
                value = config.get(key)
                if value is None:
                    continue
            else:
                value = raw
            argv += [flag, str(value)]
        if bool(config.get("compact_graphs", False)):
            argv.append("--compact-graphs")
        if bool(config.get("reuse_graph_shapes", False)):
            argv.append("--reuse-graph-shapes")
        if rl6_int("FC_RL6_TIGHT_BUCKETS",
                   int(bool(config.get("tight_buckets", False)))):
            argv.append("--tight-buckets")
        if rl6_int("FC_RL6_COMPILE_INFERENCE",
                   int(bool(config.get("compile_inference", False)))):
            argv.append("--compile-inference")
        if os.environ.get("FC_RL6_SAMPLE_METRICS") == "1":
            argv.append("--sample-metrics")
        checkpoint = (os.environ.get("FC_RESUME_CHECKPOINT")
                      or os.environ.get("FC_RL6_CHECKPOINT"))
        if checkpoint:
            argv += ["--checkpoint", checkpoint]
        else:
            weights = os.environ.get("FC_RL6_WEIGHTS")
            if weights:
                argv += ["--weights", weights]
        fraction = os.environ.get("FC_RL6_GREEDY_WORKER_FRACTION")
        if fraction in (None, ""):
            fraction = str(config.get("greedy_worker_fraction", 0.0))
        argv += ["--greedy-worker-fraction", str(float(fraction))]
        episode_log = (os.environ.get("FC_RL6_EPISODE_LOG")
                       or (str(artifact["episode_log"])
                           if artifact["episode_log"] is not None else ""))
        if episode_log:
            path = Path(episode_log)
            argv += ["--episode-log",
                     str(path if path.is_absolute() else RUN / path)]
        rc_name = ("rl6-inference-rc" if workers == 1
                   else f"rl6-inference-rc-{worker}")
        return rl6_forwarded(argv, RUN / rc_name)
    argv = [sys.executable, "-m", "stpd.p1.inference_service", "rl6-dhr1",
            "--socket", endpoint,
            "--ready-file", listening,
            "--shard-dir", os.environ["FC_RL6_SHARD_DIR"],
            "--publish-dir", os.environ["FC_RL6_PUBLISH_DIR"],
            "--vocabulary", os.environ["FC_RL6_VOCAB_PATH"],
            "--model", os.environ["FC_RL6_SERVICE_MODEL"],
            "--max-batch-rows", str(rl6_int("FC_RL6_MAX_BATCH_ROWS", 256)),
            "--max-wait-ms", str(rl6_number("FC_RL6_MAX_WAIT_MS", 2.0)),
            "--episode-chunk-steps", str(rl6_int(
                "FC_RL6_EPISODE_CHUNK_STEPS",
                int(config.get("episode_chunk_steps", 64)))),
            "--max-connections", str(rl6_int("FC_RL6_MAX_CONNECTIONS", 256)),
            "--poll-interval-s", str(rl6_number("FC_RL6_POLL_INTERVAL_S", 2.0)),
            "--seed", str(rl6_int("FC_RL6_SEED", 1)),
            "--device", "cuda:0",
            "--report", report]
    if workers > 1:
        argv += ["--page-prefix",
                 os.environ.get("FC_RL6_PAGE_PREFIX", str(artifact["page_prefix"]))]
        sampling_seed = rl6_launch.worker_sampling_seed(
            rl6_int("FC_RL6_SEED", 1), worker, workers)
        if sampling_seed is not None:
            argv += ["--sampling-seed", str(sampling_seed)]
    if not rl6_int("FC_RL6_USE_CUDA_GRAPH", 1):
        argv.append("--no-cuda-graph")
    if rl6_int("FC_RL6_COMPILE_INFERENCE",
               int(bool(config.get("compile_inference", False)))):
        argv.append("--compile-inference")
    sidecar_format = (os.environ.get("FC_RL6_SIDECAR_FORMAT")
                      or str(config.get("sidecar_format") or "")).strip().lower()
    if sidecar_format in ("json", "bin"):
        argv += ["--sidecar-format", sidecar_format]
    if rl6_int("FC_RL6_TIGHT_BUCKETS", int(bool(config.get("tight_buckets", False)))):
        argv.append("--tight-buckets")
    probe_config = dict(config)
    aggregation_mode = os.environ.get("FC_RL6_BATCH_AGGREGATION")
    if aggregation_mode not in (None, ""):
        probe_config["batch_aggregation"] = aggregation_mode.strip()
    aggregation_target = os.environ.get("FC_RL6_AGGREGATION_TARGET_ROWS")
    if aggregation_target not in (None, ""):
        probe_config["aggregation_target_rows"] = rl6_int(
            "FC_RL6_AGGREGATION_TARGET_ROWS")
    aggregation_wait = os.environ.get("FC_RL6_AGGREGATION_MAX_WAIT_MS")
    if aggregation_wait not in (None, ""):
        probe_config["aggregation_max_wait_ms"] = rl6_number(
            "FC_RL6_AGGREGATION_MAX_WAIT_MS")
    try:
        argv += rl6_launch.inference_probe_flags(probe_config)
    except rl6_launch.Rl6PlanError as error:
        raise SystemExit(str(error)) from None
    if os.environ.get("FC_RL6_SAMPLE_METRICS") == "1":
        argv.append("--sample-metrics")
    # A resumed generation must serve the checkpoint the learner restored from
    # its very first step.  Otherwise the new inference page group is emitted at
    # v0, every page is stale under max_policy_lag, and both sides wait forever.
    # ``FC_RL6_WEIGHTS`` stays a raw state-dict warm start (``--weights``); only
    # a complete checkpoint may take the ``--checkpoint`` path.
    checkpoint = (os.environ.get("FC_RESUME_CHECKPOINT")
                  or os.environ.get("FC_RL6_CHECKPOINT"))
    if checkpoint:
        argv += ["--checkpoint", checkpoint]
    else:
        weights = os.environ.get("FC_RL6_WEIGHTS")
        if weights:
            argv += ["--weights", weights]
    fraction = os.environ.get("FC_RL6_GREEDY_WORKER_FRACTION")
    if fraction in (None, ""):
        fraction = str(config.get("greedy_worker_fraction", 0.0))
    argv += ["--greedy-worker-fraction", str(float(fraction))]
    episode_log = (os.environ.get("FC_RL6_EPISODE_LOG")
                   or (str(artifact["episode_log"])
                       if artifact["episode_log"] is not None else ""))
    if episode_log:
        path = Path(episode_log)
        argv += ["--episode-log",
                 str(path if path.is_absolute() else RUN / path)]
    rc_name = ("rl6-inference-rc" if workers == 1
               else f"rl6-inference-rc-{worker}")
    return rl6_forwarded(argv, RUN / rc_name)


def _watch_rl6_publications(publish_dir: Path, stop: threading.Event) -> None:
    """Append one `checkpoint_published` line per new policy version.

    supervise.py's checkpoint retention/run record reads those lines; the DHR1
    service hot-reloads the same atomic `latest.json`, so one file is the truth.
    """
    latest = publish_dir / "latest.json"
    seen: int | None = None
    try:
        seen = int(json.loads(latest.read_text())["policy_version"])
    except (OSError, ValueError, KeyError, TypeError):
        seen = None
    while not stop.wait(2.0):
        try:
            record = json.loads(latest.read_text())
            version = int(record["policy_version"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if seen is not None and version <= seen:
            continue
        seen = version
        try:
            with (RUN / "learner-events.jsonl").open("a") as handle:
                handle.write(json.dumps({
                    "t": time.time(), "kind": "checkpoint_published",
                    "policy_version": version,
                    "published_at": record.get("created_unix"),
                    "total_rows": record.get("total_rows")}, default=str) + "\n")
        except OSError:
            return


def _rl6_rank0_summary(path: Path) -> dict[str, Any] | None:
    """The rank-0 JSON summary in torchrun's merged output (each rank prints one)."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            index = start + 1
            continue
        index = end
        if isinstance(value, dict) and "schema" in value:
            found.append(value)
    rank0 = [item for item in found if item.get("rank") == 0]
    return (rank0 or found or [None])[-1]


def rl6_learner() -> int:
    """GPU 1+2: torchrun --nproc_per_node=2 -m stpd.rl.rl6_runner."""
    learner_execution_flags = importlib.import_module(
        "rl6_launch").learner_execution_flags

    mode = os.environ.get("FC_RL6_MODE", "ppo")
    config = rl6_config()
    argv = [sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={rl6_int('FC_RANKS', 2)}",
            "--standalone", "-m", "stpd.rl.rl6_runner",
            "--mode", mode,
            "--model", os.environ["FC_RL6_MODEL_ARCH"],
            "--device", "cuda",
            "--shard-root", os.environ["FC_RL6_SHARD_DIR"],
            "--publish-dir", os.environ["FC_RL6_PUBLISH_DIR"],
            "--vocab-path", os.environ["FC_RL6_VOCAB_PATH"],
            "--dataset-rows", str(rl6_int("FC_RL6_DATASET_ROWS", 16384)),
            "--microbatch-rows", str(rl6_int("FC_RL6_MICROBATCH_ROWS", 256)),
            "--target-kl", str(rl6_number("FC_RL6_TARGET_KL", 0.03)),
            "--advantage-norm", str(config.get("advantage_norm", "by_combat")),
            "--gae-lambda", str(config.get("gae_lambda", 0.99)),
            "--combat-end-kappa", str(config.get("combat_end_kappa", 0.5)),
            "--publish-every", str(rl6_int("FC_RL6_PUBLISH_EVERY", 1)),
            "--milestone-every", str(rl6_int("FC_RL6_MILESTONE_EVERY", 0)),
            "--keep-recent", str(rl6_int("FC_RL6_KEEP_RECENT", 5)),
            "--seed", str(rl6_int("FC_RL6_SEED", 1)),
            "--output", str(RUN / "learner-summary.json")]
    milestone_dir = os.environ.get("FC_RL6_MILESTONE_DIR")
    if milestone_dir:
        argv += ["--milestone-dir", milestone_dir]
    if rl6_int("FC_RL6_EMA_WARMUP", int(bool(config.get("ema_warmup", False)))):
        argv.append("--ema-warmup")
    if rl6_int("FC_RL6_WARMUP_HEAD", int(bool(config.get("warmup_head", False)))):
        argv.append("--warmup-head")
    learner_config_effective = dict(config)
    if os.environ.get("FC_RL6_TIGHT_BUCKETS") not in (None, ""):
        learner_config_effective["tight_buckets"] = bool(
            rl6_int("FC_RL6_TIGHT_BUCKETS",
                    int(bool(config.get("tight_buckets", False)))))
    shm_name = (rl6_extra_option("--shm-name")
                or os.environ.get("FC_RL6_SHM_NAME")
                or str(config.get("shm_name") or ""))
    if "--shm-name" in sys.argv[3:] and not rl6_extra_option("--shm-name"):
        raise SystemExit("--shm-name requires a value")
    if shm_name:
        learner_config_effective["shm_name"] = shm_name
    if "--action-bucket-8" in sys.argv[3:]:
        learner_config_effective["action_bucket_8"] = True
    elif os.environ.get("FC_RL6_ACTION_BUCKET_8") not in (None, ""):
        learner_config_effective["action_bucket_8"] = bool(
            rl6_int("FC_RL6_ACTION_BUCKET_8", 0))
    elif bool(config.get("action_bucket_8", False)):
        learner_config_effective["action_bucket_8"] = True
    argv += learner_execution_flags(learner_config_effective, mode)
    if os.environ.get("FC_RL6_SAMPLE_METRICS") == "1":
        argv += ["--step-metrics-dir", str(RUN)]
    steps = rl6_int("FC_RL6_STEPS", 0)
    if steps:
        argv += ["--steps", str(steps)]
    wall = rl6_number("FC_RL6_WALL", 0)
    if wall:
        argv += ["--wall-seconds", str(wall)]
    if mode == "distill":
        teacher = os.environ.get("FC_RL6_TEACHER_JSON")
        if not teacher:
            print("rl6 distillation without FC_RL6_TEACHER_JSON", file=sys.stderr,
                  flush=True)
            return 2
        argv += ["--teacher-json", teacher,
                 "--rows", str(rl6_int("FC_RL6_DISTILL_ROWS", 5_000_000)),
                 "--distill-temperature", str(rl6_number("FC_RL6_DISTILL_TEMPERATURE", 3.0)),
                 "--distill-decay-steps", str(rl6_int("FC_RL6_DISTILL_DECAY_STEPS", 1000))]
    checkpoint = os.environ.get("FC_RL6_CHECKPOINT") or os.environ.get("FC_RESUME_CHECKPOINT")
    if checkpoint:
        argv += ["--checkpoint", checkpoint]
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_rl6_publications,
                               args=(Path(os.environ["FC_RL6_PUBLISH_DIR"]), stop),
                               name="rl6-publications", daemon=True)
    watcher.start()
    run_log = RUN / "rl6-learner-run.log"
    try:
        code = rl6_forwarded(argv, RUN / "rl6-learner-rc", log_path=run_log)
    finally:
        stop.set()
        watcher.join(timeout=5.0)
    if code != 0:
        return code  # no report: gpu.sh's signal/nonzero rc is the resume fact
    summary = _rl6_rank0_summary(run_log)
    if summary is None:
        summary_path = RUN / "learner-summary.json"
        try:
            summary = json.loads(summary_path.read_text())
        except (OSError, ValueError) as error:
            rl6_write(RUN / "learner-report.json", {
                "schema": "stpd/rl6-learner-report-1",
                "failure": f"rl6_runner_wrote_no_summary: {error!r}",
                "summary": None})
            return 6
    if summary.get("failure"):
        rl6_write(RUN / "learner-report.json", {
            "schema": "stpd/rl6-learner-report-1",
            "failure": summary["failure"], "summary": summary})
        return 6
    report = {
        "schema": "stpd/rl6-learner-report-1", "failure": None,
        "summary": {**summary, "window_end": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "clock": {"wall_seconds": summary.get("elapsed_seconds"),
                  "training_seconds": summary.get("elapsed_seconds"),
                  "chain_training_seconds": None,
                  "chain_training_budget_seconds": None},
        "rl6": {"model_arch": summary.get("model_arch"), "mode": mode,
                "policy_version": summary.get("policy_version")}}
    rl6_write(RUN / "learner-report.json", report)
    return 0


def resolve_direct_baseline(config, environ):
    """Do not let inherited variables silently change a pinned initial state."""
    baseline = str(config.get("direct_baseline") or "").strip()
    if baseline and environ.get("STS2_HEADLESS_DIRECT_BASELINE_JSON", "").strip():
        raise ValueError("explicit progress JSON conflicts with direct_baseline")
    for key in ("FC_RL6_DIRECT_BASELINE", "STS2_HEADLESS_DIRECT_BASELINE"):
        supplied = environ.get(key, "").strip()
        if supplied:
            if baseline and supplied != baseline:
                raise ValueError(f"{key} conflicts with direct_baseline")
            baseline = supplied
    return baseline


def rl6_direct_env(node_index: int, worker: int) -> None:
    """One pinned `Sts2Headless` DHR1 worker: no Node.js anywhere on this path.

    A TCP deployment carries the dial endpoint (``tcp://host:port``) straight
    to the native host; there is no local Unix socket and no proxy.  A single
    node keeps the shared-run-directory Unix path.
    """
    config = rl6_config()
    transport = str(config.get("transport", "unix"))
    socket = (os.environ.get("FC_RL6_DIAL_SOCKET")
              or os.environ.get("STS2_HEADLESS_DIRECT_SOCKET")
              or os.environ["FC_RL6_SOCKET"])
    if transport == "tcp" and not socket.startswith("tcp://"):
        raise SystemExit("rl6-direct-env tcp transport needs a tcp:// dial endpoint")
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0)) or [0]
    else:  # non-Linux import (tests): one logical CPU per worker
        cpus = list(range(max(1, os.cpu_count() or 1)))
    cpu = cpus[worker % len(cpus)]
    with contextlib.suppress(OSError, AttributeError):
        os.sched_setaffinity(0, {cpu})
    rl6_launch = importlib.import_module("rl6_launch")
    socket = rl6_launch.allocated_endpoint(socket, RUN, owner=False)
    format_rl6_worker_seed = rl6_launch.format_rl6_worker_seed

    workers = max(1, rl6_int("FC_RL6_ENV_WORKERS_PER_NODE", 1))
    worker_slot = node_index * workers + worker
    # Exact 1/W balance, independent of OS SO_REUSEPORT: every env slot maps
    # deterministically to one inference worker.  W=1 leaves the base endpoint
    # untouched, so the historical single-worker deployment is identical.
    inference_workers = max(1, rl6_int(
        "FC_RL6_INFERENCE_WORKERS", int(config.get("inference_workers", 1))))
    routed_worker = worker_slot % inference_workers
    if inference_workers > 1:
        socket = rl6_launch.inference_worker_endpoint(
            socket, routed_worker, transport=transport)
    seed_start = rl6_int("FC_RL6_SEED_START", rl6_int("FC_SEED_START", 0))
    attempt = rl6_int("FC_RL6_WORKER_ATTEMPT", 1)
    seed = format_rl6_worker_seed(seed_start, worker_slot, attempt)
    asc_spec = (os.environ.get("FC_RL6_ASCENSIONS")
                or str(config.get("ascensions") or "A0-A10")).strip().upper()
    asc_levels = [0]
    if "-" in asc_spec:
        parts = asc_spec.split("-", 1)
        try:
            lo = int(parts[0].lstrip("A"))
            hi = int(parts[1].lstrip("A"))
            if 0 <= lo <= hi <= 10:
                asc_levels = list(range(lo, hi + 1))
        except ValueError:
            asc_levels = list(range(11))
    else:
        try:
            single = int(asc_spec.lstrip("A"))
            if 0 <= single <= 10:
                asc_levels = [single]
        except ValueError:
            asc_levels = list(range(11))
    ascension = asc_levels[worker_slot % len(asc_levels)]
    character = (os.environ.get("FC_RL6_CHARACTER")
                 or str(config.get("character") or "Defect"))
    dotnet = (Path(os.environ.get("FC_SITE_NODE_RELEASE", ""))
              / str(os.environ.get("FC_SITE_DOTNET_DIR", "")) / "dotnet")
    dll = Path(os.environ.get("FC_SITE_ENV_CANDIDATE", "")) / CANDIDATE_DLL
    if not dotnet.is_file() or not dll.is_file():
        raise SystemExit(f"direct-host worker needs dotnet and Sts2Headless.dll: "
                         f"{dotnet} {dll}")
    max_steps_per_episode = rl6_int(
        "FC_RL6_MAX_STEPS_PER_EPISODE",
        int(config.get("max_steps_per_episode", 4096)))
    if max_steps_per_episode < 0:
        raise SystemExit(
            f"FC_RL6_MAX_STEPS_PER_EPISODE must be >= 0, got {max_steps_per_episode}")
    greedy_max_steps = rl6_int(
        "FC_RL6_GREEDY_MAX_STEPS_PER_EPISODE",
        int(config.get("greedy_max_steps_per_episode", 4096)))
    if greedy_max_steps < 0:
        raise SystemExit(
            f"FC_RL6_GREEDY_MAX_STEPS_PER_EPISODE must be >= 0, got {greedy_max_steps}")
    greedy_fraction = rl6_number(
        "FC_RL6_GREEDY_WORKER_FRACTION",
        float(config.get("greedy_worker_fraction", 0.0) or 0.0))
    # Smooth deterministic per-slot greedy assignment across the run so C#
    # (new_runs_only + greedy_max_steps + greedy save export) and the C++
    # gateway (RL6_ARM_GREEDY argmax) always agree on the exact same workers.
    is_greedy = (
        greedy_fraction > 0.0
        and int((worker_slot + 1) * greedy_fraction)
        > int(worker_slot * greedy_fraction)
    )
    arm_name = "greedy" if is_greedy else "control"
    save_starts_share = rl6_number(
        "FC_RL6_SAVE_STARTS_SHARE",
        float(config.get("save_starts_share", 0.0) or 0.0))
    save_pool_dir = (
        os.environ.get("FC_RL6_SAVE_POOL_DIR")
        or str(config.get("save_pool_dir") or "")
        or (str(Path(os.environ.get("TMPDIR") or "/tmp")
                / f"rl6-save-pool-{RUN.name}")
            if save_starts_share > 0.0 else "")
    )
    greedy_export_dir = (
        os.environ.get("FC_RL6_SAVE_GREEDY_EXPORT_DIR")
        or str(config.get("save_greedy_export_dir") or "")
        or (str(RUN / "rl6-greedy-saves") if save_starts_share > 0.0 else "")
    )
    env = dict(os.environ)
    env.update({
        "STS2_HEADLESS_DIRECT": "1",
        "STS2_HEADLESS_SHADOW": os.environ.get("FC_RL6_SHADOW_PARITY", "0"),
        "STS2_HEADLESS_DIRECT_SOCKET": socket,
        "STS2_HEADLESS_DIRECT_VOCAB": os.environ["FC_RL6_VOCAB_PATH"],
        "STS2_HEADLESS_DIRECT_ARM": arm_name,
        "STS2_HEADLESS_DIRECT_WORKER_SLOT": str(worker_slot),
        "STS2_HEADLESS_DIRECT_MAX_EPISODES": str(
            rl6_int("FC_RL6_DIRECT_MAX_EPISODES", 0)),
        "STS2_HEADLESS_DIRECT_MAX_STEPS_PER_EPISODE": str(max_steps_per_episode),
        "STS2_HEADLESS_DIRECT_GREEDY_MAX_STEPS": str(greedy_max_steps),
        "STS2_HEADLESS_DIRECT_SEED": str(seed),
        "STS2_HEADLESS_DIRECT_ASCENSION": str(ascension),
        "STS2_HEADLESS_DIRECT_CHARACTER": character,
        "STS2_HEADLESS_DIRECT_SAVE_STARTS_SHARE": str(save_starts_share),
        "STS2_HEADLESS_DIRECT_DIED_LATER_WEIGHT": str(
            float(config.get("died_later_weight", 0.5))),
        "STS2_HEADLESS_DIRECT_USES_PER_SAVE": str(
            int(config.get("uses_per_save", 8))),
        "STS2_HEADLESS_DIRECT_SAVE_POOL_MAX": str(
            int(config.get("save_pool_max", 16))),
        "STS2_HEADLESS_DIRECT_ACT_TARGET_MIN_GAMES": str(
            int(config.get("save_act_target_min_games", 30))),
        "STS2_HEADLESS_DIRECT_SAVE_ACT_TARGET": str(
            config.get("save_act_target") or "greedy_cell"),
        "STS2_HEADLESS_DIRECT_SAVE_ACT_FLOOR": str(
            float(config.get("save_act_floor", 0.10))),
        "STS2_HEADLESS_DIRECT_SAVE_GREEDY_SHARE": str(
            float(config.get("save_greedy_share", 0.25))),
        "STS2_HEADLESS_DIRECT_SAVE_GREEDY_PROBLEM_SHARE": str(
            float(config.get("save_greedy_problem_share", 0.35))),
        "STS2_HEADLESS_DIRECT_SAVE_PROBLEM_ACT_MODE": str(
            config.get("save_problem_act_mode") or "natural"),
        "STS2_HEADLESS_DIRECT_SAVE_POOL_DIR": save_pool_dir,
        "STS2_HEADLESS_DIRECT_GREEDY_EXPORT_DIR": greedy_export_dir,
        "STS2_HEADLESS_DIRECT_TIMEOUT_MS": str(
            rl6_int("FC_RL6_DIRECT_TIMEOUT_MS", int(config.get("direct_timeout_ms", 60000)))),
        "STS2_HEADLESS_FAST_CHAIN": "1",
        "STS2_HEADLESS_QUIET": "1",
        "DOTNET_PROCESSOR_COUNT": "1",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        # Stable aliases (the native implementation's own names are above).
        "STS2_DIRECT_HOST": "1",
        "STS2_DIRECT_SOCKET": socket,
        "STS2_DIRECT_VOCAB": os.environ["FC_RL6_VOCAB_PATH"],
        "STS2_DIRECT_MAX_EPISODES": str(rl6_int("FC_RL6_DIRECT_MAX_EPISODES", 0)),
        "STS2_DIRECT_MAX_STEPS_PER_EPISODE": str(
            rl6_int("FC_RL6_MAX_STEPS_PER_EPISODE",
                    int(config.get("max_steps_per_episode", 4096)))),
    })
    if transport == "tcp":
        # The optional local reset/load listener accepts a Unix path only.
        env["STS2_HEADLESS_DIRECT_NO_CONTROL"] = "1"
    direct_baseline = resolve_direct_baseline(config, os.environ)
    if direct_baseline:
        env["STS2_HEADLESS_DIRECT_BASELINE"] = direct_baseline
    command = [str(dotnet), str(dll)]
    if rl6_int("FC_RL6_NUMA_PINNING", 0) and shutil.which("numactl"):
        numa_nodes = max(1, rl6_int("FC_RL6_NUMA_NODES", 2))
        numa = min(numa_nodes - 1, (cpu * numa_nodes) // max(1, len(cpus)))
        command = ["numactl", f"--cpunodebind={numa}", f"--physcpubind={cpu}", *command]
    print(json.dumps({"rl6_worker": worker, "node": node_index, "cpu": cpu,
                      "arm": arm_name, "socket": socket, "seed": seed,
                      "ascension": ascension,
                      "inference_worker": routed_worker,
                      "command": command}), flush=True)
    os.execvpe(command[0], command, env)


def rl6_worker_supervisor(node_index: int, worker: int, pid_dir: Path) -> int:
    """Keep one direct-host worker slot alive across unexpected exits.

    Each attempt is the same ``rl6-direct-env`` role (which execs the native
    process in place) and its PID is atomically published as
    ``<pid_dir>/p<worker>.json`` before the wait.  ``rl6-env-sampler`` re-reads
    that directory on every sample, so a restart replaces the pid without a
    coverage hole in the cumulative ``/proc/<pid>/stat`` numerator.  Restarts
    are bounded; once the cap is reached the supervisor writes the failure and
    exits nonzero so the env node reports it instead of looping forever.
    """
    rl6_launch = importlib.import_module("rl6_launch")

    pid_dir = Path(pid_dir)
    pid_dir.mkdir(parents=True, exist_ok=True)
    pid_path = pid_dir / f"p{worker}.json"
    stop = threading.Event()
    current: list[subprocess.Popen[bytes]] = []

    def halt(signum: int, _frame: Any) -> None:
        del signum
        stop.set()
        for child in list(current):  # noqa: PERF101 - snapshot before signals
            with contextlib.suppress(ProcessLookupError, OSError):
                child.send_signal(signal.SIGTERM)

    for signum in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            signal.signal(signum, halt)
    max_restarts = rl6_int("FC_RL6_WORKER_RESTART_MAX", 12)
    backoff = rl6_number("FC_RL6_WORKER_RESTART_BACKOFF_S", 1.0)
    if backoff < 0:
        raise SystemExit("FC_RL6_WORKER_RESTART_BACKOFF_S must be non-negative")
    attempt = 0
    failures = 0
    recycles = 0
    sigkills = 0
    last_exit_code: int | None = None
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               "rl6-direct-env", str(RUN), str(node_index), str(worker)]
    while not stop.is_set():
        if (RUN / "STOP").exists() or (RUN / "DRAIN").exists():
            break
        attempt += 1
        child_env = dict(os.environ)
        child_env["FC_RL6_WORKER_ATTEMPT"] = str(attempt)
        started = time.monotonic()
        child = subprocess.Popen(command, env=child_env)
        current[:] = [child]
        rl6_launch.write_json_atomic(pid_path, {
            "schema": "spireagent/friday-fastchain-rl6-worker-pid-1",
            "node": node_index, "slot": worker, "pid": child.pid,
            "attempt": attempt, "failures": failures, "recycles": recycles,
            "sigkills": sigkills, "last_exit_code": last_exit_code,
            "started_unix": time.time(), "active": True})
        print(json.dumps({"rl6_worker_supervisor": {
            "node": node_index, "slot": worker, "pid": child.pid,
            "attempt": attempt, "failures": failures, "recycles": recycles}}), flush=True)
        if stop.is_set():
            # A drain signal before the worker was built: give the native
            # process a bounded graceful exit, then never hang the env node.
            try:
                code = child.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                child.kill()
                code = child.wait()
        else:
            code = child.wait()
        current.clear()
        if stop.is_set() or (RUN / "STOP").exists() or (RUN / "DRAIN").exists():
            break
        elapsed = time.monotonic() - started
        # P0-08: Clean exit code 0 (e.g. intentional periodic worker recycle
        # via STS2_HEADLESS_DIRECT_MAX_EPISODES_PER_PROCESS) does NOT consume
        # failure restart budget; immediate 0-exit spin (< 5s) still counts as failure.
        if code == 0 and elapsed >= 5.0:
            recycles += 1
            print(json.dumps({"rl6_worker_supervisor_recycle": {
                "node": node_index, "slot": worker, "exit_code": 0,
                "recycles": recycles, "elapsed_s": round(elapsed, 2)}}), flush=True)
            continue
        failures += 1
        last_exit_code = code
        if code in (-9, 137):
            sigkills += 1
        if failures > max_restarts:
            rl6_launch.write_json_atomic(pid_path, {
                "schema": "spireagent/friday-fastchain-rl6-worker-pid-1",
                "node": node_index, "slot": worker, "pid": 0,
                "attempt": attempt, "failures": failures, "recycles": recycles,
                "sigkills": sigkills, "last_exit_code": last_exit_code,
                "active": False, "failed": True,
                "exit_code": code, "ended_unix": time.time()})
            print(json.dumps({"rl6_worker_supervisor_failed": {
                "node": node_index, "slot": worker, "attempt": attempt,
                "failures": failures, "recycles": recycles,
                "exit_code": code, "max_restarts": max_restarts}}), flush=True)
            return code if code else 1
        print(json.dumps({"rl6_worker_supervisor_restart": {
            "node": node_index, "slot": worker, "exit_code": code,
            "restart": failures, "max_restarts": max_restarts}}), flush=True)
        # Charge elapsed healthy runtime against the retry delay. Keep the
        # attempt cap and the full backoff for immediate startup failures.
        delay = min(30.0, backoff * failures)
        if elapsed < delay and stop.wait(delay - elapsed):
            break
    rl6_launch.write_json_atomic(pid_path, {
        "schema": "spireagent/friday-fastchain-rl6-worker-pid-1",
        "node": node_index, "slot": worker, "pid": 0,
        "attempt": attempt, "failures": failures, "recycles": recycles,
        "sigkills": sigkills, "last_exit_code": last_exit_code,
        "active": False, "stopped_unix": time.time()})
    return 0


def rl6_env_sampler(node_index: int, pid_source: Path, output: Path) -> int:
    """Per-env-node `/proc/<pid>/stat` sampler for the direct-host workers.

    ``pid_source`` is the supervisor slot directory (or, for an older layout, a
    plain pid file).  In the directory case the active pid list is re-read on
    every sample, so a restarted worker's cumulative CPU is still counted and
    the coverage record names the expected slot count.  The snapshot is
    atomically replaced every sample, so the post-window benchmark can read the
    measured worker CPU even before every env node has reaped its last worker.
    """
    rl6_launch = importlib.import_module("rl6_launch")

    pid_source = Path(pid_source)
    output = Path(output)
    dynamic = pid_source.is_dir()
    stop = threading.Event()

    def halt(signum: int, _frame: Any) -> None:
        del signum
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            signal.signal(signum, halt)
    expected = rl6_int("FC_RL6_ENV_WORKERS_PER_NODE", 0)
    if dynamic:
        if expected <= 0:
            expected = len(rl6_launch.read_worker_pids(pid_source))
        pids = rl6_launch.read_worker_pids(pid_source)
    else:
        pids = rl6_launch.read_pid_file(pid_source)
        expected = len(pids)
    print(json.dumps({"rl6_env_sampler": {"node": node_index, "pids": len(pids),
                                        "pid_source": str(pid_source),
                                        "dynamic": dynamic,
                                        "expected_pids": expected,
                                        "output": str(output)}}), flush=True)
    if not dynamic and not pids:
        rl6_launch.write_json_atomic(output, {
            "schema": rl6_launch.RL6_ENV_RESOURCE_SCHEMA, "kind": "env_cpu",
            "node": node_index, "pids": [], "samples": [], "cpu_ms": 0.0,
            "workers": {}, "source": "proc_stat_worker_cpu",
            "coverage": {"samples": 0, "live_pids": 0, "expected_pids": 0,
                         "ratio": 0.0, "complete": False}})
        return 0

    # Samples stream to JSONL; the atomically replaced summary only keeps a
    # short tail, so a 20 h run cannot rewrite a growing list every 0.5 s.
    samples_path = output.with_name("rl6-env-samples.jsonl")

    window_end = RUN / "rl6-window-end"

    def publish(snapshot: dict[str, Any]) -> None:
        # Once a sample brackets the end, leave the file stable while the
        # supervisors drain. Only the sampler can attest this final boundary.
        if window_end.exists():
            try:
                end = float(window_end.read_text())
            except (ValueError, OSError):
                end = None
            if end is not None and snapshot["samples"][-1]["t"] >= end:
                stop.set()
                return
        write_summary(snapshot, final=False)

    def write_summary(snapshot: dict[str, Any], *, final: bool) -> None:
        snapshot["final"] = final
        snapshot["samples_path"] = samples_path.name
        snapshot["node"] = node_index
        snapshot["source"] = "proc_stat_worker_cpu"
        snapshot["samples_count"] = len(snapshot.get("samples") or [])
        snapshot["samples"] = list(snapshot.get("samples") or [])[-8:]
        if dynamic:
            snapshot["worker_slots"] = rl6_launch.summarize_worker_slots(pid_source)
        rl6_launch.write_json_atomic(output, snapshot)

    provider = ((lambda: rl6_launch.read_worker_pids(pid_source))
                if dynamic else None)
    summary = rl6_launch.sample_proc_group_cpu(
        pids, interval_s=float(os.environ.get("FC_RL6_CPU_INTERVAL_S",
                                              rl6_launch.RL6_ENV_RESOURCE_DEFAULT_INTERVAL_S)),
        stop=stop, on_sample=publish, sample_path=samples_path,
        pid_provider=provider, expected_pids=expected if dynamic else None,
        end_on_empty=not dynamic)
    write_summary(summary, final=True)
    print(json.dumps({"rl6_env_sampler_done": {
        "node": node_index, "cpu_ms": summary.get("cpu_ms"),
        "pids": len(summary.get("pids") or []),
        "coverage": summary.get("coverage")}}), flush=True)
    return 0


def rl6_nic_sampler(output: Path, interface: str | None = None) -> int:
    """GPU-node `/sys/class/net/<iface>` sampler for the measured 10GbE rate."""
    rl6_launch = importlib.import_module("rl6_launch")

    stop = threading.Event()

    def halt(signum: int, _frame: Any) -> None:
        del signum
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):
            signal.signal(signum, halt)
    chosen = interface or os.environ.get("FC_RL6_NIC_INTERFACE") or None
    summary = rl6_launch.sample_nic_counters(
        Path(output), chosen,
        interval_s=float(os.environ.get("FC_RL6_NIC_INTERVAL_S",
                                        rl6_launch.RL6_NIC_DEFAULT_INTERVAL_S)),
        stop=stop)
    print(json.dumps({"rl6_nic_sampler_done": {
        "interface": summary.get("interface"), "samples": len(summary.get("samples") or []),
        "detection": summary.get("detection")}}), flush=True)
    return 0


def rl6_cpu_witness(output: Path, seconds: float) -> int:
    """One short /proc affinity/CPU sample for the GPU job's RL6 processes.

    Runs beside the learner window, not before it: the OS affinity of the
    torchrun launcher and both ranks is the fact this records.  A missing match
    is written as an empty target set (it never stops the job).
    """
    rl6_launch = importlib.import_module("rl6_launch")
    job = rl6_int("SLURM_JOB_ID", 0)
    # Delay beyond torchrun startup when a trial needs a steady-window sample.
    time.sleep(rl6_number("FC_RL6_CPU_WITNESS_DELAY_SECONDS", 1.0))
    summary = rl6_launch.sample_rl6_cpu_witness(
        output, seconds=seconds, job=job)
    print(json.dumps({"rl6_cpu_witness": {
        "job": job, "targets": len(summary.get("targets") or []),
        "complete": summary.get("complete"), "interval_s": summary.get("interval_s"),
        "error": summary.get("error")}}), flush=True)
    return 0


def rl6_benchmark() -> int:
    """Post-window Roofline report on the still-allocated cards."""
    # Imported by name (not a sibling-import statement): the RL5 harness copy
    # deliberately does not carry the RL6 planner, so this stays lazy.
    import importlib

    rl6_launch = importlib.import_module("rl6_launch")
    config = rl6_config()
    evidence = rl6_launch.measured_system_evidence(RUN, config)
    evidence_path = RUN / "rl6-system-evidence.json"
    rl6_write(evidence_path, evidence)
    profile = os.environ.get("FC_RL6_PROFILE") or ""
    if not profile or not Path(profile).is_file():
        candidate = (Path(os.environ.get("FC_SITE_SRC_DIR", "")) / "tools" / "friday"
                     / "fastchain" / "rl6-100m.toml")
        if candidate.is_file():
            profile = str(candidate)
    output = RUN / "rl6-benchmark"
    output.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("FC_RL6_BENCHMARK_DEVICE", "cuda")
    if device == "cuda" and os.environ.get("FC_LEARNER_GPUS"):
        # The post-window benchmark runs after the live inference service has
        # exited; measure the training gate on the two learner cards with
        # torchrun, never on the inference card and never single-rank.
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["FC_LEARNER_GPUS"]
    ncu = (os.environ.get("FC_RL6_NCU_DRAM_JSON")
           or os.environ.get("FC_SITE_NCU_DRAM_JSON") or None)
    if ncu and not Path(ncu).is_absolute():
        ncu = str(RUN / ncu)
    ncu_unavailable = (os.environ.get("FC_RL6_NCU_UNAVAILABLE_REASON")
                       or os.environ.get("FC_SITE_NCU_UNAVAILABLE_REASON") or None)
    tight_buckets = bool(rl6_int(
        "FC_RL6_TIGHT_BUCKETS", int(bool(config.get("tight_buckets", False)))))
    bench_microbatch = rl6_int("FC_RL6_MICROBATCH_ROWS",
                               int(config.get("microbatch_rows", 256)))
    bench_rows = rl6_int("FC_RL6_BENCHMARK_ROWS", 32)
    if device == "cuda" and bench_rows < bench_microbatch:
        bench_rows = bench_microbatch
    bench_grad_accum = int(config.get("grad_accum_steps", 1) or 1)
    bench_compile = bool(config.get("compile_model", False))
    bench_compile_inference = bool(config.get("compile_inference", False))
    bench_freeze = bool(config.get("freeze_text_encoder", False))
    # CUDA benchmark timeouts: overlap the column decode with the GPU step and
    # pin host batches.  An explicit --train-steps / config value still wins;
    # benchmark_command applies the grad-accum>=8 => 3-step default only when
    # none is supplied here.
    action_bucket_8 = bool(
        rl6_int("FC_RL6_ACTION_BUCKET_8",
                int(bool(config.get("action_bucket_8", False)))))
    r20_native = bool(rl6_int("FC_RL6_R20_NATIVE",
                              int(bool(config.get("r20_native", False)))))
    bench_prefetch = rl6_int(
        "FC_RL6_BENCHMARK_PREFETCH_WORKERS",
        int(config.get("benchmark_prefetch_workers", 0) or 0)) or None
    bench_pin = config.get("benchmark_pin_memory")
    bench_train_steps = rl6_int(
        "FC_RL6_BENCHMARK_TRAIN_STEPS",
        int(config.get("benchmark_train_steps", 0) or 0)) or None
    argv = rl6_launch.benchmark_command(
        profile if Path(profile).is_file() else None, output, evidence_path,
        device=device, rows=bench_rows,
        python=sys.executable, ddp=device == "cuda",
        tight_buckets=tight_buckets,
        model_arch=(os.environ.get("FC_RL6_MODEL_ARCH")
                    or str(config.get("model")
                           or config.get("primary_model") or "mfast_256")),
        microbatch_rows=bench_microbatch if device == "cuda" else None,
        grad_accum_steps=bench_grad_accum if device == "cuda" else None,
        compile_model=bench_compile if device == "cuda" else False,
        compile_inference=(bench_compile_inference if device == "cuda" else False),
        freeze_text_encoder=bench_freeze if device == "cuda" else False,
        scene_len=(31 if r20_native else 96) if (device == "cuda" and tight_buckets) else None,
        action_len=(8 if (r20_native and action_bucket_8) else 16)
        if (device == "cuda" and tight_buckets) else None,
        action_bucket_8=action_bucket_8 if device == "cuda" else False,
        operator_floor=(device == "cuda"),
        ncu_dram_json=ncu, ncu_unavailable_reason=ncu_unavailable,
        prefetch_workers=bench_prefetch if device == "cuda" else None,
        pin_memory=(None if bench_pin is None else bool(bench_pin))
        if device == "cuda" else None,
        train_steps=bench_train_steps if device == "cuda" else None)
    if not Path(profile).is_file():
        print(f"RL6 benchmark profile {profile!r} is not a file; using the built-in "
              "profile defaults", file=sys.stderr, flush=True)
    return rl6_forwarded(argv, RUN / "rl6-benchmark-rc")


def rl6_watch_guard(extra_args: list[str]) -> int:
    """Run ``rl6_watch_guard.main`` lazily so RL5 harness stays untouched."""
    import importlib

    mod = importlib.import_module("rl6_watch_guard")
    return int(mod.main(["--run-dir", str(RUN), *extra_args]))


if __name__ == "__main__":
    if MODE in ("rl6-inference", "rl6_inference"):
        sys.exit(rl6_inference())
    if MODE in ("rl6-learner", "rl6_learner"):
        sys.exit(rl6_learner())
    if MODE in ("rl6-direct-env", "rl6_direct_env"):
        if len(sys.argv) < 5:
            raise SystemExit(f"{MODE} RUN NODE_INDEX WORKER")
        rl6_direct_env(int(sys.argv[3]), int(sys.argv[4]))
        sys.exit(127)  # execvpe never returns
    if MODE in ("rl6-worker-supervisor", "rl6_worker_supervisor"):
        if len(sys.argv) < 6:
            raise SystemExit(f"{MODE} RUN NODE_INDEX WORKER PID_DIR")
        sys.exit(rl6_worker_supervisor(int(sys.argv[3]), int(sys.argv[4]),
                                       Path(sys.argv[5])))
    if MODE in ("rl6-benchmark", "rl6_benchmark"):
        sys.exit(rl6_benchmark())
    if MODE in ("rl6-watch-guard", "rl6_watch_guard"):
        sys.exit(rl6_watch_guard(list(sys.argv[3:])))
    if MODE in ("rl6-env-sampler", "rl6_env_sampler"):
        if len(sys.argv) < 6:
            raise SystemExit(f"{MODE} RUN NODE_INDEX PID_SOURCE OUTPUT")
        sys.exit(rl6_env_sampler(int(sys.argv[3]), Path(sys.argv[4]),
                                 Path(sys.argv[5])))
    if MODE in ("rl6-nic-sampler", "rl6_nic_sampler"):
        if len(sys.argv) < 4:
            raise SystemExit(f"{MODE} RUN OUTPUT [INTERFACE]")
        sys.exit(rl6_nic_sampler(Path(sys.argv[3]),
                                 sys.argv[4] if len(sys.argv) > 4 else None))
    if MODE in ("rl6-cpu-witness", "rl6_cpu_witness"):
        if len(sys.argv) < 5:
            raise SystemExit(f"{MODE} RUN OUTPUT SECONDS")
        sys.exit(rl6_cpu_witness(Path(sys.argv[3]), float(sys.argv[4])))
    if MODE == "learner":
        try:
            failed = learner()
        except BaseException as error:  # noqa: BLE001 - setup failed before owner.run()
            # Review D2: a setup failure (an unrestorable CP, no prep hosts, a refused
            # config) writes a report too, so the supervisor stops instead of resuming.
            import traceback
            failed = f"setup {type(error).__name__}: {getattr(error, 'code', '')} {error}"
            if not (RUN / "learner-report.json").exists():
                (RUN / "learner-report.json").write_text(json.dumps({
                    "failure": failed, "setup_failure": True, "summary": None,
                    "failure_trace": traceback.format_exc()}, default=str, indent=1))
            stop_once(f"learner failure {failed}")
            traceback.print_exc()
            # A failure after SegmentLearner was built (hwcheck 11-19: the hand-off socket
            # bind) leaves its threads and child processes unclosed; a normal interpreter
            # exit waits on them and the GPU job held its cards until a scancel. Report and
            # STOP are written: end now, the job's end reaps the rest.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(6)
        if failed is not None:
            sys.exit(6)
    else:
        try:
            service()
        except BaseException:  # noqa: BLE001 - any service failure ends the process loudly
            import traceback
            traceback.print_exc()
            stop_once("service failure (see service-*.log)")
            sys.stderr.flush()
            os._exit(70)
