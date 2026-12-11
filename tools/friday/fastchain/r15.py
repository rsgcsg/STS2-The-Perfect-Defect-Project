"""RL6 R15 short-window budget: W4/W6/W8 x per-core 6/10/12, and the graph contract.

This module is deliberately pure: it turns measured card/group peaks into an
admission decision and a fallback, but it never runs a GPU, a job or a device
query.  The measured inputs are the R12/R13/R14 Friday runs:

* inference-card peaks: 26,776 MiB (R12), 29,618 MiB (R13), 32,446 MiB (R14),
  all with W=4 and one ``torch.compile`` CUDA-graph worker per process;
* env-group peak: 19,206 MiB for 64 workers (4/core, 16 cores/group) in R12,
  extrapolated by R13 to ~28.2 GiB at 6/core with a 48 GiB group allocation.

The per-worker inference numbers are ``card peak / 4``.  They are apportioned
averages, not isolated per-process RSS: the card also holds the CUDA context
and transient batches.  The env number is a linear extrapolation from 4/core,
not a measured 6/core RSS.  Both are labelled in ``SOURCES`` and in every
result; a caller must not present them as a per-process measurement.

The graph contract is the launcher-side half of the memory fix.  The inference
kernel keeps the explicit ``CudaGraphBucketRunner``; the environment variables
below let the kernel cap the graph cache and the batch buckets without changing
the request protocol or the training recipe.  The kernel side is owned by the
inference writer; this module only validates and records the contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

R15_SCHEMA = "spireagent/friday-fastchain-rl6-r15-budget-1"

# nvidia-smi reports 40,960 MiB on the A100 PCIe 40GB cards used by R12-R14.
CARD_MIB = 40_960
# Fail-closed engineering reserve, not a measurement.  It absorbs allocator
# fragmentation and the non-graph part of a worker that grows after startup.
CARD_RESERVE_MIB = 512
# R13 report line 7: the env group allocation was kept at 48 GiB.
ENV_GROUP_MIB = 48 * 1024
ENV_CORES_PER_GROUP = 16
# Candidate is the honest label when only the lower measured bound fits, or
# when the env projection has less than 5% headroom.  Neither is a measurement
# of the requested cell.
CANDIDATE_HEADROOM_FRACTION = 0.05

INFERENCE_WORKERS_MEASURED = 4
ENV_WORKERS_MEASURED = 64
ENV_GROUP_WORKERS = ENV_WORKERS_MEASURED

# ``peak_mib`` is the whole inference card during the run, not one process.
INFERENCE_CARD_PEAKS_MIB: tuple[tuple[str, int, int], ...] = (
    ("R12", 26_776, INFERENCE_WORKERS_MEASURED),
    ("R13", 29_618, INFERENCE_WORKERS_MEASURED),
    ("R14", 32_446, INFERENCE_WORKERS_MEASURED),
)
ENV_GROUP_PEAK_MIB = 19_206

SOURCES: tuple[str, ...] = (
    "R12 report line 7: 416 cores at 4 workers/core",
    "R12 report line 19: inference card peak 26,776 MiB at W=4",
    "R13 report line 7: R12 env group 19,206 MiB; 6/core ~28.2 GiB; 48 GiB allocation",
    "R13 report line 15: inference card peak 29,618 MiB at W=4",
    "R14 report line 32: inference card peak 32,446 MiB at W=4",
    "R14 report line 3 / line 31: 256 cores, 6 game processes per core, 1,536 workers",
)

R15_INFERENCE_WORKERS = (4, 6, 8)
R15_WORKERS_PER_CORE = (6, 10, 12)

# Graph-budget contract (launcher -> inference kernel, inherited by the child).
GRAPH_ENV = {
    "contract": "FC_RL6_GRAPH_CONTRACT",
    "max_graphs": "FC_RL6_GRAPH_MAX_GRAPHS",
    "batch_buckets": "FC_RL6_GRAPH_BATCH_BUCKETS",
    "scene_buckets": "FC_RL6_GRAPH_SCENE_BUCKETS",
    "action_buckets": "FC_RL6_GRAPH_ACTION_BUCKETS",
}
GRAPH_CONTRACT_VERSION = "stpd/rl6-graph-budget-1"
GRAPH_DEFAULT_MAX = 128
GRAPH_DEFAULT_BATCH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024)
GRAPH_MEMORY_NOTE = (
    "torch.compile wraps the same Rl6MFast (no second model copy); mode='default' "
    "deliberately avoids Inductor's reduce-overhead CUDA-graph pool "
    "(python/stpd/p1/rl6_forward.py:123-125) so the explicit "
    "CudaGraphBucketRunner is the only capture path. The VRAM growth is the graph "
    "cache: per captured shape the runner keeps a static input batch, a static "
    "output and a private CUDA graph pool for the forward intermediates. The "
    "kernel hardcodes max_graphs=128 (python/stpd/p1/rl6_inference.py:859-866); "
    "R14 observed 40-44 captures per worker (12 warmup + 28-32 runtime), so the "
    "cap and the batch buckets, not the compiled weights, are the controllable "
    "VRAM term."
)
GRAPH_KERNEL_ACTIONS: tuple[str, ...] = (
    ("read FC_RL6_GRAPH_CONTRACT; an absent value keeps today's behaviour, a "
     "present value other than stpd/rl6-graph-budget-1 is ignored forward-compatibly"),
    ("parse FC_RL6_GRAPH_MAX_GRAPHS as an int in 1..128; an invalid present value "
     "must fail before the listener binds, not silently fall back"),
    ("parse FC_RL6_GRAPH_BATCH_BUCKETS as sorted unique positive ints; absent keeps "
     "CudaGraphBucketRunner.DEFAULT_BATCH_BUCKETS"),
    ("parse the optional FC_RL6_GRAPH_SCENE_BUCKETS/ACTION_BUCKETS as sorted unique "
     "positive ints and build BucketSpec(scene=..., action=...); absent keeps self.buckets"),
    ("pass max_graphs and batch_buckets to CudaGraphBucketRunner in _new_runner"),
    ("record the effective max_graphs/buckets and the capture_failed / "
     "rl6_graph_budget_exhausted counts in the runtime report"),
)
GRAPH_KERNEL_POINTS: tuple[str, ...] = (
    ("python/stpd/p1/rl6_inference.py:859-866 `_new_runner` hardcodes max_graphs=128 "
     "and does not read any graph env var"),
    ("python/stpd/p1/rl6_forward.py:306-311 `CudaGraphBucketRunner.__init__` already "
     "accepts max_graphs and batch_buckets"),
    ("python/stpd/p1/rl6_forward.py:515-523 `capture` raises "
     "rl6_graph_budget_exhausted at the cap; :580-588 `run` catches it and falls "
     "back eager with capture_failed, so a cap is fail-open for requests"),
    ("python/stpd/p1/rl6_inference.py:1132-1246 `warmup_graphs` iterates "
     "runner.batch_buckets, so the same env value must drive capture and warmup"),
    ("python/stpd/p1/inference_service.py:518-521 currently derives BucketSpec only "
     "from --tight-buckets; scene/action env overrides belong here"),
    ("tools/friday/fastchain/roles.py:795-829 builds the child argv and inherits "
     "the exported FC_RL6_GRAPH_* environment"),
)
# The compiled startup currently captures two hot scene/action shapes
# (rl6_inference.warmup_graphs).  A cap below this many captures cannot even
# hold the warmed hot graph set and would fall back to eager for production
# batches; record it, never silently accept it as a safe cut.
COMPILED_WARMUP_SHAPES = 2


@dataclass(frozen=True)
class CellAssessment:
    requested_workers: int
    requested_per_core: int
    status: str
    inference_verdict: str
    env_verdict: str
    inference_per_worker_low_mib: float
    inference_per_worker_high_mib: float
    inference_projected_low_mib: float
    inference_projected_high_mib: float
    inference_headroom_mib: float
    env_per_worker_mib: float
    env_projected_mib: float
    env_headroom_mib: float
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _positive_int(value: Any) -> int | None:
    if type(value) is not int or value < 1:
        return None
    return value


def _buckets(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("graph buckets must be a non-empty list of positive ints")
    if any(type(item) is not int or item < 1 for item in value):
        raise ValueError("graph buckets must be positive ints")
    if tuple(sorted(set(value))) != tuple(value):
        raise ValueError("graph buckets must be sorted and unique")
    return tuple(value)


def inference_per_worker_bounds() -> tuple[float, float]:
    """The low/high apportioned per-worker MiB from the measured card peaks."""
    values = [peak / workers for _, peak, workers in INFERENCE_CARD_PEAKS_MIB]
    return min(values), max(values)


def graph_budget(rl6: dict[str, Any]) -> dict[str, Any]:
    """Validate and describe the graph-budget request carried by a profile.

    Absent keys mean the kernel's current defaults.  ``configured`` is true
    when the profile names at least one knob; ``active`` is true when the
    request actually reduces something.  Buckets above ``max_batch_rows`` are
    legal: the kernel skips them during warmup and a larger live batch takes
    the exact-length eager path, which is correct but not graph-covered.
    """
    configured = any(key in rl6 for key in (
        "graph_max_graphs", "graph_batch_buckets",
        "graph_scene_buckets", "graph_action_buckets"))
    max_graphs = rl6.get("graph_max_graphs", GRAPH_DEFAULT_MAX)
    if type(max_graphs) is not int or not 1 <= max_graphs <= GRAPH_DEFAULT_MAX:
        raise ValueError(
            f"graph_max_graphs must be an int in 1..{GRAPH_DEFAULT_MAX}, "
            f"got {max_graphs!r}")
    batch = _buckets(rl6.get("graph_batch_buckets"), GRAPH_DEFAULT_BATCH_BUCKETS)
    scene = _buckets(rl6.get("graph_scene_buckets"), ())
    action = _buckets(rl6.get("graph_action_buckets"), ())
    max_batch_rows = _positive_int(rl6.get("max_batch_rows")) or 512
    compile_inference = bool(rl6.get("compile_inference", False))
    usable_batches = tuple(item for item in batch if item <= max_batch_rows)
    shapes = COMPILED_WARMUP_SHAPES if compile_inference else 5
    warmup_floor = shapes * len(usable_batches)
    active = bool(configured and (
        max_graphs != GRAPH_DEFAULT_MAX
        or batch != GRAPH_DEFAULT_BATCH_BUCKETS
        or scene or action))
    warnings: list[str] = []
    if max_graphs < warmup_floor:
        warnings.append(
            f"max_graphs={max_graphs} is below the {warmup_floor} compiled "
            "warmup captures; warmup will leave graphs uncaptured")
    env = {
        GRAPH_ENV["contract"]: GRAPH_CONTRACT_VERSION,
        GRAPH_ENV["max_graphs"]: str(max_graphs),
        GRAPH_ENV["batch_buckets"]: ",".join(map(str, batch)),
    }
    if scene:
        env[GRAPH_ENV["scene_buckets"]] = ",".join(map(str, scene))
    if action:
        env[GRAPH_ENV["action_buckets"]] = ",".join(map(str, action))
    return {
        "configured": configured,
        "active": active,
        "contract": GRAPH_CONTRACT_VERSION,
        "max_graphs": max_graphs,
        "batch_buckets": list(batch),
        "scene_buckets": list(scene),
        "action_buckets": list(action),
        "max_batch_rows": max_batch_rows,
        "compile_inference": compile_inference,
        "warmup_captures_lower_bound": warmup_floor,
        "env": env,
        "warnings": warnings,
        "memory_note": GRAPH_MEMORY_NOTE,
        "kernel_actions": list(GRAPH_KERNEL_ACTIONS),
        "kernel_points": list(GRAPH_KERNEL_POINTS),
        "kernel_side": "not implemented in this tree: the inference writer must "
                       "read these environment variables in Rl6InferenceRuntime._new_runner "
                       "and pass max_graphs/batch_buckets to CudaGraphBucketRunner",
    }


def assess(workers: int, per_core: int, *,
           rl6: dict[str, Any] | None = None,
           graph: dict[str, Any] | None = None) -> CellAssessment:
    """Project one (W, per-core) cell against the measured peaks.

    ``admitted`` means the upper measured per-worker bound plus the reserve
    fits the inference card and the env projection has >=5% headroom.
    ``candidate`` means only the lower bound fits, or the env projection is
    within 5% of the 48 GiB group allocation.  ``refused`` means neither
    bound fits.  A candidate is never a measurement of that cell.
    """
    workers = _positive_int(workers)
    per_core = _positive_int(per_core)
    if workers is None or per_core is None:
        raise ValueError("workers and per_core must be positive ints")
    rl6 = dict(rl6 or {})
    graph = graph or graph_budget(rl6)

    low, high = inference_per_worker_bounds()
    inference_low = workers * low
    inference_high = workers * high
    if inference_high + CARD_RESERVE_MIB <= CARD_MIB:
        inference_verdict = "admitted"
    elif inference_low + CARD_RESERVE_MIB <= CARD_MIB:
        inference_verdict = "candidate"
    else:
        inference_verdict = "refused"
    inference_headroom = CARD_MIB - CARD_RESERVE_MIB - inference_high

    env_per_worker = ENV_GROUP_PEAK_MIB / ENV_GROUP_WORKERS
    env_projected = per_core * ENV_CORES_PER_GROUP * env_per_worker
    env_headroom = ENV_GROUP_MIB - env_projected
    if env_headroom < 0:
        env_verdict = "refused"
    elif env_headroom < ENV_GROUP_MIB * CANDIDATE_HEADROOM_FRACTION:
        env_verdict = "candidate"
    else:
        env_verdict = "admitted"

    reasons: list[str] = []
    reasons.append(
        f"inference W={workers}: {inference_low:.0f}-{inference_high:.0f} MiB "
        f"projected (per-worker {low:.1f}-{high:.1f} MiB), "
        f"verdict={inference_verdict}")
    reasons.append(
        f"env {per_core}/core: {env_projected:.0f} MiB of {ENV_GROUP_MIB} MiB "
        f"per 16-core group (headroom {env_headroom:.0f} MiB), "
        f"verdict={env_verdict}")
    if graph["active"]:
        reasons.append(
            f"graph budget requested: max_graphs={graph['max_graphs']}, "
            f"batch_buckets={graph['batch_buckets']}; effect on MiB is unmeasured")
    elif workers > INFERENCE_WORKERS_MEASURED:
        reasons.append(
            "graph budget not requested; W>4 must first cut per-worker memory "
            "below the measured lower bound")
    reasons.extend(graph.get("warnings") or [])

    if "refused" in (inference_verdict, env_verdict):
        status = "refused"
    elif "candidate" in (inference_verdict, env_verdict):
        status = "candidate"
    else:
        status = "admitted"

    return CellAssessment(
        requested_workers=workers,
        requested_per_core=per_core,
        status=status,
        inference_verdict=inference_verdict,
        env_verdict=env_verdict,
        inference_per_worker_low_mib=round(low, 3),
        inference_per_worker_high_mib=round(high, 3),
        inference_projected_low_mib=round(inference_low, 3),
        inference_projected_high_mib=round(inference_high, 3),
        inference_headroom_mib=round(inference_headroom, 3),
        env_per_worker_mib=round(env_per_worker, 3),
        env_projected_mib=round(env_projected, 3),
        env_headroom_mib=round(env_headroom, 3),
        reasons=tuple(reasons),
    )


def fallback_candidates(workers: int, per_core: int) -> list[tuple[int, int]]:
    """The bounded fallback order: per-core 10 first, then W6, then both."""
    out: list[tuple[int, int]] = []
    for candidate in (
            (min(workers, 6), min(per_core, 10)),
            (min(workers, 6), 6),
            (4, min(per_core, 10)),
            (4, 6)):
        if candidate != (workers, per_core) and candidate not in out:
            out.append(candidate)
    return out


def resolve(rl6: dict[str, Any], *, allow_fallback: bool = False) -> dict[str, Any]:
    """Resolve the requested cell, optionally falling back from a refusal.

    A fallback is static and explicit: the plan records both the request and
    the effective cell, and the caller still has to admit the candidate.  It
    never changes the training recipe, the seed/window semantics or the model.
    """
    requested_workers = _positive_int(rl6.get("inference_workers", 1))
    requested_per_core = _positive_int(rl6.get("workers_per_core", 1))
    if requested_workers is None or requested_per_core is None:
        raise ValueError("inference_workers and workers_per_core must be positive")
    graph = graph_budget(rl6)
    requested = assess(requested_workers, requested_per_core, rl6=rl6, graph=graph)
    effective = requested
    fallback: dict[str, Any] | None = None
    if requested.status == "refused" and allow_fallback:
        for workers, per_core in fallback_candidates(requested_workers, requested_per_core):
            candidate = assess(workers, per_core, rl6=rl6, graph=graph)
            if candidate.status != "refused":
                effective = candidate
                fallback = {
                    "used": True,
                    "from": {"inference_workers": requested_workers,
                             "workers_per_core": requested_per_core},
                    "to": {"inference_workers": workers,
                           "workers_per_core": per_core},
                    "reason": f"requested {requested.status}; "
                              f"first non-refused fallback is {candidate.status}",
                }
                break
    if fallback is None:
        fallback = {"used": False, "from": None, "to": None, "reason": None}
    return {
        "schema": R15_SCHEMA,
        "requested": {"inference_workers": requested_workers,
                      "workers_per_core": requested_per_core},
        "effective": {"inference_workers": effective.requested_workers,
                      "workers_per_core": effective.requested_per_core},
        "status": effective.status,
        "requested_status": requested.status,
        "fallback": fallback,
        "inference_verdict": effective.inference_verdict,
        "env_verdict": effective.env_verdict,
        "memory": {
            "card_mib": CARD_MIB,
            "card_reserve_mib": CARD_RESERVE_MIB,
            "inference_card_peaks_mib": {
                name: peak for name, peak, _ in INFERENCE_CARD_PEAKS_MIB},
            "inference_per_worker_low_mib": effective.inference_per_worker_low_mib,
            "inference_per_worker_high_mib": effective.inference_per_worker_high_mib,
            "inference_projected_low_mib": effective.inference_projected_low_mib,
            "inference_projected_high_mib": effective.inference_projected_high_mib,
            "inference_headroom_mib": effective.inference_headroom_mib,
            "env_group_mib": ENV_GROUP_MIB,
            "env_cores_per_group": ENV_CORES_PER_GROUP,
            "env_per_worker_mib": effective.env_per_worker_mib,
            "env_projected_mib": effective.env_projected_mib,
            "env_headroom_mib": effective.env_headroom_mib,
        },
        "graph": graph,
        "reasons": list(effective.reasons),
        "sources": list(SOURCES),
    }


def grid(rl6: dict[str, Any] | None = None, *,
         allow_fallback: bool = False) -> list[dict[str, Any]]:
    """The nine requested cells, resolved independently of the profile."""
    base = dict(rl6 or {})
    rows: list[dict[str, Any]] = []
    for workers in R15_INFERENCE_WORKERS:
        for per_core in R15_WORKERS_PER_CORE:
            cell = {**base, "inference_workers": workers,
                    "workers_per_core": per_core}
            resolved = resolve(cell, allow_fallback=allow_fallback)
            rows.append({
                "requested": {"inference_workers": workers,
                              "workers_per_core": per_core},
                "effective": resolved["effective"],
                "status": resolved["status"],
                "requested_status": resolved["requested_status"],
                "fallback": resolved["fallback"],
                "memory": resolved["memory"],
                "graph": resolved["graph"],
                "reasons": resolved["reasons"],
            })
    return rows


def graph_presets(workers: int) -> dict[str, Any]:
    """The low-risk graph requests used by the short-window sweep.

    The preset is a request, not a measurement: W>4 asks the kernel to keep
    the two hot compiled shapes but cap the batch buckets at 256 rows.  W8 is still
    refused by :func:`resolve` because even the measured lower bound exceeds
    the card, so an accepted W8 request is in practice the W6 fallback; it
    uses the same graph cut.
    """
    if workers <= 4:
        return {"graph_max_graphs": GRAPH_DEFAULT_MAX,
                "graph_batch_buckets": list(GRAPH_DEFAULT_BATCH_BUCKETS)}
    return {"graph_max_graphs": 32,
            "graph_batch_buckets": [16, 32, 64, 128, 256]}


def mixed_layout_evidence() -> dict[str, Any]:
    """Why extra inference workers on the two learner cards are not bounded now.

    The mapping is described, not executed.  It needs a second card's MPS
    daemon and a non-MPS learner to coexist, or the learner to become an MPS
    client; neither is wired in the real launcher, and the memory/rank/window
    effects have never been measured.
    """
    reasons = (
        ("layout.py:88-101 accepts exactly one inference card; a data-parallel "
         "rank on that card is refused as 'not wired yet'."),
        ("gpu.sh:177-194 starts one MPS daemon with CUDA_VISIBLE_DEVICES=$SVCG; "
         "gpu.sh:205/218 start every inference worker on that same $SVCG."),
        ("gpu.sh:298-300 runs the learner with CUDA_MPS_PIPE_DIRECTORY and "
         "CUDA_MPS_LOG_DIRECTORY unset on cards $LG, so a daemon placed on a "
         "learner card would not serve the learner and would have to coexist "
         "with a non-MPS NCCL rank."),
        ("rl6_launch.py:870-877 pins the inference role to physical card 0; "
         "rl6_launch.py:890-894 gives the learner CUDA_VISIBLE_DEVICES=1,2 and "
         "torchrun --nproc_per_node=2, so rank 0 is local cuda:0 (physical 1) "
         "and rank 1 is local cuda:1 (physical 2)."),
        ("R14 live-r14f4.json: inference card 0 peaked at 32,446 MiB; learner "
         "cards 1 and 2 were 20,401 MiB each. One extra 8,111 MiB worker per "
         "learner card leaves about 12,448 MiB; the W8 mapping needs two extra "
         "per card, leaving about 4,337 MiB before graph growth and NCCL "
         "buffers; a third would exceed 40,960 MiB."),
        ("No RL6 branch memory guard exists (gpu.sh only arms FC_MEM_GUARD for "
         "the RL5 branch), so an over-budget co-located worker would OOM the "
         "learner rather than fail closed before it starts."),
    )
    return {
        "bounded": False,
        "candidate_mapping": {
            "cards": 3,
            "inference_card": 0,
            "train_cards": [1, 2],
            "ranks": 2,
            "learner_visible_physical": [1, 2],
            "learner_rank_devices": {"rank0": "cuda:0 (physical 1)",
                                     "rank1": "cuda:1 (physical 2)"},
            "extra_inference_visible_devices": [1, 2],
            "extra_inference_workers_per_train_card": 2,
            "extra_inference_workers_total": 4,
            "total_inference_workers": 8,
            "mps_daemons": "card 0 only in the current launcher",
            "status": "not runnable without a real-machine MPS/NCCL "
                      "qualification and a per-card memory guard",
        },
        "reasons": reasons,
        "sources": list(SOURCES),
    }
