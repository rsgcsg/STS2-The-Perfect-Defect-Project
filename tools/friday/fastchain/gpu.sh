#!/bin/bash
# Fast-chain GPU job (submitted by launch.py; port of the private fc-gpu3.sh).
# One job holds every card of the layout: card FC_SERVICE_CARD runs the K inference
# services under MPS; the learner (SegmentLearner, sgd_process) sees FC_LEARNER_VISIBLE
# and uses FC_LEARNER_DEVICE. All values come from $FC_RUN/job-env.sh (run profile +
# site profile + layout); this script holds no defaults of its own.
umask 077
set +u; source /etc/profile >/dev/null 2>&1
[ -n "$FC_RUN" ] || { echo "FC_RUN unset"; exit 2; }
source "$FC_RUN/job-env.sh"
module load "$FC_SITE_MODULE_LOAD" >/dev/null 2>&1; set -u
RUN=$FC_RUN; H=$FC_HARNESS; PY=$FC_SITE_PYTHON
# --- exit code: ---
# The job's exit code for supervise.py (review D1): absent = the node died or was preempted.
trap 'echo $? > "$RUN/gpu-rc"' EXIT
# A signal (scancel, preemption, time limit: Slurm sends SIGTERM before SIGKILL) ends the
# job 128+N. Without these bash runs the EXIT trap with $? of the interrupted `wait`, 0:
# V6 smoke attempt 2 had gpu-rc 0 8 ms after a scancel, read as a plain end, not resumed.
trap 'exit 143' TERM; trap 'exit 129' HUP; trap 'exit 130' INT
# --- end exit code ---
stop_once() { ( set -o noclobber; echo "$1" > "$RUN/STOP" ) 2>/dev/null; }  # never overwrite a reason
# --- launcher check: ---
# The launcher (also inside supervise.py, which runs it in-process, for every generation)
# touches launcher-alive every 10 s until this job confirms its start with gpu-started
# (review #540 M1). Older than launcher_stale_seconds = the launcher died while this job
# pended (SIGKILL, crash, lost login node): refuse, never run unsupervised; STOP makes the
# prep and env jobs that start after this one exit at once. A stale first reading is read
# once more after 30 s, after opening the file (NFS close-to-open revalidates its cached
# attributes, which can lag up to acregmax 60 s): a false refusal costs the whole queue wait.
beat() {  # "<age> s old", or "missing"
  local m; m=$(date -r "$RUN/launcher-alive" +%s 2>/dev/null) && echo "$(( $(date +%s) - m )) s old" || echo missing
}
stale() { [ "$1" = missing ] || [ "${1%% *}" -gt $FC_LAUNCHER_STALE_SECONDS ]; }
AGE=$(beat)
if stale "$AGE"; then
  echo "launcher heartbeat $AGE (> $FC_LAUNCHER_STALE_SECONDS s); reading it again in 30 s $(date -Is)"
  sleep 30; cat "$RUN/launcher-alive" >/dev/null 2>&1; AGE=$(beat)
fi
if stale "$AGE"; then
  echo "launcher gone before GPU start: heartbeat $AGE (> $FC_LAUNCHER_STALE_SECONDS s); refusing $(date -Is)"
  stop_once "launcher gone before GPU start: heartbeat $AGE"; exit 3
fi
echo "${SLURM_JOB_ID:-} $(date -Is) launcher heartbeat $AGE" > "$RUN/gpu-started"
# --- end launcher check ---
export PYTHONPATH=$FC_SITE_SRC_DIR/python:$FC_SITE_LZ4_PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=$FC_SITE_LIB_PATH:${LD_LIBRARY_PATH:-}
export TORCHINDUCTOR_CACHE_DIR=$FC_SITE_INDUCTOR_CACHE TMPDIR=$FC_SITE_GPU_LOCAL_TMP/fc-$SLURM_JOB_ID
export STPD_P1_LOCAL_INFERENCE_AUTH=$(cat "$FC_SITE_INFERENCE_AUTH_FILE")
export STPD_REMOTE_PREPARE_AUTH=$(cat "$FC_SITE_PREPARE_AUTH_FILE")
mkdir -p $TMPDIR $TORCHINDUCTOR_CACHE_DIR
# /dev/shm hand-off blocks left by a failed service exit: clear this user's blocks, but
# only when no other job of this user runs on this node.
shm_clean() { [ "$(squeue -u $USER -w $(hostname -s) -h -o %i | grep -vc "^$SLURM_JOB_ID$")" = 0 ] && {
  echo "shm cleanup ($1): $(find /dev/shm -maxdepth 1 -user $USER -name 'psm_*' -print -delete | wc -l) blocks";
  find /dev/shm -maxdepth 1 -user $USER -type d -name 'rl6-shards-*' -exec rm -rf {} + 2>/dev/null || true;
  find /dev/shm -maxdepth 1 -user $USER -type d -name 'rl6-pub-*' -exec rm -rf {} + 2>/dev/null || true;
  find /dev/shm -maxdepth 1 -user $USER -name 'rl6-r20-*' -delete 2>/dev/null || true; }; }
shm_clean start
ulimit -n 65536 2>/dev/null || ulimit -n $(ulimit -Hn)
echo "node=$(hostname -s) start=$(date -Is) job=$SLURM_JOB_ID run=$FC_RUNTAG src=$(cat $FC_SITE_SRC_DIR/REV 2>/dev/null || git -C $FC_SITE_SRC_DIR rev-parse HEAD) cpus=$(taskset -pc $$ | sed 's/.*: //')"
echo "layout: $FC_NAME services=$FC_SERVICES -> card $FC_SERVICE_CARD; learner sees $FC_LEARNER_VISIBLE device $FC_LEARNER_DEVICE ranks $FC_RANKS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# --- RL6 opt-in branch (FC_RL6=1): 3 cards, DHR1 inference + 2-rank learner --
# The RL5 path below is byte-for-byte unchanged when the profile has no [rl6]:
# this branch is entered only from an RL6 job-env.sh.
if [ "${FC_RL6:-0}" = 1 ]; then
  JG=(${CUDA_VISIBLE_DEVICES//,/ })
  [ ${#JG[@]} -eq 3 ] || { echo "rl6 job gpus ${CUDA_VISIBLE_DEVICES} != 3"; stop_once "service failure: rl6 gpus"; exit 7; }
  if [ -n "${FC_RL6_HARDWARE:-}" ]; then
    "$PY" -m stpd.rl.rl6_hardware > "$RUN/devices.json" || {
      stop_once "device qualification failed"; exit 7;
    }
  fi
  SVCG=${JG[$FC_SERVICE_CARD]}
  LG=$(for i in ${FC_LEARNER_VISIBLE//,/ }; do echo -n "${JG[$i]},"; done); LG=${LG%,}
  export FC_LEARNER_GPUS=$LG FC_SERVICE_GPU=$SVCG
  echo "rl6 placement: inference card $SVCG; learner CUDA_VISIBLE_DEVICES=$LG (2 ranks)" | tee $RUN/rl6-placement.txt
  R20=${FC_RL6_R20_NATIVE:-0}
  R20_SHM_NAME="${FC_RL6_SHM_NAME:-}"
  if [ "$R20" = 1 ] && [ -z "$R20_SHM_NAME" ]; then
    R20_SHM_NAME="/dev/shm/rl6-r20-${SLURM_JOB_ID:-local}"
  fi
  export FC_RL6_R20_NATIVE="$R20" FC_RL6_SHM_NAME="${R20_SHM_NAME:-}" FC_RL6_ACTION_BUCKET_8="${FC_RL6_ACTION_BUCKET_8:-0}"
  if [ "$R20" = 1 ]; then
    rm -f -- "$R20_SHM_NAME" 2>/dev/null || true
    echo "rl6 r20 native: single GPU owner on card $SVCG; MPS disabled; shm=$R20_SHM_NAME"
  fi
  BG=()
  RL6_LOCAL_SHARD_DIR=""
  if [ "${FC_RL6_LOCAL_SHARDS:-0}" = 1 ]; then
    SHM_FREE=$(df -P -B1 /dev/shm 2>/dev/null | awk 'NR==2{print $4}' || echo 0)
    if [ "${FC_RL6_CLEANUP_CONSUMED_SHARDS:-0}" = 1 ] && [ "${SHM_FREE:-0}" -ge 17179869184 ]; then
      RL6_LOCAL_SHARD_DIR="/dev/shm/rl6-shards-${SLURM_JOB_ID:-$$}"
    else
      RL6_LOCAL_SHARD_DIR="$TMPDIR/rl6-shards"
    fi
    mkdir -p "$RL6_LOCAL_SHARD_DIR"
    export FC_RL6_SHARD_DIR="$RL6_LOCAL_SHARD_DIR"
    # The effective shard root is /dev/shm or TMPDIR, not the persistent
    # profile path; record it so launch health/evidence read the real pages.
    printf '%s\n' "$FC_RL6_SHARD_DIR" > "$RUN/rl6-active-shard-dir"
    echo "rl6 local shards: $FC_RL6_SHARD_DIR (shm_free=${SHM_FREE:-0} cleanup=${FC_RL6_CLEANUP_CONSUMED_SHARDS:-0})"
  fi
  RL6_LOCAL_PUBLISH_DIR=""
  if [ "${FC_RL6_LOCAL_PUBLISH:-0}" = 1 ]; then
    PUB_SHM_FREE=$(df -P -B1 /dev/shm 2>/dev/null | awk 'NR==2{print $4}' || echo 0)
    if [ "${PUB_SHM_FREE:-0}" -ge 17179869184 ] && [ "${FC_RL6_MILESTONE_EVERY:-0}" -gt 0 ]; then
      RL6_LOCAL_PUBLISH_DIR="/dev/shm/rl6-pub-${SLURM_JOB_ID:-$$}"
      mkdir -p "$RL6_LOCAL_PUBLISH_DIR"
      # Hot weights stay on this node for low-latency reloads; every 500-step
      # full milestone still lands in the persistent profile publish dir.
      export FC_RL6_MILESTONE_DIR="${FC_RL6_PUBLISH_DIR:-}"
      export FC_RL6_PUBLISH_DIR="$RL6_LOCAL_PUBLISH_DIR"
      printf '%s\n' "$FC_RL6_PUBLISH_DIR" > "$RUN/rl6-active-publish-dir"
      echo "rl6 local publish: $FC_RL6_PUBLISH_DIR (milestone=$FC_RL6_MILESTONE_DIR shm_free=${PUB_SHM_FREE:-0})"
    else
      echo "rl6 local publish skipped (shm_free=${PUB_SHM_FREE:-0} milestone_every=${FC_RL6_MILESTONE_EVERY:-0})"
    fi
  fi
  CPUS=($($PY -c "import os; print(' '.join(map(str, sorted(os.sched_getaffinity(0)))))" 2>/dev/null))
  SCPU=""; LCPU=""; INF_DECODE_THREADS=""
  if [ "${FC_RL6_RANK_CORES:-0}" -gt 0 ] &&
     { [ "${#CPUS[@]}" -lt 8 ] || ! command -v taskset >/dev/null 2>&1; }; then
    stop_once "service failure: rl6 cannot apply the planned CPU affinity"
    exit 8
  fi
  if [ "${#CPUS[@]}" -ge 8 ] && command -v taskset >/dev/null 2>&1; then
    SC=${FC_RL6_SERVICE_CORES:-0}
    if [ "$SC" -le 0 ] 2>/dev/null; then
      SC=$(( ${#CPUS[@]} / 3 ))
      [ "$SC" -gt 16 ] && SC=16
      [ "$SC" -lt 4 ] && SC=4
    fi
    RC=${FC_RL6_RANK_CORES:-0}
    if [ "$RC" -le 0 ] && [ "$SC" -ge "${#CPUS[@]}" ]; then
      SC=$(( ${#CPUS[@]} / 2 ))
    fi
    if [ "${R20:-0}" = 1 ] && [ "${#CPUS[@]}" -eq 62 ]; then
      [ "$SC" = 28 ] && SC=26
      [ "$RC" = 16 ] && RC=15
      echo "rl6 r20 62-core node: service=$SC rank=$RC"
    fi
    SCPU=$(IFS=,; echo "${CPUS[*]:0:$SC}")
    RANKS=${FC_RANKS:-2}
    if [ "$RC" -gt 0 ] 2>/dev/null; then
      LC=$(( RC * RANKS ))
      if [ $(( SC + LC )) -gt "${#CPUS[@]}" ]; then
        echo "rl6 cpu request service=$SC + rank=$RC x $RANKS = $(( SC + LC )) > ${#CPUS[@]} allocated" >&2
        stop_once "service failure: rl6 cpu request exceeds allocation"
        exit 8
      fi
      LCPU=$(IFS=,; echo "${CPUS[*]:$SC:$LC}")
      echo "rl6 cpu plan: service=[$SCPU] rank_cores=$RC ranks=$RANKS learner=[$LCPU] request=$(( SC + LC )) allocated=${#CPUS[@]}"
    else
      LCPU=$(IFS=,; echo "${CPUS[*]:$SC}")
    fi
    INF_DECODE_THREADS=$(( SC < 12 ? SC : 12 ))
    echo "rl6 cpu pinning: service=[$SCPU] (decode_threads=$INF_DECODE_THREADS) learner=[$LCPU]"
  fi
  # Per-card memory/utilization samples in the format readout.py already reads
  # (`gpu.csv`: epoch-ms, card index, util %, MiB).  Fail-soft: a node without
  # nvidia-smi must not stop the job, but on a GPU node the absence is visible
  # in the sample log.  The learner's cards and the inference card are all
  # covered by nvidia-smi's physical indices.
  if [ "${FC_RL6_RESOURCE_SAMPLING:-1}" = 1 ] && command -v nvidia-smi >/dev/null 2>&1; then
    GPU_SAMPLE_S=${FC_RL6_GPU_SAMPLE_SECONDS:-2.0}
    ( while :; do
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null \
          | sed "s/^/$(date +%s%3N), /"
        sleep "$GPU_SAMPLE_S"
      done ) > "$RUN/gpu.csv" 2>/dev/null &
    GS=$!; BG+=($GS)
    echo "rl6 gpu samples: $RUN/gpu.csv interval=${GPU_SAMPLE_S}s"
  fi
  # A reaped-but-not-yet-waited child is a zombie: `kill -0` still succeeds.
  rl6_alive() { local st; st=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$st" ] && [[ "$st" != *Z* ]]; }
  # Every inference worker must stay alive while the learner starts.  A single
  # helper keeps the array expansion in one place and never dereferences the
  # long-removed scalar $IP.
  rl6_all_inf_alive() { local pid; [ "${#IPIDS[@]}" -gt 0 ] || return 1; for pid in "${IPIDS[@]}"; do rl6_alive "$pid" || return 1; done; return 0; }
  MPS=0
  rl6_cleanup() { rc=$?; echo $rc > "$RUN/gpu-rc"; kill "${BG[@]}" 2>/dev/null;
    # Do not remove the shared handoff underneath workers that are draining.
    local child left attempt
    for attempt in {1..10}; do
      left=0
      for child in "${BG[@]}"; do
        if rl6_alive "$child"; then left=1; fi
      done
      [ "$left" = 0 ] && break
      sleep 1
    done
    for child in "${BG[@]}"; do
      if rl6_alive "$child"; then kill -KILL "$child" 2>/dev/null || true; fi
      wait "$child" 2>/dev/null || true
    done
    if [ "${MPS:-0}" = 1 ]; then echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true; fi
    if [ "${R20:-0}" = 1 ] && [ -n "${R20_SHM_NAME:-}" ]; then rm -f -- "$R20_SHM_NAME" 2>/dev/null || true; fi
    [ -n "${RL6_LOCAL_SHARD_DIR:-}" ] && rm -rf "$RL6_LOCAL_SHARD_DIR"
    [ -n "${RL6_LOCAL_PUBLISH_DIR:-}" ] && rm -rf "$RL6_LOCAL_PUBLISH_DIR"
    if [ "${R20:-0}" = 1 ]; then
      find /dev/shm -maxdepth 1 -user "$USER" \( -name 'rl6-*' -o -name 'psm_*' \) -print >"$RUN/shm-after.log" && echo checked >"$RUN/shm-checked.log"
    fi
    return "$rc"; }
  trap rl6_cleanup EXIT
  # A preemption / time-limit SIGTERM must not throw the learning window away:
  # the learner installs its own SIGTERM handler, writes the final full
  # checkpoint and exits.  Ask it to do that, wait up to the grace bound, then
  # exit 143 into rl6_cleanup (which stops inference/MPS/tmpfs).  Without this
  # the old `trap 'exit 143' TERM` killed the learner immediately, losing up to
  # one window of training at a Slurm wall-time boundary.
  rl6_on_term() {
    local pid=${LP:-} grace=${FC_RL6_TERM_GRACE_S:-90} waited=0
    if [ -n "$pid" ] && rl6_alive "$pid"; then
      echo "SIGTERM: learner pid=$pid writes its final checkpoint (grace ${grace}s) $(date -Is)"
      kill -TERM "$pid" 2>/dev/null || true
      while rl6_alive "$pid" && [ "$waited" -lt "$grace" ]; do
        sleep 1; waited=$(( waited + 1 ))
      done
      if rl6_alive "$pid"; then
        echo "learner pid=$pid still alive after ${grace}s; killing $(date -Is)"
        kill -KILL "$pid" 2>/dev/null || true
      fi
      wait "$pid" 2>/dev/null || true
      echo "learner pid=$pid stopped after ${waited}s $(date -Is)"
    fi
    exit 143
  }
  trap rl6_on_term TERM; trap 'exit 129' HUP; trap 'exit 130' INT
  # Direct native DHR1 serving: a Unix socket for a shared run directory or a
  # real tcp:// listen endpoint for cross-node workers.  There is no bridge.
  # Real /sys/class/net counters for the hardware Roofline gate.  The learner
  # window below is the exact interval the summarizer intersects them with.
  NIC_IF=${FC_RL6_NIC_INTERFACE:-${FC_SITE_NIC_INTERFACE:-}}
  $PY -u $H/roles.py rl6-nic-sampler "$RUN" "$RUN/rl6-nic-samples.jsonl" ${NIC_IF:+"$NIC_IF"} > $RUN/rl6-nic-sampler.log 2>&1 &
  NS=$!; BG+=($NS)
  IW=${FC_RL6_INFERENCE_WORKERS:-1}
  [ "$IW" -ge 1 ] 2>/dev/null && [ "$IW" -le 16 ] || { echo "bad FC_RL6_INFERENCE_WORKERS=$IW"; exit 4; }
  if [ "${R20:-0}" = 1 ] && [ "$IW" != 1 ]; then
    echo "rl6 r20 native requires exactly one native GPU owner (inference_workers=$IW)"
    stop_once "service failure: rl6 r20 requires one native owner"; exit 5
  fi
  read -ra LISTENINGS <<< "${FC_RL6_LISTENING_FILES:-${FC_RL6_LISTENING_FILE:-$RUN/rl6-inference-listening}}"
  read -ra REPORTS <<< "${FC_RL6_INFERENCE_REPORT_FILES:-$RUN/rl6-inference-report.json}"
  read -ra EPISODES <<< "${FC_RL6_INFERENCE_EPISODE_FILES:-${FC_RL6_EPISODE_LOG:--}}"
  read -ra PREFIXES <<< "${FC_RL6_INFERENCE_PAGE_PREFIXES:-rl6}"
  read -ra ILOGS <<< "${FC_RL6_INFERENCE_LOG_FILES:-$RUN/rl6-inference.log}"
  [ ${#LISTENINGS[@]} -eq "$IW" ] && [ ${#REPORTS[@]} -eq "$IW" ] \
    && [ ${#EPISODES[@]} -eq "$IW" ] && [ ${#PREFIXES[@]} -eq "$IW" ] \
    && [ ${#ILOGS[@]} -eq "$IW" ] \
    || { echo "rl6 worker artifact lists do not match W=$IW"; stop_once "service failure: rl6 worker lists"; exit 5; }
  # The plan maps each inference process to an allocated local card slot.
  # Shared learner cards keep their own CUDA contexts, outside service MPS.
  WORKER_CARD_SPEC=${FC_RL6_WORKER_CARDS:-}
  if [ -n "$WORKER_CARD_SPEC" ]; then
    read -ra WORKER_CARDS <<< "${WORKER_CARD_SPEC//,/ }"
  else
    WORKER_CARDS=()
    for ((w=0; w<IW; w++)); do WORKER_CARDS+=("$FC_SERVICE_CARD"); done
  fi
  [ "${#WORKER_CARDS[@]}" -eq "$IW" ] || {
    stop_once "service failure: rl6 worker card mapping"; exit 5;
  }
  CHECKED_CARDS=()
  for card_slot in "${WORKER_CARDS[@]}"; do
    case "$card_slot" in 0|1|2) ;; *)
      stop_once "service failure: rl6 invalid worker card"; exit 5;;
    esac
    if [ "$card_slot" != "$FC_SERVICE_CARD" ] && [ -z "${CHECKED_CARDS[$card_slot]:-}" ]; then
      mode=$(nvidia-smi -i "${JG[$card_slot]}" --query-gpu=compute_mode --format=csv,noheader)
      [ "$mode" = "Default" ] || {
        stop_once "service failure: shared learner card requires Default CUDA compute mode"
        exit 5
      }
      CHECKED_CARDS[$card_slot]=1
    fi
  done
  # W>1 may share the dedicated service card. Start MPS only on that card.
  # This is best effort: a site without the command or permission falls back to direct
  # CUDA contexts with a loud hint instead of failing the job.
  if [ "$IW" -gt 1 ] && [ "${R20:-0}" != 1 ]; then
    if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
      export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/rl6-mps-pipe"
      export CUDA_MPS_LOG_DIRECTORY="$TMPDIR/rl6-mps-log"
      mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
      CUDA_VISIBLE_DEVICES=$SVCG nvidia-cuda-mps-control -d >/dev/null 2>&1 || true
      sleep 1
      if echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
        MPS=1
        echo "rl6 mps daemon started on card $SVCG for $IW inference workers (pipe=$CUDA_MPS_PIPE_DIRECTORY)"
      else
        echo "rl6 mps control did not answer; inference workers fall back to direct CUDA contexts"
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
      fi
    else
      echo "rl6 mps command missing; inference workers fall back to direct CUDA contexts"
    fi
  fi
  IPIDS=()
  if [ -n "$SCPU" ]; then
    IFS=',' read -ra SCPUS <<< "$SCPU"
    NCP=${#SCPUS[@]}
  fi
  for ((w=0; w<IW; w++)); do
    card_slot=${WORKER_CARDS[$w]}
    WENV=(env)
    if [ "$card_slot" != "$FC_SERVICE_CARD" ]; then
      WENV+=(-u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY)
    fi
    WENV+=(CUDA_VISIBLE_DEVICES=${JG[$card_slot]} FC_RL6_WORKER_INDEX=$w
          FC_RL6_LISTENING_FILE=${LISTENINGS[$w]}
          FC_RL6_REPORT_FILE=${REPORTS[$w]}
          FC_RL6_PAGE_PREFIX=${PREFIXES[$w]})
    if [ "${R20:-0}" = 1 ]; then
      WENV+=(FC_RL6_R20_NATIVE=1 FC_RL6_SHM_NAME="$R20_SHM_NAME" FC_RL6_ACTION_BUCKET_8="${FC_RL6_ACTION_BUCKET_8:-1}")
    fi
    if [ "${EPISODES[$w]}" = "-" ]; then WENV+=(FC_RL6_EPISODE_LOG=)
    else WENV+=(FC_RL6_EPISODE_LOG=${EPISODES[$w]}); fi
    if [ -n "$SCPU" ]; then
      A=$(( w * NCP / IW )); B=$(( (w + 1) * NCP / IW ))
      [ "$B" -le "$A" ] && B=$(( A + 1 ))
      CHUNK=$(IFS=,; echo "${SCPUS[*]:$A:$((B - A))}")
      THR=$(( B - A )); [ "$THR" -gt 12 ] && THR=12; [ "$THR" -lt 1 ] && THR=1
      WENV+=(RL6_FAST_DECODE_THREADS=$THR taskset -c "$CHUNK")
    fi
    R20_INF_ARGS=()
    if [ "${R20:-0}" = 1 ]; then R20_INF_ARGS=(--r20-shm-name "$R20_SHM_NAME"); fi
    "${WENV[@]}" $PY -u $H/roles.py rl6-inference "$RUN" ${R20_INF_ARGS[@]+"${R20_INF_ARGS[@]}"} > "${ILOGS[$w]}" 2>&1 &
    IPIDS+=($!); BG+=($!)
    echo "rl6 inference worker $w card-slot=$card_slot"
  done
  READY=0; T0=$(date +%s); LIMIT=${FC_RL6_READY_TIMEOUT_S%.*}; [ -n "$LIMIT" ] || LIMIT=300
  while :; do
    DEAD=0; for pid in "${IPIDS[@]}"; do rl6_alive "$pid" || DEAD=1; done
    [ "$DEAD" = 0 ] || break
    ALL=1; for f in "${LISTENINGS[@]}"; do [ -s "$f" ] || ALL=0; done
    [ "$ALL" = 1 ] && { READY=1; break; }
    [ $(( $(date +%s) - T0 )) -ge $LIMIT ] && break
    sleep 1
  done
  if [ $READY != 1 ]; then
    echo "rl6 inference workers did not bind all ${IW} endpoints within ${LIMIT}s (listening=${LISTENINGS[*]} logs=${ILOGS[*]}) $(date -Is)"
    stop_once "service failure: rl6 inference not ready"; exit 5
  fi
  # R20 has a bounded SHM ring and cannot accumulate rollouts while
  # both learner ranks compile. Rank zero admits workers after warmup.
  if [ "$R20" = 1 ]; then
    export FC_RL6_WINDOW_START_FILE="$RUN/rl6-window-start"
    export FC_RL6_SHM_ADMISSION_FILE="$FC_RL6_READY_FILE"
    export FC_RL6_SHM_DRAIN_FILE="$RUN/DRAIN"
  else
    echo "$(date -Is)" > "$FC_RL6_READY_FILE"
  fi
  read -ra IENDPOINTS <<< "${FC_RL6_INFERENCE_ENDPOINTS:-$FC_RL6_SOCKET}"
  echo "rl6 inference ready $(date -Is): ${IW} worker(s) endpoints=${IENDPOINTS[*]}"
  # A visible page is the writer's commit point: its rollout sidecar is
  # already in place. Let a cold env array produce one before starting DDP.
  # R20 native consumes immutable SHM chunks from the single GPU owner instead
  # of page files, so there is no page-file readiness wait on that path.
  if [ "${R20:-0}" = 1 ]; then
    echo "rl6 r20 native: SHM region $R20_SHM_NAME (no page-file wait) $(date -Is)"
  else
    T0=$(date +%s)
    while ! compgen -G "$FC_RL6_SHARD_DIR/*.p1v3page" >/dev/null; do
      if ! rl6_all_inf_alive || [ -e "$RUN/STOP" ] || [ $(( $(date +%s) - T0 )) -ge "$LIMIT" ]; then
        stop_once "rl6 learner startup: no committed shard"
        exit 6
      fi
      sleep 1
    done
  fi
  # Wait briefly (bounded) so all env nodes have live workers reporting
  # /proc CPU before opening the steady measurement window.
  ENV_NODES=${FC_RL6_ENV_NODES:-1}
  ENV_WPN=${FC_RL6_ENV_WORKERS_PER_NODE:-1}
  READY_WAIT=0
  while [ "$R20" != 1 ] && [ $READY_WAIT -lt 20 ]; do
    LIVE_NODES=$($PY -c "
import glob, json, sys
need_w = int(sys.argv[1])
ready = 0
for p in glob.glob(sys.argv[2]):
    try:
        d = json.load(open(p))
        if int((d.get('coverage') or {}).get('live_pids', 0)) >= need_w:
            ready += 1
    except Exception:
        pass
print(ready)
" "$ENV_WPN" "$RUN/env-n*/rl6-env-resources.json" 2>/dev/null || echo 0)
    [ "$LIVE_NODES" -ge "$ENV_NODES" ] && break
    sleep 1; READY_WAIT=$(( READY_WAIT + 1 ))
  done
  # Count every env node that is actively sampling at the window start, not
  # only the fully staffed ones the readiness loop demanded: a node with one
  # late worker still owns a resource file the Gate 3 coverage must include.
  ACTIVE_ENV_NODES=$($PY -c "
import glob, json, os, sys, time
cutoff = time.time() - 10.0
active = 0
for path in glob.glob(sys.argv[1]):
    try:
        if os.path.getmtime(path) < cutoff:
            continue
        with open(path, encoding='utf-8') as handle:
            value = json.load(handle)
        if int((value.get('coverage') or {}).get('live_pids', 0)) > 0:
            active += 1
    except (OSError, ValueError, TypeError):
        pass
print(active)
" "$RUN/env-n*/rl6-env-resources.json" 2>/dev/null || echo 0)
  case "$ACTIVE_ENV_NODES" in ''|*[!0-9]*) ACTIVE_ENV_NODES=0 ;; esac
  date +%s.%N > "$RUN/rl6-window-start"
  ALLOC_ENV=()
  if [ -n "${FC_RL6_LEARNER_ALLOC_CONF:-}" ]; then
    ALLOC_ENV=(PYTORCH_CUDA_ALLOC_CONF=$FC_RL6_LEARNER_ALLOC_CONF)
  fi
  R20_LEARNER_ARGS=()
  if [ "${R20:-0}" = 1 ]; then
    R20_LEARNER_ARGS=(--shm-name "$R20_SHM_NAME")
    if [ "${FC_RL6_ACTION_BUCKET_8:-1}" = 1 ]; then
      R20_LEARNER_ARGS+=(--action-bucket-8)
    fi
  fi
  if [ -n "$LCPU" ]; then
    env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY ${ALLOC_ENV[@]+"${ALLOC_ENV[@]}"} OMP_NUM_THREADS=1 TORCH_ELASTIC_SHUTDOWN_TIMEOUT=${FC_RL6_TERM_GRACE_S:-90} CUDA_VISIBLE_DEVICES=$LG taskset -c "$LCPU" $PY -u $H/roles.py rl6-learner "$RUN" ${R20_LEARNER_ARGS[@]+"${R20_LEARNER_ARGS[@]}"} > $RUN/learner.log 2>&1 &
  else
    env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY ${ALLOC_ENV[@]+"${ALLOC_ENV[@]}"} OMP_NUM_THREADS=1 TORCH_ELASTIC_SHUTDOWN_TIMEOUT=${FC_RL6_TERM_GRACE_S:-90} CUDA_VISIBLE_DEVICES=$LG $PY -u $H/roles.py rl6-learner "$RUN" ${R20_LEARNER_ARGS[@]+"${R20_LEARNER_ARGS[@]}"} > $RUN/learner.log 2>&1 &
  fi
  LP=$!; BG+=($LP)
  if [ "${FC_RL6_RESOURCE_SAMPLING:-1}" = 1 ]; then
    $PY -u $H/roles.py rl6-cpu-witness "$RUN" "$RUN/rl6-cpu-witness.json" \
      "${FC_RL6_CPU_WITNESS_SECONDS:-2.0}" > "$RUN/rl6-cpu-witness.log" 2>&1 &
    CW=$!; BG+=($CW)
    echo "rl6 cpu witness: $RUN/rl6-cpu-witness.json interval=${FC_RL6_CPU_WITNESS_SECONDS:-2.0}s"
  fi
  # An inference death mid-window must end the learner, not let it replay a stale buffer.
  # Also poll rl6_watch_guard.py periodically to catch entropy collapse / max_steps loops /
  # greedy stream stalls / KL skip storms before burning hours of GPU budget.
  # Run the real guard with a deadline. Only a consistent report and exit
  # status constitute a verdict. The caller owns the consecutive failure count.
  rl6_watch_check() {
    local out="$RUN/.rl6-watch-guard-last.out" verdict
    verdict=$("$PY" - "$out" "${FC_RL6_WATCH_GUARD_TIMEOUT_S:-120}" "$H/roles.py" rl6-watch-guard "$RUN" "$@" <<'PYGUARD'
import json, subprocess, sys
with open(sys.argv[1], "w+") as output:
    try:
        result = subprocess.run([sys.executable, "-u", *sys.argv[3:]],
                                stdout=output, timeout=float(sys.argv[2]))
    except subprocess.TimeoutExpired:
        print("timeout")
    else:
        output.seek(0)
        try:
            report = json.load(output)
            verdict = report.get("verdict") if isinstance(report, dict) else None
        except ValueError:
            verdict = None
        expected = {"OK": 0, "WARN": 0, "STOP": 2, "DATA_MISSING": 3}
        print(verdict if expected.get(verdict) == result.returncode
              else f"invalid rc={result.returncode}")
PYGUARD
    ) || verdict=failed
    cat "$out" >> "$RUN/rl6-watch-guard.log" 2>/dev/null || true
    case "$verdict" in
      OK|WARN) WG_MISSES=0; return 0 ;;
      STOP) stop_once "service failure: rl6_watch_guard STOP" ;;
      *)
        WG_MISSES=$(( WG_MISSES + 1 ))
        echo "guard unavailable: $verdict ($WG_MISSES/3)" | tee -a "$RUN/rl6-watch-guard.log" > "$RUN/rl6-watch-guard-error"
        if [ "$WG_MISSES" -lt 3 ]; then return 0; fi
        stop_once "service failure: rl6_watch_guard unavailable ($verdict)"
        ;;
    esac
    echo "rl6_watch_guard triggered STOP; requesting bounded checkpoint shutdown"
    kill -TERM "$$"  # parent batch shell owns rl6_on_term and its grace timeout
    return 1
  }
  WG_MISSES=0
  WG_INT=${FC_RL6_WATCH_GUARD_INTERVAL_S:-60}
  WG_GRACE=${FC_RL6_WATCH_GUARD_GRACE_S:-180}
  WG_T0=$(date +%s)
  WG_LAST=$WG_T0
  # Native ranks compile before admitting environments. Until admission,
  # enforce the startup timeout and worker liveness, not episode health.
  WG_WAITING=${R20:-0}
  ( while rl6_alive $LP; do
      DEAD=0; for pid in "${IPIDS[@]}"; do rl6_alive "$pid" || DEAD=1; done
      if [ "$DEAD" != 0 ]; then
        echo "an rl6 inference worker died during the learning window $(date -Is)"
        stop_once "service failure: rl6 inference died"; kill -TERM "$$"; break
      fi
      NOW=$(date +%s)
      if [ "$WG_WAITING" = 1 ]; then
        if [ -e "$FC_RL6_READY_FILE" ]; then
          WG_WAITING=0; WG_T0=$NOW; WG_LAST=$NOW
        elif [ $(( NOW - WG_T0 )) -ge "$LIMIT" ]; then
          stop_once "service failure: rl6 learner admission timeout"
          kill -TERM "$$"; break
        else
          sleep 5; continue
        fi
      fi
      if [ "${WG_INT:-0}" -gt 0 ] && [ $(( NOW - WG_T0 )) -ge "${WG_GRACE:-180}" ] && [ $(( NOW - WG_LAST )) -ge "$WG_INT" ]; then
        WG_LAST=$NOW
        WG_ARGS=(--enforce-stop)
        if [ "${FC_RL6_SAVE_STARTS_SHARE:-0}" != "0" ] && [ "${FC_RL6_SAVE_STARTS_SHARE:-0}" != "0.0" ]; then
          WG_ARGS+=(--expect-save-starts)
        fi
        if [ "${FC_RL6_GREEDY_WORKER_FRACTION:-0}" = "0" ] || [ "${FC_RL6_GREEDY_WORKER_FRACTION:-0}" = "0.0" ]; then
          WG_ARGS+=(--no-expect-greedy)
        fi
        rl6_watch_check "${WG_ARGS[@]}" || break
      fi
      sleep 5
    done ) & IWATCH=$!; BG+=($IWATCH)
  wait $LP; LRC=$?; kill $IWATCH 2>/dev/null
  date +%s.%N > "$RUN/rl6-window-end"
  # No learner remains to retire shared memory. Drain workers now, while
  # their samplers flush and inference can still complete in-flight requests.
  stop_once "gpu job end"
  # Wait for the sampler to finish writing the stream. An mtime alone
  # can be fresh while the file is still being replaced during worker drain.
  WINDOW_END=$(cat "$RUN/rl6-window-end" 2>/dev/null || date +%s.%N)
  TARGET_ENV_NODES=$($PY -c "
import glob, os, sys
cutoff = float(sys.argv[1]) - 15.0
live_end = 0
for path in glob.glob(sys.argv[2]):
    try:
        with open(path, 'rb'):
            pass
        if os.path.getmtime(path) >= cutoff:
            live_end += 1
    except OSError:
        pass
print(max(int(sys.argv[3]), live_end))
" "$WINDOW_END" "$RUN/env-n*/rl6-env-resources.json" "${ACTIVE_ENV_NODES:-0}" 2>/dev/null || echo "${ACTIVE_ENV_NODES:-0}")
  case "$TARGET_ENV_NODES" in ''|*[!0-9]*) TARGET_ENV_NODES=${ACTIVE_ENV_NODES:-0} ;; esac
  ENV_WAIT=0; ENV_FRESH=0
  while [ "$ENV_WAIT" -lt 15 ]; do
    ENV_FRESH=$($PY -c "
import glob, json, sys
cutoff = float(sys.argv[1])
fresh = 0
for path in glob.glob(sys.argv[2]):
    try:
        with open(path) as stream:
            node = json.load(stream)
        if node.get('final') and node['samples'][-1]['t'] >= cutoff:
            fresh += 1
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass
print(fresh)
" "$WINDOW_END" "$RUN/env-n*/rl6-env-resources.json" 2>/dev/null || echo 0)
    case "$ENV_FRESH" in ''|*[!0-9]*) ENV_FRESH=0 ;; esac
    [ "${TARGET_ENV_NODES:-0}" -le 0 ] && break
    [ "$ENV_FRESH" -ge "$TARGET_ENV_NODES" ] && break
    sleep 1; ENV_WAIT=$(( ENV_WAIT + 1 ))
  done
  echo "rl6 post-window env resources: fresh=$ENV_FRESH active=${TARGET_ENV_NODES:-0} start=${ACTIVE_ENV_NODES:-0} waited=${ENV_WAIT}s $(date -Is)"
  kill -TERM $NS 2>/dev/null; wait $NS 2>/dev/null
  echo "rl6 learner exit=$LRC $(date -Is)"
  kill -TERM "${IPIDS[@]}" 2>/dev/null
  KILLED=0; IRC=0
  for pid in "${IPIDS[@]}"; do
    for i in $(seq 1 60); do rl6_alive "$pid" || break; sleep 1; done
    if rl6_alive "$pid"; then kill -KILL "$pid" 2>/dev/null; KILLED=1; fi
    wait "$pid" 2>/dev/null; rc=$?
    [ "$rc" != 0 ] && IRC=$rc
  done
  [ $KILLED = 1 ] && IRC=0  # a hung shutdown after a clean window is not a training failure
  echo "rl6 inference exit=$IRC killed=$KILLED workers=${#IPIDS[@]} $(date -Is)"
  rm -f "$FC_RL6_READY_FILE" "${LISTENINGS[@]}"
  BRC=0
  if [ "${FC_RL6_BENCHMARK:-0}" = 1 ] && [ $LRC = 0 ] && [ $IRC = 0 ]; then
    echo "rl6 post-window benchmark start $(date -Is)"
    # The benchmark runs on the learner cards; never inherit the inference
    # card's MPS pipe (which may already be gone by now).
    env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY \
      $PY -u $H/roles.py rl6-benchmark "$RUN" || BRC=$?
    echo "rl6 post-window benchmark rc=$BRC $(date -Is)"
  fi
  RC=0
  [ $LRC = 0 ] || RC=6
  if [ $RC = 0 ] && [ $IRC != 0 ]; then RC=5; fi
  if [ $RC = 0 ] && [ -s $RUN/learner-report.json ] && ! $PY -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('failure') is not None)" $RUN/learner-report.json; then RC=6; fi
  if [ "$RC" = 0 ] && [ "$BRC" != 0 ]; then RC=7; fi
  echo "end=$(date -Is) rc=$RC learner_rc=$LRC inference_rc=$IRC benchmark_rc=$BRC"
  if [ "${MPS:-0}" = 1 ]; then echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true; MPS=0; fi
  rm -rf $TMPDIR
  exit $RC
fi
# --- end RL6 branch ---
# Start checks on this node (refuse = no run): bz2, lz4, python_env_sha256, local tmp.
$PY $H/preflight.py job-gpu --run $RUN --path $TMPDIR || { stop_once "service failure: gpu preflight"; exit 9; }
JG=(${CUDA_VISIBLE_DEVICES//,/ })
[ ${#JG[@]} -eq $FC_CARDS ] || { echo "job gpus ${CUDA_VISIBLE_DEVICES} != $FC_CARDS planned"; stop_once "service failure: gpus"; exit 7; }
SVCG=${JG[$FC_SERVICE_CARD]}
LG=$(for i in ${FC_LEARNER_VISIBLE//,/ }; do echo -n "${JG[$i]},"; done); LG=${LG%,}
echo "placement: services on physical card $SVCG; learner CUDA_VISIBLE_DEVICES=$LG device $FC_LEARNER_DEVICE" | tee $RUN/placement.txt
export FC_LEARNER_GPUS=$LG FC_SERVICE_GPU=$SVCG
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps-pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps-log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
# The services share the inference card under MPS; without it the measured setup changes
# silently (review S3): refuse.
CUDA_VISIBLE_DEVICES=$SVCG nvidia-cuda-mps-control -d || { stop_once "service failure: mps daemon did not start"; exit 8; }
sleep 1; echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1 || { stop_once "service failure: mps control not answering"; exit 8; }
echo "mps daemon started (card $SVCG only)"
BG=()
trap 'rc=$?; echo $rc > "$RUN/gpu-rc"; kill "${BG[@]}" 2>/dev/null; echo quit | nvidia-cuda-mps-control 2>/dev/null' EXIT
CPUS=($($PY -c "import os; print(' '.join(map(str, sorted(os.sched_getaffinity(0)))))"))
LC=$FC_LEARNER_CORES
LCPU=$(IFS=,; echo "${CPUS[*]:0:$LC}"); SCPU=$(IFS=,; echo "${CPUS[*]:$LC}")
( while sleep 2; do nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sed "s/^/$(date +%s%3N), /"; done ) > $RUN/gpu.csv 2>/dev/null &
GS=$!; BG+=($GS)
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); while [ "$CG" != /sys/fs/cgroup ] && [[ "$(basename $CG)" != job_* ]]; do CG=$(dirname $CG); done
# Memory guard on non-reclaimable memory (anon+shmem+file_dirty+file_writeback; clean page
# cache is reclaimable: c3c5). Above the guard: STOP once; above the hard stop: scancel.
GUARD=$FC_MEM_GUARD_BYTES; HARD=$FC_MEM_HARD_BYTES
( fired=0; while sleep 5; do m=$(awk '$1=="anon"||$1=="shmem"||$1=="file_dirty"||$1=="file_writeback"{s+=$2} END{printf "%d", s}' $CG/memory.stat 2>/dev/null || echo 0)
  echo "$(date +%s) $(cat /proc/loadavg) mem=$m peak=$(cat $CG/memory.peak 2>/dev/null) $(awk '$1=="anon"||$1=="file"||$1=="shmem"||$1=="file_dirty"||$1=="file_writeback"{printf "%s=%s ",$1,$2}' $CG/memory.stat 2>/dev/null)"
  if [ "$m" -gt "$GUARD" ] && [ $fired = 0 ]; then fired=1; ( set -o noclobber; echo "service failure memory guard mem=$m" > $RUN/STOP ) 2>/dev/null; echo "MEMGUARD fired mem=$m $(date -Is)" >> $RUN/memguard.txt; fi
  if [ "$m" -gt "$HARD" ]; then echo "MEMGUARD hard mem=$m $(date -Is) scancel" >> $RUN/memguard.txt; scancel $SLURM_JOB_ID; fi
done ) > $RUN/load.txt &
LS=$!; BG+=($LS)
# A2 disk watermarks on the run dir (segments) and the node-local tmp: below the warn
# level one loud line; below the stop level DRAIN once (env nodes stop admitting new
# games), then after FC_ENV_DRAIN_SECONDS STOP "disk stop" (review D3: the learner stops
# instead of waiting for data until its deadline). Samples go to disk.txt.
( warned=""; while sleep $FC_DISK_SAMPLE_SECONDS; do
  if [ -e $RUN/disk-stop ] && [ $(( $(date +%s) - $(stat -c %Y $RUN/disk-stop) )) -ge $FC_ENV_DRAIN_SECONDS ]; then
    stop_once "disk stop: $(cat $RUN/disk-stop)"; fi
  for d in $RUN $FC_SITE_GPU_LOCAL_TMP; do
    set -- $(df -P -B1 "$d" 2>/dev/null | awk 'NR==2{print $2, $4}'); [ -n "${1:-}" ] || continue
    pct=$(( $2 * 100 / $1 )); echo "$(date +%s) $d free_pct=$pct avail=$2 size=$1"
    if [ $pct -lt $FC_DISK_STOP_FREE_PCT ] && [ ! -e $RUN/disk-stop ]; then
      echo "DISK STOP $d free ${pct}% < ${FC_DISK_STOP_FREE_PCT}%: no new games $(date -Is)" | tee $RUN/disk-stop >> $RUN/disk-watermark.txt
      ( set -o noclobber; cat $RUN/disk-stop > $RUN/DRAIN ) 2>/dev/null
    elif [ $pct -lt $FC_DISK_WARN_FREE_PCT ] && [[ " $warned " != *" $d "* ]]; then
      warned="$warned $d"; echo "DISK WARN $d free ${pct}% < ${FC_DISK_WARN_FREE_PCT}% $(date -Is)" >> $RUN/disk-watermark.txt
    fi
  done; done ) > $RUN/disk.txt 2>&1 &
DS=$!; BG+=($DS)
$PY $H/proc_cpu.py $CG $RUN/proc-cpu.txt 10 &
PS_=$!; BG+=($PS_)
# The learner is no MPS client (the daemon serves the inference card only).
env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY PYTORCH_CUDA_ALLOC_CONF=$FC_LEARNER_ALLOC_CONF CUDA_VISIBLE_DEVICES=$LG taskset -c $LCPU $PY -u $H/roles.py learner $RUN > $RUN/learner.log 2>&1 &
LP=$!
SPS=()
for k in $(seq 0 $((FC_SERVICES - 1))); do
  CUDA_VISIBLE_DEVICES=$SVCG SVC_INDEX=$k taskset -c $SCPU $PY -u $H/roles.py service $RUN > $RUN/service-$k.log 2>&1 &
  SPS+=($!)
done
# Every role's exit code counts (review B2): a learner that crashed without a report or a
# service that exited non-zero makes the job fail, whatever STOP says.
wait $LP; LRC=$?; echo "learner exit=$LRC $(date -Is)"
stop_once "gpu job end"
SRC=0
for pid in "${SPS[@]}"; do wait $pid; rc=$?; echo "service pid=$pid exit=$rc $(date -Is)"; [ $rc = 0 ] || SRC=$rc; done
kill $GS $LS $PS_ $DS 2>/dev/null
df -h $FC_SITE_GPU_LOCAL_TMP | tail -1; du -sh $TMPDIR/learner-live $RUN/segments-* 2>/dev/null
shm_clean end; echo quit | nvidia-cuda-mps-control 2>/dev/null; trap 'echo $? > "$RUN/gpu-rc"' EXIT; rm -rf $TMPDIR
# Smoke gate (FC_SMOKE=1): non-zero unless every service reported, rows were scored and
# handed off, and nothing failed.
RC=0
if [ "$FC_SMOKE" = 1 ]; then
  $PY - "$RUN" "$FC_SERVICES" <<'PYEOF' || RC=9
import json, sys
from pathlib import Path
run, n = Path(sys.argv[1]), int(sys.argv[2])
stop = (run / "STOP").read_text() if (run / "STOP").exists() else ""
bad = ["stop:" + stop] if stop.startswith(("service", "learner failure")) else []
total = [0, 0]
for k in range(n):
    f = run / f"service-report-{k}.json"
    if not f.exists():
        bad.append(f"no report {k}"); continue
    r = json.loads(f.read_text())
    rows, handed = r["service"].get("rows", 0), r.get("handoff", {}).get("handed_off", 0)
    print(f"smoke service {k}: rows={rows} handed_off={handed} error={r.get('error')}")
    total[0] += rows or 0; total[1] += handed or 0
    if r.get("error"):
        bad.append(f"service {k}")
if not total[0] or not total[1]:
    bad.append("no rows scored or handed off at all")
learner = json.loads((run / "learner-report.json").read_text())
if learner.get("failure"):
    bad.append("learner " + learner["failure"])
print("smoke gate:", "FAIL " + ", ".join(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
PYEOF
fi
# A service failure stopped the run: exit 5 (env side: 4); a learner failure: exit 6.
if [ $RC = 0 ] && { grep -q "^service failure" $RUN/STOP 2>/dev/null || [ $SRC != 0 ]; }; then RC=5; fi
if [ $RC = 0 ] && { [ $LRC != 0 ] || [ ! -s $RUN/learner-report.json ] || grep -q "^learner failure" $RUN/STOP 2>/dev/null; }; then RC=6; fi
if [ $RC = 0 ] && [ -s $RUN/learner-report.json ] && ! $PY -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get(\"failure\") is not None)" $RUN/learner-report.json; then RC=6; fi
echo "end=$(date -Is) rc=$RC"
exit $RC
