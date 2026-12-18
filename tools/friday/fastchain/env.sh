#!/bin/bash
# Fast-chain environment node (one array element = one node; submitted by launch.py; port
# of the private fc-env2.sh). Admission sidecar + FC_ENV_AGGREGATORS aggregators (each to
# its own service) + drivers. Never retries a game; unknown stays unknown; originals kept.
# Joins when the services are up and leaves at the GPU side's DRAIN.
umask 077
source /etc/profile >/dev/null 2>&1
[ -n "$FC_RUN" ] || { echo "FC_RUN unset"; exit 2; }
source "$FC_RUN/job-env.sh"
module load "$FC_SITE_MODULE_LOAD" >/dev/null 2>&1
set -uo pipefail
NODEIDX=$(( ${FC_NODEIDX_BASE:-0} + ${SLURM_ARRAY_TASK_ID:-0} ))
ulimit -n 65536 2>/dev/null || ulimit -n $(ulimit -Hn)
RUN=$FC_RUN; H=$FC_HARNESS; PY=$FC_SITE_PYTHON; rel=$FC_SITE_NODE_RELEASE
export PATH="$rel/$FC_SITE_NODE_BIN:$rel/$FC_SITE_DOTNET_DIR:$PATH" REL=$rel
export DOTNET_ROOT="$rel/$FC_SITE_DOTNET_DIR" DOTNET="$rel/$FC_SITE_DOTNET_DIR/dotnet"
export DOTNET_NOLOGO=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_PROCESSOR_COUNT=1
export DOTNET_SKIP_WORKLOAD_INTEGRITY_CHECK=1 DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=1
export DOTNET_CLI_HOME=$FC_SITE_ENV_TMP_ROOT/dotnet-home/$SLURM_JOB_ID TMPDIR=$FC_SITE_ENV_TMP_ROOT/$SLURM_JOB_ID
export PYTHONPATH=$FC_SITE_SRC_DIR/python:$FC_SITE_LZ4_PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=$FC_SITE_LIB_PATH:${LD_LIBRARY_PATH:-}
export STPD_P1_LOCAL_INFERENCE_AUTH=$(cat "$FC_SITE_INFERENCE_AUTH_FILE")
mkdir -p $DOTNET_CLI_HOME $TMPDIR
O=$RUN/env-n$NODEIDX-$SLURM_JOB_ID; mkdir -p $O
# --- RL6 opt-in branch (FC_RL6=1): pinned direct-host Sts2Headless workers ----
# No Node.js, no admission sidecar, no aggregator: the C# process speaks DHR1 to
# the GPU node itself.  The RL5 path below is untouched for a profile without
# [rl6] (this branch is entered only from an RL6 job-env.sh).
if [ "${FC_RL6:-0}" = 1 ]; then
  source $H/gpu_job.sh
  echo "rl6 direct-env array=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} nodeidx=$NODEIDX start=$(date -Is) workers=$FC_RL6_ENV_WORKERS_PER_NODE transport=$FC_RL6_TRANSPORT"
  READY_FILE=${FC_RL6_READY_FILE:-$RUN/rl6-inference-ready}
  # Reopen the existing file even when new directory entries are stale.
  rl6_draining() {
    local state
    [ -e "$RUN/DRAIN" ] || [ -e "$RUN/STOP" ] ||
      { IFS= read -r state 2>/dev/null < "$READY_FILE" && [ "$state" = drain ]; }
  }
  JOINED=0
  for i in $(seq 1 $FC_WAIT_N); do
    [ -e "$READY_FILE" ] && { JOINED=1; break; }
    [ -e $RUN/STOP ] && break
    if [ $(( i % 12 )) = 1 ]; then
      read -r V D <<< "$(gpu_job_state "$(cat $RUN/gpu-job.txt 2>/dev/null)")"
      [ "$V" = gone ] && { echo "GPU job gone before this RL6 node joined: $D $(date -Is)"; exit 0; }
    fi
    sleep 5
  done
  [ $JOINED = 1 ] || { echo "rl6 inference not ready after the join wait $(date -Is)"; exit 2; }
  rl6_draining && { echo "gpu side ended before this RL6 node joined: $(date -Is)"; exit 0; }
  # No proxy and no local Unix socket: a TCP deployment hands the native host
  # the site's tcp:// dial endpoint directly; a unix deployment uses the shared
  # run-directory socket.  Direct workers run continuous in-process episodes.
  export STS2_HEADLESS_DIRECT_MAX_EPISODES=0
  W=${FC_RL6_ENV_WORKERS_PER_NODE:-1}
  export FC_RL6_INFERENCE_WORKERS=${FC_RL6_INFERENCE_WORKERS:-1}
  echo "rl6 inference routing: ${FC_RL6_INFERENCE_WORKERS} worker(s); slot (nodeidx*$W+p) % ${FC_RL6_INFERENCE_WORKERS} -> base endpoint ${FC_RL6_DIAL_SOCKET:-$FC_RL6_SOCKET}"
  PIDS_DIR=$O/rl6-worker-pids.d; mkdir -p "$PIDS_DIR"
  pids=(); idx=()
  for p in $(seq 0 $((W - 1))); do
    # One bounded supervisor per slot: it restarts an unexpected exit and
    # atomically replaces p<slot>.json with the live worker pid, so the
    # sampler's /proc numerator follows every restart across the window.
    $PY -u $H/roles.py rl6-worker-supervisor "$RUN" "$NODEIDX" "$p" "$PIDS_DIR" > $O/p$p.log 2>&1 &
    pids+=($!); idx+=($p)
  done
  # Real /proc/<pid>/stat CPU across this node's live worker PIDs.  The
  # supervisor slot directory is re-read every sample and the snapshot is
  # atomically replaced, so the post-window benchmark sees measured env_core_ms
  # even while the last workers are still draining.
  $PY -u $H/roles.py rl6-env-sampler "$RUN" "$NODEIDX" "$PIDS_DIR" "$O/rl6-env-resources.json" > $O/rl6-resources.log 2>&1 &
  RES=$!
  drain() { echo "rl6 drain $1 $(date -Is)"; kill -TERM "${pids[@]}" 2>/dev/null; }
  trap "drain slurm_signal" USR1
  trap 'exit 143' TERM
  rl6_drain_watch() {
    local i=0 gone=0 need=$(( (FC_ENV_GPU_GONE_GRACE_SECONDS + 29) / 30 )) V D
    [ $need -ge 1 ] || need=1
    while :; do
      if rl6_draining; then drain file; return 0; fi
      i=$(( i + 1 ))
      if [ $(( i % 15 )) = 0 ]; then
        read -r V D <<< "$(gpu_job_state "$(cat $RUN/gpu-job.txt 2>/dev/null)")"
        if [ "$V" = gone ]; then gone=$(( gone + 1 )); else gone=0; fi
        if [ $gone -ge $need ]; then
          echo "GPU job gone from the queue for $gone checks (>= $FC_ENV_GPU_GONE_GRACE_SECONDS s) without DRAIN/STOP: leaving $(date -Is) $D" > $O/gpu-gone.txt
          drain gpu-gone; return 0
        fi
      fi
      sleep 2
    done
  }
  ( rl6_drain_watch ) & WATCH=$!
  FAIL=0; FAIL_BEFORE_STOP=0
  for k in "${!pids[@]}"; do
    pid=${pids[$k]}; p=${idx[$k]}
    wait $pid; rc=$?
    while [ $rc -gt 128 ] && kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done
    echo "$rc" > $O/p$p.rc
    echo "rl6 worker=$p pid=$pid exit=$rc"
    if [ $rc -ne 0 ]; then
      FAIL=1
      [ -e $RUN/STOP ] || [ -e $RUN/DRAIN ] || FAIL_BEFORE_STOP=1
    fi
  done
  kill $WATCH 2>/dev/null
  kill -TERM $RES 2>/dev/null; wait $RES 2>/dev/null
  STOPTXT=$(cat $RUN/STOP 2>/dev/null)
  if [ $FAIL -ne 0 ] && [ $FAIL_BEFORE_STOP = 0 ] && [[ "$STOPTXT" == "gpu job end"* ]]; then
    echo "rl6 end=$(date -Is) fail=$FAIL ended with the GPU side: $STOPTXT"; exit 0
  fi
  if [ -e $O/gpu-gone.txt ]; then
    echo "rl6 end=$(date -Is) fail=$FAIL LEFT BECAUSE THE GPU JOB IS GONE: $(cat $O/gpu-gone.txt)"; exit 6
  fi
  echo "rl6 end=$(date -Is) fail=$FAIL"
  exit $FAIL
fi
# --- end RL6 branch ---
CORES=${SLURM_CPUS_PER_TASK:-$FC_ENV_NODE_CORES}
P=$($PY -c "print(max(1, int($CORES * $FC_ENV_PROCS_FRACTION)))"); K=$FC_ENV_SLOTS
NSVC=$FC_SERVICES; AGGS=$FC_ENV_AGGREGATORS; ENC=$FC_ENV_ENCODERS
echo "array=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} nodeidx=$NODEIDX pkg=$(cut -c1-12 $FC_SITE_ENV_PKG/SOURCE_REVISION 2>/dev/null) memo=$FC_ENV_MEMO"
echo "node=$(hostname -s) start=$(date -Is) model=$(lscpu | grep 'Model name' | sed 's/.*: *//') cpus=$(taskset -pc $$ | sed 's/.*: //') procs=$P slots=$K"
svc_of() { echo $(( (NODEIDX * AGGS + $1) % NSVC )); }
have() { for a in $(seq 0 $((AGGS - 1))); do [ -s $RUN/service-$(svc_of $a).json ] || return 1; done; [ -s $RUN/inference.json ] && [ -s $RUN/env-sha.txt ]; }
# --- join wait: ---
# A job started without a live GPU job (a cancelled run, or a submit whose outcome was
# unknown) leaves within a minute instead of holding the node for the whole wait (#540).
source $H/gpu_job.sh
for i in $(seq 1 $FC_WAIT_N); do
  have && break; [ -e $RUN/STOP ] && break
  if [ $(( i % 12 )) = 1 ]; then
    read -r V D <<< "$(gpu_job_state "$(cat $RUN/gpu-job.txt 2>/dev/null)")"
    [ "$V" = gone ] && { echo "GPU job gone before this node joined: $D $(date -Is)"; exit 0; }
  fi
  sleep 5
done
# --- end join wait ---
# A node that arrives after the GPU side ended (or while it drains) has nothing to join.
if [ -e $RUN/STOP ] || [ -e $RUN/DRAIN ]; then
  echo "gpu side ended or draining before this node joined: $(cat $RUN/STOP 2>/dev/null) $(date -Is)"; exit 0
fi
have || { echo "no service"; exit 2; }
if [ -s $RUN/env-drain-at ] && [ $(( $(cat $RUN/env-drain-at) - $(date +%s) )) -lt $FC_MIN_JOIN_S ]; then
  echo "too late to join: $(( $(cat $RUN/env-drain-at) - $(date +%s) )) s left before env drain $(date -Is)"; exit 0; fi
# Start check: deps + python_env_sha256 equal to the GPU side's (attach would refuse later).
$PY $H/preflight.py env-node --run $RUN || { echo "preflight failed on $(hostname -s)"; exit 9; }
echo "preflight driver env_driver.mjs $(sha256sum $H/env_driver.mjs | cut -c1-12)"
cg=$(awk -F: '$2 ~ /cpuacct/ {print $3}' /proc/self/cgroup)
usage() { if [ -r /sys/fs/cgroup/cpu,cpuacct$cg/cpuacct.usage ]; then cat /sys/fs/cgroup/cpu,cpuacct$cg/cpuacct.usage;
  else awk '/usage_usec/ {print $2*1000}' /sys/fs/cgroup$(awk -F: '$1=="0" {print $3}' /proc/self/cgroup)/cpu.stat; fi; }
( while true; do echo "$(date +%s%3N) $(usage)"; sleep 2; done ) > $O/cgroup.txt &
SAMPLER=$!
PROCSF=/sys/fs/cgroup/cpu,cpuacct$cg/cgroup.procs
[ -r $PROCSF ] || PROCSF=/sys/fs/cgroup$(awk -F: '$1=="0" {print $3}' /proc/self/cgroup)/cgroup.procs
python3 -u $H/proc_sampler.py $PROCSF $O/procs.jsonl 2 &
PSAMP=$!
bash $H/native_nice.sh $FC_NATIVE_NICE $O/nice.log &
NICER=$!
$PY -u $H/env_admission.py $RUN/inference.json $TMPDIR/admit.sock $O/admit.jsonl > $O/admit.log 2>&1 &
ADM=$!
AGGP=()
for a in $(seq 0 $((AGGS - 1))); do
  AGG_ID=fc-n$NODEIDX-a$a $PY -u $H/env_aggregator.py $RUN/service-$(svc_of $a).json $TMPDIR/agg-$a.sock $ENC $O/aggregator-$a.json $FC_AGGREGATOR_WINDOW_MS > $O/aggregator-$a.log 2>&1 &
  AGGP+=($!)
done
ready() { for a in $(seq 0 $((AGGS - 1))); do grep -q '"ready"' $O/aggregator-$a.log 2>/dev/null || return 1; done; grep -q '"ready"' $O/admit.log 2>/dev/null; }
for i in $(seq 1 120); do ready && break; sleep 1; done
ready || { echo "aggregator/admission not ready"; cat $O/aggregator-*.log $O/admit.log; kill "${AGGP[@]}" $ADM; exit 3; }
echo "aggregators: $(for a in $(seq 0 $((AGGS - 1))); do echo -n "a$a->service-$(svc_of $a) "; done)"
echo "joined=$(date -Is) $(date +%s)"
GC=$([ "$FC_DRIVER_SINGLE_THREADED_GC" = 1 ] && echo --single-threaded-gc on || echo --single-threaded-gc off)
# #530 S-1: one ascension level per driver from ascension_mix (largest remainder over this
# node's drivers); #529: R7 audit games chosen by the admission sidecar when the rate > 0.
ASC=($($PY -c "import json, sys; sys.path.insert(0, sys.argv[3]); import run_profile; print(*run_profile.ascension_plan(json.loads(sys.argv[1]), int(sys.argv[2])))" "$FC_ASCENSION_MIX" $P $H))
[ ${#ASC[@]} -eq $P ] || { echo "ascension plan failed: ${ASC[*]}"; kill "${AGGP[@]}" $ADM; exit 3; }
# I4: one exploration arm per driver, interleaved over the run's driver numbers (node x P + p).
ARM=($($PY -c "import json, sys; sys.path.insert(0, sys.argv[4]); import run_profile; print(*run_profile.exploration_plan(json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])))" "$FC_EXPLORATION_LADDER" $(( NODEIDX * P )) $P $H))
[ ${#ARM[@]} -eq $P ] || { echo "exploration plan failed: ${ARM[*]}"; kill "${AGGP[@]}" $ADM; exit 3; }
R7=$(awk "BEGIN { print ($FC_R7_GAMES_PER_HOUR > 0) ? \"on\" : \"off\" }")
echo "ascension per driver: ${ASC[*]} arm per driver: ${ARM[*]} replay_k=$FC_REPLAY_K r7=$R7"
# Save starts (tickets.mjs): one pool per job on this node's own disk (/tmp: local xfs, 106 and
# 181 GB on two fc430 smp nodes 11-15; TMPDIR is shared scratch), shared by this node's
# drivers, capped by save_starts.pool_gb, deleted when the job ends. Recipe A's greedy cell
# (tickets.mjs) shares its floor stats and saves through $RUN/greedy-cell (the shared run dir);
# each node imports the exports it owns (save sha256 mod FC_ENV_NODES = NODEIDX).
SAVEPOOL=/tmp/fc-saves-$SLURM_JOB_ID
trap 'rm -rf $SAVEPOOL' EXIT
# #603: disjoint seed streams. Driver d = NODEIDX x P + p - 1 of the run's FC_ENV_NODES x P
# takes seed lines FC_SEED_START + d, + stride, ... (FC_SEED_START > 0: a resumed generation
# starts past an earlier one's lines); a wrap past the file's end is allowed and counted.
SEED_STRIDE=$(( FC_ENV_NODES * P ))
# eval_only: the run's frozen eval list (launch.py), one game per seed, no wrap; then stop.
SEEDS=$FC_SITE_SEEDS_FILE EVAL=off; [ "$FC_EVAL_ONLY" = 1 ] && SEEDS=$FC_EVAL_SEEDS_FILE EVAL=on
pids=()
for p in $(seq 1 $P); do
  node $H/env_driver.mjs --pkg $FC_SITE_ENV_PKG --memo "$FC_ENV_MEMO" --out $O/p$p --tag n$NODEIDX-p$p --slots $K --single-choice omit --compact on \
    --warm-s $FC_DRIVER_WARM_SECONDS --steady-s $FC_DRIVER_STEADY_SECONDS --status-s $FC_DRIVER_STATUS_SECONDS --link $TMPDIR/agg-$(( (p - 1) % AGGS )).sock --admit $TMPDIR/admit.sock \
    --seeds $SEEDS --eval-only $EVAL --eval-retries $FC_EVAL_NOT_STARTED_RETRIES --seed-offset $(( FC_SEED_START + NODEIDX * P + p - 1 )) --seed-stride $SEED_STRIDE \
    --input-spec $FC_SITE_INPUT_SPEC_FILE --initial-progress $FC_SITE_INITIAL_PROGRESS_FILE --candidate $FC_SITE_ENV_CANDIDATE \
    --cold-start $FC_DRIVER_COLD_START --elu-preload $H/elu_preload.mjs \
    --inference-timeout-ms $FC_DRIVER_INFERENCE_TIMEOUT_MS --reopen-backoff-start-ms $FC_DRIVER_REOPEN_BACKOFF_START_MS \
    --reopen-backoff-cap-ms $FC_DRIVER_REOPEN_BACKOFF_CAP_MS --reopen-backoff-jitter $FC_DRIVER_REOPEN_BACKOFF_JITTER \
    --reduce-light-interval $FC_DRIVER_REDUCE_LIGHT_INTERVAL $GC --ascension ${ASC[$((p - 1))]} --r7 $R7 \
    --exploration-ladder "$FC_EXPLORATION_LADDER" --arm ${ARM[$((p - 1))]} --replay-k $FC_REPLAY_K \
    --temperature-min $FC_SAMPLING_TEMPERATURE_MIN --save-starts "$FC_SAVE_STARTS" --save-pool $SAVEPOOL \
    --greedy-dir $RUN/greedy-cell --node-index $NODEIDX --node-count $FC_ENV_NODES \
    > $O/p$p.driver.log 2>&1 &
  pids+=($!)
done
drain() { cat $RUN/STOP > $O/stop-at-drain.txt 2>/dev/null; echo "drain $1 $(date -Is) stop=$(cat $O/stop-at-drain.txt 2>/dev/null)"; kill -USR1 "${pids[@]}" 2>/dev/null; }
trap "drain slurm_signal" USR1
# --- drain watch: ---
# Leave on DRAIN/STOP, or when the GPU job has been gone from the queue for
# FC_ENV_GPU_GONE_GRACE_SECONDS (a hard GPU death writes no STOP, and drivers live until
# DRAIN: without this a node held its cores until --time while no supervise was running).
# gpu_job_state every 30 s; a failed squeue is unknown, never gone, and restarts the count.
drain_watch() {
  local i=0 gone=0 need=$(( (FC_ENV_GPU_GONE_GRACE_SECONDS + 29) / 30 )) V D
  [ $need -ge 1 ] || need=1
  while :; do
    if [ -e $RUN/DRAIN ] || [ -e $RUN/STOP ]; then cat $RUN/STOP > $O/stop-at-drain.txt 2>/dev/null; echo "drain file $(date -Is) stop=$(cat $O/stop-at-drain.txt 2>/dev/null)"; kill -USR1 "${pids[@]}" 2>/dev/null; return 0; fi
    i=$(( i + 1 ))
    if [ $(( i % 15 )) = 0 ]; then
      read -r V D <<< "$(gpu_job_state "$(cat $RUN/gpu-job.txt 2>/dev/null)")"
      if [ "$V" = gone ]; then gone=$(( gone + 1 )); else gone=0; fi
      if [ $gone -ge $need ]; then
        echo "GPU job gone from the queue for $gone checks (>= $FC_ENV_GPU_GONE_GRACE_SECONDS s) without DRAIN/STOP: leaving $(date -Is) $D" | tee $O/gpu-gone.txt
        kill -USR1 "${pids[@]}" 2>/dev/null; return 0
      fi
    fi
    sleep 2
  done
}
# --- end drain watch ---
( drain_watch ) &
WATCH=$!
FAIL=0
for pid in "${pids[@]}"; do
  wait $pid; rc=$?
  while [ $rc -gt 128 ] && kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done
  echo "pid=$pid exit=$rc"; [ $rc -eq 0 ] || FAIL=1
done
kill $WATCH 2>/dev/null
kill "${AGGP[@]}"; wait "${AGGP[@]}"
kill $ADM $SAMPLER $PSAMP $NICER 2>/dev/null
# Drivers that died because the GPU side failed are not an env error: exit 4.
STOPTXT=$(cat $O/stop-at-drain.txt 2>/dev/null || cat $RUN/STOP 2>/dev/null)
if [ $FAIL -ne 0 ] && [[ "$STOPTXT" == "service failure"* ]]; then
  echo "end=$(date -Is) fail=$FAIL ended by GPU-side failure: $STOPTXT"; exit 4
fi
if [ -e $O/gpu-gone.txt ]; then
  echo "end=$(date -Is) fail=$FAIL LEFT BECAUSE THE GPU JOB IS GONE without DRAIN/STOP: $(cat $O/gpu-gone.txt)"; exit 6
fi
echo "end=$(date -Is) fail=$FAIL"
exit $FAIL
