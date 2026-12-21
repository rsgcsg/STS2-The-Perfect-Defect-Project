"""Exercise the deployed shell decision and TERM path without a scheduler."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "tools" / "friday" / "fastchain"
SHELL = (HARNESS / "gpu.sh").read_text()
CHECK = SHELL[SHELL.index("  rl6_watch_check()"):SHELL.index("  WG_INT=")]
STOP = next(line for line in SHELL.splitlines() if line.startswith("stop_once()"))
ALIVE = next(line for line in SHELL.splitlines() if "rl6_alive() {" in line)
TERM = SHELL[SHELL.index("  rl6_on_term()"):SHELL.index("  trap rl6_on_term TERM")]
DRIVER = "\n".join([STOP, ALIVE, TERM, CHECK, """
trap rl6_on_term TERM
trap 'kill "$LP" 2>/dev/null || true' EXIT
( trap 'echo saved > "$RUN/saved"; exit 0' TERM
  touch "$RUN/ready"
  while true; do sleep 0.05; done ) & LP=$!
while [ ! -e "$RUN/ready" ]; do sleep 0.02; done
( for mode in "$@"; do
    export MODE=$mode
    rl6_watch_check --enforce-stop || break
  done ) & child=$!
wait "$child"
"""])
FIXTURE = """
import json, os, sys, time
mode = os.environ['MODE']
if mode == 'hang':
    time.sleep(10)
if mode == 'broken':
    sys.exit(4)
print(json.dumps({'verdict': mode}))
sys.exit({'STOP':2, 'DATA_MISSING':3}.get(mode, 0))
"""


def run_guard(tmp_path, *modes, real=False):
    if not real:
        (tmp_path / "roles.py").write_text(FIXTURE)
    return subprocess.run(
        ["bash", "-uc", DRIVER, "test", *modes], timeout=15, check=False,
        env=dict(os.environ, PY=sys.executable, RUN=str(tmp_path),
                 H=str(HARNESS if real else tmp_path), FC_RL6_TERM_GRACE_S="3",
                 FC_RL6_WATCH_GUARD_TIMEOUT_S="5" if real else "0.5"),
    ).returncode


@pytest.mark.parametrize("modes", [
    ["missing"] * 3, ["broken", "hang", "bogus"], ["STOP"],
])
def test_guard_bounded_term(tmp_path, modes):
    assert run_guard(tmp_path, *modes, real=modes[0] == "missing") == 143
    assert "rl6_watch_guard" in (tmp_path / "STOP").read_text()
    assert (tmp_path / "saved").is_file()


def test_first_reason_and_recovery(tmp_path):
    assert run_guard(tmp_path, "broken", "broken", "OK", "broken", "WARN") == 0
    assert not (tmp_path / "STOP").exists()
    (tmp_path / "STOP").write_text("earlier")
    assert run_guard(tmp_path, "STOP") == 143
    assert (tmp_path / "STOP").read_text() == "earlier"

def test_real_guard_stop(tmp_path):
    (tmp_path / "rl6-steps-rank0.jsonl").write_text("".join(
        json.dumps({"step": i, "entropy_k2": 0.01, "stepped": True}) + "\n"
        for i in range(950)))
    (tmp_path / "rl6-episodes.jsonl").write_text("".join(
        json.dumps({"t": 1000 + i, "arm": "greedy", "termination_reason": "death"}) + "\n"
        for i in range(100)))
    assert run_guard(tmp_path, "guard", real=True) == 143
    assert "rl6_watch_guard" in (tmp_path / "STOP").read_text()
    assert (tmp_path / "saved").exists()


def test_dead_inference_forces_bounded_shutdown(tmp_path):
    text = SHELL.split("( while rl6_alive $LP; do", 1)[1].split("NOW=$(date", 1)[0]
    driver = DRIVER.split("( for mode", 1)[0].replace(
        """trap 'echo saved > "$RUN/saved"; exit 0' TERM""", "trap '' TERM")
    driver += 'IPIDS=(99999999)\n( while rl6_alive $LP; do' + text + 'done ) &\nwait "$LP"'
    result = subprocess.run(
        ["bash", "-uc", driver], timeout=10, check=False, capture_output=True,
        env=dict(os.environ, RUN=str(tmp_path), FC_RL6_TERM_GRACE_S="1"))
    assert result.returncode == 143
    assert b"killing" in result.stdout
    assert "inference died" in (tmp_path / "STOP").read_text()


@pytest.mark.parametrize("admit", [True, False])
def test_native_guard_starts_at_admission(tmp_path, admit):
    loop = SHELL[SHELL.index("  WG_INT="):SHELL.index(" ) & IWATCH=")]
    driver = DRIVER.split("( for mode", 1)[0]
    driver += """
R20=1; LIMIT=600; IPIDS=($LP)
FC_RL6_READY_FILE="$RUN/admission"
now=0
date() { echo "$now"; }
sleep() {
    now=$((now+60))
    if [ "$MODE" = admit ] && [ "$now" = 420 ]; then touch "$FC_RL6_READY_FILE"; fi
    if [ "$now" -gt 660 ]; then kill -TERM "$$"; exit 9; fi
}
rl6_watch_check() { echo "$now" > "$RUN/checked"; return 1; }
""" + loop + ' ) & child=$!\nwait "$child"\n'
    result = subprocess.run(
        ["bash", "-uc", driver], timeout=10, check=False, capture_output=True,
        env=dict(os.environ, RUN=str(tmp_path), MODE="admit" if admit else "timeout",
                 FC_RL6_TERM_GRACE_S="2", FC_RL6_WATCH_GUARD_INTERVAL_S="60",
                 FC_RL6_WATCH_GUARD_GRACE_S="180"))
    if admit:
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "checked").read_text().strip() == "600"
    else:
        assert result.returncode == 143, result.stderr
        assert not (tmp_path / "checked").exists()
        assert "admission timeout" in (tmp_path / "STOP").read_text()
