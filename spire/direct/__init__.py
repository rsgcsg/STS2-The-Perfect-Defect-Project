"""One private local DHR1 connection, seeded Defect A0 episodes.

Read frame, submit a zero-based index once, persist the native ack, then
advance. A received ack and a settled episode are separate facts. On any
I/O fault leave the context and retain the log. Never replay an attempt.
"""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import tempfile
import time
from typing import Iterator

from spire.p1 import Vocabulary
from spire.p1.wire import unpack_wire_row

from .sampling import Sampling

from spire.games.target import BASELINE as _BASELINE, GAME, PROGRESS, DIRECT
_HEADER = struct.Struct("<4sHHIQQI")
_REPLY = struct.Struct("<4sHBBHHQI")
_COMMIT = struct.Struct("<QBBHBBHffQQII")
_STATUS = {1: "Delivered", 2: "NotStarted", 3: "Unknown", 4: "EnvCrash"}


class HostError(RuntimeError):
    """Stop this episode. Inspect status, ack and the retained worker log."""


def _expect(message: dict, **fields) -> None:
    for k, v in fields.items():
        if type(message.get(k)) is not type(v) or message[k] != v:
            raise HostError(f"unexpected {message.get('type')}.{k}")


class _WorkerLog:
    """Read only newly flushed lines at DHR1 request boundaries."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.start = {}
        self.episodes = {}

    def read(self):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.startswith(b"{"):
                    continue
                record = json.loads(line)
                name = record.get("type")
                if name in ("direct_ready", "direct_baseline_verified"):
                    events = self.start
                elif name in ("direct_episode", "direct_exit"):
                    events = self.episodes
                else:
                    continue
                if name in events:
                    raise HostError(f"duplicate {name}")
                events[name] = record
            self.offset = stream.tell()

    def take(self, name, number):
        self.read()
        event = self.episodes.pop(name, {})
        _expect(event, episode=number, episode_id=number)
        return event


def _read(conn: socket.socket, n: int) -> bytes:
    data = bytearray()
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            raise HostError("host disconnected")
        data.extend(chunk)
    return bytes(data)


def episode_origin(episode, number, seed, sampling):
    """Validate the actual start, regardless of the transport used to send actions."""
    markers = 0
    if episode.get("save_start") is True:
        if number == 1 or not sampling or not sampling.save_share:
            raise HostError("unexpected save start")
        _expect(episode, seed=None, save_from_greedy=False)
        act, floor = episode.get("save_act"), episode.get("loaded_floor")
        if (type(act) is not int or act not in (1, 2, 3) or type(floor) is not int
                or floor < 0 or type(episode.get("problem")) is not bool
                or not re.fullmatch("[0-9a-f]{16}", episode.get("save_id") or "")):
            raise HostError("invalid save start")
        markers = 6 if episode["problem"] else 4
        origin = "problem" if episode["problem"] else "general"
    else:
        _expect(episode, seed=seed if number == 1 else seed + str(number - 1),
                save_start=False, problem=False)
        if sampling:
            _expect(episode, save_id=None, save_act=None, save_from_greedy=None, loaded_floor=0)
        origin = "fresh"
    return markers, origin


class Game:
    result: dict | None = None
    ack: dict | None = None
    step = 0
    status = "starting"

    def __init__(self, conn, process, log, vocabulary, runtime, seed, limit, clock,
                 sampling=None, number=1, offset=0):
        self._number = number
        self._last = sampling is None or number == sampling.episodes
        self._arm = "greedy" if sampling is None else "control"
        self._wire = 4 if sampling is None else 8
        self._offset = offset
        self._conn, self._process = conn, process
        self._log = log if isinstance(log, _WorkerLog) else _WorkerLog(log)
        self._vocab, self._limit, self._clock = vocabulary, limit, clock
        self.episode = self._log.take("direct_episode", number)
        self.start = self._log.start.get("direct_ready", {})
        self.baseline = self._log.start.get("direct_baseline_verified", {})
        _expect(self.start, character="Defect", ascension=0, arm=self._arm,
                save_pool=bool(sampling and sampling.save_share), shadow=False, step_budget=clock, max_steps=limit,
                vocab_digest=vocabulary.digest,
                vocab_version=vocabulary.version_token)
        if not isinstance(self.start.get("runtime"), dict):
            raise HostError("missing host runtime")
        _expect(self.start["runtime"], **runtime)
        _expect(self.baseline, baseline=_BASELINE, strict_verified=True, progress_sha256=PROGRESS)
        if sampling and not sampling.matches(self.start):
            raise HostError("sampling settings not confirmed by host")
        if number == 1:
            _expect(self.episode, snapshot=self.start.get("snapshot"),
                    control_token=self.start.get("control_token"))
        self.snapshot = self.episode.get("snapshot")
        self._token = self.episode.get("control_token")
        if type(self.snapshot) is not int or type(self._token) is not int:
            raise HostError("invalid initial snapshot or control token")
        self._markers, self.origin = episode_origin(self.episode, number, seed, sampling)
        self._observe()

    def _request(self, flags):
        magic, version, arm, n, snapshot, token, reserved = _HEADER.unpack(
            _read(self._conn, _HEADER.size))
        if (magic, version, arm, token, reserved) != (b"DHR1", 1, self._wire | flags, self._token, 0):
            raise HostError("invalid DHR1 header or control token")
        if not snapshot or not 0 < n <= 1 << 20 or (flags == 1 and n != _COMMIT.size):
            raise HostError("invalid snapshot or payload size")
        return snapshot, _read(self._conn, n)

    def _observe(self):
        snapshot, frame = self._request(0)
        if snapshot != self.snapshot:
            raise HostError("unexpected decision snapshot")
        row = unpack_wire_row(frame, vocabulary=self._vocab)
        if not row.actions.count:
            raise HostError("invalid decision row")
        self._choices = row.actions.count
        self.frame = frame
        self.status = "ready"

    def _reply(self, index, receipt):
        self._conn.sendall(_REPLY.pack(b"DHR1", 1, 1, 0, index, 0, receipt, 0))

    def submit(self, index: int) -> dict:
        if self.status != "ready" or self._conn.fileno() < 0:
            raise HostError("no outstanding decision")
        if type(index) is not int or not 0 <= index < self._choices:
            raise ValueError("index outside current catalog")
        self.ack = None
        self.status = "unknown"
        receipt = self._offset + self.step + 1
        try:
            self._reply(index, receipt)
            successor, payload = self._request(1)
        except OSError as e:
            raise HostError("submission outcome unknown") from e
        (rid, code, terminal, outcome, level, combat, pad, reward, hp,
         episode, step, flags, reserved) = _COMMIT.unpack(payload)
        if (rid, episode, step, level, pad, reserved) != (receipt, self._number, self.step, 0, 0, 0):
            raise HostError("unmatched commit")
        if (code not in _STATUS or terminal > 1 or combat > 1 or outcome > 50
                or not math.isfinite(hp) or not math.isfinite(reward)):
            raise HostError("malformed commit")
        if code == 1:
            at_limit = self.step + 1 == self._limit
            expected = 0 if terminal else 1
            if at_limit and not terminal and not self._clock:
                expected = 8
            if (flags & ~6) == 16 and terminal and at_limit and self._clock and outcome != 49 and hp == 0:
                expected = 16
            if (flags != (expected | self._markers) or successor == self.snapshot or
                    (expected == 1 and (at_limit or outcome or reward))):
                raise HostError("inconsistent commit successor")
        self.ack = dict(receipt_id=rid, status=_STATUS[code], terminal=bool(terminal),
                        outcome_class=outcome, ascension=level, combat=bool(combat),
                        reward=reward, hp_target=hp, episode_id=episode,
                        step_index=step, next_flags=flags, successor=successor)
        self.status = _STATUS[code]
        if code != 1:
            raise HostError(f"action not confirmed: {self.status}")
        return self.ack.copy()

    def advance(self) -> bytes | None:
        if self.status != "Delivered" or self._conn.fileno() < 0:
            raise HostError("no new delivered commit")
        self.status = "advancing"
        ack = self.ack
        self.snapshot = ack["successor"]
        self.step += 1
        self.frame = None
        try:
            self._reply(0, ack["receipt_id"])
            if ack["next_flags"] & 1:
                self._observe()
            else:
                self._finish(ack)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise HostError("host failed after commit") from e
        return self.frame

    def _finish(self, ack):
        if self._last and self._process.wait(timeout=60):
            raise HostError("host exited unsuccessfully")
        if not self._last:
            # The host flushes direct_exit and direct_episode before its next
            # request. Peek without consuming any byte of that next decision.
            self._conn.recv(1, socket.MSG_PEEK)
        end = self._log.take("direct_exit", self._number)
        if self._last and self._log.episodes:
            raise HostError("unexpected extra episode")
        reason = {0: "terminal", 16: "budget_loss", 8: "max_steps"}[ack["next_flags"] & ~6]
        _expect(end, arm=self._arm, steps=self.step,
                status=reason, problem=bool(self._markers & 2), save_start=bool(self._markers))
        if ack["terminal"]:
            _expect(end, terminal=True, snapshot=self.snapshot, ascension=0,
                    outcome_class=ack["outcome_class"], victory=ack["outcome_class"] == 49)
            for key in ("reward", "hp_target"):
                if not math.isclose(end[key], ack[key], rel_tol=1e-6):
                    raise HostError(f"terminal {key} mismatch")
        self.result = end
        self.status = reason


def validate_limits(seed: str, budget: int, limit: int = 4096) -> int:
    """Validate one request before launch and return the actual host limit."""
    if (not isinstance(seed, str) or not seed.strip() or seed != seed.strip()
            or any(c in seed for c in ",;\n\r\0")):
        raise ValueError("expected one seed")
    if type(budget) is not int or not 0 <= budget <= 1_000_000:
        raise ValueError("invalid budget")
    limit = budget or limit
    if type(limit) is not int or not 1 <= limit <= 1_000_000:
        raise ValueError("invalid limit")
    return limit


def worker_env(address, vocab, seed, budget, limit, sampling):
    """Both transports launch the same DirectHost with explicit research inputs."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STS2_", "FC_"))}
    env.update(STS2_HEADLESS_DIRECT="1", STS2_HEADLESS_FAST_CHAIN="1",
               STS2_HEADLESS_SHADOW="0", STS2_HEADLESS_QUIET="1",
               DOTNET_PROCESSOR_COUNT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1")
    options = dict(SOCKET=address, BASELINE=_BASELINE, VOCAB=str(vocab),
                   CHARACTER="Defect", ASCENSION="0", NO_CONTROL="1",
                   MAX_STEPS_PER_EPISODE=str(limit), GREEDY_MAX_STEPS=str(limit),
                   STEP_BUDGET="1" if budget else "0")
    if sampling is None:
        options.update(ARM="greedy", SEED_LIST=seed)
    else:
        options.update(sampling.options(seed))
    env.update({"STS2_HEADLESS_DIRECT_" + k: v for k, v in options.items()})
    return env


@contextmanager
def _worker(dll: Path, vocab: Path, seed: str, budget: int, log: Path,
            limit: int, sampling: Sampling | None):
    """Positive budget replaces the unscored safety limit. Log must be new."""
    limit = validate_limits(seed, budget, limit)
    dll = dll.resolve(strict=True)
    vocab = vocab.resolve(strict=True)
    if len(dll.parents) < 6:
        raise ValueError("expected a retained DirectHost tree")
    game_dll = dll.parents[5] / "lib" / "sts2.dll"
    vocabulary = Vocabulary.loads(vocab.read_bytes())
    runtime = dict(direct_input=DIRECT, sts2_mvid=GAME["sts2_mvid"])
    for key, file in (("sts2_dll", game_dll), ("headless_dll", dll), ("vocab", vocab)):
        with file.open("rb") as stream:
            runtime[key + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    _expect(runtime, sts2_dll_sha256=GAME["game_sha256"])
    with (tempfile.TemporaryDirectory(dir="/tmp") as tmp,
          socket.socket(socket.AF_UNIX) as listener, log.open("xb") as output):
        address = tmp + "/dhr1"
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(0.25)
        env = worker_env(address, vocab, seed, budget, limit, sampling)
        process = subprocess.Popen(["dotnet", str(dll)], cwd=tmp, env=env,
                                   stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    conn, _ = listener.accept()
                    break
                except TimeoutError:
                    continue
            else:
                raise HostError("host did not connect, check worker log")
            with conn:
                conn.settimeout(60)
                yield conn, process, _WorkerLog(log), vocabulary, runtime, seed, limit, bool(budget)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


@contextmanager
def launch(dll: Path, vocab: Path, *, seed: str, budget: int,
           log: Path, limit: int = 4096) -> Iterator[Game]:
    """One fresh greedy evaluation. Positive budget replaces the safety limit."""
    with _worker(dll, vocab, seed, budget, log, limit, None) as args:
        yield Game(*args)


def _games(args, sampling):
    offset = 0
    for number in range(1, sampling.episodes + 1):
        game = Game(*args, sampling, number, offset)
        yield game
        if game.result is None:
            raise HostError("cannot skip an unfinished game")
        offset += game.step


@contextmanager
def sample(dll: Path, vocab: Path, *, seed: str, budget: int, log: Path,
           sampling: Sampling, limit: int = 4096) -> Iterator[Iterator[Game]]:
    """One control worker. Consume each episode before requesting the next."""
    if not isinstance(sampling, Sampling):
        raise TypeError("expected Sampling options")
    with _worker(dll, vocab, seed, budget, log, limit, sampling) as args:
        yield _games(args, sampling)
