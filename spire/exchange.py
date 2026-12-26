"""Synchronous handoff at DirectHost decisions. For development only.

Use one caller. The game waits between calls. Exit the context to stop
permanently. A failed submission or observation poisons the session.
"""
import base64
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from .direct import launch, validate_limits
from .games.target import research_host as restore_host
from .library import Library
from .p1 import Vocabulary
from .p1.wire import unpack_wire_row
from .play import _write
from .records.evidence import _digest, _expect, _load, _number, _settled
from .records.session import _events
from .selection import LocalPlayer, Player, Selection, local_player, recorded_player, restore_player


_SCHEMA = "spire/exchange-1"


def _actions(row, vocabulary):
    actions = []
    offset = 0
    for i, size in enumerate(row.actions.operand_count):
        end = offset + int(size)
        operands = [dict(role=int(row.operands.role[j]), entity=int(row.operands.entity_idx[j]))
                    for j in range(offset, end)]
        kind = (vocabulary.identifier("action", int(row.actions.kind_id[i]))
                if row.actions.kind_known[i] else row.texts.text(int(row.actions.kind_ref[i])))
        actions.append(dict(index=i, kind=kind,
                            label=row.texts.text(int(row.actions.label_ref[i])), operands=operands))
        offset = end
    return actions


def _summary(start, steps, external, overrides, end):
    status = end["status"] if end else "stopped"
    settled = status in ("terminal", "budget_loss")
    result = dict(schema=_SCHEMA, purpose="development", ok=settled, status=status,
                  steps=steps, external_steps=external, overrides=overrides,
                  seed=start["seed"], player=start["player"], host=start["host"],
                  host_pin=start["host_pin"], budget=start["budget"], limit=start["limit"])
    if settled:
        _settled(dict(end, termination_reason=status, status="finished",
                      won=end["victory"], hp=end["hp_target"]),
                 dict(ascension=0, max_steps_per_episode=start["limit"]), start["budget"])
        result.update(won=end["victory"], reward=end["reward"], floor=end["floor"],
                      outcome_class=end["outcome_class"])
    return result


class Exchange:
    """One paused decision at a time. Tokens are local to a single live view."""

    def __init__(self, game, policy, vocabulary, journal, start):
        self._game, self._policy, self._vocabulary = game, policy, vocabulary
        self._journal, self._start = journal, start
        self._external = self._overrides = 0
        self.receipt = None
        self._token = None
        self._observe()

    def _observe(self):
        game = self._game
        if game.frame is not None:
            self._choice = self._policy.choose(game.frame, step=game.step, budget=self._start["budget"])
            _write(self._journal, event="decision", step=game.step, snapshot=game.snapshot,
                   public_input=base64.b64encode(game.frame).decode("ascii"),
                   suggestion=self._choice.index)
            self._token = token_hex(16)

    @property
    def frame(self) -> bytes | None:
        return self._game.frame if self._token else None

    def view(self) -> dict:
        game = self._game
        result = dict(step=game.step, snapshot=str(game.snapshot))
        if not self._token:
            if game.result is None:
                raise RuntimeError("inactive exchange")
            return dict(result, status=game.status)
        actions = _actions(unpack_wire_row(game.frame, vocabulary=self._vocabulary), self._vocabulary)
        return dict(result, status="paused", token=self._token, count=len(actions),
                    suggestion=self._choice.index, scores=list(self._choice.scores), actions=actions)

    def choose(self, token: str, index: int) -> dict:
        """The engineering proxy takes this one decision, even if following advice."""
        if type(index) is not int or not 0 <= index < len(self._choice.scores):
            raise ValueError("index outside current catalog")
        self._submit(token, index, "engineering_proxy")
        return self.view()

    def run(self, token: str, steps: int | None = 1) -> dict:
        """Give the player up to steps actions. None runs to the host's end."""
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("expected a positive step count or None")
        while True:
            self._submit(token, self._choice.index, "player")
            if not self._token or steps == 1:
                return self.view()
            if steps is not None:
                steps -= 1
            token = self._token

    def _submit(self, token, index, controller):
        if type(token) is not str or token != self._token:
            raise ValueError("stale or inactive decision")
        self._token = None
        game = self._game
        _write(self._journal, event="attempt", controller=controller, index=index,
               step=game.step, snapshot=game.snapshot)
        try:
            ack = game.submit(index)
        except Exception:
            _write(self._journal, event="unconfirmed", state=game.status, ack=game.ack)
            raise
        _write(self._journal, event="commit", ack=ack)
        game.advance()
        self._external += controller == "engineering_proxy"
        self._overrides += index != self._choice.index
        self._observe()


@contextmanager
def exchange(library: Library, destination: Path, *, player: Selection, host: str,
             seed: str, budget: int = 0, limit: int = 4096, host_pin: str | None = None,
             checkpoint_pin: str | None = None):
    """Open a new run. Normal exit while paused records an unscored stop."""
    limit = validate_limits(seed, budget, limit)
    if destination.resolve().is_relative_to(library.root):
        raise ValueError("run outside the retained library")
    destination.mkdir(mode=0o700, parents=True)
    with TemporaryDirectory() as work:
        root = Path(work)
        if isinstance(player, Player):
            if checkpoint_pin is not None:
                raise ValueError("checkpoint_pin requires a local player")
            policy, identity = restore_player(library, root / "player", player)
        else:
            policy, identity = local_player(player, root / "player", checkpoint_pin=checkpoint_pin)
        vocab = root / "player/vocab.json"
        vocabulary = Vocabulary.loads(vocab.read_bytes())
        selected = restore_host(library, host, root / "host", expected_sha256=host_pin,
                                vocab_digest=vocabulary.digest)
        path = destination / "events.jsonl"
        with launch(selected.dll, vocab, seed=seed, budget=budget, limit=limit,
                    log=destination / "worker.log") as game, path.open("x") as journal:
            runtime = game.start["runtime"]
            if runtime["sts2_mvid"] != selected.identity["sts2_mvid"]:
                raise ValueError("loaded assembly differs from retained host")
            start = dict(event="start", schema=_SCHEMA, purpose="development", player=identity,
                         host=host, host_pin=selected.identity["sha256"], runtime=runtime,
                         seed=seed, budget=budget, limit=limit, snapshot=game.snapshot,
                         progress_sha256=game.baseline["progress_sha256"])
            _write(journal, **start)
            session = Exchange(game, policy, vocabulary, journal, start)
            try:
                yield session
                if not session._token and game.result is None:
                    raise RuntimeError("incomplete submission, inspect journal before proceeding")
            finally:
                session._token = None
            _write(journal, event="exit", result=game.result)
            receipt = _summary(start, game.step, session._external, session._overrides, game.result)
        with path.open("rb") as stream:
            receipt["events_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (destination / "receipt.json").open("x") as stream:
            _write(stream, **receipt)
        session.receipt = receipt


def _review(events, start, policy, *, cases=None, selected=None, sealed=True):
    # Partial journals are diagnostic only. Count deliveries, never attempts.
    def incomplete():
        if sealed or next(events, None) is not None:
            raise ValueError("unexpected incomplete exchange")
        return dict(_summary(start, step, len(external), overrides, None),
                    status="incomplete", external_choices=external)

    snapshot = _number(start, "snapshot", 1)
    budget, limit = start["budget"], start["limit"]
    _expect(start, limit=validate_limits(start["seed"], budget, limit))
    step = 0
    external = []
    overrides = 0
    case = None
    while True:
        decision = next(events, None)
        if decision is None:
            return incomplete()
        _expect(decision, event="decision", step=step, snapshot=snapshot)
        frame = base64.b64decode(decision["public_input"], validate=True)
        choice = policy.choose(frame, step=step, budget=budget)
        _expect(decision, suggestion=choice.index)
        if case is not None:
            case["successor_observed"] = True
            case["next_input_sha256"] = hashlib.sha256(frame).hexdigest()
        case = None
        if cases is not None and selected in (None, step):
            row = unpack_wire_row(frame, vocabulary=policy.vocab)
            case = dict(step=step, snapshot=str(snapshot), input_sha256=hashlib.sha256(frame).hexdigest(),
                        actions=_actions(row, policy.vocab), scores=list(choice.scores),
                        suggestion=choice.index, attempt=None, actor=None, index=None,
                        delivery="no_attempt", successor=None, successor_observed=False)
            cases.append(case)
        attempt = next(events, None)
        if attempt is None:
            return incomplete()
        if attempt.get("event") == "exit":
            _expect(attempt, result=None)
            end = None
            break
        _expect(attempt, event="attempt", step=step, snapshot=snapshot)
        index = _number(attempt, "index")
        if index >= len(choice.scores):
            raise ValueError("index outside recorded catalog")
        controller = attempt["controller"]
        if controller != "engineering_proxy":
            _expect(attempt, controller="player", index=choice.index)
        if case is not None:
            case.update(attempt=dict(controller=controller, index=index), delivery="unknown")
        commit = next(events, None)
        if commit is None:
            return incomplete()
        if commit["event"] == "unconfirmed":
            state = commit["state"]
            if commit["ack"] is None:
                _expect(commit, state="unknown")
            else:
                if state not in ("Unknown", "NotStarted", "EnvCrash"):
                    raise ValueError("unexpected failed delivery state")
                _expect(commit["ack"], status=state, episode_id=1, receipt_id=step + 1,
                        step_index=step, ascension=0)
            if case is not None:
                case.update(delivery="not_started" if state == "NotStarted" else "unknown",
                            host_state=state)
            return incomplete()
        _expect(commit, event="commit")
        ack = commit["ack"]
        _expect(ack, status="Delivered", episode_id=1, ascension=0, receipt_id=step + 1,
                step_index=step)
        successor = _number(ack, "successor", 1)
        if successor == snapshot:
            raise ValueError("unchanged successor")
        if controller == "engineering_proxy":
            external.append(dict(step=step, suggestion=choice.index, index=index))
            overrides += index != choice.index
        if case is not None:
            case.update(actor=controller, index=index, delivery="delivered", successor=str(successor),
                        receipt_id=ack["receipt_id"], terminal=ack["terminal"])
        snapshot = successor
        step += 1
        if ack["terminal"] is not True:
            _expect(ack, terminal=False, reward=0., outcome_class=0)
            if step < limit:
                _expect(ack, next_flags=1)
                continue
            if budget:
                raise ValueError("missing budget settlement")
            _expect(ack, next_flags=8)
        else:
            _expect(ack, next_flags=16 if ack["next_flags"] == 16 else 0)
            if ack["next_flags"] == 16 and step != budget:
                raise ValueError("unexpected budget settlement")
        exit_event = next(events, None)
        if exit_event is None:
            return incomplete()
        _expect(exit_event, event="exit")
        end = exit_event["result"]
        _expect(end, type="direct_exit", steps=step, episode=1, episode_id=1,
                arm="greedy", save_start=False, problem=False)
        if not ack["terminal"]:
            _expect(end, status="max_steps", seed=start["seed"])
        else:
            _expect(end, terminal=True, snapshot=snapshot, outcome_class=_number(ack, "outcome_class"),
                    status="budget_loss" if ack["next_flags"] == 16 else "terminal")
            if case is not None:
                case["successor_observed"] = True
            for key in ("reward", "hp_target"):
                if (type(ack[key]) not in (int, float) or type(end[key]) not in (int, float)
                        or not math.isfinite(ack[key]) or not math.isclose(ack[key], end[key], rel_tol=1e-6)):
                    raise ValueError(f"terminal commit disagrees on {key}")
        if case is not None:
            case["exit_status"] = end["status"]
        break

    summary = _summary(start, step, len(external), overrides, end)
    if not sealed:
        return incomplete()
    item = next(events, None)
    if item is None or item["event"] != "receipt":
        raise ValueError("missing exchange receipt")
    receipt = item["result"]
    _expect(receipt, **summary)
    if next(events, None) is not None or receipt.keys() != summary.keys() | {"events_sha256"}:
        raise ValueError("unexpected exchange data")
    if cases is not None:
        summary["events_sha256"] = _digest(receipt, "events_sha256")
    return dict(summary, external_choices=external)


def review_exchange(library: Library, destination: Path, trained: Path | LocalPlayer | None = None) -> dict:
    """Check the journal and recompute recommendations. Never resume or submit."""
    return _read_exchange(library, _events(destination), trained)


def exchange_cases(library: Library, destination: Path, trained: Path | LocalPlayer | None = None,
                   *, step: int | None = None) -> dict:
    """Export the recorded catalog and recomputed logits for one zero-based step or all.

    Check the whole stream, even if only one step is requested. With no receipt
    inspect a well-formed prefix only. Never use the export for scoring or learning.
    """
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("expected a zero-based step")
    sealed = (destination / "receipt.json").exists()
    cases = []
    if sealed:
        result = _read_exchange(library, _events(destination), trained, cases=cases, selected=step)
    else:
        digest = hashlib.sha256()

        def prefix():
            with (destination / "events.jsonl").open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    yield _load(line)

        result = _read_exchange(library, prefix(), trained, cases=cases, selected=step, sealed=False)
        result["events_sha256"] = digest.hexdigest()
    if step is not None and not cases:
        raise ValueError("step outside recorded decisions")
    return dict(result, sealed=sealed, cases=cases,
                usage=dict(debug=True, human_demonstration=False, training=False, evaluation=False))


def _read_exchange(library, events, trained, **options):
    start = next(events, {})
    _expect(start, event="start", schema=_SCHEMA, purpose="development")
    _digest(start, "progress_sha256")
    runtime = start["runtime"]
    _expect(runtime, direct_input="p1v3-direct-2")
    host = library.read(start["host"], expected_sha256=_digest(start, "host_pin"))
    meta = host["set"]["metadata"]
    for field in ("sts2_mvid", "sts2_dll_sha256", "headless_dll_sha256"):
        _expect(runtime, **{field: meta[field]})
    player = start["player"]
    with TemporaryDirectory() as work:
        root = Path(work) / "player"
        policy, identity = recorded_player(library, root, player, trained)
        _expect(start, player=identity)
        _expect(runtime, vocab_sha256=hashlib.sha256((root / "vocab.json").read_bytes()).hexdigest())
        return _review(events, start, policy, **options)
