"""Build small fixed reports with frozen P1v3 bytes."""

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from spire.contracts import Turn
from spire.records import read_episode
from tests.public_frame import FRAME, VOCAB


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class RecordingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "decision-vocab.json").write_bytes(VOCAB)
        self.frame = FRAME
        self.lines = []
        for i in range(2):
            self.lines += [
                {
                    "episode": 1,
                    "snapshot": i + 1,
                    "attempt": i + 5,
                    "action": 0,
                    "frame": base64.b64encode(self.frame).decode(),
                },
                {
                    "ack": i + 5,
                    "episode_id": 9,
                    "step": i,
                    "status": "Delivered",
                    "successor": i + 2,
                    "terminal": i == 1,
                    "truncated": False,
                    "budget_loss": False,
                    "outcome": 24 * i,
                },
            ]
        self.runtime = {
            "sts2_mvid": "test",
            "direct_input": "p1v3-direct-2",
            "headless_dll_sha256": "a" * 64,
            "sts2_dll_sha256": "b" * 64,
            "vocab_sha256": sha(VOCAB),
        }
        files = {
            "headless_dll": {"sha256": "a" * 64},
            "vocab": {"sha256": sha(VOCAB)},
            "checkpoint": {"path": "model", "sha256": "c" * 64},
        }
        self.inputs = {
            "schema": "stpd/rl6-eval-inputs-1",
            "record_decisions": True,
            "character": "Defect",
            "direct_baseline": "full",
            "ascension": 0,
            "workers": 1,
            "expected_runtime": self.runtime,
            "files": files,
            "seeds": ["A"],
            "variants": ["raw"],
        }
        self.start = {
            "log": "worker-raw-0.log",
            "character": "Defect",
            "ascension": 0,
            "arm": "greedy",
            "baseline": "full",
            "runtime": self.runtime,
            "progress_sha256": "f" * 64,
        }
        self.result = {
            "seed": "A",
            "ascension": 0,
            "save_start": False,
            "problem": False,
            "arm": "greedy",
            "floor": 24,
            "bosses_cleared": 1,
            "outcome_class": 24,
            "steps": 2,
            "won": False,
        }
        self.exit = {
            "type": "direct_exit",
            "episode": 1,
            "episode_id": 9,
            "snapshot": 3,
            "steps": 2,
            "status": "terminal",
            "outcome_class": 24,
        }
        self.artifact = {
            "file": "worker-raw-0.decisions.jsonl",
            "worker": self.start["log"],
            "episodes": [
                {
                    "type": "direct_episode",
                    "seed": "A",
                    "episode": 1,
                    "episode_id": 9,
                    "snapshot": 1,
                },
                self.exit,
            ],
        }
        self.loaded = {
            "checkpoint": "model",
            "checkpoint_sha256": "c" * 64,
            "policy_version": 7,
            "use_ema": False,
        }
        self.arm = {
            "variant": "raw",
            "ascension": 0,
            "checkpoint": "model",
            "checkpoint_sha256": "c" * 64,
            "initial_checkpoint": self.loaded,
            "worker_starts": [self.start],
            "worker_errors": [],
            "runtime_verified": True,
            "episodes": [self.result],
            "decisions": [self.artifact],
        }
        self.data = {
            "schema": "stpd/rl6-fast-eval-1",
            "variants": [self.arm],
            "inputs": self.inputs,
            "ascension": 0,
            "character": "Defect",
            "direct_baseline": "full",
            "checkpoint": "model",
            "seeds": 1,
            "weights": "raw",
        }
        self.clock(2, True)

    def clock(self, limit, visible):
        self.inputs.update(max_steps_per_episode=limit, step_budget=visible)
        self.start.update(max_steps=limit, step_budget=visible)
        self.arm.update(
            max_steps_per_episode=limit,
            step_budget=visible,
            service_step_budget=limit if visible else 0,
        )

    def read(self, *, variant="raw", seed="A"):
        trace = b"".join(json.dumps(line).encode() + b"\n" for line in self.lines)
        self.artifact.setdefault("sha256", sha(trace))
        (self.root / self.artifact["file"]).write_bytes(trace)
        report = self.root / "report.json"
        report.write_text(json.dumps(self.data))
        return read_episode(report, seed=seed, variant=variant)

    def test_natural_terminal_on_last_step(self):
        episode = self.read()
        self.assertEqual(episode.turns, (Turn(self.frame, 0),) * 2)
        self.assertEqual((episode.step_budget, episode.policy_version, episode.floor), (2, 7, 24))
        self.assertFalse(episode.budget_loss)
        self.assertEqual(episode.host_sha256, "a" * 64)
        self.assertEqual(episode.game_sha256, "b" * 64)
        self.assertEqual(episode.checkpoint_sha256, "c" * 64)

    def test_limit_without_clock(self):
        for limit in (0, 2):
            self.clock(limit, False)
            self.assertEqual(self.read().step_budget, 0)

    def test_natural_floor_must_agree_with_final_ack(self):
        self.result.update(floor=33, outcome_class=28)
        self.exit["outcome_class"] = self.lines[-1]["outcome"] = 28
        with self.assertRaisesRegex(ValueError, "floor"):
            self.read()

    def test_compass_and_budget_projection(self):
        self.result.update(floor=35, outcome_class=50)
        self.exit["outcome_class"] = self.lines[-1]["outcome"] = 50
        self.assertEqual(self.read().floor, 35)
        self.result.update(bosses_cleared=2)
        with self.assertRaisesRegex(ValueError, "floor"):
            self.read()
        self.result.update(floor=33, outcome_class=34, termination_reason="budget_loss",
                           hp=0, reward=0.5 * (33 / 48) ** 2 + 0.2)
        self.lines[-1]["budget_loss"] = True
        self.exit["status"] = "budget_loss"
        self.exit["outcome_class"] = self.lines[-1]["outcome"] = 34
        self.artifact.pop("sha256")
        self.assertTrue(self.read().budget_loss)

    def test_ema_win(self):
        self.data["weights"] = self.arm["variant"] = "ema"
        self.inputs["variants"] = ["ema"]
        self.loaded["use_ema"] = True
        self.start["log"] = self.artifact["worker"] = "worker-ema-0.log"
        self.artifact["file"] = "worker-ema-0.decisions.jsonl"
        self.result.update(won=True, outcome_class=49, floor=48, bosses_cleared=3)
        self.exit["outcome_class"] = self.lines[-1]["outcome"] = 49
        self.assertTrue(self.read(variant="ema").won)
        with self.assertRaises(ValueError):
            self.read(variant="raw")

    def test_distinct_episodes_can_share_one_worker(self):
        self.data["seeds"] = 2
        self.inputs["seeds"].append("B")
        self.arm["episodes"].append({**self.result, "seed": "B"})
        self.artifact["episodes"].extend(
            [
                {
                    "type": "direct_episode",
                    "seed": "B",
                    "episode": 2,
                    "episode_id": 10,
                    "snapshot": 4,
                },
                {**self.exit, "episode": 2, "episode_id": 10, "snapshot": 6},
            ]
        )
        for i in range(2):
            self.lines.extend(
                [
                    {**self.lines[2 * i], "episode": 2, "attempt": i + 7, "snapshot": i + 4},
                    {**self.lines[2 * i + 1], "episode_id": 10, "ack": i + 7, "successor": i + 5},
                ]
            )
        self.assertEqual(len(self.read(seed="B").turns), 2)
        self.artifact["episodes"][2]["episode_id"] = 9
        with self.assertRaises(ValueError):
            self.read(seed="A")

    def test_budget_loss_needs_the_actual_limit_and_reward(self):
        self.result.update(termination_reason="budget_loss", hp=0, reward=0.225, bosses_cleared=1)
        self.exit["status"] = "budget_loss"
        self.lines[-1]["budget_loss"] = True
        self.assertTrue(self.read().budget_loss)
        self.result["reward"] = 0
        with self.assertRaises(ValueError):
            self.read()
        self.result["reward"] = 0.225
        self.clock(3, True)
        with self.assertRaises(ValueError):
            self.read()

    def test_evidence_conflicts(self):
        for item, key, value in (
            (self.inputs, "seeds", ["B"]),
            (self.arm, "worker_errors", ["failed"]),
            (self.arm, "runtime_verified", False),
            (self.arm, "service_step_budget", 0),
            (self.start, "progress_sha256", ""),
            (self.start, "step_budget", False),
            (self.start, "runtime", {}),
            (self.loaded, "policy_version", True),
            (self.loaded, "checkpoint_sha256", "b" * 64),
            (self.loaded, "use_ema", True),
            (self.inputs["files"]["headless_dll"], "sha256", "b" * 64),
            (self.artifact, "worker", "worker-raw-1.log"),
            (self.exit, "episode_id", 10),
            (self.exit, "snapshot", 4),
            (self.exit, "steps", 1),
            (self.exit, "status", "unknown"),
            (self.result, "won", True),
            (self.result, "step_budget", False),
            (self.result, "unknown", True),
            (self.result, "truncated", True),
            (self.result, "max_steps", True),
            (self.result, "termination_reason", "aborted"),
            (self.result, "missing_receipt", True),
        ):
            with self.subTest(key=key):
                original = item.copy()
                item[key] = value
                with self.assertRaises(ValueError):
                    self.read()
                item.clear()
                item.update(original)

    def test_incomplete_identity(self):
        for item, key in (
            (self.arm, "worker_errors"),
            (self.runtime, "headless_dll_sha256"),
            (self.runtime, "sts2_dll_sha256"),
            (self.runtime, "sts2_mvid"),
        ):
            with self.subTest(key=key):
                value = item.pop(key)
                with self.assertRaises(ValueError):
                    self.read()
                item[key] = value
        with self.assertRaises(ValueError):
            self.read(seed="other")
        with self.assertRaises(ValueError):
            self.read(variant="both")

    def test_excess_steps(self):
        self.clock(1, True)
        with self.assertRaises(ValueError):
            self.read()

    def test_invalid_rows_even_when_file_digest_matches(self):
        for i, field, value in (
            (0, "action", True),
            (2, "action", 1),
            (0, "frame", "eA=="),
            (2, "snapshot", 4),
            (1, "ack", 2),
            (1, "terminal", True),
            (1, "status", "Unknown"),
            (1, "successor", 1),
            (1, "step", False),
            (1, "episode_id", 1),
            (1, "truncated", True),
            (3, "outcome", 5),
            (3, "step", 0),
            (3, "budget_loss", True),
            (3, "terminal", False),
        ):
            with self.subTest(field=field, value=value):
                original = self.lines[i][field]
                self.lines[i][field] = value
                self.artifact.pop("sha256", None)
                with self.assertRaises(ValueError):
                    self.read()
                self.lines[i][field] = original
        self.lines.pop()
        self.artifact.pop("sha256")
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            self.read()

    def test_damaged_recording(self):
        self.artifact["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.read()
        (self.root / "decision-vocab.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "vocab_sha256"):
            self.read()
