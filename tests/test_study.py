import unittest

from spire.contracts import Choice, Episode, Turn
from spire.research import compare


class Fake:
    version = 2

    def __init__(self, action):
        self.action = action
        self.received = []

    def choose(self, frame, *, step, budget):
        self.received.append((frame, step, budget))
        return Choice(self.action, (1., 0.) if not self.action else (0., 1.))


class CompareTests(unittest.TestCase):
    episode = Episode((Turn(b'a', 0), Turn(b'b', 0)), 'm', 'v', 2, 8, 'h', 'g', False, 1, False)

    def test_same_observations_and_clock_even_after_divergence(self):
        a, b = Fake(0), Fake(1)
        result = compare(self.episode, a, b)
        self.assertEqual(a.received, [(b'a', 0, 8), (b'b', 1, 8)])
        self.assertEqual(a.received, b.received)
        self.assertEqual([change['turn'] for change in result['changes']], [1, 2])

    def test_unreproduced_source_cannot_establish_a_comparison(self):
        result = compare(self.episode, Fake(1), Fake(0))
        self.assertNotIn("changes", result)
        self.assertEqual(result["source_matches"], 0)
        self.assertEqual(len(result["source_mismatches"]), 2)

    def test_local_alternative_uses_verified_vocabulary_and_raw_weights(self):
        from pathlib import Path
        from unittest.mock import patch
        from spire.research import Player, study

        source = Player("original", "ema")
        directory = Path("experiment")
        identity = dict(weights="raw", training=dict(vocab_sha256="v"))
        with patch("spire.research.recording", return_value=({"sha256": "r"}, self.episode)), \
             patch("spire.research.restore_player", return_value=(Fake(0), {})), \
             patch("spire.research.local_player", return_value=(Fake(1), identity)) as load:
            result = study(None, "report", "seed", source, alternative=directory, checkpoint_pin="pin")
            self.assertEqual(load.call_args.args[0], directory)
            self.assertEqual(load.call_args.kwargs["checkpoint_pin"], "pin")
            self.assertEqual(result["alternative"], identity)
            self.assertEqual(result["changed_choices"], 2)
            identity["training"]["vocab_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                study(None, "report", "seed", source, alternative=directory)

    def test_checkpoint_pin_cannot_be_silently_ignored(self):
        from spire.research import Player, study

        source = Player("original", "raw")
        with self.assertRaisesRegex(ValueError, "--trained"):
            study(None, "report", "seed", source, alternative=source, checkpoint_pin="pin")

    def test_matching_weights_cannot_substitute_training_evidence(self):
        from unittest.mock import patch
        from spire.research import Player, study

        chosen = {"name": "actual", "set_sha256": "1" * 64}
        alias = {"name": "same-weights", "set_sha256": "2" * 64}
        ref = {"sha256": "r", "recorded_selection": {"model": chosen}}
        with patch("spire.research.recording", return_value=(ref, self.episode)), \
             patch("spire.research.restore_player", return_value=(Fake(0), chosen)) as load:
            result = study(None, "report", "seed", Player("", "raw"))
            self.assertEqual(result["source"], chosen)
            self.assertEqual(load.call_args.args[2], Player("actual", "raw", "1" * 64))
            load.return_value = (Fake(0), alias)
            with self.assertRaisesRegex(ValueError, "recorded set"):
                study(None, "report", "seed", Player("same-weights", "raw"))
