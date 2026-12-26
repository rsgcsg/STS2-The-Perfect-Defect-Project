"""Exercise the on-disk v1 format with no model, game, or existing library."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from spire.library import Library


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class LibraryTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        base = Path(scratch.name)
        self.out = base / "restored"
        self.root = base / "library"
        self.objects = self.root / "objects/sha256"
        self.indexes = self.root / "payload-indexes/v1"
        self.inputs = self.root / "retained/v1"
        self.reports = self.root / "retained/reports/v1"
        for folder in (self.objects, self.indexes, self.inputs, self.reports):
            folder.mkdir(parents=True)
        self.library = Library(self.root)

    def publish(self, name, files):
        entries = {}
        for key, data in files.items():
            chunks = []
            for start in range(0, len(data), 8388608):
                block = data[start:start + 8388608]
                (self.objects / sha(block)).write_bytes(block)
                chunks.append({"sha256": sha(block), "size": len(block)})
            identity = {"sha256": sha(data), "size": len(data)}
            (self.indexes / (sha(data) + ".json")).write_bytes(encode({
                "schema": "stpd/payload-index-v1", **identity, "chunks": chunks,
            }))
            entries[key] = {"execute": 0, "payload": {
                "role": "file", "media_type": "application/octet-stream", **identity,
            }}
        content = {"files": entries, "metadata": {"label": "试验"}}
        pin = sha(encode(content))
        folder = self.reports if name.startswith("report/") else self.inputs
        (folder / name.removeprefix("report/")).write_bytes(encode({
            "schema": "spireagent/local-files-1", "name": name, "set": content, "sha256": pin,
        }))
        return pin

    def test_zero_chunks_keep_offsets_and_length_and_are_checked(self):
        block = bytes(8388608)
        data = block + b"middle" + block + bytes(19)
        pin = self.publish("region", {"arena": data})
        self.library.restore("region", self.out, expected_sha256=pin)
        self.assertEqual((self.out / "arena").read_bytes(), data)
        (self.objects / sha(block)).write_bytes(block[:-1] + b"x")
        other = self.out.with_name("other")
        with self.assertRaisesRegex(ValueError, "damaged chunk"):
            self.library.restore("region", other, expected_sha256=pin)
        self.assertFalse(other.exists())

    def test_reports_and_inputs_use_separate_names_and_restore_independent_bytes(self):
        self.publish("run", {"checkpoint.safetensors": b"model"})
        pin = self.publish("report/run", {"report.json": b"{}", "worker/decisions": b""})
        self.assertEqual(self.library.names(), ["report/run", "run"])
        record = self.library.read("report/run", expected_sha256=pin)
        self.assertEqual(record["set"]["metadata"]["label"], "试验")
        self.library.restore("report/run", self.out, expected_sha256=pin)
        self.assertEqual((self.out / "worker/decisions").read_bytes(), b"")
        result = self.out / "report.json"
        self.assertEqual(result.read_bytes(), b"{}")
        result.write_bytes(b"changed")
        self.assertEqual((self.objects / sha(b"{}")).read_bytes(), b"{}")
        with self.assertRaises(FileExistsError):
            self.library.restore("report/run", self.out, expected_sha256=pin)
        self.assertEqual(result.read_bytes(), b"changed")

    def test_missing_unselected_training_page_does_not_block_two_file_restore(self):
        model = b"a" * 8388608 + b"tail"
        pin = self.publish("run", {"checkpoint.safetensors": model, "vocab.json": b"vocab",
                                   "batch/page": b"lost"})
        (self.objects / sha(b"lost")).unlink()
        with self.assertRaises(FileNotFoundError):
            self.library.restore("run", self.out, expected_sha256=pin)
        self.assertFalse(self.out.exists())
        wanted = ("checkpoint.safetensors", "vocab.json")
        self.library.restore("run", self.out, expected_sha256=pin, files=wanted)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), list(wanted))
        self.assertEqual((self.out / wanted[0]).read_bytes(), model)

    def test_name_pin_and_receipt_are_checked_independently(self):
        pin = self.publish("one", {"file": b"one"})
        self.publish("two", {"file": b"two"})
        with self.assertRaises(ValueError):
            self.library.restore("two", self.out, expected_sha256=pin)
        with self.assertRaises(ValueError):
            self.library.restore("two", self.out, expected_sha256=None)
        receipt = (self.inputs / "one").read_bytes()
        (self.inputs / "two").write_bytes(receipt)
        with self.assertRaises(ValueError):
            self.library.read("two", expected_sha256=pin)
        (self.inputs / "one").write_bytes(receipt.replace(b'"file":', b'"other":'))
        with self.assertRaises(ValueError):
            self.library.read("one")
        self.assertFalse(self.out.exists())

    def test_bad_chunk_and_wrong_assembly_never_publish_partial_results(self):
        pin = self.publish("a", {"a": b"ok", "b": b"old"})
        (self.objects / sha(b"old")).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "chunk"):
            self.library.restore("a", self.out, expected_sha256=pin)
        self.assertFalse(self.out.exists())
        # A valid block of the same length still fails the assembled file digest.
        (self.objects / sha(b"new")).write_bytes(b"new")
        index = self.indexes / (sha(b"old") + ".json")
        value = json.loads(index.read_bytes())
        value["chunks"][0]["sha256"] = sha(b"new")
        index.write_bytes(encode(value))
        with self.assertRaisesRegex(ValueError, "contents"):
            self.library.restore("a", self.out, expected_sha256=pin)
        self.assertFalse(self.out.exists())

    def test_bad_selections_and_unsafe_paths_are_rejected(self):
        pin = self.publish("a", {"file": b"x"})
        for files in ((), ("missing",), ("file", "file")):
            with self.subTest(files=files), self.assertRaises(ValueError):
                self.library.restore("a", self.out, expected_sha256=pin, files=files)
        with self.assertRaises(ValueError):
            self.library.read("report/../../v1/a")
        with self.assertRaises(ValueError):
            self.library.restore("a", self.root / "copy", expected_sha256=pin)
        bad = self.publish("test", {"../outside": b"data"})
        with self.assertRaises(ValueError):
            self.library.restore("test", self.out, expected_sha256=bad)
        self.assertFalse((self.out.parent / "outside").exists())
        self.assertFalse(self.out.exists())

    def test_linked_object_and_dangling_destination_are_rejected(self):
        pin = self.publish("a", {"file": b"data"})
        self.out.symlink_to(self.out.parent / "absent")
        with self.assertRaises(FileExistsError):
            self.library.restore("a", self.out, expected_sha256=pin)
        self.assertTrue(self.out.is_symlink())
        self.out.unlink()
        other = self.out.parent / "elsewhere"
        blob = self.objects / sha(b"data")
        blob.rename(other)
        blob.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "linked"):
            self.library.restore("a", self.out, expected_sha256=pin)
        self.assertFalse(self.out.exists())
