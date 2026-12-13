#!/usr/bin/env python3
"""Regression tests for the edit oracle's completed-log contract. No model files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest

from vision_edit_parity import Audit, segments


class EditHistory(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def segment(self, name, first, end, *, text="history", branches=2, status=0, **overrides):
        directory = self.root / ("attempt-" + name)
        directory.mkdir()
        data = text.encode()
        log = directory / "render.stdout.txt"
        log.write_bytes(data)
        metrics = dict(stdout_sha256=hashlib.sha256(data).hexdigest(), exit_code=status)
        (directory / "render.metrics.json").write_text(json.dumps(metrics))
        receipt = dict(attempt=directory.name, first=first, end=end, render=metrics,
                       unet_calls=(end-first)*branches, clip_calls=branches if first < end else 0)
        receipt.update(overrides)
        (directory / "attempt.json").write_text(json.dumps(receipt))
        return log

    def history(self, branches=2):
        return [(a, b) for a, b, _ in segments(self.root, 1, 4, branches)]

    def test_contiguous_then_replays(self):
        # Directory order is independent of the iteration range.
        self.segment("z", 1, 2)
        self.segment("b", 2, 4)
        self.assertEqual(self.history(), [(1, 2), (2, 4)])
        self.segment("a", 4, 4)
        self.segment("c", 4, 4)
        self.assertEqual(self.history(), [(1, 2), (2, 4), (4, 4), (4, 4)])

    def test_positive_only(self):
        self.segment("p", 1, 4, branches=1)
        self.segment("d", 4, 4)
        self.assertEqual(self.history(1), [(1, 4), (4, 4)])
        with self.assertRaises(AssertionError):
            self.history(2)

    def test_missing_before_replay(self):
        self.segment("orphan", 4, 4)
        with self.assertRaisesRegex(AssertionError, "missing or overlapping"):
            self.history()
        self.segment("prefix", 1, 3)
        with self.assertRaisesRegex(AssertionError, "missing or overlapping"):
            self.history()

    def test_overlap_or_partial_history(self):
        self.segment("prefix", 1, 3)
        with self.assertRaisesRegex(AssertionError, "missing completed"):
            self.history()
        self.segment("overlap", 2, 4)
        with self.assertRaisesRegex(AssertionError, "missing or overlapping"):
            self.history()

    def test_no_empty_intermediate(self):
        self.segment("early", 1, 1)
        self.segment("rest", 1, 4)
        with self.assertRaises(AssertionError):
            self.history()

    def test_invalid_replay_receipt(self):
        self.segment("full", 1, 4)
        for index, mutation in enumerate([dict(clip_calls=1), dict(unet_calls=1),
                                         dict(unet_calls=False), dict(status=1),
                                         dict(attempt="other"), dict(render={})]):
            with self.subTest(mutation=mutation):
                log = self.segment(str(index), 4, 4, **mutation)
                with self.assertRaises(AssertionError):
                    self.history()
                log.parent.rename(self.root / str(index))

    def test_hash_mismatch(self):
        self.segment("full", 1, 4)
        log = self.segment("decode", 4, 4)
        log.write_text("replaced")
        with self.assertRaisesRegex(AssertionError, "hash mismatch"):
            self.history()

    def test_decode_transcript(self):
        def read(raw, reference=1.0):
            path = self.root / "stream"
            path.write_text(raw)
            audit = Audit(path)
            audit.expect("NEX-VISION/1")
            audit.vector("START", [reference], exact=[1.0])
            audit.finish(True)

        valid = "NEX-VISION/1\nSTART\n[1.0]\nIMAGE\nEND NEX-VISION/1\n"
        read(valid)
        for invalid in (valid.replace("1.0", "1.00000000001"), valid.replace("IMAGE", "COMMIT"),
                        valid.replace("IMAGE", "POS_CONTEXT\nIMAGE"), valid + "extra\n",
                        valid.split("END")[0], valid.split("[")[0]):
            with self.subTest(stream=invalid), self.assertRaises(AssertionError):
                read(invalid)
        with self.assertRaises(AssertionError):
            read(valid, reference=1.25)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    unittest.main()
