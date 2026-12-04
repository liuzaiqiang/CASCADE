"""CPU-only tests for online ranking, eviction cleanup, and atomic saving."""
import json
import tempfile
import unittest
from pathlib import Path
from utils.polyp_candidate_selection import PolypTopN, atomic_checkpoint, is_archived_candidate, validate_polyp_topk


class PolypTopNTests(unittest.TestCase):
    def test_threshold_rank_ties_and_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            top = PolypTopN(root, 2, 80.0, "cascade_polyp_TestDataset")
            def save(path):
                Path(path).write_bytes(b"mock weights")
            (root / "PolypPVT-CASCADE.pth").write_bytes(b"best")
            (root / "last.pth").write_bytes(b"last")
            for epoch, dice in enumerate([.79, .80, .85, .85, .85, .90, .83], 1):
                top.observe(epoch, dice, 1.0, {"Kvasir": {"soft_dice": dice, "count": 100}}, save)
                self.assertLessEqual(len(list(root.glob("epoch_*.pth"))), 2)
            self.assertEqual((root / "PolypPVT-CASCADE.pth").read_bytes(), b"best")
            self.assertEqual((root / "last.pth").read_bytes(), b"last")
            self.assertEqual([r["epoch"] for r in top.board], [6, 3])
            history = [json.loads(line) for line in (root / "polyp_topk_history.jsonl").read_text().splitlines()]
            self.assertEqual([r["epoch"] for r in history], [2, 3, 4, 6])
            self.assertEqual(len(list(root.glob("epoch_*.pth"))), 2)
            self.assertFalse(is_archived_candidate(root / history[0]["checkpoint"]))
            self.assertEqual({p.name for p in root.glob("epoch_*.pth")}, {r["checkpoint"] for r in top.board})
            self.assertTrue(is_archived_candidate(root / history[-1]["checkpoint"]))
            self.assertEqual(len((root / "polyp_epoch_metrics.jsonl").read_text().splitlines()), 7)
            manifest = json.loads((root / "polyp_topk_manifest.json").read_text())
            self.assertEqual([r["epoch"] for r in manifest["entries"]], [6, 3])
            self.assertFalse(manifest["retain_evicted_checkpoints"])

    def test_invalid_and_atomic_failure(self):
        for args in ((2, 1, 0), (1, 0, 0), (1, 1, -1), (1, 1, 101), (1, 1, float("nan"))):
            with self.assertRaises(ValueError):
                validate_polyp_topk(*args)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pth"
            path.write_bytes(b"original")
            def bad_save(name):
                Path(name).write_bytes(b"partial")
                raise IOError("simulated failure")
            with self.assertRaises(IOError):
                atomic_checkpoint(bad_save, path)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
