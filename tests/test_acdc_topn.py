"""CPU-only ACDC Top-N and independent best fallback regression."""
import json
import tempfile
import unittest
from pathlib import Path

from utils.polyp_candidate_selection import ArchivedTopN, save_best_if_improved


class ACDCTopNTests(unittest.TestCase):
    def run_scores(self, root, scores, enabled=True):
        top = ArchivedTopN(root, 2, 80.0, "valid", family="acdc",
                           ranking_metric="validation_mean_dice") if enabled else None
        best = -1.0
        for epoch, dice in enumerate(scores, 1):
            def save(path):
                Path(path).write_text(str(epoch), encoding="utf-8")
            if save_best_if_improved(dice, best, save, root / "best.pth"):
                best = dice
            if top is not None:
                top.observe(epoch, dice, .5, {"valid": {"mean_dice": dice, "count": 182}}, save)
                self.assertLessEqual(len(list(root.glob("epoch_*.pth"))), top.size)
        return top

    def test_all_below_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            top = self.run_scores(root, [.55, .79, .71])
            self.assertEqual(top.board, [])
            self.assertEqual((root / "best.pth").read_text(), "2")
            self.assertEqual([p.name for p in root.glob("*.pth")], ["best.pth"])
            self.assertEqual(json.loads((root / "acdc_topk_manifest.json").read_text())["entries"], [])

    def test_threshold_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "last.pth").write_bytes(b"last")
            top = self.run_scores(root, [.79, .80, .82, .85, .82])
            self.assertEqual([r["epoch"] for r in top.board], [4, 3])
            self.assertEqual((root / "best.pth").read_text(), "4")
            self.assertFalse((root / "epoch_002_dice_80.00.pth").exists())
            self.assertEqual({p.name for p in root.glob("epoch_*.pth")}, {r["checkpoint"] for r in top.board})
            self.assertEqual((root / "last.pth").read_bytes(), b"last")
            history = [json.loads(line) for line in (root / "acdc_topk_history.jsonl").read_text().splitlines()]
            self.assertEqual([r["epoch"] for r in history], [2, 3, 4])
            manifest = json.loads((root / "acdc_topk_manifest.json").read_text())
            self.assertFalse(manifest["retain_evicted_checkpoints"])
            self.assertEqual(len((root / "acdc_epoch_metrics.jsonl").read_text().splitlines()), 5)

    def test_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(self.run_scores(root, [.5, .7, .6], enabled=False))
            self.assertEqual((root / "best.pth").read_text(), "2")
            self.assertFalse((root / "acdc_topk_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
