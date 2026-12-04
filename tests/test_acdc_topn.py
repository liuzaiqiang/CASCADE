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
            top = self.run_scores(root, [.79, .80, .82, .85, .82])
            self.assertEqual([r["epoch"] for r in top.board], [4, 3])
            self.assertEqual((root / "best.pth").read_text(), "4")
            self.assertTrue((root / "epoch_002_dice_80.00.pth").is_file())
            self.assertEqual(len(list(root.glob("epoch_*.pth"))), 3)

    def test_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(self.run_scores(root, [.5, .7, .6], enabled=False))
            self.assertEqual((root / "best.pth").read_text(), "2")
            self.assertFalse((root / "acdc_topk_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
