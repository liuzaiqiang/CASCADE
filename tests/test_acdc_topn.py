"""CPU-only ACDC Top-N and independent best fallback regression."""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest
# 从 pathlib 引入 Path，供本文件的test_acdc_topn.py逻辑调用。
from pathlib import Path

# 从 utils.polyp_candidate_selection 引入 ArchivedTopN, save_best_if_improved，供本文件的test_acdc_topn.py逻辑调用。
from utils.polyp_candidate_selection import ArchivedTopN, save_best_if_improved


# 定义 ACDCTopNTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class ACDCTopNTests(unittest.TestCase):
    # 定义 run_scores 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def run_scores(self, root, scores, enabled=True):
        # 设置top（top）：计算或取得 ArchivedTopN(root, 2, 80.0, "valid", family="acdc",，供当前 run_scores 中的后续语句使用。
        top = ArchivedTopN(root, 2, 80.0, "valid", family="acdc",
                           # 设置ranking_metric（ranking_metric）：计算或取得 "validation_mean_dice") if enabled else None，供当前 run_scores 中的后续语句使用。
                           ranking_metric="validation_mean_dice") if enabled else None
        # 设置历史最高筛选指标（best）：计算或取得 -1.0，供当前 run_scores 中的后续语句使用。
        best = -1.0
        # 遍历 enumerate(scores, 1)，每次将当前元素绑定给 epoch, dice，然后执行循环体。
        for epoch, dice in enumerate(scores, 1):
            # 定义 save 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
            def save(path):
                # 调用 Path，执行当前 save 所需的操作；参数决定处理对象和行为。
                Path(path).write_text(str(epoch), encoding="utf-8")
            # 检查条件 save_best_if_improved(dice, best, save, root / "best.pth")；仅条件成立时进入下方分支，否则继续检查后续分支。
            if save_best_if_improved(dice, best, save, root / "best.pth"):
                # 设置历史最高筛选指标（best）：计算或取得 dice，供当前 save 中的后续语句使用。
                best = dice
            # 检查条件 top is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
            if top is not None:
                # 调用 top.observe，执行当前 save 所需的操作；参数决定处理对象和行为。
                top.observe(epoch, dice, .5, {"valid": {"mean_dice": dice, "count": 182}}, save)
                # 调用 self.assertLessEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
                self.assertLessEqual(len(list(root.glob("epoch_*.pth"))), top.size)
        # 结束当前函数并将 top 返回调用者，作为后续计算或判断的输入。
        return top

    # 定义 test_all_below_threshold 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_all_below_threshold(self):
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(tmp)
            # 设置top（top）：计算或取得 self.run_scores(root, [.55, .79, .71])，供当前 test_all_below_threshold 中的后续语句使用。
            top = self.run_scores(root, [.55, .79, .71])
            # 调用 self.assertEqual，执行当前 test_all_below_threshold 所需的操作；参数决定处理对象和行为。
            self.assertEqual(top.board, [])
            # 调用 self.assertEqual，执行当前 test_all_below_threshold 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "best.pth").read_text(), "2")
            # 调用 self.assertEqual，执行当前 test_all_below_threshold 所需的操作；参数决定处理对象和行为。
            self.assertEqual([p.name for p in root.glob("*.pth")], ["best.pth"])
            # 调用 self.assertEqual，执行当前 test_all_below_threshold 所需的操作；参数决定处理对象和行为。
            self.assertEqual(json.loads((root / "acdc_topk_manifest.json").read_text())["entries"], [])

    # 定义 test_threshold_and_history 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_threshold_and_history(self):
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(tmp)
            (root / "last.pth").write_bytes(b"last")
            # 设置top（top）：计算或取得 self.run_scores(root, [.79, .80, .82, .85, .82])，供当前 test_threshold_and_history 中的后续语句使用。
            top = self.run_scores(root, [.79, .80, .82, .85, .82])
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual([r["epoch"] for r in top.board], [4, 3])
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "best.pth").read_text(), "4")
            # 调用 self.assertFalse，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertFalse((root / "epoch_002_dice_80.00.pth").exists())
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual({p.name for p in root.glob("epoch_*.pth")}, {r["checkpoint"] for r in top.board})
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "last.pth").read_bytes(), b"last")
            # 设置history（history）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
            history = [json.loads(line) for line in (root / "acdc_topk_history.jsonl").read_text().splitlines()]
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual([r["epoch"] for r in history], [2, 3, 4])
            # 设置manifest（manifest）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
            manifest = json.loads((root / "acdc_topk_manifest.json").read_text())
            # 调用 self.assertFalse，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertFalse(manifest["retain_evicted_checkpoints"])
            # 调用 self.assertEqual，执行当前 test_threshold_and_history 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len((root / "acdc_epoch_metrics.jsonl").read_text().splitlines()), 5)

    # 定义 test_disabled 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_disabled(self):
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(tmp)
            # 调用 self.assertIsNone，执行当前 test_disabled 所需的操作；参数决定处理对象和行为。
            self.assertIsNone(self.run_scores(root, [.5, .7, .6], enabled=False))
            # 调用 self.assertEqual，执行当前 test_disabled 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "best.pth").read_text(), "2")
            # 调用 self.assertFalse，执行当前 test_disabled 所需的操作；参数决定处理对象和行为。
            self.assertFalse((root / "acdc_topk_manifest.json").exists())


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 unittest.main，执行当前 test_disabled 所需的操作；参数决定处理对象和行为。
    unittest.main()
