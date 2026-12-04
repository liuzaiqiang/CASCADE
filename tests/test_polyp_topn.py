"""CPU-only tests for online ranking, eviction cleanup, and atomic saving."""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest
# 从 pathlib 引入 Path，供本文件的test_polyp_topn.py逻辑调用。
from pathlib import Path
# 从 utils.polyp_candidate_selection 引入 PolypTopN, atomic_checkpoint, is_archived_candidate, validate_polyp_topk，供本文件的test_polyp_topn.py逻辑调用。
from utils.polyp_candidate_selection import PolypTopN, atomic_checkpoint, is_archived_candidate, validate_polyp_topk


# 定义 PolypTopNTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class PolypTopNTests(unittest.TestCase):
    # 定义 test_threshold_rank_ties_and_eviction 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_threshold_rank_ties_and_eviction(self):
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(tmp)
            # 设置top（top）：计算或取得 PolypTopN(root, 2, 80.0, "cascade_polyp_TestDataset")，供当前 test_threshold_rank_ties_and_eviction 中的后续语句使用。
            top = PolypTopN(root, 2, 80.0, "cascade_polyp_TestDataset")
            # 定义 save 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
            def save(path):
                # 调用 Path，执行当前 save 所需的操作；参数决定处理对象和行为。
                Path(path).write_bytes(b"mock weights")
            (root / "PolypPVT-CASCADE.pth").write_bytes(b"best")
            (root / "last.pth").write_bytes(b"last")
            # 遍历 enumerate([.79, .80, .85, .85, .85, .90, .83], 1)，每次将当前元素绑定给 epoch, dice，然后执行循环体。
            for epoch, dice in enumerate([.79, .80, .85, .85, .85, .90, .83], 1):
                # 调用 top.observe，执行当前 save 所需的操作；参数决定处理对象和行为。
                top.observe(epoch, dice, 1.0, {"Kvasir": {"soft_dice": dice, "count": 100}}, save)
                # 调用 self.assertLessEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
                self.assertLessEqual(len(list(root.glob("epoch_*.pth"))), 2)
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "PolypPVT-CASCADE.pth").read_bytes(), b"best")
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual((root / "last.pth").read_bytes(), b"last")
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual([r["epoch"] for r in top.board], [6, 3])
            # 设置history（history）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
            history = [json.loads(line) for line in (root / "polyp_topk_history.jsonl").read_text().splitlines()]
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual([r["epoch"] for r in history], [2, 3, 4, 6])
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len(list(root.glob("epoch_*.pth"))), 2)
            # 调用 self.assertFalse，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertFalse(is_archived_candidate(root / history[0]["checkpoint"]))
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual({p.name for p in root.glob("epoch_*.pth")}, {r["checkpoint"] for r in top.board})
            # 调用 self.assertTrue，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertTrue(is_archived_candidate(root / history[-1]["checkpoint"]))
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len((root / "polyp_epoch_metrics.jsonl").read_text().splitlines()), 7)
            # 设置manifest（manifest）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
            manifest = json.loads((root / "polyp_topk_manifest.json").read_text())
            # 调用 self.assertEqual，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertEqual([r["epoch"] for r in manifest["entries"]], [6, 3])
            # 调用 self.assertFalse，执行当前 save 所需的操作；参数决定处理对象和行为。
            self.assertFalse(manifest["retain_evicted_checkpoints"])

    # 定义 test_invalid_and_atomic_failure 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_invalid_and_atomic_failure(self):
        # 遍历 ((2, 1, 0), (1, 0, 0), (1, 1, -1), (1, 1, 101), (1, 1, float("nan")))，每次将当前元素绑定给 args，然后执行循环体。
        for args in ((2, 1, 0), (1, 0, 0), (1, 1, -1), (1, 1, 101), (1, 1, float("nan"))):
            # 进入上下文 self.assertRaises(ValueError)；退出时由上下文管理器负责释放资源或恢复状态。
            with self.assertRaises(ValueError):
                # 调用 validate_polyp_topk，执行当前 test_invalid_and_atomic_failure 所需的操作；参数决定处理对象和行为。
                validate_polyp_topk(*args)
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            path = Path(tmp) / "best.pth"
            # 调用 path.write_bytes，执行当前 test_invalid_and_atomic_failure 所需的操作；参数决定处理对象和行为。
            path.write_bytes(b"original")
            # 定义 bad_save 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
            def bad_save(name):
                # 调用 Path，执行当前 bad_save 所需的操作；参数决定处理对象和行为。
                Path(name).write_bytes(b"partial")
                # 显式抛出异常 IOError("simulated failure")，停止当前无效流程，保留报错信息供排查。
                raise IOError("simulated failure")
            # 进入上下文 self.assertRaises(IOError)；退出时由上下文管理器负责释放资源或恢复状态。
            with self.assertRaises(IOError):
                # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
                atomic_checkpoint(bad_save, path)
            # 调用 self.assertEqual，执行当前 bad_save 所需的操作；参数决定处理对象和行为。
            self.assertEqual(path.read_bytes(), b"original")
            # 调用 self.assertEqual，执行当前 bad_save 所需的操作；参数决定处理对象和行为。
            self.assertEqual(list(Path(tmp).iterdir()), [path])


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 unittest.main，执行当前 bad_save 所需的操作；参数决定处理对象和行为。
    unittest.main()
