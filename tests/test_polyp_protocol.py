"""CPU-only regression of path, sample pairing, and paper split counts."""
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
from unittest.mock import patch
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest
# 从 pathlib 引入 Path，供本文件的test_polyp_protocol.py逻辑调用。
from pathlib import Path
# 从 lib.polyp_protocol 引入 PAPER_TEST_COUNTS, canonical_test_name, inspect_paper_protocol, pair_index，供本文件的test_polyp_protocol.py逻辑调用。
from lib.polyp_protocol import PAPER_TEST_COUNTS, canonical_test_name, inspect_paper_protocol, pair_index

# 定义 PolypProtocolTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class PolypProtocolTests(unittest.TestCase):
    # 定义 make_pairs 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def make_pairs(self, root, count):
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir()
        # 遍历 range(count)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(count):
            (root / "images" / ("{}.jpg".format(i))).write_bytes("{}:{}".format(root.name, i).encode())
            (root / "masks" / ("{}.png".format(i))).write_bytes(b"mask")

    # 定义 test_both_documented_profiles 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_both_documented_profiles(self):
        # 遍历 ((1448, 64), (1450, 62))，每次将当前元素绑定给 n, clinic，然后执行循环体。
        for n, clinic in ((1448, 64), (1450, 62)):
            # 进入上下文 self.subTest(n=n), tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
            with self.subTest(n=n), tempfile.TemporaryDirectory() as tmp:
                # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
                root = Path(tmp)
                # 设置train, test（train, test）：计算或取得 root / "cascade_polyp_TrainDataset", root / "cascade_polyp_TestDataset"，供当前 test_both_documented_profiles 中的后续语句使用。
                train, test = root / "cascade_polyp_TrainDataset", root / "cascade_polyp_TestDataset"
                # 调用 self.make_pairs，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                self.make_pairs(train, n)
                # 设置expected（expected）：计算或取得 dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic})，供当前 test_both_documented_profiles 中的后续语句使用。
                expected = dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic})
                # 遍历 expected.items()，每次将当前元素绑定给 name, count，然后执行循环体。
                for name, count in expected.items():
                    # 调用 self.make_pairs，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                    self.make_pairs(test / name, count)
                # 调用 self.assertEqual，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                self.assertEqual(inspect_paper_protocol(train, test), dict(train=n, validation=0, **expected))
                # 设置target（target）：计算或取得 test / "Kvasir" / "images" / "0.jpg"，供当前 test_both_documented_profiles 中的后续语句使用。
                target = test / "Kvasir" / "images" / "0.jpg"
                # 设置original（original）：计算或取得 target.read_bytes()，供当前 test_both_documented_profiles 中的后续语句使用。
                original = target.read_bytes()
                # 调用 target.write_bytes，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                target.write_bytes((train / "images" / "0.jpg").read_bytes())
                # 进入上下文 self.assertRaisesRegex(ValueError, "overlap")；退出时由上下文管理器负责释放资源或恢复状态。
                with patch.dict("os.environ", {"POLYP_CHECK_SPLIT_OVERLAP": "0"}):
                    self.assertEqual(inspect_paper_protocol(train, test), dict(train=n, validation=0, **expected))
                with patch.dict("os.environ", {"POLYP_CHECK_SPLIT_OVERLAP": "1"}), self.assertRaisesRegex(ValueError, "overlap"):
                    # 调用 inspect_paper_protocol，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                    inspect_paper_protocol(train, test)
                # 调用 target.write_bytes，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                target.write_bytes(original)
                (test / "CVC-ClinicDB" / "images" / "extra.jpg").write_bytes(b"extra")
                (test / "CVC-ClinicDB" / "masks" / "extra.png").write_bytes(b"mask")
                # 进入上下文 self.assertRaisesRegex(ValueError, "expected")；退出时由上下文管理器负责释放资源或恢复状态。
                with self.assertRaisesRegex(ValueError, "expected"):
                    # 调用 inspect_paper_protocol，执行当前 test_both_documented_profiles 所需的操作；参数决定处理对象和行为。
                    inspect_paper_protocol(train, test)

    # 定义 test_pairing_and_aliases 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_pairing_and_aliases(self):
        # 调用 self.assertEqual，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
        self.assertEqual(canonical_test_name("ColonDB"), "CVC-ColonDB")
        # 调用 self.assertEqual，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
        self.assertEqual(canonical_test_name("EndoScene"), "CVC-300")
        # 调用 self.assertEqual，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
        self.assertEqual(canonical_test_name("ETIS"), "ETIS-LaribPolypDB")
        # 进入上下文 self.assertRaises(ValueError)；退出时由上下文管理器负责释放资源或恢复状态。
        with self.assertRaises(ValueError):
            # 调用 canonical_test_name，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
            canonical_test_name("unknown")
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(tmp)
            # 调用 self.make_pairs，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
            self.make_pairs(root, 2)
            # 调用 self.assertEqual，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len(pair_index(root)), 2)
            # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
            (root / "masks" / "0.png").unlink()
            # 进入上下文 self.assertRaisesRegex(ValueError, "unmatched")；退出时由上下文管理器负责释放资源或恢复状态。
            with self.assertRaisesRegex(ValueError, "unmatched"):
                # 调用 pair_index，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
                pair_index(root)

# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 unittest.main，执行当前 test_pairing_and_aliases 所需的操作；参数决定处理对象和行为。
    unittest.main()
