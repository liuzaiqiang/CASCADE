"""CPU-only logging regression; no medical data or GPU required."""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的test_file_load_audit.py逻辑调用。
from pathlib import Path
# 导入 subprocess，使后续代码可以访问对应库的接口。
import subprocess
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest

# 设置ROOT（ROOT）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
ROOT = Path(__file__).resolve().parents[1]


# 定义 FileLoadAuditTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class FileLoadAuditTests(unittest.TestCase):
    # 定义 test_first_success_across_processes_and_failure_propagation 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_first_success_across_processes_and_failure_propagation(self):
        # 进入上下文 tempfile.TemporaryDirectory() as tmp；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as tmp:
            # 设置run（run）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            run = Path(tmp) / "run"
            # 调用 run.mkdir，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            run.mkdir()
            # 设置sample（sample）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            sample = Path(tmp) / "sample"
            # 调用 sample.write_text，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            sample.write_text("synthetic", encoding="utf-8")
            # 设置env（env）：计算或取得 dict(os.environ)，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
            env = dict(os.environ)
            # 调用 env.pop，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            env.pop("CASCADE_FILE_AUDIT_DIR", None)
            # 设置code（code）：计算或取得 """，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
            code = """
from lib.file_load_audit import audit_load, configure_file_audit
from pathlib import Path
import sys
sample, run = map(Path, sys.argv[1:])
with audit_load('split', sample):
    sample.read_text()
configure_file_audit(run)
with audit_load('split', sample):
    sample.read_text()
for _ in range(2):
    try:
        with audit_load('sample', sample.parent/'missing', group=sample.parent):
            raise ValueError('bad sample')
    except ValueError:
        pass
    else:
        raise AssertionError('failure swallowed')
try:
    with audit_load('checkpoint', sample):
        raise RuntimeError('state mismatch')
except RuntimeError:
    pass
"""
            # 调用 subprocess.run，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            subprocess.run([sys.executable, "-c", code, str(sample), str(run)],
                           # 设置cwd（cwd）：计算或取得 ROOT, env=env, check=True, timeout=10)，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
                           cwd=ROOT, env=env, check=True, timeout=10)
            # 设置env["CASCADE_FILE_AUDIT_DIR"]（env["CASCADE_FILE_AUDIT_DIR"]）：计算或取得 str(run)，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
            env["CASCADE_FILE_AUDIT_DIR"] = str(run)
            # 设置child（child）：计算或取得 """，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
            child = """
from lib.file_load_audit import audit_load
from pathlib import Path
import sys
sample = Path(sys.argv[1])
for _ in range(100):
    with audit_load('sample', sample, group=sample.parent):
        sample.read_text()
"""
            # 设置processes（processes）：计算或取得 [subprocess.Popen([sys.executable, "-c", child, str(sample)],，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
            processes = [subprocess.Popen([sys.executable, "-c", child, str(sample)],
                                         # 设置cwd（cwd）：计算或取得 ROOT, env=env) for _ in range(8)]，供当前 test_first_success_across_processes_and_failure_propagation 中的后续语句使用。
                                         cwd=ROOT, env=env) for _ in range(8)]
            # 遍历 processes，每次将当前元素绑定给 process，然后执行循环体。
            for process in processes:
                # 调用 self.assertEqual，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
                self.assertEqual(process.wait(timeout=15), 0)
            # 设置rows（rows）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
            rows = [json.loads(line) for line in (run/"file_loads.jsonl").read_text(encoding="utf-8").splitlines()]
            # 调用 self.assertEqual，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            self.assertEqual(sum(r["kind"] == "split" and r["status"] == "SUCCESS" for r in rows), 1)
            # 调用 self.assertEqual，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            self.assertEqual(sum(r["kind"] == "sample" and r["status"] == "SUCCESS" for r in rows), 1)
            # 调用 self.assertEqual，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            self.assertEqual(sum(r["kind"] == "sample" and r["status"] == "FAILED" for r in rows), 2)
            # 调用 self.assertFalse，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(any(r["kind"] == "checkpoint" and r["status"] == "SUCCESS" for r in rows))


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 unittest.main，执行当前 test_first_success_across_processes_and_failure_propagation 所需的操作；参数决定处理对象和行为。
    unittest.main()
