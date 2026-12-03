"""CPU-only logging regression; no medical data or GPU required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FileLoadAuditTests(unittest.TestCase):
    def test_first_success_across_processes_and_failure_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            sample = Path(tmp) / "sample"
            sample.write_text("synthetic", encoding="utf-8")
            env = dict(os.environ)
            env.pop("CASCADE_FILE_AUDIT_DIR", None)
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
            subprocess.run([sys.executable, "-c", code, str(sample), str(run)],
                           cwd=ROOT, env=env, check=True, timeout=10)
            env["CASCADE_FILE_AUDIT_DIR"] = str(run)
            child = """
from lib.file_load_audit import audit_load
from pathlib import Path
import sys
sample = Path(sys.argv[1])
for _ in range(100):
    with audit_load('sample', sample, group=sample.parent):
        sample.read_text()
"""
            processes = [subprocess.Popen([sys.executable, "-c", child, str(sample)],
                                         cwd=ROOT, env=env) for _ in range(8)]
            for process in processes:
                self.assertEqual(process.wait(timeout=15), 0)
            rows = [json.loads(line) for line in (run/"file_loads.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(r["kind"] == "split" and r["status"] == "SUCCESS" for r in rows), 1)
            self.assertEqual(sum(r["kind"] == "sample" and r["status"] == "SUCCESS" for r in rows), 1)
            self.assertEqual(sum(r["kind"] == "sample" and r["status"] == "FAILED" for r in rows), 2)
            self.assertFalse(any(r["kind"] == "checkpoint" and r["status"] == "SUCCESS" for r in rows))


if __name__ == "__main__":
    unittest.main()
