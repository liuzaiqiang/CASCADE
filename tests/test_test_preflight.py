"""CPU-only regression checks for test input validation and standalone exit capture."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from lib.test_preflight import (validate_checkpoint_file, validate_volume_files, validate_output,
                                test_output_dir, create_test_output)

ROOT = Path(__file__).resolve().parents[1]


class TestPreflight(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Missing CHECKPOINT'):
                validate_checkpoint_file('')
            checkpoint = root / 'best.pth'
            checkpoint.write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'Missing config.json'):
                validate_checkpoint_file(str(checkpoint))
            (root / 'config.json').write_text('{}')
            self.assertEqual(validate_checkpoint_file(str(checkpoint)), checkpoint.resolve())

    def test_volume_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'test_vol.txt'
            manifest.write_text('case1\ncase2\n')
            (root / 'case1.npy.h5').touch()
            with self.assertRaisesRegex(ValueError, 'Missing 1 test files'):
                validate_volume_files(root, root, 'test_vol', '.npy.h5', expected=2)
            (root / 'case2.npy.h5').touch()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate_volume_files(root, root, 'test_vol', '.npy.h5', expected=2), 2)
            with self.assertRaisesRegex(ValueError, 'Expected 12'):
                validate_volume_files(root, root, 'test_vol', '.npy.h5', expected=12)
            manifest.write_text('case1\ncase1\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                validate_volume_files(root, root, 'test_vol', '.npy.h5')

    def test_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validate_output(root / 'new' / 'test')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                validate_output(root)

    def test_checkpoint_sibling_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'epoch_001_dice_80.00_hd95_20.00.pth'
            checkpoint.write_bytes(b'fixture')
            for family in ('synapse', 'acdc', 'polyp'):
                path = test_output_dir(checkpoint, family)
                self.assertEqual(path.parent, root.resolve())
                self.assertRegex(path.name, r'^test_' + family + r'_.*_\d{8}_\d{6}_\d{6}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for command, expected in [('exit 0', 0), ('exit 7', 7), ('kill -KILL $$', 137)]:
                pidfile, exitfile = root / 'pid', root / 'exit_code'
                run = subprocess.run(['bash', str(ROOT / 'sh/test_supervisor.sh'),
                                      str(root / 'log'), str(pidfile), str(exitfile),
                                      'bash', '-c', command], capture_output=True, text=True, timeout=5)
                self.assertEqual(run.returncode, expected)
                self.assertEqual(int(exitfile.read_text()), expected)
                self.assertGreater(int(pidfile.read_text()), 0)
                self.assertIn('TASK_EXIT_CODE={}'.format(expected), run.stdout)


if __name__ == '__main__':
    unittest.main()
)
                self.assertFalse(path.exists())
                with contextlib.redirect_stdout(io.StringIO()):
                    create_test_output(path)
                self.assertTrue(path.is_dir())
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    test_output_dir(checkpoint, family, str(path))
                self.assertNotEqual(test_output_dir(checkpoint, family), path)
            self.assertTrue(test_output_dir(checkpoint, 'synapse', smoke=True).name.startswith('SMOKE_TEST_'))
            with self.assertRaisesRegex(ValueError, 'direct child'):
                test_output_dir(checkpoint, 'polyp', str(root / 'nested' / 'result'))
            with self.assertRaisesRegex(ValueError, 'direct child'):
                test_output_dir(checkpoint, 'acdc', str(root.parent / 'outside'))
            self.assertEqual(test_output_dir(checkpoint, 'polyp', 'manual_test'), root / 'manual_test')

    def test_supervisor_real_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for command, expected in [('exit 0', 0), ('exit 7', 7), ('kill -KILL $$', 137)]:
                pidfile, exitfile = root / 'pid', root / 'exit_code'
                run = subprocess.run(['bash', str(ROOT / 'sh/test_supervisor.sh'),
                                      str(root / 'log'), str(pidfile), str(exitfile),
                                      'bash', '-c', command], capture_output=True, text=True, timeout=5)
                self.assertEqual(run.returncode, expected)
                self.assertEqual(int(exitfile.read_text()), expected)
                self.assertGreater(int(pidfile.read_text()), 0)
                self.assertIn('TASK_EXIT_CODE={}'.format(expected), run.stdout)


if __name__ == '__main__':
    unittest.main()
