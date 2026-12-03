"""Shell调度回归测试：复制启动器到临时项目，用模拟Python替代真实训练。"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
MOCK = r'''#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
if args[0] == '-c':
    sys.exit(int(os.environ.get('MOCK_PREFLIGHT_RC', '0')))
seed = args[args.index('--seed') + 1]
def record(event):
    with Path(os.environ['MOCK_TRACE']).open('a') as stream:
        stream.write(json.dumps({'event': event, 'seed': seed, 'args': args,
                                 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                 'queue': os.environ.get('CASCADE_QUEUE_ID')}) + '\n')
def stop(sig, frame):
    record('TERM')
    sys.exit(143)
signal.signal(signal.SIGTERM, stop)
record('START')
time.sleep(float(os.environ.get('MOCK_SLEEP', '.12')))
record('END')
sys.exit(7 if seed == os.environ.get('MOCK_FAIL_SEED') else 0)
'''

@unittest.skipUnless(os.name == 'posix' and shutil.which('setsid') and shutil.which('nohup'),
                     'Linux setsid/nohup required')
class SeedQueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        scripts = self.root / 'sh'
        scripts.mkdir()
        for name in ('launch.sh', 'run_seed_queue.sh', 'start_train_synapse.sh',
                     'start_train_acdc.sh', 'start_train_polyp.sh'):
            shutil.copy2(ROOT / 'sh' / name, scripts / name)
            subprocess.run(['bash', '-n', str(scripts / name)], check=True)
        mock = self.root / 'mock_python'
        mock.write_text(MOCK, encoding='utf-8')
        mock.chmod(0o755)
        self.trace = self.root / 'trace.jsonl'
        self.env = dict(os.environ, CONDA_BASE='', CONDA_ENV_PREFIX='',
                        PYTHON_BIN=str(mock), MOCK_TRACE=str(self.trace),
                        CUDA_DEVICE='1', SYNAPSE_TOPK_ENABLED='1', SYNAPSE_TOPK_SIZE='4',
                        SYNAPSE_TOPK_DICE_THRESHOLD='0', DATASET_NAME='ColonDB',
                        CONTINUE_ON_ERROR='0', SMOKE_TEST='0', CASCADE_QUEUE_WAIT='0')
        for key in ('MOCK_FAIL_SEED', 'MOCK_SLEEP', 'MOCK_PREFLIGHT_RC', 'CASCADE_QUEUE_ID'):
            self.env.pop(key, None)

    def until(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(.03)
        self.fail('Timed out waiting for simulated task')

    def launch(self, family, seeds, **overrides):
        result = subprocess.run(
            ['bash', str(self.root / 'sh/run_seed_queue.sh'), family, *map(str, seeds)],
            env=dict(self.env, **overrides), capture_output=True, text=True, check=True, timeout=10)
        out = dict(line.split('=', 1) for line in result.stdout.splitlines()
                   if line.startswith('QUEUE_') and '=' in line)
        def cleanup():
            if not Path(out['QUEUE_EXIT_CODE_FILE']).exists():
                try:
                    os.kill(int(out['QUEUE_PID']), signal.SIGTERM)
                except ProcessLookupError:
                    pass
        self.addCleanup(cleanup)
        return out

    def wait_result(self, out, expected):
        path = Path(out['QUEUE_EXIT_CODE_FILE'])
        self.until(lambda: path.exists() and path.read_text().strip())
        self.assertEqual(int(path.read_text()), expected)
        return self.events()

    def events(self):
        return [json.loads(row) for row in self.trace.read_text().splitlines()] if self.trace.exists() else []

    def test_serial_synapse(self):
        out = self.launch('synapse', [2222, 3407, 5678])
        events = self.wait_result(out, 0)
        self.assertEqual([(x['event'], x['seed']) for x in events],
                         [(event, str(seed)) for seed in (2222, 3407, 5678) for event in ('START', 'END')])
        self.assertTrue(all('--synapse_topk_size' in x['args'] and x['queue'] == out['QUEUE_ID']
                            and x['gpu'] == '1' for x in events))

    def test_stop_on_failure(self):
        out = self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407')
        self.assertEqual([x['seed'] for x in self.wait_result(out, 7)], ['2222', '2222', '3407', '3407'])

    def test_continue_on_failure(self):
        out = self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407', CONTINUE_ON_ERROR='1')
        self.assertEqual(len(self.wait_result(out, 1)), 6)

    def test_other_datasets_without_topn(self):
        for family in ('acdc', 'polyp'):
            self.trace.unlink(missing_ok=True)
            events = self.wait_result(self.launch(family, [0, 4294967295]), 0)
            self.assertEqual(len(events), 4)
            self.assertFalse(any('topk' in arg for event in events for arg in event['args']))
            if family == 'polyp':
                self.assertTrue(all('ColonDB' in x['args'] for x in events))

    def test_preflight_failure(self):
        self.assertEqual(self.wait_result(self.launch('synapse', [1, 2], MOCK_PREFLIGHT_RC='9'), 9), [])

    def test_invalid_seeds(self):
        for seeds in (['1', '1'], ['4294967296'], ['-1'], ['02'], ['abc']):
            result = subprocess.run(['bash', str(self.root / 'sh/run_seed_queue.sh'), 'synapse', *seeds],
                                    env=self.env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)

    def test_cancel(self):
        out = self.launch('synapse', [1, 2], MOCK_SLEEP='20')
        self.until(lambda: self.events())
        os.kill(int(out['QUEUE_PID']), signal.SIGTERM)
        self.wait_result(out, 143)
        self.until(lambda: any(x['event'] == 'TERM' for x in self.events()))
        self.assertEqual([(x['event'], x['seed']) for x in self.events()], [('START', '1'), ('TERM', '1')])

    def test_single_launch_stays_background(self):
        result = subprocess.run(['bash', str(self.root / 'sh/start_train_synapse.sh')],
                                env=dict(self.env, MOCK_SLEEP='3', SEED='44'),
                                capture_output=True, text=True, check=True, timeout=10)
        self.assertIn('Background process started', result.stdout)
        self.assertFalse(any(x['event'] == 'END' for x in self.events()))
        self.until(lambda: any(x['event'] == 'END' for x in self.events()))

if __name__ == '__main__':
    unittest.main()
