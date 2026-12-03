"""Shell调度回归测试：复制启动器到临时项目，用模拟Python替代真实训练。"""
import json
import os
import fcntl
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
seed = os.environ['SEED']
entry = args[1]
phase = 'train' if entry.startswith('train_') else 'test'
def value(key, default=None):
    return args[args.index('--'+key)+1] if '--'+key in args else default
def record(event):
    with Path(os.environ['MOCK_TRACE']).open('a') as stream:
        stream.write(json.dumps({'event': event, 'seed': seed, 'args': args, 'phase': phase,
                                 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                 'queue': os.environ.get('CASCADE_QUEUE_ID'), 'item': os.environ.get('CASCADE_QUEUE_ITEM'), 'stamp': os.environ.get('CASCADE_QUEUE_ITEM_STAMP')}) + '\n')
def stop(sig, frame):
    record('TERM')
    sys.exit(143)
signal.signal(signal.SIGTERM, stop)
record('START')
time.sleep(float(os.environ.get('MOCK_SLEEP', '.12')))
if phase == 'train':
    root = Path.cwd() / 'mock_runs' / os.environ['RUN_ID']
    root.mkdir(parents=True)
    family = 'polyp' if 'polyp' in entry else 'acdc' if 'ACDC' in entry else 'synapse'
    cfg = dict(seed=int(seed), img_size=int(value('img_size')), num_classes=9 if family=='synapse' else 4,
               model_variant=value('model_variant','PVT-CASCADE'), batch_size=int(value('batch_size','24')),
               max_epochs=int(value('max_epochs','150')), base_lr=.0001, lr=.0001,
               volume_path='/fake/vol', list_dir='/fake/list', deterministic=1, vit_name='R50-ViT-B_16',
               n_skip=3, vit_patches_size=16, root_dir='/fake/acdc', z_spacing=10,
               synapse_topk_enabled=int(value('synapse_topk_enabled','0')),
               dataset_name=value('dataset_name','ColonDB'), batchsize=16,
               train_path=value('train_path','/fake/ColonDB/train'))
    (root/'config.json').write_text(json.dumps(cfg))
    name = 'best.pth'
    if family == 'synapse' and cfg['synapse_topk_enabled']:
        name = 'epoch_001_dice_80.1234_hd95_12.1234.pth'
        (root/'synapse_topk_manifest.json').write_text(json.dumps({'entries':[{'checkpoint':name}]}))
    if family == 'polyp':
        name = 'PolypPVT-CASCADE.pth'
    (root/name).write_bytes(b'mock')
    print('RUN_OUTPUT:', root, flush=True)
else:
    assert Path(value('checkpoint',value('pth_path'))).is_file()
record('END')
sys.exit(7 if seed == os.environ.get('MOCK_FAIL_SEED') or
         phase+':'+seed == os.environ.get('MOCK_FAIL_PHASE') else 0)
'''

@unittest.skipUnless(os.name == 'posix' and shutil.which('setsid') and shutil.which('nohup') and shutil.which('flock'),
                     'Linux setsid/nohup required')
class SeedQueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        scripts = self.root / 'sh'
        scripts.mkdir()
        for name in ('launch.sh', 'run_seed_queue.sh', 'start_train_synapse.sh',
                     'start_train_acdc.sh', 'start_train_polyp.sh', 'start_test_synapse.sh',
                     'start_test_acdc.sh', 'start_test_polyp.sh'):
            shutil.copy2(ROOT / 'sh' / name, scripts / name)
            subprocess.run(['bash', '-n', str(scripts / name)], check=True)
        (self.root / 'tools').mkdir()
        shutil.copy2(ROOT / 'tools/seed_queue_test.py', self.root / 'tools/seed_queue_test.py')
        mock = self.root / 'mock_python'
        mock.write_text(MOCK, encoding='utf-8')
        mock.chmod(0o755)
        self.trace = self.root / 'trace.jsonl'
        self.env = dict(os.environ, CONDA_BASE='', CONDA_ENV_PREFIX='',
                        PYTHON_BIN=str(mock), MOCK_TRACE=str(self.trace),
                        CUDA_DEVICE=str(100000 + os.getpid()), QUEUE_MODE='train', SYNAPSE_TOPK_ENABLED='1', SYNAPSE_TOPK_SIZE='4',
                        SYNAPSE_TOPK_DICE_THRESHOLD='0', DATASET_NAME='ColonDB',
                        CONTINUE_ON_ERROR='0', SMOKE_TEST='0', CASCADE_QUEUE_WAIT='0')
        for key in ('MOCK_FAIL_SEED', 'MOCK_SLEEP', 'MOCK_PREFLIGHT_RC', 'CASCADE_QUEUE_ID', 'MOCK_FAIL_PHASE', 'CHECKPOINT_MAP', 'CASCADE_QUEUE_LOG_RECEIPT', 'CASCADE_QUEUE_ITEM', 'CASCADE_QUEUE_ITEM_STAMP'):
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
        # exit_code先于进程最后关闭锁FD写出；等待同卡锁真正释放，再开展下一个测试。
        lock = Path('/tmp/cascade-seed-queue-{}'.format(os.getuid())) / ('gpu_' + self.env['CUDA_DEVICE'] + '.lock')
        def lock_free():
            with lock.open('a') as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except BlockingIOError:
                    return False
        self.until(lock_free)
        return self.events()

    def events(self):
        return [json.loads(row) for row in self.trace.read_text().splitlines()] if self.trace.exists() else []

    def test_serial_synapse(self):
        out = self.launch('synapse', [2222, 3407, 5678])
        events = self.wait_result(out, 0)
        self.assertEqual([(x['event'], x['seed']) for x in events],
                         [(event, str(seed)) for seed in (2222, 3407, 5678) for event in ('START', 'END')])
        self.assertTrue(all('--synapse_topk_size' in x['args'] and x['queue'] == out['QUEUE_ID']
                            and x['gpu'] == self.env['CUDA_DEVICE'] for x in events))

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

    def test_repeated_seed_train_test(self):
        out = self.launch('synapse', [2222, 2222, 3407, 2222], QUEUE_MODE='train-test')
        events = self.wait_result(out, 0)
        self.assertEqual([(x['item'], x['seed'], x['phase'], x['event']) for x in events],
                         [(str(i), str(seed), phase, event)
                          for i, seed in enumerate((2222,2222,3407,2222), 1)
                          for phase in ('train','test') for event in ('START','END')])
        self.assertEqual(len(list((self.root/'mock_runs').glob('*/config.json'))), 4)
        stamps = [(x['seed'], x['stamp']) for x in events if x['phase']=='train' and x['event']=='START']
        self.assertEqual(len(set(stamps)), 4)
        for seed, stamp in stamps:
            self.assertRegex(stamp, r'^\d{8}_\d{6}(?:_\d+)?
        for i in range(0, len(events), 4):
            checkpoint = events[i+2]['args']
            path = Path(checkpoint[checkpoint.index('--checkpoint')+1])
            self.assertIn('_seed'+events[i]['seed']+'_', path.parent.name)

    def test_repeated_seed_test_only_polyp(self):
        self.wait_result(self.launch('polyp', [17]), 0)
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        mapping = self.root/'checkpoints.tsv'
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        self.trace.unlink()
        events = self.wait_result(self.launch('polyp', [17,17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        starts = [x for x in events if x['event'] == 'START']
        self.assertEqual([x['item'] for x in starts], ['1','2'])
        dirs = [x['args'][x['args'].index('--output_dir')+1] for x in starts]
        self.assertEqual(len(set(dirs)), 2)

    def test_invalid_seeds(self):
        for seeds in (['4294967296'], ['-1'], ['02'], ['abc']):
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
        self.assertIn('PID_FILE=', result.stdout)
        self.assertFalse(any(x['event'] == 'END' for x in self.events()))
        self.until(lambda: any(x['event'] == 'END' for x in self.events()))

    def test_train_test_serial(self):
        for family in ('synapse', 'acdc', 'polyp'):
            self.trace.unlink(missing_ok=True)
            events = self.wait_result(self.launch(family, [2222, 3407], QUEUE_MODE='train-test'), 0)
            self.assertEqual([(x['seed'], x['phase'], x['event']) for x in events],
                             [(str(seed), phase, event) for seed in (2222,3407)
                              for phase in ('train','test') for event in ('START','END')])
            if family != 'synapse':
                self.assertFalse(any('topk' in arg for x in events for arg in x['args']))

    def test_test_failure_stops_queue(self):
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              MOCK_FAIL_PHASE='test:1'), 7)
        self.assertEqual([(x['phase'], x['seed']) for x in events],
                         [('train','1'),('train','1'),('test','1'),('test','1')])

    def test_train_failure_skips_test(self):
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              MOCK_FAIL_PHASE='train:1'), 7)
        self.assertEqual([x['phase'] for x in events], ['train','train'])

    def test_gpu_queue_lock(self):
        first = self.launch('synapse', [1], MOCK_SLEEP='2')
        second = subprocess.run(['bash', str(self.root/'sh/run_seed_queue.sh'), 'acdc', '2'],
                                env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(second.returncode, 73)
        self.wait_result(first, 0)

    def test_explicit_test_queue(self):
        self.wait_result(self.launch('synapse', [17]), 0)
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        mapping = self.root/'checkpoints.tsv'
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        self.trace.unlink()
        events = self.wait_result(self.launch('synapse', [17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        self.assertEqual([(x['phase'], x['event']) for x in events], [('test','START'),('test','END')])

if __name__ == '__main__':
    unittest.main()
)
            receipts = list((self.root/'logs').glob(out['QUEUE_ID']+'.seed_'+seed+'.'+stamp+'.*_log'))
            self.assertEqual(len(receipts), 2)
        for i in range(0, len(events), 4):
            checkpoint = events[i+2]['args']
            path = Path(checkpoint[checkpoint.index('--checkpoint')+1])
            self.assertIn('_seed'+events[i]['seed']+'_', path.parent.name)

    def test_repeated_seed_test_only_polyp(self):
        self.wait_result(self.launch('polyp', [17]), 0)
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        mapping = self.root/'checkpoints.tsv'
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        self.trace.unlink()
        events = self.wait_result(self.launch('polyp', [17,17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        starts = [x for x in events if x['event'] == 'START']
        self.assertEqual([x['item'] for x in starts], ['1','2'])
        dirs = [x['args'][x['args'].index('--output_dir')+1] for x in starts]
        self.assertEqual(len(set(dirs)), 2)

    def test_invalid_seeds(self):
        for seeds in (['4294967296'], ['-1'], ['02'], ['abc']):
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
        self.assertIn('PID_FILE=', result.stdout)
        self.assertFalse(any(x['event'] == 'END' for x in self.events()))
        self.until(lambda: any(x['event'] == 'END' for x in self.events()))

    def test_train_test_serial(self):
        for family in ('synapse', 'acdc', 'polyp'):
            self.trace.unlink(missing_ok=True)
            events = self.wait_result(self.launch(family, [2222, 3407], QUEUE_MODE='train-test'), 0)
            self.assertEqual([(x['seed'], x['phase'], x['event']) for x in events],
                             [(str(seed), phase, event) for seed in (2222,3407)
                              for phase in ('train','test') for event in ('START','END')])
            if family != 'synapse':
                self.assertFalse(any('topk' in arg for x in events for arg in x['args']))

    def test_test_failure_stops_queue(self):
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              MOCK_FAIL_PHASE='test:1'), 7)
        self.assertEqual([(x['phase'], x['seed']) for x in events],
                         [('train','1'),('train','1'),('test','1'),('test','1')])

    def test_train_failure_skips_test(self):
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              MOCK_FAIL_PHASE='train:1'), 7)
        self.assertEqual([x['phase'] for x in events], ['train','train'])

    def test_gpu_queue_lock(self):
        first = self.launch('synapse', [1], MOCK_SLEEP='2')
        second = subprocess.run(['bash', str(self.root/'sh/run_seed_queue.sh'), 'acdc', '2'],
                                env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(second.returncode, 73)
        self.wait_result(first, 0)

    def test_explicit_test_queue(self):
        self.wait_result(self.launch('synapse', [17]), 0)
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        mapping = self.root/'checkpoints.tsv'
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        self.trace.unlink()
        events = self.wait_result(self.launch('synapse', [17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        self.assertEqual([(x['phase'], x['event']) for x in events], [('test','START'),('test','END')])

if __name__ == '__main__':
    unittest.main()
