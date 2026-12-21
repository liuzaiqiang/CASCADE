"""Shell调度回归测试：复制启动器到临时项目，用模拟Python替代真实训练。"""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的test_seed_queue.py逻辑调用。
from pathlib import Path
# 导入 shutil，使后续代码可以访问对应库的接口。
import shutil
# 导入 signal，使后续代码可以访问对应库的接口。
import signal
# 导入 subprocess，使后续代码可以访问对应库的接口。
import subprocess
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 导入 time，使后续代码可以访问对应库的接口。
import time
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest

# 设置ROOT（ROOT）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
ROOT = Path(__file__).resolve().parents[1]
# 设置MOCK（MOCK）：计算或取得 r'''#!/usr/bin/env python3，供当前 test_seed_queue.py 中的后续语句使用。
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
        name = 'Polyp' + cfg['model_variant'] + '.pth'
    (root/name).write_bytes(b'mock')
    print('RUN_OUTPUT:', root, flush=True)
else:
    assert Path(value('checkpoint',value('pth_path'))).is_file()
record('END')
sys.exit(7 if seed == os.environ.get('MOCK_FAIL_SEED') or
         phase+':'+seed == os.environ.get('MOCK_FAIL_PHASE') else 0)
'''

# 应用装饰器 unittest.skipUnless(os.name == 'posix' and shutil.which('setsid') and shutil.which('nohup'),，改变或声明该函数的调用方式。
@unittest.skipUnless(os.name == 'posix' and shutil.which('setsid') and shutil.which('nohup'),
                     'Linux setsid/nohup required')
# 定义 SeedQueueTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class SeedQueueTests(unittest.TestCase):
    # 定义 setUp 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def setUp(self):
        # 设置temporary（temporary）：计算或取得 tempfile.TemporaryDirectory()，供当前 setUp 中的后续语句使用。
        temporary = tempfile.TemporaryDirectory()
        # 调用 self.addCleanup，执行当前 setUp 所需的操作；参数决定处理对象和行为。
        self.addCleanup(temporary.cleanup)
        # 设置self.root（self.root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        self.root = Path(temporary.name)
        # 设置scripts（scripts）：计算或取得 self.root / 'sh'，供当前 setUp 中的后续语句使用。
        scripts = self.root / 'sh'
        # 调用 scripts.mkdir，执行当前 setUp 所需的操作；参数决定处理对象和行为。
        scripts.mkdir()
        for name in ('launch.sh', 'conda_paths.sh', 'run_seed_queue.sh', 'start_train_synapse.sh',
                     'start_train_acdc.sh', 'start_train_polyp.sh', 'start_test_synapse.sh',
                     'start_test_acdc.sh', 'start_test_polyp.sh'):
            # 调用 shutil.copy2，执行当前 setUp 所需的操作；参数决定处理对象和行为。
            shutil.copy2(ROOT / 'sh' / name, scripts / name)
            # 调用 subprocess.run，执行当前 setUp 所需的操作；参数决定处理对象和行为。
            subprocess.run(['bash', '-n', str(scripts / name)], check=True)
        (self.root / 'tools').mkdir()
        # 调用 shutil.copy2，执行当前 setUp 所需的操作；参数决定处理对象和行为。
        shutil.copy2(ROOT / 'tools/seed_queue_test.py', self.root / 'tools/seed_queue_test.py')
        # 设置mock（mock）：计算或取得 self.root / 'mock_python'，供当前 setUp 中的后续语句使用。
        mock = self.root / 'mock_python'
        # 调用 mock.write_text，执行当前 setUp 所需的操作；参数决定处理对象和行为。
        mock.write_text(MOCK, encoding='utf-8')
        # 调用 mock.chmod，执行当前 setUp 所需的操作；参数决定处理对象和行为。
        mock.chmod(0o755)
        # 设置self.trace（self.trace）：计算或取得 self.root / 'trace.jsonl'，供当前 setUp 中的后续语句使用。
        self.trace = self.root / 'trace.jsonl'
        # 设置self.env（self.env）：计算或取得 dict(os.environ, CONDA_BASE='', CONDA_ENV_PREFIX='',，供当前 setUp 中的后续语句使用。
        # 临时模拟Conda激活，避免依赖实际服务器路径或真实GPU环境。
        conda_base = self.root / 'mock_conda'
        conda_env = conda_base / 'envs/cascade'
        conda_env.mkdir(parents=True)
        conda_profile = conda_base / 'etc/profile.d/conda.sh'
        conda_profile.parent.mkdir(parents=True)
        conda_profile.write_text('conda() { [[ "$1" == activate ]] && export CONDA_PREFIX="$2"; }\n')
        self.env = dict(os.environ, CONDA_BASE=str(conda_base), CONDA_ENV_PREFIX=str(conda_env),
                        # 设置PYTHON_BIN（PYTHON_BIN）：计算或取得 str(mock), MOCK_TRACE=str(self.trace),，供当前 setUp 中的后续语句使用。
                        PYTHON_BIN=str(mock), MOCK_TRACE=str(self.trace),
                        # 设置CUDA_DEVICE（CUDA_DEVICE）：计算或取得 str(100000 + os.getpid()), QUEUE_MODE='train', SYNAPSE_TOPK_ENABLED='1', SYNAPSE_TOPK_SIZE='4',，供当前 setUp 中的后续语句使用。
                        CUDA_DEVICE=str(100000 + os.getpid()), QUEUE_MODE='train', SYNAPSE_TOPK_ENABLED='1', SYNAPSE_TOPK_SIZE='4',
                        # 设置SYNAPSE_TOPK_DICE_THRESHOLD（SYNAPSE_TOPK_DICE_THRESHOLD）：计算或取得 '0', POLYP_PROTOCOL='internal', DATASET_NAME='ColonDB',，供当前 setUp 中的后续语句使用。
                        SYNAPSE_TOPK_DICE_THRESHOLD='0', POLYP_PROTOCOL='internal', DATASET_NAME='ColonDB',
                        # 设置CONTINUE_ON_ERROR（CONTINUE_ON_ERROR）：计算或取得 '0', SMOKE_TEST='0', CASCADE_QUEUE_WAIT='0')，供当前 setUp 中的后续语句使用。
                        CONTINUE_ON_ERROR='0', SMOKE_TEST='0', CASCADE_QUEUE_WAIT='0')
        # 遍历 ('MOCK_FAIL_SEED', 'MOCK_SLEEP', 'MOCK_PREFLIGHT_RC', 'CASCADE_QUEUE_ID', 'MOCK_FAIL_PHASE', 'CHECKPOINT_MAP', 'CASCADE_，每次将当前元素绑定给 key，然后执行循环体。
        for key in ('MOCK_FAIL_SEED', 'MOCK_SLEEP', 'MOCK_PREFLIGHT_RC', 'CASCADE_QUEUE_ID', 'MOCK_FAIL_PHASE', 'CHECKPOINT_MAP', 'CASCADE_QUEUE_LOG_RECEIPT', 'CASCADE_QUEUE_ITEM', 'CASCADE_QUEUE_ITEM_STAMP'):
            # 调用 self.env.pop，执行当前 setUp 所需的操作；参数决定处理对象和行为。
            self.env.pop(key, None)

    # 定义 until 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def until(self, predicate, timeout=20):
        # 设置deadline（deadline）：计算或取得 time.monotonic() + timeout，供当前 until 中的后续语句使用。
        deadline = time.monotonic() + timeout
        # 条件 time.monotonic() < deadline 成立期间重复执行循环体，直到条件变化或主动退出。
        while time.monotonic() < deadline:
            # 设置value（value）：计算或取得 predicate()，供当前 until 中的后续语句使用。
            value = predicate()
            # 检查条件 value；仅条件成立时进入下方分支，否则继续检查后续分支。
            if value:
                # 结束当前函数并将 value 返回调用者，作为后续计算或判断的输入。
                return value
            # 调用 time.sleep，执行当前 until 所需的操作；参数决定处理对象和行为。
            time.sleep(.03)
        # 调用 self.fail，执行当前 until 所需的操作；参数决定处理对象和行为。
        self.fail('Timed out waiting for simulated task')

    # 定义 launch 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def launch(self, family, seeds, **overrides):
        # 设置result（result）：计算或取得 subprocess.run(，供当前 launch 中的后续语句使用。
        result = subprocess.run(
            ['bash', str(self.root / 'sh/run_seed_queue.sh'), family, *map(str, seeds)],
            # 设置env（env）：计算或取得 dict(self.env, **overrides), capture_output=True, text=True, check=True, timeout=10)，供当前 launch 中的后续语句使用。
            env=dict(self.env, **overrides), capture_output=True, text=True, check=True, timeout=10)
        # 设置out（out）：计算或取得 dict(line.split('=', 1) for line in result.stdout.splitlines()，供当前 launch 中的后续语句使用。
        out = dict(line.split('=', 1) for line in result.stdout.splitlines()
                   if line.startswith('QUEUE_') and '=' in line)
        # 定义 cleanup 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
        def cleanup():
            # 检查条件 not Path(out['QUEUE_EXIT_CODE_FILE']).exists()；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not Path(out['QUEUE_EXIT_CODE_FILE']).exists():
                # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
                try:
                    # 调用 os.kill，执行当前 cleanup 所需的操作；参数决定处理对象和行为。
                    os.kill(int(out['QUEUE_PID']), signal.SIGTERM)
                # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
                except ProcessLookupError:
                    # 此分支刻意不执行额外操作。
                    pass
        # 调用 self.addCleanup，执行当前 cleanup 所需的操作；参数决定处理对象和行为。
        self.addCleanup(cleanup)
        # 结束当前函数并将 out 返回调用者，作为后续计算或判断的输入。
        return out

    # 定义 wait_result 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def wait_result(self, out, expected):
        # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        path = Path(out['QUEUE_EXIT_CODE_FILE'])
        # 调用 self.until，执行当前 wait_result 所需的操作；参数决定处理对象和行为。
        self.until(lambda: path.exists() and path.read_text().strip())
        # 调用 self.assertEqual，执行当前 wait_result 所需的操作；参数决定处理对象和行为。
        self.assertEqual(int(path.read_text()), expected)
        # 结束当前函数并将 self.events() 返回调用者，作为后续计算或判断的输入。
        return self.events()

    # 定义 events 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def events(self):
        # 结束当前函数并将 [json.loads(row) for row in self.trace.read_text().splitlines()] if self.trace.exists() else [] 返回调用者，作为后续计算或判断的输入。
        return [json.loads(row) for row in self.trace.read_text().splitlines()] if self.trace.exists() else []

    # 定义 test_serial_synapse 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_serial_synapse(self):
        # 设置out（out）：计算或取得 self.launch('synapse', [2222, 3407, 5678])，供当前 test_serial_synapse 中的后续语句使用。
        out = self.launch('synapse', [2222, 3407, 5678])
        # 设置events（events）：计算或取得 self.wait_result(out, 0)，供当前 test_serial_synapse 中的后续语句使用。
        events = self.wait_result(out, 0)
        # 调用 self.assertEqual，执行当前 test_serial_synapse 所需的操作；参数决定处理对象和行为。
        self.assertEqual([(x['event'], x['seed']) for x in events],
                         [(event, str(seed)) for seed in (2222, 3407, 5678) for event in ('START', 'END')])
        # 调用 self.assertTrue，执行当前 test_serial_synapse 所需的操作；参数决定处理对象和行为。
        self.assertTrue(all('--synapse_topk_size' in x['args'] and x['queue'] == out['QUEUE_ID']
                            # 设置and x['gpu']（and x['gpu']）：计算或取得 = self.env['CUDA_DEVICE'] for x in events))，供当前 test_serial_synapse 中的后续语句使用。
                            and x['gpu'] == self.env['CUDA_DEVICE'] for x in events))

    # 定义 test_stop_on_failure 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_stop_on_failure(self):
        # 设置out（out）：计算或取得 self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407')，供当前 test_stop_on_failure 中的后续语句使用。
        out = self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407')
        # 调用 self.assertEqual，执行当前 test_stop_on_failure 所需的操作；参数决定处理对象和行为。
        self.assertEqual([x['seed'] for x in self.wait_result(out, 7)], ['2222', '2222', '3407', '3407'])

    # 定义 test_continue_on_failure 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_continue_on_failure(self):
        # 设置out（out）：计算或取得 self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407', CONTINUE_ON_ERROR='1')，供当前 test_continue_on_failure 中的后续语句使用。
        out = self.launch('synapse', [2222, 3407, 5678], MOCK_FAIL_SEED='3407', CONTINUE_ON_ERROR='1')
        # 调用 self.assertEqual，执行当前 test_continue_on_failure 所需的操作；参数决定处理对象和行为。
        self.assertEqual(len(self.wait_result(out, 1)), 6)

    # 定义 test_other_datasets_with_topn 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_other_datasets_with_topn(self):
        # 遍历 ('acdc', 'polyp')，每次将当前元素绑定给 family，然后执行循环体。
        for family in ('acdc', 'polyp'):
            # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
            self.trace.unlink(missing_ok=True)
            # 设置events（events）：计算或取得 self.wait_result(self.launch(family, [0, 4294967295]), 0)，供当前 test_other_datasets_with_topn 中的后续语句使用。
            events = self.wait_result(self.launch(family, [0, 4294967295]), 0)
            # 调用 self.assertEqual，执行当前 test_other_datasets_with_topn 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len(events), 4)
            # 调用 self.assertFalse，执行当前 test_other_datasets_with_topn 所需的操作；参数决定处理对象和行为。
            self.assertTrue(all('--'+family+'_topk_enabled' in event['args'] for event in events))
            # 检查条件 family == 'polyp'；仅条件成立时进入下方分支，否则继续检查后续分支。
            if family == 'polyp':
                # 调用 self.assertTrue，执行当前 test_other_datasets_with_topn 所需的操作；参数决定处理对象和行为。
                self.assertTrue(all('ColonDB' in x['args'] for x in events))

    def test_colondb_transcascade_train_test(self):
        out = self.launch('polyp', [2222, 3407], MODEL_VARIANT='TransCASCADE',
                          QUEUE_MODE='train-test', POLYP_PROTOCOL='')
        events = self.wait_result(out, 0)
        self.assertEqual([(x['phase'], x['event']) for x in events],
                         [('train', 'START'), ('train', 'END'), ('test', 'START'), ('test', 'END')] * 2)
        for train, test in ((events[0], events[2]), (events[4], events[6])):
            self.assertEqual(train['args'][train['args'].index('--model_variant') + 1], 'TransCASCADE')
            self.assertEqual(train['args'][train['args'].index('--dataset_name') + 1], 'ColonDB')
            checkpoint = Path(test['args'][test['args'].index('--pth_path') + 1])
            self.assertEqual(checkpoint.name, 'PolypTransCASCADE.pth')

    # 定义 test_preflight_failure 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_preflight_failure(self):
        # 调用 self.assertEqual，执行当前 test_preflight_failure 所需的操作；参数决定处理对象和行为。
        self.assertEqual(self.wait_result(self.launch('synapse', [1, 2], MOCK_PREFLIGHT_RC='9'), 9), [])

    # 定义 test_repeated_seed_train_test 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_repeated_seed_train_test(self):
        # 设置out（out）：计算或取得 self.launch('synapse', [2222, 2222, 3407, 2222], QUEUE_MODE='train-test')，供当前 test_repeated_seed_train_test 中的后续语句使用。
        out = self.launch('synapse', [2222, 2222, 3407, 2222], QUEUE_MODE='train-test')
        # 设置events（events）：计算或取得 self.wait_result(out, 0)，供当前 test_repeated_seed_train_test 中的后续语句使用。
        events = self.wait_result(out, 0)
        # 调用 self.assertEqual，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
        self.assertEqual([(x['item'], x['seed'], x['phase'], x['event']) for x in events],
                         [(str(i), str(seed), phase, event)
                          for i, seed in enumerate((2222,2222,3407,2222), 1)
                          for phase in ('train','test') for event in ('START','END')])
        # 调用 self.assertEqual，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
        self.assertEqual(len(list((self.root/'mock_runs').glob('*/config.json'))), 4)
        # 设置stamps（stamps）：计算或取得 [(x['seed'], x['stamp']) for x in events if x['phase']=='train' and x['event']=='START']，供当前 test_repeated_seed_train_test 中的后续语句使用。
        stamps = [(x['seed'], x['stamp']) for x in events if x['phase']=='train' and x['event']=='START']
        # 调用 self.assertEqual，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
        self.assertEqual(len(set(stamps)), 4)
        # 遍历 stamps，每次将当前元素绑定给 seed, stamp，然后执行循环体。
        for seed, stamp in stamps:
            # 调用 self.assertRegex，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
            self.assertRegex(stamp, r'^\d{8}_\d{6}(?:_\d+)?$')
            # 设置receipts（receipts）：计算或取得 list((self.root/'logs').glob(out['QUEUE_ID']+'.seed_'+seed+'.'+stamp+'.*_log'))，供当前 test_repeated_seed_train_test 中的后续语句使用。
            receipts = list((self.root/'logs').glob(out['QUEUE_ID']+'.seed_'+seed+'.'+stamp+'.*_log'))
            # 调用 self.assertEqual，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
            self.assertEqual(len(receipts), 2)
        # 遍历 range(0, len(events), 4)，每次将当前元素绑定给 i，然后执行循环体。
        for i in range(0, len(events), 4):
            # 设置完整分割权重文件（checkpoint）：计算或取得 events[i+2]['args']，供当前 test_repeated_seed_train_test 中的后续语句使用。
            checkpoint = events[i+2]['args']
            # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            path = Path(checkpoint[checkpoint.index('--checkpoint')+1])
            # 调用 self.assertIn，执行当前 test_repeated_seed_train_test 所需的操作；参数决定处理对象和行为。
            self.assertIn('_seed'+events[i]['seed']+'_', path.parent.name)

    # 定义 test_repeated_seed_test_only_polyp 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_repeated_seed_test_only_polyp(self):
        # 调用 self.wait_result，执行当前 test_repeated_seed_test_only_polyp 所需的操作；参数决定处理对象和行为。
        self.wait_result(self.launch('polyp', [17]), 0)
        # 设置完整分割权重文件（checkpoint）：计算或取得 next((self.root/'mock_runs').glob('*/*.pth'))，供当前 test_repeated_seed_test_only_polyp 中的后续语句使用。
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        # 设置mapping（mapping）：计算或取得 self.root/'checkpoints.tsv'，供当前 test_repeated_seed_test_only_polyp 中的后续语句使用。
        mapping = self.root/'checkpoints.tsv'
        # 调用 mapping.write_text，执行当前 test_repeated_seed_test_only_polyp 所需的操作；参数决定处理对象和行为。
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
        self.trace.unlink()
        # 设置events（events）：计算或取得 self.wait_result(self.launch('polyp', [17,17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)，供当前 test_repeated_seed_test_only_polyp 中的后续语句使用。
        events = self.wait_result(self.launch('polyp', [17,17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        # 设置starts（starts）：计算或取得 [x for x in events if x['event'] == 'START']，供当前 test_repeated_seed_test_only_polyp 中的后续语句使用。
        starts = [x for x in events if x['event'] == 'START']
        # 调用 self.assertEqual，执行当前 test_repeated_seed_test_only_polyp 所需的操作；参数决定处理对象和行为。
        self.assertEqual([x['item'] for x in starts], ['1','2'])
        # 设置dirs（dirs）：计算或取得 [x['args'][x['args'].index('--output_dir')+1] for x in starts]，供当前 test_repeated_seed_test_only_polyp 中的后续语句使用。
        dirs = [x['args'][x['args'].index('--output_dir')+1] for x in starts]
        # 调用 self.assertEqual，执行当前 test_repeated_seed_test_only_polyp 所需的操作；参数决定处理对象和行为。
        self.assertEqual(len(set(dirs)), 2)
        self.assertTrue(all(Path(d).parent == checkpoint.parent for d in dirs))
        self.assertTrue(all(Path(d).name.startswith('test_polyp_') for d in dirs))

    # 定义 test_invalid_seeds 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_invalid_seeds(self):
        # 遍历 (['4294967296'], ['-1'], ['02'], ['abc'])，每次将当前元素绑定给 seeds，然后执行循环体。
        for seeds in (['4294967296'], ['-1'], ['02'], ['abc']):
            # 设置result（result）：计算或取得 subprocess.run(['bash', str(self.root / 'sh/run_seed_queue.sh'), 'synapse', *seeds],，供当前 test_invalid_seeds 中的后续语句使用。
            result = subprocess.run(['bash', str(self.root / 'sh/run_seed_queue.sh'), 'synapse', *seeds],
                                    # 设置env（env）：计算或取得 self.env, capture_output=True, text=True, timeout=10)，供当前 test_invalid_seeds 中的后续语句使用。
                                    env=self.env, capture_output=True, text=True, timeout=10)
            # 调用 self.assertEqual，执行当前 test_invalid_seeds 所需的操作；参数决定处理对象和行为。
            self.assertEqual(result.returncode, 2)

    # 定义 test_cancel 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_cancel(self):
        # 设置out（out）：计算或取得 self.launch('synapse', [1, 2], MOCK_SLEEP='20')，供当前 test_cancel 中的后续语句使用。
        out = self.launch('synapse', [1, 2], MOCK_SLEEP='20')
        # 调用 self.until，执行当前 test_cancel 所需的操作；参数决定处理对象和行为。
        self.until(lambda: self.events())
        # 调用 os.kill，执行当前 test_cancel 所需的操作；参数决定处理对象和行为。
        os.kill(int(out['QUEUE_PID']), signal.SIGTERM)
        # 调用 self.wait_result，执行当前 test_cancel 所需的操作；参数决定处理对象和行为。
        self.wait_result(out, 143)
        # 调用 self.until，执行当前 test_cancel 所需的操作；参数决定处理对象和行为。
        self.until(lambda: any(x['event'] == 'TERM' for x in self.events()))
        # 调用 self.assertEqual，执行当前 test_cancel 所需的操作；参数决定处理对象和行为。
        self.assertEqual([(x['event'], x['seed']) for x in self.events()], [('START', '1'), ('TERM', '1')])

    # 定义 test_single_launch_stays_background 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_single_launch_stays_background(self):
        # 设置result（result）：计算或取得 subprocess.run(['bash', str(self.root / 'sh/start_train_synapse.sh')],，供当前 test_single_launch_stays_background 中的后续语句使用。
        result = subprocess.run(['bash', str(self.root / 'sh/start_train_synapse.sh')],
                                # 设置env（env）：计算或取得 dict(self.env, MOCK_SLEEP='3', SEED='44'),，供当前 test_single_launch_stays_background 中的后续语句使用。
                                env=dict(self.env, MOCK_SLEEP='3', SEED='44'),
                                # 设置capture_output（capture_output）：计算或取得 True, text=True, check=True, timeout=10)，供当前 test_single_launch_stays_background 中的后续语句使用。
                                capture_output=True, text=True, check=True, timeout=10)
        # 调用 self.assertIn，执行当前 test_single_launch_stays_background 所需的操作；参数决定处理对象和行为。
        self.assertIn('Background process started', result.stdout)
        # 调用 self.assertIn，执行当前 test_single_launch_stays_background 所需的操作；参数决定处理对象和行为。
        self.assertIn('PID_FILE=', result.stdout)
        # 调用 self.assertFalse，执行当前 test_single_launch_stays_background 所需的操作；参数决定处理对象和行为。
        self.assertFalse(any(x['event'] == 'END' for x in self.events()))
        # 调用 self.until，执行当前 test_single_launch_stays_background 所需的操作；参数决定处理对象和行为。
        self.until(lambda: any(x['event'] == 'END' for x in self.events()))

    # 定义 test_train_test_serial 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_train_test_serial(self):
        # 遍历 ('synapse', 'acdc', 'polyp')，每次将当前元素绑定给 family，然后执行循环体。
        for family in ('synapse', 'acdc', 'polyp'):
            # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
            self.trace.unlink(missing_ok=True)
            # 设置events（events）：计算或取得 self.wait_result(self.launch(family, [2222, 3407], QUEUE_MODE='train-test'), 0)，供当前 test_train_test_serial 中的后续语句使用。
            events = self.wait_result(self.launch(family, [2222, 3407], QUEUE_MODE='train-test'), 0)
            # 调用 self.assertEqual，执行当前 test_train_test_serial 所需的操作；参数决定处理对象和行为。
            self.assertEqual([(x['seed'], x['phase'], x['event']) for x in events],
                             [(str(seed), phase, event) for seed in (2222,3407)
                              for phase in ('train','test') for event in ('START','END')])
            # 检查条件 family != 'synapse'；仅条件成立时进入下方分支，否则继续检查后续分支。
            # 三个任务均支持训练Top-N；测试入口不应接收训练专用筛选参数。
            self.assertTrue(all('--'+family+'_topk_enabled' in x['args']
                                for x in events if x['phase'] == 'train'))
            self.assertFalse(any('topk' in arg for x in events if x['phase'] == 'test'
                                 for arg in x['args']))
            self.assertFalse(any(arg in ('--batch_size','--max_epochs','--base_lr','--lr','--img_size','--testsize')
                                 for x in events if x['phase'] == 'test' for arg in x['args']))

    # 定义 test_test_failure_stops_queue 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_test_failure_stops_queue(self):
        # 设置events（events）：计算或取得 self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',，供当前 test_test_failure_stops_queue 中的后续语句使用。
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              # 设置MOCK_FAIL_PHASE（MOCK_FAIL_PHASE）：计算或取得 'test:1'), 7)，供当前 test_test_failure_stops_queue 中的后续语句使用。
                                              MOCK_FAIL_PHASE='test:1'), 7)
        # 调用 self.assertEqual，执行当前 test_test_failure_stops_queue 所需的操作；参数决定处理对象和行为。
        self.assertEqual([(x['phase'], x['seed']) for x in events],
                         [('train','1'),('train','1'),('test','1'),('test','1')])

    # 定义 test_train_failure_skips_test 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_train_failure_skips_test(self):
        # 设置events（events）：计算或取得 self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',，供当前 test_train_failure_skips_test 中的后续语句使用。
        events = self.wait_result(self.launch('synapse', [1,2], QUEUE_MODE='train-test',
                                              # 设置MOCK_FAIL_PHASE（MOCK_FAIL_PHASE）：计算或取得 'train:1'), 7)，供当前 test_train_failure_skips_test 中的后续语句使用。
                                              MOCK_FAIL_PHASE='train:1'), 7)
        # 调用 self.assertEqual，执行当前 test_train_failure_skips_test 所需的操作；参数决定处理对象和行为。
        self.assertEqual([x['phase'] for x in events], ['train','train'])

    # 同一GPU、同一数据集、相同seed的两个独立队列必须真正重叠执行。
    def test_same_gpu_same_seed_queues_overlap(self):
        first = self.launch('synapse', [2222, 2222], MOCK_SLEEP='3')
        self.until(lambda: any(e['queue'] == first['QUEUE_ID'] and e['event'] == 'START'
                               for e in self.events()))
        second = self.launch('synapse', [2222, 2222], MOCK_SLEEP='3')
        self.assertNotEqual(first['QUEUE_ID'], second['QUEUE_ID'])
        self.assertNotEqual(first['QUEUE_LOG'], second['QUEUE_LOG'])
        self.assertNotEqual(first['QUEUE_PID'], second['QUEUE_PID'])
        # 在首个任务结束前，第二个队列已启动，不是等待同卡锁释放后才运行。
        self.until(lambda: any(e['queue'] == second['QUEUE_ID'] and e['event'] == 'START'
                               for e in self.events()))
        events = self.events()
        first_end = next((i for i,e in enumerate(events)
                          if e['queue'] == first['QUEUE_ID'] and e['event'] == 'END'), len(events))
        second_start = next(i for i,e in enumerate(events)
                            if e['queue'] == second['QUEUE_ID'] and e['event'] == 'START')
        self.assertLess(second_start, first_end)
        self.wait_result(first, 0)
        self.wait_result(second, 0)
        events = self.events()
        for queue in (first, second):
            rows = [e for e in events if e['queue'] == queue['QUEUE_ID']]
            # 各队列内部仍严格串行，且使用同一物理GPU。
            self.assertEqual([(e['seed'],e['event']) for e in rows],
                             [('2222','START'),('2222','END')]*2)
            self.assertTrue(all(e['gpu'] == self.env['CUDA_DEVICE'] for e in rows))
        self.assertEqual(len(list((self.root/'mock_runs').glob('*/config.json'))), 4)

    # 取消一个队列时只通知其所属进程组，同GPU另一队列应继续正常执行。
    def test_cancel_one_same_gpu_queue(self):
        first = self.launch('synapse', [1, 2], MOCK_SLEEP='15')
        second = self.launch('acdc', [3, 4], MOCK_SLEEP='1')
        self.until(lambda: {e['queue'] for e in self.events() if e['event'] == 'START'}
                   == {first['QUEUE_ID'],second['QUEUE_ID']})
        os.kill(int(first['QUEUE_PID']), signal.SIGTERM)
        self.wait_result(first, 143)
        self.wait_result(second, 0)
        self.until(lambda: any(e['queue'] == first['QUEUE_ID'] and e['event'] == 'TERM'
                               for e in self.events()))
        rows = self.events()
        self.assertEqual([(e['seed'],e['event']) for e in rows if e['queue'] == first['QUEUE_ID']],
                         [('1','START'),('1','TERM')])
        self.assertEqual([(e['seed'],e['event']) for e in rows if e['queue'] == second['QUEUE_ID']],
                         [('3','START'),('3','END'),('4','START'),('4','END')])

    # 定义 test_explicit_test_queue 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_explicit_test_queue(self):
        # 调用 self.wait_result，执行当前 test_explicit_test_queue 所需的操作；参数决定处理对象和行为。
        self.wait_result(self.launch('synapse', [17]), 0)
        # 设置完整分割权重文件（checkpoint）：计算或取得 next((self.root/'mock_runs').glob('*/*.pth'))，供当前 test_explicit_test_queue 中的后续语句使用。
        checkpoint = next((self.root/'mock_runs').glob('*/*.pth'))
        # 设置mapping（mapping）：计算或取得 self.root/'checkpoints.tsv'，供当前 test_explicit_test_queue 中的后续语句使用。
        mapping = self.root/'checkpoints.tsv'
        # 调用 mapping.write_text，执行当前 test_explicit_test_queue 所需的操作；参数决定处理对象和行为。
        mapping.write_text('17\t'+str(checkpoint)+'\n')
        # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
        self.trace.unlink()
        # 设置events（events）：计算或取得 self.wait_result(self.launch('synapse', [17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)，供当前 test_explicit_test_queue 中的后续语句使用。
        events = self.wait_result(self.launch('synapse', [17], QUEUE_MODE='test', CHECKPOINT_MAP=str(mapping)), 0)
        # 调用 self.assertEqual，执行当前 test_explicit_test_queue 所需的操作；参数决定处理对象和行为。
        self.assertEqual([(x['phase'], x['event']) for x in events], [('test','START'),('test','END')])

# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 调用 unittest.main，执行当前 test_explicit_test_queue 所需的操作；参数决定处理对象和行为。
    unittest.main()
