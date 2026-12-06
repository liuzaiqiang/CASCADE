"""CPU合成回归测试，不读取数据集，不启动真实训练。python -m unittest discover -s tests -p test_synapse_topn.py"""
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 导入 unittest，使后续代码可以访问对应库的接口。
import unittest
# 从 pathlib 引入 Path，供本文件的test_synapse_topn.py逻辑调用。
from pathlib import Path
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 从 utils.synapse_candidate_selection 引入 (should_enter_topk, add_topk_entry,，供本文件的test_synapse_topn.py逻辑调用。
from utils.synapse_candidate_selection import (should_enter_topk, add_topk_entry,
                                               candidate_checkpoint_name, validate_topk_config)
# 从 utils.read_only_evaluation 引入 read_only_evaluation，供本文件的test_synapse_topn.py逻辑调用。
from utils.read_only_evaluation import read_only_evaluation
# 从 utils.synapse_metrics 引入 summarize_volume_metrics，供本文件的test_synapse_topn.py逻辑调用。
from utils.synapse_metrics import summarize_volume_metrics

# 定义 TopNTests 类，继承 unittest.TestCase；将相关状态与操作封装为可复用对象。
class TopNTests(unittest.TestCase):
    # 定义 test_threshold_and_names 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_threshold_and_names(self):
        # 调用 self.assertFalse，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
        self.assertFalse(should_enter_topk(.838999, [], 6, 83.9))
        # 调用 self.assertTrue，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
        self.assertTrue(should_enter_topk(.839, [], 6, 83.9))
        # 调用 self.assertEqual，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
        self.assertEqual(candidate_checkpoint_name(87, .812345, 19.1234),
                         'epoch_087_dice_81.23_hd95_19.12.pth')
        # 调用 self.assertTrue，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
        self.assertTrue(candidate_checkpoint_name(1, .1, float('nan')).endswith('_hd95_nan.pth'))
        # 进入上下文 self.assertRaises(ValueError)；退出时由上下文管理器负责释放资源或恢复状态。
        with self.assertRaises(ValueError):
            # 调用 validate_topk_config，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
            validate_topk_config(1, 0, 0)
        # 进入上下文 self.assertRaises(ValueError)；退出时由上下文管理器负责释放资源或恢复状态。
        with self.assertRaises(ValueError):
            # 调用 validate_topk_config，执行当前 test_threshold_and_names 所需的操作；参数决定处理对象和行为。
            validate_topk_config(1, 6, 101)

    # 定义 test_300_epoch_simulation 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_evaluated_filename(self):
        from utils.synapse_candidate_selection import evaluated_checkpoint_name
        metrics = dict(cases=12, mean_dice=.8, mean_hd95=19.12,
                       per_class=[[.81+i*.01, 0, 0, 0] for i in range(8)])
        self.assertEqual(evaluated_checkpoint_name(87, metrics),
            'epoch_087_dice_80.00_hd95_19.12_Aorta81.00_GB82.00_KL83.00_KR84.00_Liver85.00_PC86.00_SP87.00_SM88.00.pth')
        self.assertTrue(evaluated_checkpoint_name(87, metrics, 'last').startswith('last_epoch_087_'))
        metrics['cases'] = 11
        with self.assertRaises(ValueError):
            evaluated_checkpoint_name(87, metrics)

    def test_300_epoch_simulation(self):
        # 进入上下文 tempfile.TemporaryDirectory() as directory；退出时由上下文管理器负责释放资源或恢复状态。
        with tempfile.TemporaryDirectory() as directory:
            # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
            root = Path(directory)
            # 设置board, history（board, history）：计算或取得 [], []，供当前 test_300_epoch_simulation 中的后续语句使用。
            board, history = [], []
            # 遍历 range(1, 301)，每次将当前元素绑定给 epoch，然后执行循环体。
            for epoch in range(1, 301):
                # 设置score（score）：计算或取得 .8 if epoch <= 6 else .8 + ((epoch * 37) % 101) / 10000，供当前 test_300_epoch_simulation 中的后续语句使用。
                score = .8 if epoch <= 6 else .8 + ((epoch * 37) % 101) / 10000
                # 检查条件 not should_enter_topk(score, board, 6, 0)；仅条件成立时进入下方分支，否则继续检查后续分支。
                if not should_enter_topk(score, board, 6, 0):
                    # 跳过当前循环剩余步骤，直接处理下一个元素。
                    continue
                # 设置name（name）：计算或取得 candidate_checkpoint_name(epoch, score, 12.345)，供当前 test_300_epoch_simulation 中的后续语句使用。
                name = candidate_checkpoint_name(epoch, score, 12.345)
                (root / name).write_bytes(b'mock')
                # 设置row（row）：初始化容器，随后按需要填充数据或记录。
                row = {'epoch': epoch, 'rank_dice': score, 'checkpoint': name}
                # 将本次结果追加到 history，保留现有列表记录供后续汇总。
                history.append(row)
                # 设置board, evicted（board, evicted）：计算或取得 add_topk_entry(board, row, 6)，供当前 test_300_epoch_simulation 中的后续语句使用。
                board, evicted = add_topk_entry(board, row, 6)
                # 遍历 evicted，每次将当前元素绑定给 item，然后执行循环体。
                for item in evicted:
                    # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
                    (root / item['checkpoint']).unlink()
            # 调用 self.assertEqual，执行当前 test_300_epoch_simulation 所需的操作；参数决定处理对象和行为。
            self.assertEqual(board, sorted(history, key=lambda x: (-x['rank_dice'], x['epoch']))[:6])
            # 调用 self.assertEqual，执行当前 test_300_epoch_simulation 所需的操作；参数决定处理对象和行为。
            self.assertEqual({p.name for p in root.glob('*.pth')}, {e['checkpoint'] for e in board})
            # 调用 self.assertFalse，执行当前 test_300_epoch_simulation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(should_enter_topk(board[-1]['rank_dice'], board, 6, 0))

    # 定义 test_read_only_evaluation 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_read_only_evaluation(self):
        # 设置分割网络（model）：创建二维卷积层；参数依次控制输入/输出通道、卷积核及步长或填充等，实际空间形状由这些配置共同决定。
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1),
                                    # 调用 torch.nn.BatchNorm2d，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
                                    torch.nn.BatchNorm2d(2), torch.nn.Dropout(.2))
        # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
        model.train()
        # 设置当前特征张量（x）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        x = torch.randn(2, 1, 8, 8)
        # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
        model(x).sum().backward()
        # 设置before（before）：获取模型参数及持久缓冲区的状态字典，用于权重保存或核验。
        before = {key: value.clone() for key, value in model.state_dict().items()}
        # 设置grads（grads）：计算或取得 [p.grad.clone() for p in model.parameters()]，供当前 test_read_only_evaluation 中的后续语句使用。
        grads = [p.grad.clone() for p in model.parameters()]
        # 进入上下文 read_only_evaluation(model)；退出时由上下文管理器负责释放资源或恢复状态。
        with read_only_evaluation(model):
            # 调用 self.assertFalse，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(torch.is_grad_enabled())
            # 调用 self.assertFalse，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(model.training)
            # 调用 self.assertFalse，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(model[1].training)
            # 调用 self.assertFalse，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
            self.assertFalse(model(x).requires_grad)
        # 调用 self.assertTrue，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
        self.assertTrue(model.training)
        # 调用 self.assertTrue，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
        # 调用 self.assertTrue，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
        self.assertTrue(all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads)))
        # 进入上下文 self.assertRaisesRegex(RuntimeError, 'modified parameter')；退出时由上下文管理器负责释放资源或恢复状态。
        with self.assertRaisesRegex(RuntimeError, 'modified parameter'):
            # 进入上下文 read_only_evaluation(model)；退出时由上下文管理器负责释放资源或恢复状态。
            with read_only_evaluation(model):
                # 调用 next，执行当前 test_read_only_evaluation 所需的操作；参数决定处理对象和行为。
                next(model.parameters()).add_(1)
        # 进入上下文 self.assertRaisesRegex(RuntimeError, 'modified buffer')；退出时由上下文管理器负责释放资源或恢复状态。
        with self.assertRaisesRegex(RuntimeError, 'modified buffer'):
            # 进入上下文 read_only_evaluation(model)；退出时由上下文管理器负责释放资源或恢复状态。
            with read_only_evaluation(model):
                model[1].running_mean.add_(1)

    def test_transcascade_embedding_keeps_pretrained_parameters(self):
        """CPU regression: forward must preserve pretrained tensors and optimizer references."""
        from types import SimpleNamespace
        from lib.cnn_vit_backbone import Embeddings
        config = SimpleNamespace(patches={"size": (4, 4)}, hidden_size=8,
                                 transformer={"dropout_rate": 0.0})
        model = Embeddings(config, img_size=16)
        # 模拟预训练加载：写入非零位置编码及投影卷积参数。
        with torch.no_grad():
            model.position_embeddings.fill_(0.25)
            model.patch_embeddings.weight.fill_(0.1)
            model.patch_embeddings.bias.fill_(0.2)
        params = dict(model.named_parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = {name: p.detach().clone() for name, p in params.items()}
        x = torch.ones(2, 3, 16, 16)
        # 连续两次前向必须保留参数身份和值，且输出一致。
        y1, _ = model(x, 16)
        y2, _ = model(x, 16)
        self.assertTrue(torch.equal(y1, y2))
        for name, p in model.named_parameters():
            self.assertIs(p, params[name])
            self.assertTrue(torch.equal(p, before[name]))
        # 验证真实优化器能够更新这两个参数，而不是更新已被替换的旧引用。
        y2.square().mean().backward()
        for name in ("position_embeddings", "patch_embeddings.weight", "patch_embeddings.bias"):
            self.assertIsNotNone(params[name].grad)
            self.assertGreater(params[name].grad.abs().sum().item(), 0)
        optimizer.step()
        for name in ("position_embeddings", "patch_embeddings.weight", "patch_embeddings.bias"):
            self.assertFalse(torch.equal(params[name], before[name]))
        # 复现训练后进入评估的实际场景：评估必须保持参数与梯度不变。
        with read_only_evaluation(model):
            a, _ = model(x, 16)
            b, _ = model(x, 16)
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(model.training)
        for name, p in model.named_parameters():
            self.assertIs(p, params[name])

    # 定义 test_metric_aggregation 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def test_metric_aggregation(self):
        # 设置values（values）：计算或取得 np.array([[[.8, 10, .7, 2], [1, np.nan, 1, np.nan]],，供当前 test_metric_aggregation 中的后续语句使用。
        values = np.array([[[.8, 10, .7, 2], [1, np.nan, 1, np.nan]],
                           [[.6, 20, .5, 4], [0, 30, 0, 6]]])
        # 设置_, mean, counts（_, mean, counts）：计算或取得 summarize_volume_metrics(values, 3)，供当前 test_metric_aggregation 中的后续语句使用。
        _, mean, counts = summarize_volume_metrics(values, 3)
        # 调用 np.testing.assert_allclose，执行当前 test_metric_aggregation 所需的操作；参数决定处理对象和行为。
        np.testing.assert_allclose(mean, [.6, 22.5, .55, 4.5])
        # 调用 self.assertEqual，执行当前 test_metric_aggregation 所需的操作；参数决定处理对象和行为。
        self.assertEqual(counts.tolist(), [[2,2,2,2],[2,1,2,1]])

# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 调用 unittest.main，执行当前 test_metric_aggregation 所需的操作；参数决定处理对象和行为。
    unittest.main()
