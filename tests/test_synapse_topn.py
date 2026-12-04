"""CPU合成回归测试，不读取数据集，不启动真实训练。python -m unittest discover -s tests -p test_synapse_topn.py"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from utils.synapse_candidate_selection import (should_enter_topk, add_topk_entry,
                                               candidate_checkpoint_name, validate_topk_config)
from utils.read_only_evaluation import read_only_evaluation
from utils.synapse_metrics import summarize_volume_metrics

class TopNTests(unittest.TestCase):
    def test_threshold_and_names(self):
        self.assertFalse(should_enter_topk(.838999, [], 6, 83.9))
        self.assertTrue(should_enter_topk(.839, [], 6, 83.9))
        self.assertEqual(candidate_checkpoint_name(87, .812345, 19.1234),
                         'epoch_087_dice_81.23_hd95_19.12.pth')
        self.assertTrue(candidate_checkpoint_name(1, .1, float('nan')).endswith('_hd95_nan.pth'))
        with self.assertRaises(ValueError):
            validate_topk_config(1, 0, 0)
        with self.assertRaises(ValueError):
            validate_topk_config(1, 6, 101)

    def test_loss_ranking(self):
        board = []
        for epoch, loss, dice in [(1, .8, .9), (2, .6, .7), (3, .7, .95), (4, .6, .99), (5, .5, .4)]:
            if should_enter_topk(dice, board, 2, 99, 'loss', loss):
                board, _ = add_topk_entry(board, {'epoch': epoch, 'rank_loss': loss, 'rank_dice': dice}, 2, 'loss')
        self.assertEqual([x['epoch'] for x in board], [5, 2])
        self.assertFalse(should_enter_topk(.99, board, 2, 0, 'loss', .6))
        self.assertFalse(should_enter_topk(.99, board, 2, 0, 'loss', float('nan')))

    def test_300_epoch_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board, history = [], []
            for epoch in range(1, 301):
                score = .8 if epoch <= 6 else .8 + ((epoch * 37) % 101) / 10000
                if not should_enter_topk(score, board, 6, 0):
                    continue
                name = candidate_checkpoint_name(epoch, score, 12.345)
                (root / name).write_bytes(b'mock')
                row = {'epoch': epoch, 'rank_dice': score, 'checkpoint': name}
                history.append(row)
                board, evicted = add_topk_entry(board, row, 6)
                for item in evicted:
                    (root / item['checkpoint']).unlink()
            self.assertEqual(board, sorted(history, key=lambda x: (-x['rank_dice'], x['epoch']))[:6])
            self.assertEqual({p.name for p in root.glob('*.pth')}, {e['checkpoint'] for e in board})
            self.assertFalse(should_enter_topk(board[-1]['rank_dice'], board, 6, 0))

    def test_read_only_evaluation(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1),
                                    torch.nn.BatchNorm2d(2), torch.nn.Dropout(.2))
        model.train()
        x = torch.randn(2, 1, 8, 8)
        model(x).sum().backward()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        grads = [p.grad.clone() for p in model.parameters()]
        with read_only_evaluation(model):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.training)
            self.assertFalse(model[1].training)
            self.assertFalse(model(x).requires_grad)
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
        self.assertTrue(all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads)))
        with self.assertRaisesRegex(RuntimeError, 'modified parameter'):
            with read_only_evaluation(model):
                next(model.parameters()).add_(1)
        with self.assertRaisesRegex(RuntimeError, 'modified buffer'):
            with read_only_evaluation(model):
                model[1].running_mean.add_(1)

    def test_metric_aggregation(self):
        values = np.array([[[.8, 10, .7, 2], [1, np.nan, 1, np.nan]],
                           [[.6, 20, .5, 4], [0, 30, 0, 6]]])
        _, mean, counts = summarize_volume_metrics(values, 3)
        np.testing.assert_allclose(mean, [.6, 22.5, .55, 4.5])
        self.assertEqual(counts.tolist(), [[2,2,2,2],[2,1,2,1]])

if __name__ == '__main__':
    unittest.main()
