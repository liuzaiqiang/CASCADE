"""在线Top-N：Polyp删除淘汰权重，ACDC保留历史权重；两者保留历史指标。"""
import json
import math
import os
from pathlib import Path

from utils.synapse_candidate_selection import add_topk_entry, should_enter_topk


def validate_polyp_topk(enabled, size, threshold):
    if enabled not in (0, 1):
        raise ValueError("polyp_topk_enabled must be 0 or 1")
    if not isinstance(size, int) or size < 1:
        raise ValueError("polyp_topk_size must be positive")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("polyp_topk_dice_threshold must be in [0,100]")


def atomic_checkpoint(save, path):
    """save(path)写同目录临时文件，成功后原子替换；失败不破坏已有权重。"""
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        save(str(tmp))
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


class ArchivedTopN:
    def __init__(self, root, size, threshold, selection_split, family="polyp", ranking_metric="sample_weighted_soft_dice"):
        validate_polyp_topk(1, size, threshold)
        if family not in ("polyp", "acdc"):
            raise ValueError("Unsupported archive family")
        self.family = family
        self.retain_evicted = family == 'acdc'
        self.ranking_metric = ranking_metric
        self.root = Path(root)
        self.size = size
        self.threshold = threshold
        self.selection_split = selection_split
        self.board = []
        self.write_manifest()

    def write_manifest(self):
        path = self.root / (self.family + "_topk_manifest.json")
        tmp = path.with_suffix(".json.tmp")
        payload = {"size": self.size, "dice_threshold_percent": self.threshold,
                   "ranking_metric": self.ranking_metric,
                   "selection_split": self.selection_split,
                   "retain_evicted_checkpoints": self.retain_evicted, "entries": self.board}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(str(tmp), str(path))

    def append(self, filename, row):
        with (self.root / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

    def observe(self, epoch, dice, train_loss, dataset_metrics, save):
        dice = float(dice)
        if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
            raise ValueError("Invalid epoch or selection Dice")
        row = {"epoch": int(epoch), "rank_dice": dice,
               "mean_train_loss": float(train_loss) if math.isfinite(train_loss) else None,
               "selection_split": self.selection_split,
               "dataset_metrics": dataset_metrics}
        admitted = should_enter_topk(dice, self.board, self.size, self.threshold)
        if not admitted:
            self.append(self.family + "_epoch_metrics.jsonl", dict(row, admitted=False))
            return None
        name = "epoch_{:03d}_dice_{:.2f}.pth".format(epoch, dice * 100)
        entry = dict(row, checkpoint=name)
        if (self.root / name).exists():
            raise FileExistsError(str(self.root / name))
        new_board, evicted = add_topk_entry(self.board, entry, self.size)
        atomic_checkpoint(save, self.root / name)
        event = dict(entry, rank_on_entry=new_board.index(entry) + 1,
                     evicted_checkpoints=[item["checkpoint"] for item in evicted],
                     retain_evicted_checkpoints=self.retain_evicted)
        self.append(self.family + "_topk_history.jsonl", event)
        self.board = new_board
        self.write_manifest()
        # 先成功保存新候选并发布榜单，再删除当前实验明确淘汰的旧候选。
        # 不扫描目录、不删除全局best/last，不触碰其他实验。
        if not self.retain_evicted:
            for item in evicted:
                (self.root / item["checkpoint"]).unlink()
        self.append(self.family + "_epoch_metrics.jsonl", dict(event, admitted=True))
        return event


# 保持Polyp原接口及日志文件名兼容。
PolypTopN = ArchivedTopN


def save_best_if_improved(dice, previous_best, save, path):
    """独立于Top-N门槛，仅按有效Dice严格刷新全局best。"""
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid validation Dice")
    if dice <= previous_best:
        return False
    atomic_checkpoint(save, path)
    return True


def is_archived_candidate(path):
    path = Path(path)
    history = path.parent / "polyp_topk_history.jsonl"
    if not history.is_file() or not path.is_file():
        return False
    with history.open(encoding="utf-8") as stream:
        return any(json.loads(line).get("checkpoint") == path.name for line in stream if line.strip())
