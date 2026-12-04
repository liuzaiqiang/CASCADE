"""Synapse在线Top-N规则：Dice最大或训练epoch平均Loss最小，严格比较，早轮优先。"""
import math
from decimal import Decimal

def validate_topk_config(enabled, size, threshold_percent, selection_metric="dice"):
    if selection_metric not in ("dice", "loss"):
        raise ValueError("selection_metric must be dice or loss")
    if isinstance(enabled, bool) or enabled not in (0, 1):
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    if enabled == 0:
        return
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("synapse_topk_size must be positive")
    if not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        raise ValueError("synapse_topk_dice_threshold must be in [0,100]")

def should_enter_topk(dice, board, size, threshold_percent, selection_metric="dice", loss=None):
    validate_topk_config(1, size, threshold_percent, selection_metric)
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        return False
    if selection_metric == "loss":
        # Loss模式不受测试Dice门槛约束，否则仍由测试数据决定候选资格。
        if loss is None or not math.isfinite(loss) or loss < 0:
            return False
        return len(board) < size or loss < max(row["rank_loss"] for row in board)
    if Decimal(str(dice)) * 100 < Decimal(str(threshold_percent)):
        return False
    return len(board) < size or dice > min(row["rank_dice"] for row in board)

def add_topk_entry(board, entry, size, selection_metric="dice"):
    if selection_metric not in ("dice", "loss"):
        raise ValueError("Invalid selection metric")
    ranked = sorted([*board, entry], key=lambda row: ((row["rank_loss"] if selection_metric == "loss" else -row["rank_dice"]), row["epoch"]))
    return ranked[:size], ranked[size:]

def candidate_checkpoint_name(epoch, dice, hd95):
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid epoch or Dice")
    if math.isinf(hd95) or hd95 < 0:
        raise ValueError("Invalid HD95")
    return "epoch_{:03d}_dice_{:.2f}_hd95_{:.2f}.pth".format(epoch, dice * 100, hd95)
