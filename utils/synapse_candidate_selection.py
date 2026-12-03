"""在线Top-N纯规则：按基础Dice排名，不按HD95或文件名排序。"""
import math
from decimal import Decimal

def validate_topk_config(enabled, size, threshold_percent):
    if isinstance(enabled, bool) or enabled not in (0, 1):
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    if enabled == 0:
        return
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("synapse_topk_size must be positive")
    if not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        raise ValueError("synapse_topk_dice_threshold must be in [0,100]")

def should_enter_topk(dice, board, size, threshold_percent):
    validate_topk_config(1, size, threshold_percent)
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        return False
    if Decimal(str(dice)) * 100 < Decimal(str(threshold_percent)):
        return False
    return len(board) < size or dice > min(row["rank_dice"] for row in board)

def add_topk_entry(board, entry, size):
    ranked = sorted([*board, entry], key=lambda row: (-row["rank_dice"], row["epoch"]))
    return ranked[:size], ranked[size:]

def candidate_checkpoint_name(epoch, dice, hd95):
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid epoch or Dice")
    # 空表面导致HD95未定义时明确写nan，不虚构距离。正常有限值保留四位小数。
    if math.isinf(hd95) or hd95 < 0:
        raise ValueError("Invalid HD95")
    return "epoch_{:03d}_dice_{:.4f}_hd95_{:.4f}.pth".format(epoch, dice * 100, hd95)
