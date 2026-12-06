"""Synapse在线Top-N：只按Dice降序，严格超过末位才入榜，同分早轮优先。"""
# 导入 math，使后续代码可以访问对应库的接口。
import math
# 从 decimal 引入 Decimal，供本文件的synapse_candidate_selection.py逻辑调用。
from decimal import Decimal

# 定义 validate_topk_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def validate_topk_config(enabled, size, threshold_percent):
    # 检查条件 isinstance(enabled, bool) or enabled not in (0, 1)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if isinstance(enabled, bool) or enabled not in (0, 1):
        # 显式抛出异常 ValueError("synapse_topk_enabled must be 0 or 1")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    # 检查条件 enabled == 0；仅条件成立时进入下方分支，否则继续检查后续分支。
    if enabled == 0:
        # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
        return
    # 检查条件 isinstance(size, bool) or not isinstance(size, int) or size < 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        # 显式抛出异常 ValueError("synapse_topk_size must be positive")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("synapse_topk_size must be positive")
    # 检查条件 not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        # 显式抛出异常 ValueError("synapse_topk_dice_threshold must be in [0,100]")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("synapse_topk_dice_threshold must be in [0,100]")

# 定义 should_enter_topk 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def should_enter_topk(dice, board, size, threshold_percent):
    # 调用 validate_topk_config，执行当前 should_enter_topk 所需的操作；参数决定处理对象和行为。
    validate_topk_config(1, size, threshold_percent)
    # 检查条件 not math.isfinite(dice) or not 0 <= dice <= 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        # 结束当前函数并将 False 返回调用者，作为后续计算或判断的输入。
        return False
    # 检查条件 Decimal(str(dice)) * 100 < Decimal(str(threshold_percent))；仅条件成立时进入下方分支，否则继续检查后续分支。
    if Decimal(str(dice)) * 100 < Decimal(str(threshold_percent)):
        # 结束当前函数并将 False 返回调用者，作为后续计算或判断的输入。
        return False
    # 结束当前函数并将 len(board) < size or dice > min(row["rank_dice"] for row in board) 返回调用者，作为后续计算或判断的输入。
    return len(board) < size or dice > min(row["rank_dice"] for row in board)

# 定义 add_topk_entry 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def add_topk_entry(board, entry, size):
    # 设置ranked（ranked）：计算或取得 sorted([*board, entry], key=lambda row: (-row["rank_dice"], row["epoch"]))，供当前 add_topk_entry 中的后续语句使用。
    ranked = sorted([*board, entry], key=lambda row: (-row["rank_dice"], row["epoch"]))
    # 结束当前函数并将 ranked[:size], ranked[size:] 返回调用者，作为后续计算或判断的输入。
    return ranked[:size], ranked[size:]

# 定义 candidate_checkpoint_name 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def candidate_checkpoint_name(epoch, dice, hd95):
    # 检查条件 epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
        # 显式抛出异常 ValueError("Invalid epoch or Dice")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Invalid epoch or Dice")
    # 检查条件 math.isinf(hd95) or hd95 < 0；仅条件成立时进入下方分支，否则继续检查后续分支。
    if math.isinf(hd95) or hd95 < 0:
        # 显式抛出异常 ValueError("Invalid HD95")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Invalid HD95")
    # 结束当前函数并将 "epoch_{:03d}_dice_{:.2f}_hd95_{:.2f}.pth".format(epoch, dice * 100, hd95) 返回调用者，作为后续计算或判断的输入。
    return "epoch_{:03d}_dice_{:.2f}_hd95_{:.2f}.pth".format(epoch, dice * 100, hd95)


SYNAPSE_ORGAN_SHORT = ('Aorta','GB','KL','KR','Liver','PC','SP','SM')

def evaluated_checkpoint_name(epoch, metrics, prefix='epoch'):
    if metrics['cases'] != 12 or len(metrics['per_class']) != 8:
        raise ValueError('Expected 12 cases and 8 foreground organs')
    base = candidate_checkpoint_name(epoch, metrics['mean_dice'], metrics['mean_hd95'])[:-4]
    if prefix != 'epoch':
        base = prefix + '_' + base
    fields = []
    for name, values in zip(SYNAPSE_ORGAN_SHORT, metrics['per_class']):
        dice = float(values[0])
        if not math.isfinite(dice) or not 0 <= dice <= 1:
            raise ValueError('Invalid organ Dice: ' + name)
        fields.append('{}{:.2f}'.format(name, dice*100))
    return base + '_' + '_'.join(fields) + '.pth'
