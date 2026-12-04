"""在线Top-N：Polyp和ACDC均删除淘汰权重，仅保留当前榜单和历史指标。"""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 math，使后续代码可以访问对应库的接口。
import math
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的polyp_candidate_selection.py逻辑调用。
from pathlib import Path

# 从 utils.synapse_candidate_selection 引入 add_topk_entry, should_enter_topk，供本文件的polyp_candidate_selection.py逻辑调用。
from utils.synapse_candidate_selection import add_topk_entry, should_enter_topk


# 定义 validate_polyp_topk 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def validate_polyp_topk(enabled, size, threshold):
    # 检查条件 enabled not in (0, 1)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if enabled not in (0, 1):
        # 显式抛出异常 ValueError("polyp_topk_enabled must be 0 or 1")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("polyp_topk_enabled must be 0 or 1")
    # 检查条件 not isinstance(size, int) or size < 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not isinstance(size, int) or size < 1:
        # 显式抛出异常 ValueError("polyp_topk_size must be positive")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("polyp_topk_size must be positive")
    # 检查条件 not math.isfinite(threshold) or not 0 <= threshold <= 100；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        # 显式抛出异常 ValueError("polyp_topk_dice_threshold must be in [0,100]")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("polyp_topk_dice_threshold must be in [0,100]")


# 定义 atomic_checkpoint 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def atomic_checkpoint(save, path):
    """save(path)写同目录临时文件，成功后原子替换；失败不破坏已有权重。"""
    # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    path = Path(path)
    # 设置tmp（tmp）：计算或取得 path.with_name("." + path.name + ".tmp")，供当前 atomic_checkpoint 中的后续语句使用。
    tmp = path.with_name("." + path.name + ".tmp")
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 调用 save，执行当前 atomic_checkpoint 所需的操作；参数决定处理对象和行为。
        save(str(tmp))
        # 调用 os.replace，执行当前 atomic_checkpoint 所需的操作；参数决定处理对象和行为。
        os.replace(str(tmp), str(path))
    # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
    finally:
        # 检查条件 tmp.exists()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if tmp.exists():
            # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
            tmp.unlink()


# 定义 ArchivedTopN 类；将相关状态与操作封装为可复用对象。
class ArchivedTopN:
    # 定义 __init__ 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def __init__(self, root, size, threshold, selection_split, family="polyp", ranking_metric="sample_weighted_soft_dice"):
        # 调用 validate_polyp_topk，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        validate_polyp_topk(1, size, threshold)
        # 检查条件 family not in ("polyp", "acdc")；仅条件成立时进入下方分支，否则继续检查后续分支。
        if family not in ("polyp", "acdc"):
            # 显式抛出异常 ValueError("Unsupported archive family")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Unsupported archive family")
        # 设置self.family（self.family）：计算或取得 family，供当前 __init__ 中的后续语句使用。
        self.family = family
        # 设置self.ranking_metric（self.ranking_metric）：计算或取得 ranking_metric，供当前 __init__ 中的后续语句使用。
        self.ranking_metric = ranking_metric
        # 设置self.root（self.root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        self.root = Path(root)
        # 设置self.size（self.size）：计算或取得 size，供当前 __init__ 中的后续语句使用。
        self.size = size
        # 设置self.threshold（self.threshold）：计算或取得 threshold，供当前 __init__ 中的后续语句使用。
        self.threshold = threshold
        # 设置self.selection_split（self.selection_split）：计算或取得 selection_split，供当前 __init__ 中的后续语句使用。
        self.selection_split = selection_split
        # 设置self.board（self.board）：计算或取得 []，供当前 __init__ 中的后续语句使用。
        self.board = []
        # 调用 self.write_manifest，执行当前 __init__ 所需的操作；参数决定处理对象和行为。
        self.write_manifest()

    # 定义 write_manifest 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def write_manifest(self):
        # 设置文件路径（path）：计算或取得 self.root / (self.family + "_topk_manifest.json")，供当前 write_manifest 中的后续语句使用。
        path = self.root / (self.family + "_topk_manifest.json")
        # 设置tmp（tmp）：计算或取得 path.with_suffix(".json.tmp")，供当前 write_manifest 中的后续语句使用。
        tmp = path.with_suffix(".json.tmp")
        # 设置payload（payload）：初始化容器，随后按需要填充数据或记录。
        payload = {"size": self.size, "dice_threshold_percent": self.threshold,
                   "ranking_metric": self.ranking_metric,
                   "selection_split": self.selection_split,
                   "retain_evicted_checkpoints": False, "entries": self.board}
        # 调用 tmp.write_text，执行当前 write_manifest 所需的操作；参数决定处理对象和行为。
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        # 调用 os.replace，执行当前 write_manifest 所需的操作；参数决定处理对象和行为。
        os.replace(str(tmp), str(path))

    # 定义 append 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def append(self, filename, row):
        # 进入上下文 (self.root / filename).open("a", encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
        with (self.root / filename).open("a", encoding="utf-8") as stream:
            # 调用 stream.write，执行当前 append 所需的操作；参数决定处理对象和行为。
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            # 调用 stream.flush，执行当前 append 所需的操作；参数决定处理对象和行为。
            stream.flush()

    # 定义 observe 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def observe(self, epoch, dice, train_loss, dataset_metrics, save):
        # 设置Dice指标（dice）：计算或取得 float(dice)，供当前 observe 中的后续语句使用。
        dice = float(dice)
        # 检查条件 epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1；仅条件成立时进入下方分支，否则继续检查后续分支。
        if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
            # 显式抛出异常 ValueError("Invalid epoch or selection Dice")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Invalid epoch or selection Dice")
        # 设置row（row）：初始化容器，随后按需要填充数据或记录。
        row = {"epoch": int(epoch), "rank_dice": dice,
               "mean_train_loss": float(train_loss) if math.isfinite(train_loss) else None,
               "selection_split": self.selection_split,
               "dataset_metrics": dataset_metrics}
        # 设置admitted（admitted）：计算或取得 should_enter_topk(dice, self.board, self.size, self.threshold)，供当前 observe 中的后续语句使用。
        admitted = should_enter_topk(dice, self.board, self.size, self.threshold)
        # 检查条件 not admitted；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not admitted:
            # 将本次结果追加到 self，保留现有列表记录供后续汇总。
            self.append(self.family + "_epoch_metrics.jsonl", dict(row, admitted=False))
            # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
            return None
        # 设置name（name）：计算或取得 "epoch_{:03d}_dice_{:.2f}.pth".format(epoch, dice * 100)，供当前 observe 中的后续语句使用。
        name = "epoch_{:03d}_dice_{:.2f}.pth".format(epoch, dice * 100)
        # 设置entry（entry）：计算或取得 dict(row, checkpoint=name)，供当前 observe 中的后续语句使用。
        entry = dict(row, checkpoint=name)
        # 检查条件 (self.root / name).exists()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if (self.root / name).exists():
            # 显式抛出异常 FileExistsError(str(self.root / name))，停止当前无效流程，保留报错信息供排查。
            raise FileExistsError(str(self.root / name))
        # 设置new_board, evicted（new_board, evicted）：计算或取得 add_topk_entry(self.board, entry, self.size)，供当前 observe 中的后续语句使用。
        new_board, evicted = add_topk_entry(self.board, entry, self.size)
        # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
        atomic_checkpoint(save, self.root / name)
        # 设置event（event）：计算或取得 dict(entry, rank_on_entry=new_board.index(entry) + 1,，供当前 observe 中的后续语句使用。
        event = dict(entry, rank_on_entry=new_board.index(entry) + 1,
                     # 设置evicted_checkpoints（evicted_checkpoints）：计算或取得 [item["checkpoint"] for item in evicted],，供当前 observe 中的后续语句使用。
                     evicted_checkpoints=[item["checkpoint"] for item in evicted],
                     # 设置retain_evicted_checkpoints（retain_evicted_checkpoints）：计算或取得 False)，供当前 observe 中的后续语句使用。
                     retain_evicted_checkpoints=False)
        # 将本次结果追加到 self，保留现有列表记录供后续汇总。
        self.append(self.family + "_topk_history.jsonl", event)
        # 设置self.board（self.board）：计算或取得 new_board，供当前 observe 中的后续语句使用。
        self.board = new_board
        # 调用 self.write_manifest，执行当前 observe 所需的操作；参数决定处理对象和行为。
        self.write_manifest()
        # 先成功保存新候选并发布榜单，再删除当前实验明确淘汰的旧候选。
        # 不扫描目录、不删除全局best/last，不触碰其他实验。
        # 遍历 evicted，每次将当前元素绑定给 item，然后执行循环体。
        for item in evicted:
            # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
            (self.root / item["checkpoint"]).unlink()
        # 将本次结果追加到 self，保留现有列表记录供后续汇总。
        self.append(self.family + "_epoch_metrics.jsonl", dict(event, admitted=True))
        # 结束当前函数并将 event 返回调用者，作为后续计算或判断的输入。
        return event


# 保持Polyp原接口及日志文件名兼容。
# 设置PolypTopN（PolypTopN）：计算或取得 ArchivedTopN，供当前 observe 中的后续语句使用。
PolypTopN = ArchivedTopN


# 定义 save_best_if_improved 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def save_best_if_improved(dice, previous_best, save, path):
    """独立于Top-N门槛，仅按有效Dice严格刷新全局best。"""
    # 检查条件 not math.isfinite(dice) or not 0 <= dice <= 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        # 显式抛出异常 ValueError("Invalid validation Dice")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Invalid validation Dice")
    # 检查条件 dice <= previous_best；仅条件成立时进入下方分支，否则继续检查后续分支。
    if dice <= previous_best:
        # 结束当前函数并将 False 返回调用者，作为后续计算或判断的输入。
        return False
    # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
    atomic_checkpoint(save, path)
    # 结束当前函数并将 True 返回调用者，作为后续计算或判断的输入。
    return True


# 定义 is_archived_candidate 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def is_archived_candidate(path):
    # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    path = Path(path)
    # 设置history（history）：计算或取得 path.parent / "polyp_topk_history.jsonl"，供当前 is_archived_candidate 中的后续语句使用。
    history = path.parent / "polyp_topk_history.jsonl"
    # 检查条件 not history.is_file() or not path.is_file()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not history.is_file() or not path.is_file():
        # 结束当前函数并将 False 返回调用者，作为后续计算或判断的输入。
        return False
    # 进入上下文 history.open(encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
    with history.open(encoding="utf-8") as stream:
        # 结束当前函数并将 any(json.loads(line).get("checkpoint") == path.name for line in stream if line.strip()) 返回调用者，作为后续计算或判断的输入。
        return any(json.loads(line).get("checkpoint") == path.name for line in stream if line.strip())
