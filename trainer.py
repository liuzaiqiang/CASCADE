# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 logging，使后续代码可以访问对应库的接口。
import logging
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 导入 time，使后续代码可以访问对应库的接口。
import time
# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 从 tqdm 引入 tqdm，供本文件的trainer.py逻辑调用。
from tqdm import tqdm

# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torch.nn as nn，使后续代码可以访问对应库的接口。
import torch.nn as nn
# 导入 torch.optim as optim，使后续代码可以访问对应库的接口。
import torch.optim as optim
# 从 tensorboardX 引入 SummaryWriter，供本文件的trainer.py逻辑调用。
from tensorboardX import SummaryWriter
# 从 torch.nn.modules.loss 引入 CrossEntropyLoss，供本文件的trainer.py逻辑调用。
from torch.nn.modules.loss import CrossEntropyLoss
# 从 torch.utils.data 引入 DataLoader，供本文件的trainer.py逻辑调用。
from torch.utils.data import DataLoader
# 从 torchvision 引入 transforms，供本文件的trainer.py逻辑调用。
from torchvision import transforms

# 从 utils.dataset_synapse 引入 Synapse_dataset, RandomGenerator，供本文件的trainer.py逻辑调用。
from utils.dataset_synapse import Synapse_dataset, RandomGenerator
# 从 utils.utils 引入 one_hot_encoder，供本文件的trainer.py逻辑调用。
from utils.utils import one_hot_encoder
# 从 utils.utils 引入 DiceLoss，供本文件的trainer.py逻辑调用。
from utils.utils import DiceLoss
# 从 utils.utils 引入 val_single_volume, test_single_volume，供本文件的trainer.py逻辑调用。
from utils.utils import val_single_volume, test_single_volume
# 从 utils.read_only_evaluation 引入 read_only_evaluation，供本文件的trainer.py逻辑调用。
from utils.read_only_evaluation import read_only_evaluation
# 从 utils.synapse_metrics 引入 summarize_volume_metrics，供本文件的trainer.py逻辑调用。
from utils.synapse_metrics import summarize_volume_metrics
# 从 utils.synapse_candidate_selection 引入 (should_enter_topk, add_topk_entry, candidate_checkpoint_name)，供本文件的trainer.py逻辑调用。
from utils.synapse_candidate_selection import (should_enter_topk, add_topk_entry, candidate_checkpoint_name)
# 导入 csv，使后续代码可以访问对应库的接口。
import csv
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 从 pathlib 引入 Path，供本文件的trainer.py逻辑调用。
from pathlib import Path

# 定义 evaluation_loader 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def evaluation_loader(args):
    # 设置dataset（dataset）：计算或取得 Synapse_dataset(base_dir=args.volume_path, split="test_vol",，供当前 evaluation_loader 中的后续语句使用。
    dataset = Synapse_dataset(base_dir=args.volume_path, split="test_vol",
                              # 设置list_dir（list_dir）：计算或取得 args.list_dir, nclass=args.num_classes)，供当前 evaluation_loader 中的后续语句使用。
                              list_dir=args.list_dir, nclass=args.num_classes)
    # 检查条件 len(dataset) != 12；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(dataset) != 12:
        # 显式抛出异常 ValueError("Expected 12 test_vol cases")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Expected 12 test_vol cases")
    # 独立随机生成器避免DataLoader迭代消耗训练的全局torch随机序列。
    # 设置generator（generator）：计算或取得 torch.Generator().manual_seed(args.seed)，供当前 evaluation_loader 中的后续语句使用。
    generator = torch.Generator().manual_seed(args.seed)
    # 结束当前函数并将 DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, generator=generator) 返回调用者，作为后续计算或判断的输入。
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, generator=generator)

# 定义 inference 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def inference(args, model, best_performance):
    # 设置loader（loader）：计算或取得 evaluation_loader(args)，供当前 inference 中的后续语句使用。
    loader = evaluation_loader(args)
    # 设置评估指标累计值（metric_list）：计算或取得 []，供当前 inference 中的后续语句使用。
    metric_list = []
    # 进入上下文 read_only_evaluation(model)；退出时由上下文管理器负责释放资源或恢复状态。
    with read_only_evaluation(model):
        # 遍历 tqdm(loader)，每次将当前元素绑定给 sample，然后执行循环体。
        for sample in tqdm(loader):
            # 设置result（result）：计算或取得 val_single_volume(sample["image"], sample["label"], model,，供当前 inference 中的后续语句使用。
            result = val_single_volume(sample["image"], sample["label"], model,
                                       # 设置classes（classes）：计算或取得 args.num_classes, patch_size=[args.img_size]*2,，供当前 inference 中的后续语句使用。
                                       classes=args.num_classes, patch_size=[args.img_size]*2,
                                       # 设置case（case）：计算或取得 sample["case_name"][0], z_spacing=args.z_spacing)，供当前 inference 中的后续语句使用。
                                       case=sample["case_name"][0], z_spacing=args.z_spacing)
            # 将本次结果追加到 metric_list，保留现有列表记录供后续汇总。
            metric_list.append(np.asarray(result))
            # 检查条件 args.smoke_test and args.max_valid_cases and len(metric_list) >= args.max_valid_cases；仅条件成立时进入下方分支，否则继续检查后续分支。
            if args.smoke_test and args.max_valid_cases and len(metric_list) >= args.max_valid_cases:
                # 终止当前循环，不再处理后续元素。
                break
    # 检查条件 not args.smoke_test and len(metric_list) != 12；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not args.smoke_test and len(metric_list) != 12:
        # 显式抛出异常 RuntimeError("Incomplete Dice evaluation")，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError("Incomplete Dice evaluation")
    # 设置当前评估Dice（performance）：按指定轴或整个数组聚合当前数值，得到后续损失、特征或指标计算使用的统计量。
    performance = float(np.mean(metric_list))
    # 检查条件 not np.isfinite(performance)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not np.isfinite(performance):
        # 显式抛出异常 FloatingPointError("Nonfinite selection Dice")，停止当前无效流程，保留报错信息供排查。
        raise FloatingPointError("Nonfinite selection Dice")
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("SYNAPSE_DICE_READ_ONLY cases=%d dice=%.6f previous_best=%.6f state=UNCHANGED",
                 # 调用 len，执行当前 inference 所需的操作；参数决定处理对象和行为。
                 len(metric_list), performance, best_performance)
    # 结束当前函数并将 performance 返回调用者，作为后续计算或判断的输入。
    return performance

# 定义 evaluate_full_metrics 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def evaluate_full_metrics(args, model, epoch):
    # 入榜候选专门重新完整推理12个病例；复用独立test_synapse同一个预测/指标函数。
    # 此处没有optimizer对象、没有loss.backward、没有checkpoint重载，也不导出NIfTI/PNG。
    # 检查条件 args.smoke_test；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.smoke_test:
        # 显式抛出异常 RuntimeError("Smoke runs cannot produce formal Top-N candidates")，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError("Smoke runs cannot produce formal Top-N candidates")
    # 设置case_metrics, per_case（case_metrics, per_case）：计算或取得 [], []，供当前 evaluate_full_metrics 中的后续语句使用。
    case_metrics, per_case = [], []
    # 进入上下文 read_only_evaluation(model)；退出时由上下文管理器负责释放资源或恢复状态。
    with read_only_evaluation(model):
        # 遍历 tqdm(evaluation_loader(args), desc="Top-N full evaluation")，每次将当前元素绑定给 sample，然后执行循环体。
        for sample in tqdm(evaluation_loader(args), desc="Top-N full evaluation"):
            # 设置case（case）：计算或取得 sample["case_name"][0]，供当前 evaluate_full_metrics 中的后续语句使用。
            case = sample["case_name"][0]
            # 设置result（result）：计算或取得 test_single_volume(sample["image"], sample["label"], model,，供当前 evaluate_full_metrics 中的后续语句使用。
            result = test_single_volume(sample["image"], sample["label"], model,
                                        # 设置classes（classes）：计算或取得 args.num_classes, patch_size=[args.img_size]*2,，供当前 evaluate_full_metrics 中的后续语句使用。
                                        classes=args.num_classes, patch_size=[args.img_size]*2,
                                        # 设置test_save_path（test_save_path）：计算或取得 None, case=case, z_spacing=args.z_spacing)，供当前 evaluate_full_metrics 中的后续语句使用。
                                        test_save_path=None, case=case, z_spacing=args.z_spacing)
            # 设置values（values）：计算或取得 np.asarray(result, dtype=np.float64)，供当前 evaluate_full_metrics 中的后续语句使用。
            values = np.asarray(result, dtype=np.float64)
            # 将本次结果追加到 case_metrics，保留现有列表记录供后续汇总。
            case_metrics.append(values)
            # 将本次结果追加到 per_case，保留现有列表记录供后续汇总。
            per_case.append({"case": case, "per_class": values.tolist()})
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info("SYNAPSE_TOPK_CASE epoch=%d case=%s metrics=%s", epoch, case, values.tolist())
    # 检查条件 len(case_metrics) != 12；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(case_metrics) != 12:
        # 显式抛出异常 RuntimeError("Incomplete full evaluation")，停止当前无效流程，保留报错信息供排查。
        raise RuntimeError("Incomplete full evaluation")
    # 设置per_class, mean, count（per_class, mean, count）：计算或取得 summarize_volume_metrics(case_metrics, args.num_classes)，供当前 evaluate_full_metrics 中的后续语句使用。
    per_class, mean, count = summarize_volume_metrics(case_metrics, args.num_classes)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("SYNAPSE_FULL_READ_ONLY epoch=%d cases=12 dice=%.6f hd95=%.6f iou=%.6f assd=%.6f state=UNCHANGED",
                 epoch, *mean)
    # 结束当前函数并将 {"mean_dice": float(mean[0]), "mean_hd95": float(mean[1]), 返回调用者，作为后续计算或判断的输入。
    return {"mean_dice": float(mean[0]), "mean_hd95": float(mean[1]),
            "mean_iou": float(mean[2]), "mean_asd": float(mean[3]), "cases": 12,
            "per_class": per_class.tolist(), "per_case": per_case,
            "valid_metric_counts": count.tolist()}

# 定义 json_safe 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def json_safe(value):
    # JSON标准没有NaN；保存为null，距离未定义的语义仍保留。
    # 检查条件 isinstance(value, float) and not np.isfinite(value)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if isinstance(value, float) and not np.isfinite(value):
        # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
        return None
    # 检查条件 isinstance(value, dict)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if isinstance(value, dict):
        # 结束当前函数并将 {key: json_safe(item) for key, item in value.items()} 返回调用者，作为后续计算或判断的输入。
        return {key: json_safe(item) for key, item in value.items()}
    # 检查条件 isinstance(value, list)；仅条件成立时进入下方分支，否则继续检查后续分支。
    if isinstance(value, list):
        # 结束当前函数并将 [json_safe(item) for item in value] 返回调用者，作为后续计算或判断的输入。
        return [json_safe(item) for item in value]
    # 结束当前函数并将 value 返回调用者，作为后续计算或判断的输入。
    return value

# 定义 append_csv 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def append_csv(path, row):
    # 进入上下文 path.open("a", newline="", encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
    with path.open("a", newline="", encoding="utf-8") as stream:
        # 设置writer（writer）：计算或取得 csv.DictWriter(stream, fieldnames=list(row))，供当前 append_csv 中的后续语句使用。
        writer = csv.DictWriter(stream, fieldnames=list(row))
        # 检查条件 stream.tell() == 0；仅条件成立时进入下方分支，否则继续检查后续分支。
        if stream.tell() == 0:
            # 调用 writer.writeheader，执行当前 append_csv 所需的操作；参数决定处理对象和行为。
            writer.writeheader()
        # 调用 writer.writerow，执行当前 append_csv 所需的操作；参数决定处理对象和行为。
        writer.writerow(row)

# 定义 save_weights_atomic 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def save_weights_atomic(model, path):
    # 原子替换只用于本次新建实验目录内的目标文件；避免中断后留下半个pth。
    # 设置core（core）：计算或取得 model.module if isinstance(model, nn.DataParallel) else model，供当前 save_weights_atomic 中的后续语句使用。
    core = model.module if isinstance(model, nn.DataParallel) else model
    # 设置temporary（temporary）：计算或取得 path.with_suffix(".pth.tmp")，供当前 save_weights_atomic 中的后续语句使用。
    temporary = path.with_suffix(".pth.tmp")
    # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
    torch.save(core.state_dict(), temporary)
    # 调用 os.replace，执行当前 save_weights_atomic 所需的操作；参数决定处理对象和行为。
    os.replace(temporary, path)

# 定义 write_board 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def write_board(path, board, args):
    # 设置temporary（temporary）：计算或取得 path.with_suffix(".json.tmp")，供当前 write_board 中的后续语句使用。
    temporary = path.with_suffix(".json.tmp")
    # 设置payload（payload）：初始化容器，随后按需要填充数据或记录。
    payload = {"selection_split": args.selection_split, "monitor_split": "test_vol", "size": args.synapse_topk_size,
               "dice_threshold_percent": args.synapse_topk_dice_threshold, "ranking_metric": "dice",
               "ranking_split": "test_vol", "entries": board}
    # 调用 temporary.write_text，执行当前 write_board 所需的操作；参数决定处理对象和行为。
    temporary.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # 调用 os.replace，执行当前 write_board 所需的操作；参数决定处理对象和行为。
    os.replace(temporary, path)

# 定义 trainer_synapse 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def trainer_synapse(args, model, snapshot_path):
    # 调用 logging.basicConfig，执行当前 trainer_synapse 所需的操作；参数决定处理对象和行为。
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        # 设置format（format）：计算或取得 '[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')，供当前 trainer_synapse 中的后续语句使用。
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # 调用 logging.getLogger，执行当前 trainer_synapse 所需的操作；参数决定处理对象和行为。
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info(str(args))
    # 设置base_lr（base_lr）：计算或取得 args.base_lr，供当前 trainer_synapse 中的后续语句使用。
    base_lr = args.base_lr
    # 设置输出类别数（num_classes）：计算或取得 args.num_classes，供当前 trainer_synapse 中的后续语句使用。
    num_classes = args.num_classes
    # 设置批量大小（batch_size）：计算或取得 args.batch_size * args.n_gpu，供当前 trainer_synapse 中的后续语句使用。
    batch_size = args.batch_size * args.n_gpu

    # 设置db_train（db_train）：计算或取得 Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,，供当前 trainer_synapse 中的后续语句使用。
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,
                               # 设置transform（transform）：计算或取得 transforms.Compose(，供当前 trainer_synapse 中的后续语句使用。
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("The length of train set is: {}".format(len(db_train)))

    # 定义 worker_init_fn 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def worker_init_fn(worker_id):
        # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
        random.seed(args.seed + worker_id)

    # 设置trainloader（trainloader）：构造数据加载器，按配置批量读取样本；shuffle、worker及batch_size决定读取方式。
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True,
                             # 设置worker_init_fn（worker_init_fn）：计算或取得 worker_init_fn)，供当前 worker_init_fn 中的后续语句使用。
                             worker_init_fn=worker_init_fn)
    # 检查条件 args.n_gpu > 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.n_gpu > 1:
        # 设置分割网络（model）：计算或取得 nn.DataParallel(model)，供当前 worker_init_fn 中的后续语句使用。
        model = nn.DataParallel(model)
    # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
    model.train()
    # 设置ce_loss（ce_loss）：计算或取得 CrossEntropyLoss()，供当前 worker_init_fn 中的后续语句使用。
    ce_loss = CrossEntropyLoss()
    # 设置dice_loss（dice_loss）：计算或取得 DiceLoss(num_classes)，供当前 worker_init_fn 中的后续语句使用。
    dice_loss = DiceLoss(num_classes)

    #optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # 设置优化器（optimizer）：计算或取得 optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)，供当前 worker_init_fn 中的后续语句使用。
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    # 从 lib.experiment_paths 引入 record_model_runtime，供本文件的worker_init_fn逻辑调用。
    from lib.experiment_paths import record_model_runtime
    # 调用 record_model_runtime，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
    record_model_runtime(snapshot_path, model, optimizer=optimizer, loaders={'train': trainloader},
                         # 设置details（details）：初始化容器，随后按需要填充数据或记录。
                         details={'selection_split': args.selection_split, 'monitor_split': 'test_vol', 'monitor_cases': 12,
                                  'loss': 'sum of four heads: 0.3 CE + 0.7 Dice'})
    # 设置writer（writer）：计算或取得 SummaryWriter(snapshot_path + '/log')，供当前 worker_init_fn 中的后续语句使用。
    writer = SummaryWriter(snapshot_path + '/log')
    # 设置全局优化迭代计数（iter_num）：计算或取得 0，供当前 worker_init_fn 中的后续语句使用。
    iter_num = 0
    # 设置max_epoch（max_epoch）：计算或取得 args.max_epochs，供当前 worker_init_fn 中的后续语句使用。
    max_epoch = args.max_epochs
    # 设置max_iterations（max_iterations）：计算或取得 args.max_epochs * len(trainloader)，供当前 worker_init_fn 中的后续语句使用。
    max_iterations = args.max_epochs * len(trainloader)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    # 设置best_performance（best_performance）：计算或取得 0.0，供当前 worker_init_fn 中的后续语句使用。
    best_performance = 0.0
    # 设置candidates（candidates）：计算或取得 []，供当前 worker_init_fn 中的后续语句使用。
    candidates = []
    # 设置独立实验目录（run_dir）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    run_dir = Path(snapshot_path)
    # 设置full_count（full_count）：计算或取得 0，供当前 worker_init_fn 中的后续语句使用。
    full_count = 0
    # 设置basic_seconds（basic_seconds）：计算或取得 full_seconds = 0.0，供当前 worker_init_fn 中的后续语句使用。
    basic_seconds = full_seconds = 0.0
    # 检查条件 args.synapse_topk_enabled；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.synapse_topk_enabled:
        # 调用 write_board，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
        write_board(run_dir / 'synapse_topk_manifest.json', candidates, args)
    # 设置iterator（iterator）：计算或取得 tqdm(range(max_epoch), ncols=70)，供当前 worker_init_fn 中的后续语句使用。
    iterator = tqdm(range(max_epoch), ncols=70)
    # 遍历 iterator，每次将当前元素绑定给 epoch_num，然后执行循环体。
    for epoch_num in iterator:
        # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
        model.train()
        # 设置epoch_begin（epoch_begin）：计算或取得 time.monotonic()，供当前 worker_init_fn 中的后续语句使用。
        epoch_begin = time.monotonic()
        # 设置epoch_loss_sum（epoch_loss_sum）：计算或取得 0.0，供当前 worker_init_fn 中的后续语句使用。
        epoch_loss_sum = 0.0
        # 设置epoch_samples（epoch_samples）：计算或取得 0，供当前 worker_init_fn 中的后续语句使用。
        epoch_samples = 0
        # 调用 torch.cuda.reset_peak_memory_stats，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
        torch.cuda.reset_peak_memory_stats()
        
        # 遍历 enumerate(trainloader)，每次将当前元素绑定给 i_batch, sampled_batch，然后执行循环体。
        for i_batch, sampled_batch in enumerate(trainloader):
            # 检查条件 args.max_train_batches and i_batch >= args.max_train_batches；仅条件成立时进入下方分支，否则继续检查后续分支。
            if args.max_train_batches and i_batch >= args.max_train_batches:
                # 终止当前循环，不再处理后续元素。
                break
            # 设置image_batch, label_batch（image_batch, label_batch）：计算或取得 sampled_batch['image'], sampled_batch['label']，供当前 worker_init_fn 中的后续语句使用。
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            # 设置image_batch, label_batch（image_batch, label_batch）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            
            # 设置p1, p2, p3, p4（p1, p2, p3, p4）：计算或取得 model(image_batch) # forward，供当前 worker_init_fn 中的后续语句使用。
            p1, p2, p3, p4 = model(image_batch) # forward
            
            # 设置四头融合前后模型输出（outputs）：计算或取得 p1 + p2 + p3 + p4 # additive output aggregation，供当前 worker_init_fn 中的后续语句使用。
            outputs = p1 + p2 + p3 + p4 # additive output aggregation
            
            # 设置loss_ce1（loss_ce1）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_ce1 = ce_loss(p1, label_batch[:].long())
            # 设置loss_ce2（loss_ce2）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_ce2 = ce_loss(p2, label_batch[:].long())
            # 设置loss_ce3（loss_ce3）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_ce3 = ce_loss(p3, label_batch[:].long())
            # 设置loss_ce4（loss_ce4）：根据预测和真实标签计算对应指标或训练损失；具体聚合及平滑规则由被调用函数实现。
            loss_ce4 = ce_loss(p4, label_batch[:].long())
            # 设置loss_dice1（loss_dice1）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
            loss_dice1 = dice_loss(p1, label_batch, softmax=True)
            # 设置loss_dice2（loss_dice2）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
            loss_dice2 = dice_loss(p2, label_batch, softmax=True)
            # 设置loss_dice3（loss_dice3）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
            loss_dice3 = dice_loss(p3, label_batch, softmax=True)
            # 设置loss_dice4（loss_dice4）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
            loss_dice4 = dice_loss(p4, label_batch, softmax=True)
            
            
            # 设置loss_p1（loss_p1）：计算或取得 0.3 * loss_ce1 + 0.7 * loss_dice1，供当前 worker_init_fn 中的后续语句使用。
            loss_p1 = 0.3 * loss_ce1 + 0.7 * loss_dice1
            # 设置loss_p2（loss_p2）：计算或取得 0.3 * loss_ce2 + 0.7 * loss_dice2，供当前 worker_init_fn 中的后续语句使用。
            loss_p2 = 0.3 * loss_ce2 + 0.7 * loss_dice2
            # 设置loss_p3（loss_p3）：计算或取得 0.3 * loss_ce3 + 0.7 * loss_dice3，供当前 worker_init_fn 中的后续语句使用。
            loss_p3 = 0.3 * loss_ce3 + 0.7 * loss_dice3
            # 设置loss_p4（loss_p4）：计算或取得 0.3 * loss_ce4 + 0.7 * loss_dice4，供当前 worker_init_fn 中的后续语句使用。
            loss_p4 = 0.3 * loss_ce4 + 0.7 * loss_dice4
            
            # 设置alpha, beta, gamma, zeta（alpha, beta, gamma, zeta）：计算或取得 1., 1., 1., 1.，供当前 worker_init_fn 中的后续语句使用。
            alpha, beta, gamma, zeta = 1., 1., 1., 1.
            # 设置参与反向传播的损失（loss）：计算或取得 alpha * loss_p1 + beta * loss_p2 + gamma * loss_p3 + zeta * loss_p4 # current setting is for additive aggregation.，供当前 worker_init_fn 中的后续语句使用。
            loss = alpha * loss_p1 + beta * loss_p2 + gamma * loss_p3 + zeta * loss_p4 # current setting is for additive aggregation.
           
            # 清除上一优化步骤残留的参数梯度，防止非预期的梯度累积。
            optimizer.zero_grad()
            # 检查条件 not torch.isfinite(loss)；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not torch.isfinite(loss):
                # 显式抛出异常 FloatingPointError('Nonfinite training loss')，停止当前无效流程，保留报错信息供排查。
                raise FloatingPointError('Nonfinite training loss')
            # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
            loss.backward()
            # 利用当前反向传播所得梯度执行一次优化器更新，修改模型参数。
            optimizer.step()
            # 更新epoch_loss_sum（epoch_loss_sum）：计算或取得 loss.item() * image_batch.shape[0]，供当前 worker_init_fn 中的后续语句使用。
            epoch_loss_sum += loss.item() * image_batch.shape[0]
            # 更新epoch_samples（epoch_samples）：计算或取得 image_batch.shape[0]，供当前 worker_init_fn 中的后续语句使用。
            epoch_samples += image_batch.shape[0]
            #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # we did not use this
            # 设置lr_（lr_）：计算或取得 base_lr，供当前 worker_init_fn 中的后续语句使用。
            lr_ = base_lr
            # 遍历 optimizer.param_groups，每次将当前元素绑定给 param_group，然后执行循环体。
            for param_group in optimizer.param_groups:
                # 设置param_group['lr']（param_group['lr']）：计算或取得 lr_，供当前 worker_init_fn 中的后续语句使用。
                param_group['lr'] = lr_

            # 设置全局优化迭代计数（iter_num）：计算或取得 iter_num + 1，供当前 worker_init_fn 中的后续语句使用。
            iter_num = iter_num + 1
            # 调用 writer.add_scalar，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
            writer.add_scalar('info/lr', lr_, iter_num)
            # 调用 writer.add_scalar，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
            writer.add_scalar('info/total_loss', loss, iter_num)
            

            # 检查条件 iter_num % 20 == 0；仅条件成立时进入下方分支，否则继续检查后续分支。
            if iter_num % 20 == 0:
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
                # 设置输入图像（image）：计算或取得 image_batch[0, 0:1, :, :]，供当前 worker_init_fn 中的后续语句使用。
                image = image_batch[0, 0:1, :, :]
                # 设置输入图像（image）：计算或取得 (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)，供当前 worker_init_fn 中的后续语句使用。
                image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)
                # 调用 writer.add_image，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
                writer.add_image('train/Image', image, iter_num)
                # 设置四头融合前后模型输出（outputs）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                # 调用 writer.add_image，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
                writer.add_image('train/Prediction', outputs[0, ...] * 50, iter_num)
                # 设置labs（labs）：增加或移除指定的单元素维度，使数据匹配模型或指标接口的形状要求。
                labs = label_batch[0, ...].unsqueeze(0) * 50
                # 调用 writer.add_image，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
                writer.add_image('train/GroundTruth', labs, iter_num)
     
        
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
        # 检查条件 not epoch_samples；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not epoch_samples:
            # 显式抛出异常 RuntimeError('No training samples processed')，停止当前无效流程，保留报错信息供排查。
            raise RuntimeError('No training samples processed')
        # 设置本轮平均训练损失（epoch_loss）：计算或取得 epoch_loss_sum / epoch_samples，供当前 worker_init_fn 中的后续语句使用。
        epoch_loss = epoch_loss_sum / epoch_samples
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        logging.info('EPOCH_TRAIN epoch=%d mean_loss=%.8f samples=%d seconds=%.3f peak_allocated_mib=%.2f', epoch_num+1, epoch_loss, epoch_samples, time.monotonic()-epoch_begin, torch.cuda.max_memory_allocated()/1048576)
        # 设置begin（begin）：计算或取得 time.monotonic()，供当前 worker_init_fn 中的后续语句使用。
        begin = time.monotonic()
        # 设置当前评估Dice（performance）：计算或取得 inference(args, model, best_performance)，供当前 worker_init_fn 中的后续语句使用。
        performance = inference(args, model, best_performance)
        # 设置elapsed（elapsed）：计算或取得 time.monotonic() - begin，供当前 worker_init_fn 中的后续语句使用。
        elapsed = time.monotonic() - begin
        # 更新basic_seconds（basic_seconds）：计算或取得 elapsed，供当前 worker_init_fn 中的后续语句使用。
        basic_seconds += elapsed
        # 设置当前训练轮次（epoch）：计算或取得 epoch_num + 1，供当前 worker_init_fn 中的后续语句使用。
        epoch = epoch_num + 1
        # 调用 append_csv，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
        append_csv(run_dir / "synapse_epoch_dice.csv", {"epoch": epoch, "mean_dice": performance, "mean_train_loss": epoch_loss, "seconds": elapsed})
        # 与EMCAD参考一致：关闭Top-N仅严格刷新best；开启时仅保留榜单候选，不额外保存best/周期权重。
        # 检查条件 not args.synapse_topk_enabled；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not args.synapse_topk_enabled:
            # 检查条件 performance >= best_performance；仅条件成立时进入下方分支，否则继续检查后续分支。
            if performance >= best_performance:
                # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
                save_weights_atomic(model, run_dir / "best.pth")
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                logging.info("Saved best.pth epoch=%d dice=%.6f train_loss=%.8f", epoch, performance, epoch_loss)
        elif should_enter_topk(performance, candidates, args.synapse_topk_size,
                               args.synapse_topk_dice_threshold):
            # 设置begin（begin）：计算或取得 time.monotonic()，供当前 worker_init_fn 中的后续语句使用。
            begin = time.monotonic()
            # 设置metrics（metrics）：计算或取得 evaluate_full_metrics(args, model, epoch)，供当前 worker_init_fn 中的后续语句使用。
            metrics = evaluate_full_metrics(args, model, epoch)
            # 设置elapsed_full（elapsed_full）：计算或取得 time.monotonic() - begin，供当前 worker_init_fn 中的后续语句使用。
            elapsed_full = time.monotonic() - begin
            # 更新full_count（full_count）：计算或取得 1，供当前 worker_init_fn 中的后续语句使用。
            full_count += 1
            # 更新full_seconds（full_seconds）：计算或取得 elapsed_full，供当前 worker_init_fn 中的后续语句使用。
            full_seconds += elapsed_full
            # 检查条件 not np.isclose(performance, metrics["mean_dice"], rtol=0, atol=1e-7)；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not np.isclose(performance, metrics["mean_dice"], rtol=0, atol=1e-7):
                # 显式抛出异常 RuntimeError("Dice-only and full evaluation disagree; refusing candidate")，停止当前无效流程，保留报错信息供排查。
                raise RuntimeError("Dice-only and full evaluation disagree; refusing candidate")
            # 设置filename（filename）：计算或取得 candidate_checkpoint_name(epoch, metrics["mean_dice"], metrics["mean_hd95"])，供当前 worker_init_fn 中的后续语句使用。
            filename = candidate_checkpoint_name(epoch, metrics["mean_dice"], metrics["mean_hd95"])
            # 设置row（row）：初始化容器，随后按需要填充数据或记录。
            row = {"epoch": epoch, "rank_dice": performance, "mean_train_loss": epoch_loss, **metrics,
                   "selection_split": args.selection_split, "monitor_split": "test_vol", "volume_path": str(args.volume_path),
                   "list_dir": str(args.list_dir), "checkpoint": filename,
                   "full_seconds": elapsed_full}
            # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
            save_weights_atomic(model, run_dir / filename)
            # 进入上下文 (run_dir / "synapse_topk_history.jsonl").open("a", encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
            with (run_dir / "synapse_topk_history.jsonl").open("a", encoding="utf-8") as stream:
                # 调用 stream.write，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
                stream.write(json.dumps(json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
            # 调用 append_csv，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
            append_csv(run_dir / "synapse_topk_history.csv",
                       {key: row[key] for key in ("epoch", "rank_dice", "mean_train_loss", "mean_dice", "mean_hd95",
                                                   "mean_iou", "mean_asd", "cases", "checkpoint", "full_seconds")})
            # 设置candidates, evicted（candidates, evicted）：计算或取得 add_topk_entry(candidates, row, args.synapse_topk_size)，供当前 worker_init_fn 中的后续语句使用。
            candidates, evicted = add_topk_entry(candidates, row, args.synapse_topk_size)
            # 调用 write_board，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
            write_board(run_dir / "synapse_topk_manifest.json", candidates, args)
            # 遍历 evicted，每次将当前元素绑定给 removed，然后执行循环体。
            for removed in evicted:
                # 只删除本次运行内被动态榜单淘汰的候选文件，历史CSV/JSONL仍保留。
                # 删除已明确选中的文件路径，释放磁盘空间；不进行整个目录的递归删除。
                (run_dir / removed["checkpoint"]).unlink()
                # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
                logging.info("Evicted Top-N checkpoint %s", removed["checkpoint"])
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info("Saved Top-N checkpoint %s board_size=%d", filename, len(candidates))
        # 设置best_performance（best_performance）：计算或取得 max(best_performance, performance)，供当前 worker_init_fn 中的后续语句使用。
        best_performance = max(best_performance, performance)
        # 检查条件 epoch == max_epoch and args.save_last；仅条件成立时进入下方分支，否则继续检查后续分支。
        if epoch == max_epoch and args.save_last:
            # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
            save_weights_atomic(model, run_dir / 'last.pth')
            # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
            logging.info('Saved final last.pth epoch=%d', epoch)

    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    logging.info("SYNAPSE_EVALUATION_SUMMARY dice_epochs=%d dice_seconds=%.3f full_count=%d full_seconds=%.3f",
                 max_epoch, basic_seconds, full_count, full_seconds)
    # 调用 writer.close，执行当前 worker_init_fn 所需的操作；参数决定处理对象和行为。
    writer.close()
    # 结束当前函数并将 "Training Finished!" 返回调用者，作为后续计算或判断的输入。
    return "Training Finished!"
