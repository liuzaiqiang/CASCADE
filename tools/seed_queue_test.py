"""根据当前训练receipt或显式seed映射，启动已有测试入口。只调度，不训练、不重算榜单。"""
# 导入 json，使后续代码可以访问对应库的接口。
import json
from datetime import datetime
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的seed_queue_test.py逻辑调用。
from pathlib import Path
# 导入 sys，使后续代码可以访问对应库的接口。
import sys


# 定义 load_config 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def load_config(checkpoint):
    # 结束当前函数并将 json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8")) 返回调用者，作为后续计算或判断的输入。
    return json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))


# 定义 checkpoint_from_run 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def checkpoint_from_run(receipt, family):
    # 设置log（log）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    log = Path(receipt.read_text(encoding="utf-8").strip())
    # RUN_OUTPUT来自三个现有训练入口；仅接受这次独立日志中的唯一目录。
    # 进入上下文 log.open(encoding="utf-8", errors="replace") as stream；退出时由上下文管理器负责释放资源或恢复状态。
    with log.open(encoding="utf-8", errors="replace") as stream:
        # 设置paths（paths）：计算或取得 [line.split(":", 1)[1].strip() for line in stream if line.startswith("RUN_OUTPUT:")]，供当前 checkpoint_from_run 中的后续语句使用。
        paths = [line.split(":", 1)[1].strip() for line in stream if line.startswith("RUN_OUTPUT:")]
    # 检查条件 len(paths) != 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(paths) != 1:
        # 显式抛出异常 ValueError("Expected exactly one RUN_OUTPUT in " + str(log))，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Expected exactly one RUN_OUTPUT in " + str(log))
    # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    root = Path(paths[0]).resolve(strict=True)
    # 设置模型或运行配置（config）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    # 检查条件 family == "synapse" and config.get("synapse_topk_enabled") == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if family == "synapse" and config.get("synapse_topk_enabled") == 1:
        # 设置manifest（manifest）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
        manifest = json.loads((root / "synapse_topk_manifest.json").read_text(encoding="utf-8"))
        # 设置entries（entries）：计算或取得 manifest["entries"]，供当前 checkpoint_from_run 中的后续语句使用。
        entries = manifest["entries"]
        # 检查条件 not entries；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not entries:
            # 显式抛出异常 ValueError("No Top-N candidate; cannot test without a checkpoint")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("No Top-N candidate; cannot test without a checkpoint")
        # 沿用训练期已经产生的榜单顺序及Dice排名，绝不利用独立测试指标重新选择。
        # 设置entry（entry）：计算或取得 entries[0]，供当前 checkpoint_from_run 中的后续语句使用。
        entry = entries[0]
        # 设置name（name）：计算或取得 entry["checkpoint"]，供当前 checkpoint_from_run 中的后续语句使用。
        name = entry["checkpoint"]
        # 检查条件 Path(name).name != name；仅条件成立时进入下方分支，否则继续检查后续分支。
        if Path(name).name != name:
            # 显式抛出异常 ValueError("Invalid checkpoint name in manifest")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Invalid checkpoint name in manifest")
    # 检查条件 family == "polyp"；仅条件成立时进入下方分支，否则继续检查后续分支。
    elif family == "polyp":
        # 检查条件 config.get("polyp_protocol") == "paper" and config.get("checkpoint_policy") != "author_test_soft_dice"；仅条件成立时进入下方分支，否则继续检查后续分支。
        if config.get("polyp_protocol") == "paper" and config.get("checkpoint_policy") != "author_test_soft_dice":
            # 显式抛出异常 ValueError("Historical non-author paper policy; retrain before author-protocol queue test")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Historical non-author paper policy; retrain before author-protocol queue test")
        # 设置name（name）：计算或取得 "PolypPVT-CASCADE.pth"，供当前 checkpoint_from_run 中的后续语句使用。
        name = "PolypPVT-CASCADE.pth"
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置name（name）：计算或取得 "best.pth"，供当前 checkpoint_from_run 中的后续语句使用。
        name = "best.pth"
    # 结束当前函数并将 (root / name).resolve(strict=True) 返回调用者，作为后续计算或判断的输入。
    return (root / name).resolve(strict=True)


# 定义 checkpoint_from_map 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def checkpoint_from_map(source, seed):
    # 设置rows（rows）：初始化容器，随后按需要填充数据或记录。
    rows = {}
    # 遍历 enumerate(source.read_text(encoding="utf-8").splitlines(), 1)，每次将当前元素绑定给 number, line，然后执行循环体。
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        # 检查条件 not line.strip() or line.startswith("#")；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not line.strip() or line.startswith("#"):
            # 跳过当前循环剩余步骤，直接处理下一个元素。
            continue
        # 设置key, sep, value（key, sep, value）：计算或取得 line.partition("\t")，供当前 checkpoint_from_map 中的后续语句使用。
        key, sep, value = line.partition("\t")
        # 检查条件 not sep or not key.isdecimal() or not Path(value).is_absolute() or key in rows；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not sep or not key.isdecimal() or not Path(value).is_absolute() or key in rows:
            # 显式抛出异常 ValueError("Invalid or duplicate checkpoint-map row {}".format(number))，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Invalid or duplicate checkpoint-map row {}".format(number))
        # 设置rows[key]（rows[key]）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        rows[key] = Path(value)
    # 检查条件 str(seed) not in rows；仅条件成立时进入下方分支，否则继续检查后续分支。
    if str(seed) not in rows:
        # 显式抛出异常 ValueError("Missing explicit checkpoint for seed " + str(seed))，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Missing explicit checkpoint for seed " + str(seed))
    # 结束当前函数并将 rows[str(seed)].resolve(strict=True) 返回调用者，作为后续计算或判断的输入。
    return rows[str(seed)].resolve(strict=True)


# 定义 test_command 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def test_command(family, seed, checkpoint, launcher):
    # 检查条件 not checkpoint.is_file() or checkpoint.suffix != ".pth"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not checkpoint.is_file() or checkpoint.suffix != ".pth":
        # 显式抛出异常 ValueError("Not a PTH checkpoint: " + str(checkpoint))，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Not a PTH checkpoint: " + str(checkpoint))
    # 设置cfg（cfg）：计算或取得 load_config(checkpoint)，供当前 test_command 中的后续语句使用。
    cfg = load_config(checkpoint)
    # 检查条件 cfg.get("seed") != seed or cfg.get("smoke_test")；仅条件成立时进入下方分支，否则继续检查后续分支。
    if cfg.get("seed") != seed or cfg.get("smoke_test"):
        # 显式抛出异常 ValueError("Checkpoint seed mismatch or smoke checkpoint")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Checkpoint seed mismatch or smoke checkpoint")
    # 设置env（env）：计算或取得 dict(os.environ, CHECKPOINT=str(checkpoint), SEED=str(seed),，供当前 test_command 中的后续语句使用。
    env = dict(os.environ, CHECKPOINT=str(checkpoint), SEED=str(seed),
               # 设置IMG_SIZE（IMG_SIZE）：计算或取得 str(cfg["img_size"]), CASCADE_QUEUE_WAIT="1")，供当前 test_command 中的后续语句使用。
               IMG_SIZE=str(cfg["img_size"]), CASCADE_QUEUE_WAIT="1")
    # 设置解析后的运行参数（args）：计算或取得 ["bash", str(launcher)]，供当前 test_command 中的后续语句使用。
    # 每个队列项在权重同级新建目录；重复种子和同一权重也不会覆盖。
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    env["OUTPUT_DIR"] = str(checkpoint.parent / ("test_{}_{}_q{}_{}".format(
        family, stamp, os.getpid(), os.environ.get("CASCADE_QUEUE_ITEM", "0"))))
    args = ["bash", str(launcher)]
    # 检查条件 family == "polyp"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if family == "polyp":
        # 设置name（name）：计算或取得 cfg["dataset_name"]，供当前 test_command 中的后续语句使用。
        name = cfg["dataset_name"]
        # 检查条件 not cfg.get("train_path") or "batchsize" not in cfg；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not cfg.get("train_path") or "batchsize" not in cfg:
            # 显式抛出异常 ValueError("Not a Polyp training config")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Not a Polyp training config")
        # 设置train_path（train_path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        train_path = Path(cfg["train_path"]).resolve()
        # 检查条件 cfg.get("polyp_protocol", "internal") == "paper"；仅条件成立时进入下方分支，否则继续检查后续分支。
        if cfg.get("polyp_protocol", "internal") == "paper":
            # 调用 env.update，执行当前 test_command 所需的操作；参数决定处理对象和行为。
            env.update(POLYP_PROTOCOL="paper", DATASET_NAME="all", PAPER_POLYP_ROOT=cfg["paper_root"])
        # 上述条件不成立时执行此备用分支。
        else:
            # 检查条件 train_path.parent.name != name or train_path.name != "train"；仅条件成立时进入下方分支，否则继续检查后续分支。
            if train_path.parent.name != name or train_path.name != "train":
                # 显式抛出异常 ValueError("Nonstandard Polyp training layout; use explicit single test")，停止当前无效流程，保留报错信息供排查。
                raise ValueError("Nonstandard Polyp training layout; use explicit single test")
            # 调用 env.update，执行当前 test_command 所需的操作；参数决定处理对象和行为。
            env.update(POLYP_PROTOCOL="internal", DATASET_NAME=name, POLYP_ROOT=str(train_path.parent.parent))
        # 调用 env.update，执行当前 test_command 所需的操作；参数决定处理对象和行为。
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置expected_classes（expected_classes）：计算或取得 9 if family == "synapse" else 4，供当前 test_command 中的后续语句使用。
        expected_classes = 9 if family == "synapse" else 4
        # 检查条件 cfg.get("num_classes") != expected_classes；仅条件成立时进入下方分支，否则继续检查后续分支。
        if cfg.get("num_classes") != expected_classes:
            # 显式抛出异常 ValueError("Checkpoint dataset class count mismatch")，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Checkpoint dataset class count mismatch")
        # 调用 env.update，执行当前 test_command 所需的操作；参数决定处理对象和行为。
        env.update(MODEL_VARIANT=cfg["model_variant"], BATCH_SIZE=str(cfg["batch_size"]),
                   # 设置MAX_EPOCHS（MAX_EPOCHS）：计算或取得 str(cfg["max_epochs"]),，供当前 test_command 中的后续语句使用。
                   MAX_EPOCHS=str(cfg["max_epochs"]),
                   # 设置BASE_LR（BASE_LR）：计算或取得 str(cfg["base_lr"] if family == "synapse" else cfg["lr"]))，供当前 test_command 中的后续语句使用。
                   BASE_LR=str(cfg["base_lr"] if family == "synapse" else cfg["lr"]))
        for key in ("volume_path", "list_dir", "num_classes", "deterministic",
                    "vit_name", "n_skip", "vit_patches_size"):
            # 调用 args.extend，执行当前 test_command 所需的操作；参数决定处理对象和行为。
            args.extend(["--" + key, str(cfg[key])])
        # 检查条件 family == "acdc"；仅条件成立时进入下方分支，否则继续检查后续分支。
        if family == "acdc":
            # 遍历 ("root_dir", "z_spacing")，每次将当前元素绑定给 key，然后执行循环体。
            for key in ("root_dir", "z_spacing"):
                # 调用 args.extend，执行当前 test_command 所需的操作；参数决定处理对象和行为。
                args.extend(["--" + key, str(cfg[key])])
    # 结束当前函数并将 args, env 返回调用者，作为后续计算或判断的输入。
    return args, env


# 定义 main 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def main():
    # 设置family, seed, source, mode, launcher（family, seed, source, mode, launcher）：计算或取得 sys.argv[1:]，供当前 main 中的后续语句使用。
    family, seed, source, mode, launcher = sys.argv[1:]
    # 设置随机种子（seed）：计算或取得 int(seed)，供当前 main 中的后续语句使用。
    seed = int(seed)
    # 设置source（source）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    source = Path(source)
    # 设置完整分割权重文件（checkpoint）：计算或取得 (checkpoint_from_map(source, seed) if mode == "test"，供当前 main 中的后续语句使用。
    checkpoint = (checkpoint_from_map(source, seed) if mode == "test"
                  else checkpoint_from_run(source, family))
    # 设置args, env（args, env）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    args, env = test_command(family, seed, checkpoint, Path(launcher))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("[QUEUE] TEST_CHECKPOINT seed={} path={}".format(seed, checkpoint), flush=True)
    # 调用 os.execvpe，执行当前 main 所需的操作；参数决定处理对象和行为。
    os.execvpe(args[0], args, env)


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 main，执行当前 main 所需的操作；参数决定处理对象和行为。
    main()
