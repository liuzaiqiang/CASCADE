"""独立实验目录：按实际核心参数分层，时间戳防止覆盖。"""
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 hashlib，使后续代码可以访问对应库的接口。
import hashlib
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 platform，使后续代码可以访问对应库的接口。
import platform
# 从 importlib 引入 metadata，供本文件的experiment_paths.py逻辑调用。
from importlib import metadata
# 导入 re，使后续代码可以访问对应库的接口。
import re
# 导入 subprocess，使后续代码可以访问对应库的接口。
import subprocess
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 从 datetime 引入 datetime，供本文件的experiment_paths.py逻辑调用。
from datetime import datetime
# 从 pathlib 引入 Path，供本文件的experiment_paths.py逻辑调用。
from pathlib import Path
# 从 lib.project_paths 引入 PROJECT_ROOT, MODEL_OUTPUT_ROOT, DATA_ROOT, PRETRAINED_ROOT, PVT_WEIGHT，供本文件的experiment_paths.py逻辑调用。
from lib.project_paths import PROJECT_ROOT, MODEL_OUTPUT_ROOT, DATA_ROOT, PRETRAINED_ROOT, PVT_WEIGHT

# 定义 safe 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def safe(value):
    # 结束当前函数并将 re.sub(r"[^A-Za-z0-9._+-]", "-", str(value)).strip(".") or "na" 返回调用者，作为后续计算或判断的输入。
    return re.sub(r"[^A-Za-z0-9._+-]", "-", str(value)).strip(".") or "na"

# 定义 reserve 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def reserve(family, dataset, variant, size, batch, epochs, lr, seed, output=None, *, encoder=None, optimizer='AdamW', n_skip=None, patch_size=None):
    # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    root = Path(output or MODEL_OUTPUT_ROOT).expanduser().resolve()
    # 检查条件 root.name.lower() == family.lower()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if root.name.lower() == family.lower():
        # 设置数据或实验根目录（root）：计算或取得 root.parent，供当前 reserve 中的后续语句使用。
        root = root.parent
    # 设置base（base）：计算或取得 root / family / ("dataset_" + safe(dataset)) / ("model_" + safe(variant))，供当前 reserve 中的后续语句使用。
    base = root / family / ("dataset_" + safe(dataset)) / ("model_" + safe(variant))
    # 与EMCAD一致：稳定参数逐层拼接；使用实际解析后的参数，而非shell中尚未被覆盖的默认值。
    # 检查条件 encoder is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if encoder is not None:
        # 设置base（base）：计算或取得 base / ("encoder_" + safe(encoder))，供当前 reserve 中的后续语句使用。
        base = base / ("encoder_" + safe(encoder))
    # 遍历 (("img", size), ("batch", batch), ("epochs", epochs), ("optimizer", optimizer), ("lr", lr), ("skip", n_skip), ("vitpatch，每次将当前元素绑定给 key, value，然后执行循环体。
    for key, value in (("img", size), ("batch", batch), ("epochs", epochs), ("optimizer", optimizer), ("lr", lr), ("skip", n_skip), ("vitpatch", patch_size), ("seed", seed)):
        # 检查条件 value is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if value is not None:
            # 设置base（base）：计算或取得 base / (key + "_" + safe(value))，供当前 reserve 中的后续语句使用。
            base = base / (key + "_" + safe(value))
    # 设置stamp（stamp）：计算或取得 datetime.now().strftime("%Y%m%d%H%M%S%f")，供当前 reserve 中的后续语句使用。
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    # 设置result（result）：计算或取得 base / stamp，供当前 reserve 中的后续语句使用。
    result = base / stamp
    # 调用 result.mkdir，执行当前 reserve 所需的操作；参数决定处理对象和行为。
    result.mkdir(parents=True, exist_ok=False)
    # 结束当前函数并将 str(result) 返回调用者，作为后续计算或判断的输入。
    return str(result)

# 记录实际解析得到的训练参数、当前Git提交、解释器版本及启动命令。目录名只反映少数核心超参数，不能替代完整配置文件；例如数据集路径、数据加载线程、预训练权重文件、训练协议和调试标志均可能影响结果。采用独占创建模式，避免已有实验配置被后来任务覆盖。
# 定义 _command 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _command(args):
    # 只采集明确列出的命令，不记录完整环境变量、远程仓库URL或账号凭据。
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 结束当前函数并将 subprocess.check_output(args, cwd=PROJECT_ROOT, text=True, 返回调用者，作为后续计算或判断的输入。
        return subprocess.check_output(args, cwd=PROJECT_ROOT, text=True,
                                       # 设置stderr（stderr）：计算或取得 subprocess.DEVNULL, timeout=5).strip()，供当前 _command 中的后续语句使用。
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
    except (OSError, subprocess.SubprocessError):
        # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
        return None


# 定义 _file_identity 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _file_identity(path, hash_content=False):
    # 检查条件 path is None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if path is None:
        # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
        return None
    # 设置file（file）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    file = Path(path).expanduser().resolve()
    # 设置result（result）：初始化容器，随后按需要填充数据或记录。
    result = {"path": str(file), "exists": file.is_file()}
    # 检查条件 result["exists"]；仅条件成立时进入下方分支，否则继续检查后续分支。
    if result["exists"]:
        # 设置stat（stat）：计算或取得 file.stat()，供当前 _file_identity 中的后续语句使用。
        stat = file.stat()
        # 调用 result.update，执行当前 _file_identity 所需的操作；参数决定处理对象和行为。
        result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        # 检查条件 hash_content；仅条件成立时进入下方分支，否则继续检查后续分支。
        if hash_content:
            # 设置digest（digest）：计算或取得 hashlib.sha256()，供当前 _file_identity 中的后续语句使用。
            digest = hashlib.sha256()
            # 进入上下文 file.open("rb") as stream；退出时由上下文管理器负责释放资源或恢复状态。
            with file.open("rb") as stream:
                # 遍历 iter(lambda: stream.read(1024 * 1024), b"")，每次将当前元素绑定给 chunk，然后执行循环体。
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    # 调用 digest.update，执行当前 _file_identity 所需的操作；参数决定处理对象和行为。
                    digest.update(chunk)
            # 设置result["sha256"]（result["sha256"]）：计算或取得 digest.hexdigest()，供当前 _file_identity 中的后续语句使用。
            result["sha256"] = digest.hexdigest()
    # 结束当前函数并将 result 返回调用者，作为后续计算或判断的输入。
    return result


# 定义 _write_and_print 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _write_and_print(directory, filename, payload, event):
    # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    path = Path(directory) / filename
    # 不覆盖历史配置；打印和落盘使用同一份JSON，保持可机器读取。
    # 设置encoded（encoded）：计算或取得 json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False)，供当前 _write_and_print 中的后续语句使用。
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    # 进入上下文 path.open("x", encoding="utf-8") as stream；退出时由上下文管理器负责释放资源或恢复状态。
    with path.open("x", encoding="utf-8") as stream:
        # 调用 stream.write，执行当前 _write_and_print 所需的操作；参数决定处理对象和行为。
        stream.write(encoded + "\n")
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("{}: {}\n{}".format(event, path.resolve(), encoded), flush=True)


# 定义 _runtime_environment 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _runtime_environment():
    # 导入 torch，使后续代码可以访问对应库的接口。
    import torch
    # 设置packages（packages）：初始化容器，随后按需要填充数据或记录。
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "scikit-image", "medpy",
                 "h5py", "SimpleITK", "timm", "mmcv-full", "albumentations", "opencv-python-headless",
                 "Pillow", "tensorboardX", "ml-collections", "thop"):
        # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
        try:
            # 设置packages[name]（packages[name]）：计算或取得 metadata.version(name)，供当前 _runtime_environment 中的后续语句使用。
            packages[name] = metadata.version(name)
        # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
        except metadata.PackageNotFoundError:
            # 设置packages[name]（packages[name]）：计算或取得 None，供当前 _runtime_environment 中的后续语句使用。
            packages[name] = None
    # 设置cuda_available（cuda_available）：计算或取得 torch.cuda.is_available()，供当前 _runtime_environment 中的后续语句使用。
    cuda_available = torch.cuda.is_available()
    # 设置devices（devices）：计算或取得 []，供当前 _runtime_environment 中的后续语句使用。
    devices = []
    # 检查条件 cuda_available；仅条件成立时进入下方分支，否则继续检查后续分支。
    if cuda_available:
        # 遍历 range(torch.cuda.device_count())，每次将当前元素绑定给 index，然后执行循环体。
        for index in range(torch.cuda.device_count()):
            # 设置props（props）：计算或取得 torch.cuda.get_device_properties(index)，供当前 _runtime_environment 中的后续语句使用。
            props = torch.cuda.get_device_properties(index)
            # 将本次结果追加到 devices，保留现有列表记录供后续汇总。
            devices.append({"logical_index": index, "name": props.name,
                            "total_memory_bytes": props.total_memory,
                            "compute_capability": [props.major, props.minor]})
    # 结束当前函数并将 {"python_executable": sys.executable, "python_version": sys.version, 返回调用者，作为后续计算或判断的输入。
    return {"python_executable": sys.executable, "python_version": sys.version,
            "platform": platform.platform(), "host": platform.node(), "pid": os.getpid(),
            "packages": packages, "torch_version": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda, "cuda_available": cuda_available,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "visible_gpus": devices,
            "nvidia_smi_driver_and_gpu": _command(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                                                  # 设置"--format（"--format）：计算或取得 csv,noheader"]) if cuda_available else None}，供当前 _runtime_environment 中的后续语句使用。
                                                  "--format=csv,noheader"]) if cuda_available else None}


# 定义 record 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def record(directory, args, *, phase="train", family=None, pretrained=None, checkpoint=None):
    # 原有顶层参数保持兼容；新增_provenance区分实际路径、运行环境与Shell传入值。
    # 从 lib.file_load_audit 引入 configure_file_audit，供本文件的record逻辑调用。
    from lib.file_load_audit import configure_file_audit
    # 调用 configure_file_audit，执行当前 record 所需的操作；参数决定处理对象和行为。
    configure_file_audit(directory)
    # 设置模型或运行配置（config）：计算或取得 dict(vars(args))，供当前 record 中的后续语句使用。
    config = dict(vars(args))
    # 设置git_status（git_status）：计算或取得 _command(["git", "status", "--porcelain", "--untracked-files=no"])，供当前 record 中的后续语句使用。
    git_status = _command(["git", "status", "--porcelain", "--untracked-files=no"])
    # 调用 config.update，执行当前 record 所需的操作；参数决定处理对象和行为。
    config.update(git_commit=_command(["git", "rev-parse", "HEAD"]), python=sys.version, argv=list(sys.argv))
    # 设置tracked_env（tracked_env）：计算或取得 ("RUN_ID", "CASCADE_LOG_FILE", "CASCADE_PID_FILE", "CASCADE_QUEUE_ID",，供当前 record 中的后续语句使用。
    tracked_env = ("RUN_ID", "CASCADE_LOG_FILE", "CASCADE_PID_FILE", "CASCADE_QUEUE_ID",
                   "CASCADE_QUEUE_ITEM", "CASCADE_QUEUE_ITEM_STAMP", "RUN_PURPOSE",
                   "CONDA_BASE", "CONDA_ENV_PREFIX", "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES",
                   "PYTHONNOUSERSITE", "DATA_ROOT", "PRETRAINED_ROOT")
    # 设置provenance（provenance）：初始化容器，随后按需要填充数据或记录。
    provenance = {"phase": phase, "family": family, "started_at": datetime.now().astimezone().isoformat(),
                  "output_directory": str(Path(directory).resolve()), "cwd": os.getcwd(),
                  "project_root": str(PROJECT_ROOT), "shared_data_root": str(DATA_ROOT),
                  "shared_pretrained_root": str(PRETRAINED_ROOT),
                  "git_branch": _command(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
                  "git_tracked_changes": git_status,
                  "git_tracked_dirty": None if git_status is None else bool(git_status),
                  "launcher": {key: os.environ.get(key) for key in tracked_env},
                  "environment": _runtime_environment(),
                  "pretrained_weight": _file_identity(pretrained, hash_content=True),
                  "checkpoint": _file_identity(checkpoint, hash_content=True)}
    # 列表记录精确内容和样本数，不扫描/复制全部医学数据；列表未提供则明确为空。
    # 检查条件 config.get("list_dir")；仅条件成立时进入下方分支，否则继续检查后续分支。
    if config.get("list_dir"):
        # 设置list_root（list_root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        list_root = Path(config["list_dir"]).expanduser().resolve()
        # 设置split_names（split_names）：计算或取得 (("train", "test_vol") if phase == "train" else ("test_vol",)) if family == "synapse" else (("train", "valid") if phase ，供当前 record 中的后续语句使用。
        split_names = (("train", "test_vol") if phase == "train" else ("test_vol",)) if family == "synapse" else (("train", "valid") if phase == "train" else ("test",))
        # 设置manifests（manifests）：初始化容器，随后按需要填充数据或记录。
        manifests = {}
        # 遍历 split_names，每次将当前元素绑定给 split，然后执行循环体。
        for split in split_names:
            # 设置file（file）：计算或取得 list_root / (split + ".txt")，供当前 record 中的后续语句使用。
            file = list_root / (split + ".txt")
            # 设置identity（identity）：计算或取得 _file_identity(file, hash_content=True)，供当前 record 中的后续语句使用。
            identity = _file_identity(file, hash_content=True)
            # 检查条件 identity["exists"]；仅条件成立时进入下方分支，否则继续检查后续分支。
            if identity["exists"]:
                # 设置identity["sample_count"]（identity["sample_count"]）：计算或取得 sum(bool(line.strip()) for line in file.read_text(encoding="utf-8").splitlines())，供当前 record 中的后续语句使用。
                identity["sample_count"] = sum(bool(line.strip()) for line in file.read_text(encoding="utf-8").splitlines())
            # 设置manifests[split]（manifests[split]）：计算或取得 identity，供当前 record 中的后续语句使用。
            manifests[split] = identity
        # 设置provenance["split_lists"]（provenance["split_lists"]）：计算或取得 manifests，供当前 record 中的后续语句使用。
        provenance["split_lists"] = manifests
    # 设置path_keys（path_keys）：计算或取得 ("root_path", "root_dir", "volume_path", "list_dir", "train_path", "val_path", "data_root")，供当前 record 中的后续语句使用。
    path_keys = ("root_path", "root_dir", "volume_path", "list_dir", "train_path", "val_path", "data_root")
    # 设置provenance["resolved_data_paths"]（provenance["resolved_data_paths"]）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    provenance["resolved_data_paths"] = {key: str(Path(config[key]).expanduser().resolve())
                                         for key in path_keys if config.get(key)}
    # 检查条件 phase == "test" and checkpoint is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if phase == "test" and checkpoint is not None:
        # 设置original（original）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        original = Path(checkpoint).resolve().parent / "config.json"
        # 设置provenance["training_config"]（provenance["training_config"]）：计算或取得 _file_identity(original, hash_content=True)，供当前 record 中的后续语句使用。
        provenance["training_config"] = _file_identity(original, hash_content=True)
    # 设置config["_provenance"]（config["_provenance"]）：计算或取得 provenance，供当前 record 中的后续语句使用。
    config["_provenance"] = provenance
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    _write_and_print(directory, "config.json" if phase == "train" else "test_config.json",
                     # 设置config, "RUN_CONFIG" if phase（config, "RUN_CONFIG" if phase）：计算或取得 = "train" else "TEST_CONFIG")，供当前 record 中的后续语句使用。
                     config, "RUN_CONFIG" if phase == "train" else "TEST_CONFIG")


# 定义 record_model_runtime 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def record_model_runtime(directory, model, *, optimizer=None, loaders=None, details=None):
    # 只读取已构造模型及优化器的属性；不额外前向、反向或重建模型，不影响随机数序列。
    # 设置core（core）：计算或取得 model.module if hasattr(model, "module") else model，供当前 record_model_runtime 中的后续语句使用。
    core = model.module if hasattr(model, "module") else model
    # 设置payload（payload）：初始化容器，随后按需要填充数据或记录。
    payload = {"model_class": type(core).__name__,
               "parameter_count": sum(p.numel() for p in core.parameters()),
               "trainable_parameter_count": sum(p.numel() for p in core.parameters() if p.requires_grad),
               "optimizer": None, "loaders": {}, "details": details or {}}
    # 检查条件 optimizer is not None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if optimizer is not None:
        # 设置payload["optimizer"]（payload["optimizer"]）：初始化容器，随后按需要填充数据或记录。
        payload["optimizer"] = {"class": type(optimizer).__name__, "defaults": optimizer.defaults,
                                "param_groups": [{k: v for k, v in group.items() if k != "params"}
                                                 for group in optimizer.param_groups]}
    # 遍历 (loaders or {}).items()，每次将当前元素绑定给 name, loader，然后执行循环体。
    for name, loader in (loaders or {}).items():
        # 设置payload["loaders"][name]（payload["loaders"][name]）：初始化容器，随后按需要填充数据或记录。
        payload["loaders"][name] = {"samples": len(loader.dataset), "batches": len(loader),
                                     "batch_size": loader.batch_size, "num_workers": loader.num_workers,
                                     "drop_last": loader.drop_last, "pin_memory": loader.pin_memory,
                                     "sampler": type(loader.sampler).__name__}
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    _write_and_print(directory, "model_runtime.json", payload, "MODEL_RUNTIME")


# 定义 check_checkpoint 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def check_checkpoint(path, expected):
    # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    path = Path(path).expanduser().resolve()
    # 从 lib.file_load_audit 引入 audit_load，供本文件的check_checkpoint逻辑调用。
    from lib.file_load_audit import audit_load
    # 设置config_path（config_path）：计算或取得 path.parent / "config.json"，供当前 check_checkpoint 中的后续语句使用。
    config_path = path.parent / "config.json"
    # 进入上下文 audit_load("checkpoint_config", config_path, checkpoint=str(path), checked_fields=list(expected))；退出时由上下文管理器负责释放资源或恢复状态。
    with audit_load("checkpoint_config", config_path, checkpoint=str(path), checked_fields=list(expected)):
        # 检查条件 not path.is_file()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not path.is_file():
            # 显式抛出异常 FileNotFoundError(str(path))，停止当前无效流程，保留报错信息供排查。
            raise FileNotFoundError(str(path))
        # 检查条件 not config_path.is_file()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not config_path.is_file():
            # 显式抛出异常 FileNotFoundError("Missing training config: " + str(config_path))，停止当前无效流程，保留报错信息供排查。
            raise FileNotFoundError("Missing training config: " + str(config_path))
        # 设置模型或运行配置（config）：读取指定文件中的数据或权重；文件格式、路径及键名必须与调用约定一致。
        config = json.loads(config_path.read_text(encoding="utf-8"))
        # 遍历 expected.items()，每次将当前元素绑定给 key, value，然后执行循环体。
        for key, value in expected.items():
            # 检查条件 config.get(key) != value；仅条件成立时进入下方分支，否则继续检查后续分支。
            if config.get(key) != value:
                # 显式抛出异常 ValueError("Checkpoint config mismatch: {}: {} != {}".format(key, config.get(key), value))，停止当前无效流程，保留报错信息供排查。
                raise ValueError("Checkpoint config mismatch: {}: {} != {}".format(key, config.get(key), value))
    # 结束当前函数并将 str(path) 返回调用者，作为后续计算或判断的输入。
    return str(path)
