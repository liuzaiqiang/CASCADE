"""独立实验目录：按实际核心参数分层，时间戳防止覆盖。"""
import json
import hashlib
import os
import platform
from importlib import metadata
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from lib.project_paths import PROJECT_ROOT, MODEL_OUTPUT_ROOT, DATA_ROOT, PRETRAINED_ROOT, PVT_WEIGHT

def safe(value):
    return re.sub(r"[^A-Za-z0-9._+-]", "-", str(value)).strip(".") or "na"

def reserve(family, dataset, variant, size, batch, epochs, lr, seed, output=None, *, encoder=None, optimizer='AdamW', n_skip=None, patch_size=None):
    root = Path(output or MODEL_OUTPUT_ROOT).expanduser().resolve()
    if root.name.lower() == family.lower():
        root = root.parent
    base = root / family / ("dataset_" + safe(dataset)) / ("model_" + safe(variant))
    # 与EMCAD一致：稳定参数逐层拼接；使用实际解析后的参数，而非shell中尚未被覆盖的默认值。
    if encoder is not None:
        base = base / ("encoder_" + safe(encoder))
    for key, value in (("img", size), ("batch", batch), ("epochs", epochs), ("optimizer", optimizer), ("lr", lr), ("skip", n_skip), ("vitpatch", patch_size), ("seed", seed)):
        if value is not None:
            base = base / (key + "_" + safe(value))
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    result = base / stamp
    result.mkdir(parents=True, exist_ok=False)
    return str(result)

# 记录实际解析得到的训练参数、当前Git提交、解释器版本及启动命令。目录名只反映少数核心超参数，不能替代完整配置文件；例如数据集路径、数据加载线程、预训练权重文件、训练协议和调试标志均可能影响结果。采用独占创建模式，避免已有实验配置被后来任务覆盖。
def _command(args):
    # 只采集明确列出的命令，不记录完整环境变量、远程仓库URL或账号凭据。
    try:
        return subprocess.check_output(args, cwd=PROJECT_ROOT, text=True,
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _file_identity(path, hash_content=False):
    if path is None:
        return None
    file = Path(path).expanduser().resolve()
    result = {"path": str(file), "exists": file.is_file()}
    if result["exists"]:
        stat = file.stat()
        result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if hash_content:
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result["sha256"] = digest.hexdigest()
    return result


def _write_and_print(directory, filename, payload, event):
    path = Path(directory) / filename
    # 不覆盖历史配置；打印和落盘使用同一份JSON，保持可机器读取。
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print("{}: {}\n{}".format(event, path.resolve(), encoded), flush=True)


def _runtime_environment():
    import torch
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "scikit-image", "medpy",
                 "h5py", "SimpleITK", "timm", "mmcv-full", "albumentations", "opencv-python-headless",
                 "Pillow", "tensorboardX", "ml-collections", "thop"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    cuda_available = torch.cuda.is_available()
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({"logical_index": index, "name": props.name,
                            "total_memory_bytes": props.total_memory,
                            "compute_capability": [props.major, props.minor]})
    return {"python_executable": sys.executable, "python_version": sys.version,
            "platform": platform.platform(), "host": platform.node(), "pid": os.getpid(),
            "packages": packages, "torch_version": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda, "cuda_available": cuda_available,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "visible_gpus": devices,
            "nvidia_smi_driver_and_gpu": _command(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                                                  "--format=csv,noheader"]) if cuda_available else None}


def record(directory, args, *, phase="train", family=None, pretrained=None, checkpoint=None):
    # 原有顶层参数保持兼容；新增_provenance区分实际路径、运行环境与Shell传入值。
    from lib.file_load_audit import configure_file_audit
    configure_file_audit(directory)
    config = dict(vars(args))
    git_status = _command(["git", "status", "--porcelain", "--untracked-files=no"])
    config.update(git_commit=_command(["git", "rev-parse", "HEAD"]), python=sys.version, argv=list(sys.argv))
    tracked_env = ("RUN_ID", "CASCADE_LOG_FILE", "CASCADE_PID_FILE", "CASCADE_QUEUE_ID",
                   "CASCADE_QUEUE_ITEM", "CASCADE_QUEUE_ITEM_STAMP", "RUN_PURPOSE",
                   "CONDA_BASE", "CONDA_ENV_PREFIX", "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES",
                   "PYTHONNOUSERSITE", "DATA_ROOT", "PRETRAINED_ROOT")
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
    if config.get("list_dir"):
        list_root = Path(config["list_dir"]).expanduser().resolve()
        split_names = (("train", "test_vol") if phase == "train" else ("test_vol",)) if family == "synapse" else (("train", "valid") if phase == "train" else ("test",))
        manifests = {}
        for split in split_names:
            file = list_root / (split + ".txt")
            identity = _file_identity(file, hash_content=True)
            if identity["exists"]:
                identity["sample_count"] = sum(bool(line.strip()) for line in file.read_text(encoding="utf-8").splitlines())
            manifests[split] = identity
        provenance["split_lists"] = manifests
    path_keys = ("root_path", "root_dir", "volume_path", "list_dir", "train_path", "val_path", "data_root")
    provenance["resolved_data_paths"] = {key: str(Path(config[key]).expanduser().resolve())
                                         for key in path_keys if config.get(key)}
    if phase == "test" and checkpoint is not None:
        original = Path(checkpoint).resolve().parent / "config.json"
        provenance["training_config"] = _file_identity(original, hash_content=True)
    config["_provenance"] = provenance
    _write_and_print(directory, "config.json" if phase == "train" else "test_config.json",
                     config, "RUN_CONFIG" if phase == "train" else "TEST_CONFIG")


def record_model_runtime(directory, model, *, optimizer=None, loaders=None, details=None):
    # 只读取已构造模型及优化器的属性；不额外前向、反向或重建模型，不影响随机数序列。
    core = model.module if hasattr(model, "module") else model
    payload = {"model_class": type(core).__name__,
               "parameter_count": sum(p.numel() for p in core.parameters()),
               "trainable_parameter_count": sum(p.numel() for p in core.parameters() if p.requires_grad),
               "optimizer": None, "loaders": {}, "details": details or {}}
    if optimizer is not None:
        payload["optimizer"] = {"class": type(optimizer).__name__, "defaults": optimizer.defaults,
                                "param_groups": [{k: v for k, v in group.items() if k != "params"}
                                                 for group in optimizer.param_groups]}
    for name, loader in (loaders or {}).items():
        payload["loaders"][name] = {"samples": len(loader.dataset), "batches": len(loader),
                                     "batch_size": loader.batch_size, "num_workers": loader.num_workers,
                                     "drop_last": loader.drop_last, "pin_memory": loader.pin_memory,
                                     "sampler": type(loader.sampler).__name__}
    _write_and_print(directory, "model_runtime.json", payload, "MODEL_RUNTIME")


def check_checkpoint(path, expected):
    path = Path(path).expanduser().resolve()
    from lib.file_load_audit import audit_load
    config_path = path.parent / "config.json"
    with audit_load("checkpoint_config", config_path, checkpoint=str(path), checked_fields=list(expected)):
        if not path.is_file():
            raise FileNotFoundError(str(path))
        if not config_path.is_file():
            raise FileNotFoundError("Missing training config: " + str(config_path))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError("Checkpoint config mismatch: {}: {} != {}".format(key, config.get(key), value))
    return str(path)
