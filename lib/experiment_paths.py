"""独立实验目录：按实际核心参数分层，时间戳防止覆盖。"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from lib.project_paths import PROJECT_ROOT, MODEL_OUTPUT_ROOT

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
def record(directory, args):
    path = Path(directory) / "config.json"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config = dict(vars(args))
    config.update(git_commit=commit, python=sys.version, argv=sys.argv)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2, default=str)

def check_checkpoint(path, expected):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    config_path = path.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Missing training config: " + str(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("Checkpoint config mismatch: {}: {} != {}".format(key, config.get(key), value))
    return str(path)
