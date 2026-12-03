"""独立实验目录：按实际核心参数分层，时间戳防止覆盖。"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from lib.project_paths import PROJECT_ROOT

def safe(value):
    return re.sub(r"[^A-Za-z0-9._+-]", "-", str(value)).strip(".") or "na"

def reserve(family, dataset, variant, size, batch, epochs, lr, seed, output=None):
    root = Path(output or PROJECT_ROOT / "model_pth").expanduser().resolve()
    if root.name.lower() == family.lower():
        root = root.parent
    base = root / family / ("dataset_" + safe(dataset)) / ("model_" + safe(variant))
    for key, value in (("img", size), ("batch", batch), ("epochs", epochs), ("lr", lr), ("seed", seed)):
        base = base / (key + "_" + safe(value))
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    result = base / stamp
    result.mkdir(parents=True, exist_ok=False)
    return str(result)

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
