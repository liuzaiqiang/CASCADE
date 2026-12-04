"""根据当前训练receipt或显式seed映射，启动已有测试入口。只调度，不训练、不重算榜单。"""
import json
import os
from pathlib import Path
import sys


def load_config(checkpoint):
    return json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))


def checkpoint_from_run(receipt, family):
    log = Path(receipt.read_text(encoding="utf-8").strip())
    # RUN_OUTPUT来自三个现有训练入口；仅接受这次独立日志中的唯一目录。
    with log.open(encoding="utf-8", errors="replace") as stream:
        paths = [line.split(":", 1)[1].strip() for line in stream if line.startswith("RUN_OUTPUT:")]
    if len(paths) != 1:
        raise ValueError("Expected exactly one RUN_OUTPUT in " + str(log))
    root = Path(paths[0]).resolve(strict=True)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if family == "synapse" and config.get("synapse_topk_enabled") == 1:
        manifest = json.loads((root / "synapse_topk_manifest.json").read_text(encoding="utf-8"))
        entries = manifest["entries"]
        if not entries:
            raise ValueError("No Top-N candidate; cannot test without a checkpoint")
        # 沿用训练期已经产生的榜单顺序及Dice排名，绝不利用独立测试指标重新选择。
        entry = entries[0]
        name = entry["checkpoint"]
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint name in manifest")
    elif family == "polyp":
        if config.get("polyp_protocol") == "paper" and config.get("checkpoint_policy") != "author_test_soft_dice":
            raise ValueError("Historical non-author paper policy; retrain before author-protocol queue test")
        name = "PolypPVT-CASCADE.pth"
    else:
        name = "best.pth"
    return (root / name).resolve(strict=True)


def checkpoint_from_map(source, seed):
    rows = {}
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        key, sep, value = line.partition("\t")
        if not sep or not key.isdecimal() or not Path(value).is_absolute() or key in rows:
            raise ValueError("Invalid or duplicate checkpoint-map row {}".format(number))
        rows[key] = Path(value)
    if str(seed) not in rows:
        raise ValueError("Missing explicit checkpoint for seed " + str(seed))
    return rows[str(seed)].resolve(strict=True)


def test_command(family, seed, checkpoint, launcher):
    if not checkpoint.is_file() or checkpoint.suffix != ".pth":
        raise ValueError("Not a PTH checkpoint: " + str(checkpoint))
    cfg = load_config(checkpoint)
    if cfg.get("seed") != seed or cfg.get("smoke_test"):
        raise ValueError("Checkpoint seed mismatch or smoke checkpoint")
    env = dict(os.environ, CHECKPOINT=str(checkpoint), SEED=str(seed),
               IMG_SIZE=str(cfg["img_size"]), CASCADE_QUEUE_WAIT="1")
    args = ["bash", str(launcher)]
    if family == "polyp":
        name = cfg["dataset_name"]
        if not cfg.get("train_path") or "batchsize" not in cfg:
            raise ValueError("Not a Polyp training config")
        train_path = Path(cfg["train_path"]).resolve()
        if cfg.get("polyp_protocol", "internal") == "paper":
            env.update(POLYP_PROTOCOL="paper", DATASET_NAME="all", PAPER_POLYP_ROOT=cfg["paper_root"])
        else:
            if train_path.parent.name != name or train_path.name != "train":
                raise ValueError("Nonstandard Polyp training layout; use explicit single test")
            env.update(POLYP_PROTOCOL="internal", DATASET_NAME=name, POLYP_ROOT=str(train_path.parent.parent))
        env.update(OUTPUT_DIR=str(checkpoint.parent / "evaluations" / os.environ["CASCADE_QUEUE_ID"] /
                                   (os.environ["CASCADE_QUEUE_ITEM_STAMP"] + "_" + os.environ.get("CASCADE_QUEUE_ITEM", "0"))))
    else:
        expected_classes = 9 if family == "synapse" else 4
        if cfg.get("num_classes") != expected_classes:
            raise ValueError("Checkpoint dataset class count mismatch")
        env.update(MODEL_VARIANT=cfg["model_variant"], BATCH_SIZE=str(cfg["batch_size"]),
                   MAX_EPOCHS=str(cfg["max_epochs"]),
                   BASE_LR=str(cfg["base_lr"] if family == "synapse" else cfg["lr"]))
        for key in ("volume_path", "list_dir", "num_classes", "deterministic",
                    "vit_name", "n_skip", "vit_patches_size"):
            args.extend(["--" + key, str(cfg[key])])
        if family == "acdc":
            for key in ("root_dir", "z_spacing"):
                args.extend(["--" + key, str(cfg[key])])
    return args, env


def main():
    family, seed, source, mode, launcher = sys.argv[1:]
    seed = int(seed)
    source = Path(source)
    checkpoint = (checkpoint_from_map(source, seed) if mode == "test"
                  else checkpoint_from_run(source, family))
    args, env = test_command(family, seed, checkpoint, Path(launcher))
    print("[QUEUE] TEST_CHECKPOINT seed={} path={}".format(seed, checkpoint), flush=True)
    os.execvpe(args[0], args, env)


if __name__ == "__main__":
    main()
