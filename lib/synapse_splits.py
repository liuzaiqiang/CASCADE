"""正式训练要求独立病例级验证集；不自动修改公共列表或随机拆分。"""
from pathlib import Path
import re

def check_splits(list_dir, train_root, valid_root, test_root):
    root = Path(list_dir)
    groups = {}
    for split, directory, suffix in (
        ("train", train_root, ".npz"), ("valid_vol", valid_root, ".npy.h5"),
        ("test_vol", test_root, ".npy.h5"),
    ):
        path = root / (split + ".txt")
        names = path.read_text(encoding="utf-8").splitlines()
        names = [name.strip() for name in names if name.strip()]
        if not names or len(set(names)) != len(names):
            raise ValueError("Empty/duplicate split: " + str(path))
        cases = set()
        for name in names:
            pattern = r"(case\d+)_slice\d+" if split == "train" else r"(case\d+)"
            match = re.fullmatch(pattern, name)
            if not match:
                raise ValueError("Invalid sample ID: " + name)
            cases.add(match.group(1))
            if not (Path(directory) / (name + suffix)).is_file():
                raise FileNotFoundError(str(Path(directory) / (name + suffix)))
        groups[split] = cases
    for a, b in (("train", "valid_vol"), ("train", "test_vol"), ("valid_vol", "test_vol")):
        if groups[a] & groups[b]:
            raise ValueError("Patient leakage: {} / {}: {}".format(a, b, sorted(groups[a] & groups[b])))
    return groups
