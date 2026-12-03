"""检查作者18/12病例协议；不生成新的验证集，不修改共享列表。"""
from pathlib import Path
import re

def check_splits(list_dir, train_root, test_root):
    root = Path(list_dir)
    groups = {}
    for split, directory, suffix in (
        ("train", train_root, ".npz"),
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
    for a, b in (("train", "test_vol"),):
        if groups[a] & groups[b]:
            raise ValueError("Patient leakage: {} / {}: {}".format(a, b, sorted(groups[a] & groups[b])))
    if len(groups['train']) != 18 or len(groups['test_vol']) != 12:
        raise ValueError('Expected author Synapse 18/12 case split, got {}/{}'.format(len(groups['train']), len(groups['test_vol'])))
    return groups
