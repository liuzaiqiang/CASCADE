"""检查作者18/12病例协议；不生成新的验证集，不修改共享列表。"""
from pathlib import Path
import re
from lib.file_load_audit import audit_load

# 检查数据清单、文件存在性、病例ID交集以及18/12病例数量。不读取图像内容，不重新切片，不生成随机验证集，也不修改任何共享文件。病例级检查和切片级检查不能混为一谈：同一病例的多个切片应属于同一集合。即便文件名不同，也不能把同一个病例分配到训练和评价两侧。
def check_splits(list_dir, train_root, test_root):
    root = Path(list_dir)
    groups = {}
    for split, directory, suffix in (
        ("train", train_root, ".npz"),
        ("test_vol", test_root, ".npy.h5"),
    ):
        path = root / (split + ".txt")
        with audit_load('Synapse_split_list', path, split=split) as audit:
            names = path.read_text(encoding="utf-8").splitlines()
            names = [name.strip() for name in names if name.strip()]
            if not names or len(set(names)) != len(names):
                raise ValueError("Empty/duplicate split: " + str(path))
            audit['sample_count'] = len(names)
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
