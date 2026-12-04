"""论文联合训练/独立测试协议的只读路径及样本检查，不依赖PyTorch。
作者数据包重命名后的默认路径：data/polyp/cascade_polyp_TrainDataset 和 cascade_polyp_TestDataset/<benchmark>。
不生成随机划分、不复制数据。paper模式按作者代码使用测试Dice选权重。
"""
from pathlib import Path
import hashlib

PAPER_DATASET = "Kvasir_ClinicDB"
PAPER_TEST_COUNTS = {
    "Kvasir": 100, "CVC-ClinicDB": 64, "CVC-ColonDB": 380,
    "CVC-300": 60, "ETIS-LaribPolypDB": 196,
}
ALIASES = {
    "ClinicDB": "CVC-ClinicDB", "ColonDB": "CVC-ColonDB",
    "EndoScene": "CVC-300", "ETIS": "ETIS-LaribPolypDB",
    "ETIS-LaribDB": "ETIS-LaribPolypDB",
    "Kvasir-SEG": "Kvasir",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

def canonical_test_name(name):
    name = ALIASES.get(name, name)
    if name not in PAPER_TEST_COUNTS:
        raise ValueError("Unknown paper benchmark: " + name)
    return name

def pair_index(root):
    root = Path(root)
    def scan(directory):
        index = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if path.stem in index:
                    raise ValueError("Duplicate sample stem: " + str(path))
                index[path.stem] = path
        return index
    images, masks = scan(root / "images"), scan(root / "masks")
    if not images or images.keys() != masks.keys():
        raise ValueError("Empty or unmatched image/mask pairs: " + str(root))
    return [(images[key], masks[key]) for key in sorted(images)]

def image_hashes(pairs):
    return {hashlib.sha256(image.read_bytes()).hexdigest() for image, _ in pairs}

def inspect_paper_protocol(train_root, test_root, validation_root=None):
    """接受论文1448/64及PraNet、同作者G-CASCADE补充材料1450/62两种已公开口径。
    文件数和精确哈希只能验证基本划分，不能证明视频级去重或原始官方文件身份。
    """
    train = pair_index(train_root)
    valid = pair_index(validation_root) if validation_root else []
    train_count = len(train) + len(valid)
    clinic_count = {1448: 64, 1450: 62}.get(train_count)
    if clinic_count is None:
        raise ValueError("Expected documented training pool size 1448 or 1450 (train+optional val)")
    expected_counts = dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic_count})
    train_hash = image_hashes(train)
    valid_hash = image_hashes(valid)
    if train_hash & valid_hash:
        raise ValueError("Exact image overlap between training and validation")
    counts = {"train": len(train), "validation": len(valid)}
    for name, expected in expected_counts.items():
        pairs = pair_index(Path(test_root) / name)
        if len(pairs) != expected:
            raise ValueError("{} expected {} pairs, found {}".format(name, expected, len(pairs)))
        if (train_hash | valid_hash) & image_hashes(pairs):
            raise ValueError("Exact train/validation image overlap with paper test: " + name)
        counts[name] = len(pairs)
    return counts
