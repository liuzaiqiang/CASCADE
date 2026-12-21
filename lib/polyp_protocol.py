"""论文联合训练/独立测试协议的只读路径及样本检查，不依赖PyTorch。
作者数据包重命名后的默认路径：data/polyp/cascade_polyp_TrainDataset 和 cascade_polyp_TestDataset/<benchmark>。
不生成随机划分、不复制数据。paper模式按作者代码使用测试Dice选权重。
"""
# 从 pathlib 引入 Path，供本文件的polyp_protocol.py逻辑调用。
from pathlib import Path
# 导入 hashlib，使后续代码可以访问对应库的接口。
import hashlib
import os

# 设置PAPER_DATASET（PAPER_DATASET）：计算或取得 "Kvasir_ClinicDB"，供当前 polyp_protocol.py 中的后续语句使用。
PAPER_DATASET = "Kvasir_ClinicDB"
# 设置PAPER_TEST_COUNTS（PAPER_TEST_COUNTS）：初始化容器，随后按需要填充数据或记录。
PAPER_TEST_COUNTS = {
    "Kvasir": 100, "CVC-ClinicDB": 64, "CVC-ColonDB": 380,
    "CVC-300": 60, "ETIS-LaribPolypDB": 196,
}
# 设置ALIASES（ALIASES）：初始化容器，随后按需要填充数据或记录。
ALIASES = {
    "ClinicDB": "CVC-ClinicDB", "ColonDB": "CVC-ColonDB",
    "EndoScene": "CVC-300", "ETIS": "ETIS-LaribPolypDB",
    "ETIS-LaribDB": "ETIS-LaribPolypDB",
    "Kvasir-SEG": "Kvasir",
}
# 设置IMAGE_SUFFIXES（IMAGE_SUFFIXES）：初始化容器，随后按需要填充数据或记录。
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# 定义 canonical_test_name 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def canonical_test_name(name):
    # 设置name（name）：计算或取得 ALIASES.get(name, name)，供当前 canonical_test_name 中的后续语句使用。
    name = ALIASES.get(name, name)
    # 检查条件 name not in PAPER_TEST_COUNTS；仅条件成立时进入下方分支，否则继续检查后续分支。
    if name not in PAPER_TEST_COUNTS:
        # 显式抛出异常 ValueError("Unknown paper benchmark: " + name)，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Unknown paper benchmark: " + name)
    # 结束当前函数并将 name 返回调用者，作为后续计算或判断的输入。
    return name

# 定义 pair_index 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def pair_index(root):
    # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    root = Path(root)
    # 定义 scan 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def scan(directory):
        # 设置index（index）：初始化容器，随后按需要填充数据或记录。
        index = {}
        # 遍历 sorted(directory.iterdir())，每次将当前元素绑定给 path，然后执行循环体。
        for path in sorted(directory.iterdir()):
            # 检查条件 path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES；仅条件成立时进入下方分支，否则继续检查后续分支。
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                # 检查条件 path.stem in index；仅条件成立时进入下方分支，否则继续检查后续分支。
                if path.stem in index:
                    # 显式抛出异常 ValueError("Duplicate sample stem: " + str(path))，停止当前无效流程，保留报错信息供排查。
                    raise ValueError("Duplicate sample stem: " + str(path))
                # 设置index[path.stem]（index[path.stem]）：计算或取得 path，供当前 scan 中的后续语句使用。
                index[path.stem] = path
        # 结束当前函数并将 index 返回调用者，作为后续计算或判断的输入。
        return index
    # 设置images, masks（images, masks）：计算或取得 scan(root / "images"), scan(root / "masks")，供当前 scan 中的后续语句使用。
    images, masks = scan(root / "images"), scan(root / "masks")
    # 检查条件 not images or images.keys() != masks.keys()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not images or images.keys() != masks.keys():
        # 显式抛出异常 ValueError("Empty or unmatched image/mask pairs: " + str(root))，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Empty or unmatched image/mask pairs: " + str(root))
    # 结束当前函数并将 [(images[key], masks[key]) for key in sorted(images)] 返回调用者，作为后续计算或判断的输入。
    return [(images[key], masks[key]) for key in sorted(images)]

# 定义 image_hashes 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def image_hashes(pairs):
    # 结束当前函数并将 {hashlib.sha256(image.read_bytes()).hexdigest() for image, _ in pairs} 返回调用者，作为后续计算或判断的输入。
    return {hashlib.sha256(image.read_bytes()).hexdigest() for image, _ in pairs}

# 定义 inspect_paper_protocol 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def inspect_paper_protocol(train_root, test_root, validation_root=None):
    """接受论文1448/64及PraNet、同作者G-CASCADE补充材料1450/62两种已公开口径。
    文件数和精确哈希只能验证基本划分，不能证明视频级去重或原始官方文件身份。
    """
    # 设置train（train）：计算或取得 pair_index(train_root)，供当前 inspect_paper_protocol 中的后续语句使用。
    train = pair_index(train_root)
    # 设置valid（valid）：计算或取得 pair_index(validation_root) if validation_root else []，供当前 inspect_paper_protocol 中的后续语句使用。
    valid = pair_index(validation_root) if validation_root else []
    # 设置train_count（train_count）：计算或取得 len(train) + len(valid)，供当前 inspect_paper_protocol 中的后续语句使用。
    train_count = len(train) + len(valid)
    # 设置clinic_count（clinic_count）：初始化容器，随后按需要填充数据或记录。
    clinic_count = {1448: 64, 1450: 62}.get(train_count)
    # 检查条件 clinic_count is None；仅条件成立时进入下方分支，否则继续检查后续分支。
    if clinic_count is None:
        # 显式抛出异常 ValueError("Expected documented training pool size 1448 or 1450 (train+optional val)")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Expected documented training pool size 1448 or 1450 (train+optional val)")
    # 设置expected_counts（expected_counts）：计算或取得 dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic_count})，供当前 inspect_paper_protocol 中的后续语句使用。
    expected_counts = dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic_count})
    # 设置train_hash（train_hash）：计算或取得 image_hashes(train)，供当前 inspect_paper_protocol 中的后续语句使用。
    check_overlap = os.environ.get('POLYP_CHECK_SPLIT_OVERLAP', '0') == '1'
    train_hash = image_hashes(train) if check_overlap else set()
    # 设置valid_hash（valid_hash）：计算或取得 image_hashes(valid)，供当前 inspect_paper_protocol 中的后续语句使用。
    valid_hash = image_hashes(valid) if check_overlap else set()
    # 检查条件 train_hash & valid_hash；仅条件成立时进入下方分支，否则继续检查后续分支。
    if train_hash & valid_hash:
        # 显式抛出异常 ValueError("Exact image overlap between training and validation")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Exact image overlap between training and validation")
    # 设置counts（counts）：初始化容器，随后按需要填充数据或记录。
    counts = {"train": len(train), "validation": len(valid)}
    # 遍历 expected_counts.items()，每次将当前元素绑定给 name, expected，然后执行循环体。
    for name, expected in expected_counts.items():
        # 设置pairs（pairs）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        pairs = pair_index(Path(test_root) / name)
        # 检查条件 len(pairs) != expected；仅条件成立时进入下方分支，否则继续检查后续分支。
        if len(pairs) != expected:
            # 显式抛出异常 ValueError("{} expected {} pairs, found {}".format(name, expected, len(pairs)))，停止当前无效流程，保留报错信息供排查。
            raise ValueError("{} expected {} pairs, found {}".format(name, expected, len(pairs)))
        # 检查条件 (train_hash | valid_hash) & image_hashes(pairs)；仅条件成立时进入下方分支，否则继续检查后续分支。
        if check_overlap and (train_hash | valid_hash) & image_hashes(pairs):
            # 显式抛出异常 ValueError("Exact train/validation image overlap with paper test: " + name)，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Exact train/validation image overlap with paper test: " + name)
        # 设置counts[name]（counts[name]）：计算或取得 len(pairs)，供当前 inspect_paper_protocol 中的后续语句使用。
        counts[name] = len(pairs)
    # 结束当前函数并将 counts 返回调用者，作为后续计算或判断的输入。
    return counts
