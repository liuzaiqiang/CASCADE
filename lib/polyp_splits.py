"""只读检查内部划分的文件身份；不能替代患者/视频序列级划分审计。"""
# 从 pathlib 引入 Path，供本文件的polyp_splits.py逻辑调用。
from pathlib import Path
# 导入 hashlib，使后续代码可以访问对应库的接口。
import hashlib
import os
# 从 lib.file_load_audit 引入 audit_load，供本文件的polyp_splits.py逻辑调用。
from lib.file_load_audit import audit_load

# 定义 check_polyp_splits 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def check_polyp_splits(train, valid):
    check_overlap = os.environ.get('POLYP_CHECK_SPLIT_OVERLAP', '0') == '1'
    # 定义 scan 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
    def scan(root):
        # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        root = Path(root)
        # 设置index（index）：初始化容器，随后按需要填充数据或记录。
        index = {}
        # 遍历 ("images", "masks")，每次将当前元素绑定给 subdir，然后执行循环体。
        for subdir in ("images", "masks"):
            # 设置paths（paths）：计算或取得 sorted(p for p in (root / subdir).iterdir()，供当前 scan 中的后续语句使用。
            paths = sorted(p for p in (root / subdir).iterdir()
                           if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
            # 设置result（result）：初始化容器，随后按需要填充数据或记录。
            result = {}
            # 遍历 paths，每次将当前元素绑定给 path，然后执行循环体。
            for path in paths:
                # 检查条件 path.stem in result；仅条件成立时进入下方分支，否则继续检查后续分支。
                if path.stem in result:
                    # 显式抛出异常 ValueError("Duplicate sample stem: " + str(path))，停止当前无效流程，保留报错信息供排查。
                    raise ValueError("Duplicate sample stem: " + str(path))
                # 设置result[path.stem]（result[path.stem]）：计算或取得 path，供当前 scan 中的后续语句使用。
                result[path.stem] = path
            # 设置index[subdir]（index[subdir]）：计算或取得 result，供当前 scan 中的后续语句使用。
            index[subdir] = result
        # 检查条件 not index["images"] or index["images"].keys() != index["masks"].keys()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if not index["images"] or index["images"].keys() != index["masks"].keys():
            # 显式抛出异常 ValueError("Unmatched or empty image/mask set: " + str(root))，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Unmatched or empty image/mask set: " + str(root))
        # 设置hashes（hashes）：计算或取得 set()，供当前 scan 中的后续语句使用。
        hashes = set()
        # 遍历 index["images"].values()，每次将当前元素绑定给 path，然后执行循环体。
        for path in (index["images"].values() if check_overlap else []):
            # 进入上下文 audit_load('Polyp_split_image_hash', path, group=path.parent, first_sample=True)；退出时由上下文管理器负责释放资源或恢复状态。
            with audit_load('Polyp_split_image_hash', path, group=path.parent, first_sample=True):
                # 调用 hashes.add，执行当前 scan 所需的操作；参数决定处理对象和行为。
                hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
        # 结束当前函数并将 set(index["images"]), hashes 返回调用者，作为后续计算或判断的输入。
        return set(index["images"]), hashes
    # 设置a, ah（a, ah）：计算或取得 scan(train)，供当前 scan 中的后续语句使用。
    a, ah = scan(train)
    # 设置b, bh（b, bh）：计算或取得 scan(valid)，供当前 scan 中的后续语句使用。
    b, bh = scan(valid)
    # 检查条件 a & b or ah & bh；仅条件成立时进入下方分支，否则继续检查后续分支。
    if check_overlap and (a & b or ah & bh):
        # 显式抛出异常 ValueError("Train/validation sample ID or exact image content overlap")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Train/validation sample ID or exact image content overlap")
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    if check_overlap:
        print("Polyp train/val IDs and exact image hashes disjoint:", len(a), len(b))
