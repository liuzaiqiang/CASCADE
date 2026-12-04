"""检查作者18/12病例协议；不生成新的验证集，不修改共享列表。"""
# 从 pathlib 引入 Path，供本文件的synapse_splits.py逻辑调用。
from pathlib import Path
# 导入 re，使后续代码可以访问对应库的接口。
import re
# 从 lib.file_load_audit 引入 audit_load，供本文件的synapse_splits.py逻辑调用。
from lib.file_load_audit import audit_load

# 检查数据清单、文件存在性、病例ID交集以及18/12病例数量。不读取图像内容，不重新切片，不生成随机验证集，也不修改任何共享文件。病例级检查和切片级检查不能混为一谈：同一病例的多个切片应属于同一集合。即便文件名不同，也不能把同一个病例分配到训练和评价两侧。
# 定义 check_splits 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def check_splits(list_dir, train_root, test_root):
    # 设置数据或实验根目录（root）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    root = Path(list_dir)
    # 设置groups（groups）：初始化容器，随后按需要填充数据或记录。
    groups = {}
    for split, directory, suffix in (
        ("train", train_root, ".npz"),
        ("test_vol", test_root, ".npy.h5"),
    ):
        # 设置文件路径（path）：计算或取得 root / (split + ".txt")，供当前 check_splits 中的后续语句使用。
        path = root / (split + ".txt")
        # 进入上下文 audit_load('Synapse_split_list', path, split=split) as audit；退出时由上下文管理器负责释放资源或恢复状态。
        with audit_load('Synapse_split_list', path, split=split) as audit:
            # 设置names（names）：计算或取得 path.read_text(encoding="utf-8").splitlines()，供当前 check_splits 中的后续语句使用。
            names = path.read_text(encoding="utf-8").splitlines()
            # 设置names（names）：计算或取得 [name.strip() for name in names if name.strip()]，供当前 check_splits 中的后续语句使用。
            names = [name.strip() for name in names if name.strip()]
            # 检查条件 not names or len(set(names)) != len(names)；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not names or len(set(names)) != len(names):
                # 显式抛出异常 ValueError("Empty/duplicate split: " + str(path))，停止当前无效流程，保留报错信息供排查。
                raise ValueError("Empty/duplicate split: " + str(path))
            # 设置audit['sample_count']（audit['sample_count']）：计算或取得 len(names)，供当前 check_splits 中的后续语句使用。
            audit['sample_count'] = len(names)
        # 设置cases（cases）：计算或取得 set()，供当前 check_splits 中的后续语句使用。
        cases = set()
        # 遍历 names，每次将当前元素绑定给 name，然后执行循环体。
        for name in names:
            # 设置pattern（pattern）：计算或取得 r"(case\d+)_slice\d+" if split == "train" else r"(case\d+)"，供当前 check_splits 中的后续语句使用。
            pattern = r"(case\d+)_slice\d+" if split == "train" else r"(case\d+)"
            # 设置match（match）：计算或取得 re.fullmatch(pattern, name)，供当前 check_splits 中的后续语句使用。
            match = re.fullmatch(pattern, name)
            # 检查条件 not match；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not match:
                # 显式抛出异常 ValueError("Invalid sample ID: " + name)，停止当前无效流程，保留报错信息供排查。
                raise ValueError("Invalid sample ID: " + name)
            # 调用 cases.add，执行当前 check_splits 所需的操作；参数决定处理对象和行为。
            cases.add(match.group(1))
            # 检查条件 not (Path(directory) / (name + suffix)).is_file()；仅条件成立时进入下方分支，否则继续检查后续分支。
            if not (Path(directory) / (name + suffix)).is_file():
                # 显式抛出异常 FileNotFoundError(str(Path(directory) / (name + suffix)))，停止当前无效流程，保留报错信息供排查。
                raise FileNotFoundError(str(Path(directory) / (name + suffix)))
        # 设置groups[split]（groups[split]）：计算或取得 cases，供当前 check_splits 中的后续语句使用。
        groups[split] = cases
    # 遍历 (("train", "test_vol"),)，每次将当前元素绑定给 a, b，然后执行循环体。
    for a, b in (("train", "test_vol"),):
        # 检查条件 groups[a] & groups[b]；仅条件成立时进入下方分支，否则继续检查后续分支。
        if groups[a] & groups[b]:
            # 显式抛出异常 ValueError("Patient leakage: {} / {}: {}".format(a, b, sorted(groups[a] & groups[b])))，停止当前无效流程，保留报错信息供排查。
            raise ValueError("Patient leakage: {} / {}: {}".format(a, b, sorted(groups[a] & groups[b])))
    # 检查条件 len(groups['train']) != 18 or len(groups['test_vol']) != 12；仅条件成立时进入下方分支，否则继续检查后续分支。
    if len(groups['train']) != 18 or len(groups['test_vol']) != 12:
        # 显式抛出异常 ValueError('Expected author Synapse 18/12 case split, got {}/{}'.format(len(groups['train']), len(groups['test_vol'])))，停止当前无效流程，保留报错信息供排查。
        raise ValueError('Expected author Synapse 18/12 case split, got {}/{}'.format(len(groups['train']), len(groups['test_vol'])))
    # 结束当前函数并将 groups 返回调用者，作为后续计算或判断的输入。
    return groups
