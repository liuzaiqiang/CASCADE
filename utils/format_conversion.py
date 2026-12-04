"""离线格式转换工具；默认公共数据目录，仅在显式运行时写入。"""
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 从 pathlib 引入 Path，供本文件的format_conversion.py逻辑调用。
from pathlib import Path
# 导入 sys，使后续代码可以访问对应库的接口。
import sys
# 从 PIL 引入 Image，供本文件的format_conversion.py逻辑调用。
from PIL import Image
# 导入 random，使后续代码可以访问对应库的接口。
import random
# 检查条件 __package__ in (None, '')；仅条件成立时进入下方分支，否则继续检查后续分支。
if __package__ in (None, ''):
    # 调用 sys.path.insert，执行当前 format_conversion.py 所需的操作；参数决定处理对象和行为。
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# 从 lib.project_paths 引入 DATA_ROOT，供本文件的format_conversion.py逻辑调用。
from lib.project_paths import DATA_ROOT

# 定义 tif2png 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def tif2png(_src_path, _dst_path):
    # Pillow替代已从SciPy移除的misc.imsave；保留原始像素类别，不做归一化。
    # 进入上下文 Image.open(_src_path) as tif；退出时由上下文管理器负责释放资源或恢复状态。
    with Image.open(_src_path) as tif:
        # 调用 tif.save，执行当前 tif2png 所需的操作；参数决定处理对象和行为。
        tif.save(_dst_path)

# 定义 data_split 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def data_split(src_list):
    # 结束当前函数并将 random.sample(range(len(src_list)), 550) 返回调用者，作为后续计算或判断的输入。
    return random.sample(range(len(src_list)), 550)

# 检查条件 __name__ == '__main__'；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == '__main__':
    # 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 data_split 中的后续语句使用。
    parser = argparse.ArgumentParser()
    # 设置数据或实验根目录（root）：计算或取得 DATA_ROOT / 'CVC-EndoSceneStill' / 'CVC-612' / 'test_split'，供当前 data_split 中的后续语句使用。
    root = DATA_ROOT / 'CVC-EndoSceneStill' / 'CVC-612' / 'test_split'
    # 注册命令行选项 --src_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--src_dir', default=str(root / 'masks_tif'))
    # 注册命令行选项 --dst_dir；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument('--dst_dir', default=str(root / 'masks'))
    # 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
    args = parser.parse_args()
    # 设置source（source）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    source = Path(args.src_dir)
    # 设置target（target）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    target = Path(args.dst_dir)
    # 检查条件 not source.is_dir()；仅条件成立时进入下方分支，否则继续检查后续分支。
    if not source.is_dir():
        # 显式抛出异常 FileNotFoundError(source)，停止当前无效流程，保留报错信息供排查。
        raise FileNotFoundError(source)
    # 调用 target.mkdir，执行当前 data_split 所需的操作；参数决定处理对象和行为。
    target.mkdir(parents=True, exist_ok=True)
    # 遍历 sorted(source.iterdir())，每次将当前元素绑定给 path，然后执行循环体。
    for path in sorted(source.iterdir()):
        # 检查条件 path.suffix.lower() not in ('.tif', '.tiff')；仅条件成立时进入下方分支，否则继续检查后续分支。
        if path.suffix.lower() not in ('.tif', '.tiff'):
            # 跳过当前循环剩余步骤，直接处理下一个元素。
            continue
        # 设置out（out）：计算或取得 target / (path.stem + '.png')，供当前 data_split 中的后续语句使用。
        out = target / (path.stem + '.png')
        # 检查条件 out.exists()；仅条件成立时进入下方分支，否则继续检查后续分支。
        if out.exists():
            # 显式抛出异常 FileExistsError(out)，停止当前无效流程，保留报错信息供排查。
            raise FileExistsError(out)
        # 调用 tif2png，执行当前 data_split 所需的操作；参数决定处理对象和行为。
        tif2png(path, out)
