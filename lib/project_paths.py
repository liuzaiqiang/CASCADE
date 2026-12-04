"""公共资产路径；项目根目录为锚点，避免调用者工作目录变化导致路径漂移。"""
import os
from pathlib import Path

# 通过当前模块文件的绝对路径获取项目根目录。lib位于项目内部一级，第一次parent得到lib目录，第二次得到CASCADE根。这样即使从其他工作目录通过绝对脚本路径启动，或者由调度系统改变当前目录，默认公共资源仍然保持一致。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 从项目根向上准确四级并规范化路径，不是从lib目录向上四级，也不是从调用者终端所在目录计算。共享根应包含data与pretrained_pth；如果实际部署目录层次不同，应使用显式环境变量覆盖而不是修改多个训练脚本。
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(SHARED_ROOT / "data"))).expanduser().resolve()
PRETRAINED_ROOT = Path(os.environ.get("PRETRAINED_ROOT", str(SHARED_ROOT / "pretrained_pth"))).expanduser().resolve()
# 实验输出和公共输入应分开管理。默认在当前模型项目根目录下创建model_pth，防止不同项目相互覆盖训练权重。测试时明确选择完整分割权重，不能自动把公共编码器预训练文件作为分割网络权重。
MODEL_OUTPUT_ROOT = PROJECT_ROOT / 'model_pth'
# 共享目录仅存放输入资产；本次训练生成的权重和配置保持在各模型项目内部。
SYNAPSE_ROOT = DATA_ROOT / "Synapse"
ACDC_ROOT = DATA_ROOT / "ACDC"
POLYP_ROOT = DATA_ROOT / "polyp" / "cascade_polyp_target"
PVT_WEIGHT = PRETRAINED_ROOT / "pvt" / "pvt_v2_b2.pth"
