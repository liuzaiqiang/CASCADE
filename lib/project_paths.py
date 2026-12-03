"""公共资产路径；项目根目录为锚点，避免调用者工作目录变化导致路径漂移。"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(SHARED_ROOT / "data"))).expanduser().resolve()
PRETRAINED_ROOT = Path(os.environ.get("PRETRAINED_ROOT", str(SHARED_ROOT / "pretrained_pth"))).expanduser().resolve()
MODEL_OUTPUT_ROOT = PROJECT_ROOT / 'model_pth'
# 共享目录仅存放输入资产；本次训练生成的权重和配置保持在各模型项目内部。
SYNAPSE_ROOT = DATA_ROOT / "Synapse"
ACDC_ROOT = DATA_ROOT / "ACDC"
POLYP_ROOT = DATA_ROOT / "polyp" / "target"
PVT_WEIGHT = PRETRAINED_ROOT / "pvt" / "pvt_v2_b2.pth"
