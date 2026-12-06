#!/usr/bin/env bash
# 该入口仅设置用户常改的参数并调用统一启动器；实际 Python 参数、日志及 nohup 由 launch.sh 管理。
set -euo pipefail

# ==================== 测试参数 ====================
# 模型、输入尺寸、种子、类别、数据协议等从权重同级config.json读取；不设置训练默认值。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 完整分割模型.pth的绝对路径，必填；同级须保留config.json。
export CHECKPOINT="${CHECKPOINT:-}"
# paper默认测试全部五集，可选择某个benchmark；internal自动使用训练数据集。
# export DATASET_NAME="Kvasir"
# 作者协议数据根，默认上四级data/polyp；需包含两个cascade_polyp专用目录。
# export PAPER_POLYP_ROOT="/absolute/path/to/polyp"
# 可选：预测输出目录，默认自动生成唯一时间戳目录。
# 默认在 CHECKPOINT 同级自动创建带时间戳的测试目录；无需配置 OUTPUT_DIR。
# 可选：指定权重同级尚不存在的新目录，例如 export OUTPUT_DIR="test_manual"
# internal协议专用根；不影响paper协议。
# export POLYP_ROOT="/absolute/path/to/cascade_polyp_target"

# ==================== 服务器路径（通常无需修改） ====================
# 不设置则由统一启动器自动探测Conda；显式双空可沿用当前激活环境。
# export CONDA_BASE="/absolute/path/to/conda"
# export CONDA_ENV_PREFIX="/absolute/path/to/conda/envs/cascade"
# 公共资产默认相对于项目根向上四级；不同目录布局时才取消注释并配置。
# export DATA_ROOT="/absolute/path/to/data"
# export PRETRAINED_ROOT="/absolute/path/to/pretrained_pth"
# Python可执行文件默认使用激活环境中的python；通常无需设置。
# export PYTHON_BIN="python"

# ==================== 启动逻辑（通常无需修改） ====================
# exec替换当前包装进程，原样传递追加参数；队列模式等待实际Python退出。
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" test polyp "$@"
