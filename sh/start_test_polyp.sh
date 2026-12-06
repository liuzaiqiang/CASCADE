#!/usr/bin/env bash
# 该入口仅设置用户常改的参数并调用统一启动器；实际 Python 参数、日志及 nohup 由 launch.sh 管理。
set -euo pipefail

# ==================== 常用实验参数（优先修改这里） ====================
# 物理 GPU 编号；单个任务仅使用一张卡，队列会继承该值。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# paper 为作者联合训练及五测试集协议；internal 为单数据集独立划分。
export POLYP_PROTOCOL="${POLYP_PROTOCOL:-paper}"
# 随机种子；队列通过外部变量逐次传入，显式设置优先于这里的默认值。
export SEED="${SEED:-2222}"
# 网络输入的边长，需与训练配置一致；多器官任务通常使用224，息肉使用352。
export IMG_SIZE="${IMG_SIZE:-352}"
# 记录训练配置使用的批量大小；实际三维病例评估按切片推理。
export BATCH_SIZE="${BATCH_SIZE:-16}"
# 与训练配置对应的轮数，仅供测试配置及日志追溯。
export MAX_EPOCHS="${MAX_EPOCHS:-100}"
# AdamW 初始学习率，测试时用于追溯训练配置。
export BASE_LR="${BASE_LR:-0.0001}"
# 完整分割模型.pth的绝对路径，必填；同级须保留config.json。
export CHECKPOINT="${CHECKPOINT:-}"
# paper训练时DATASET_NAME由启动器固定为Kvasir_ClinicDB；paper测试未设置时为all，internal未设置时为ColonDB。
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
