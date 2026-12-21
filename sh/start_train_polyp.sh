#!/usr/bin/env bash
# 该入口仅设置用户常改的参数并调用统一启动器；实际 Python 参数、日志及 nohup 由 launch.sh 管理。
set -euo pipefail

# ==================== 常用实验参数（优先修改这里） ====================
# 物理 GPU 编号；单个任务仅使用一张卡，队列会继承该值。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 与 Synapse 使用同一变体选项。默认保留原作者的 PVT-CASCADE。
export MODEL_VARIANT="${MODEL_VARIANT:-PVT-CASCADE}"
# DATASET_NAME=ColonDB 默认使用 train/val/test 独立划分；无数据集选项时沿用 paper。
# export POLYP_PROTOCOL="internal"
# 随机种子；队列通过外部变量逐次传入，显式设置优先于这里的默认值。
export SEED="${SEED:-2222}"
# 网络输入的边长，需与训练配置一致；多器官任务通常使用224，息肉使用352。
export IMG_SIZE="${IMG_SIZE:-352}"
# 每次加载的二维图像数量，显存不足时可降低；息肉每批还有三尺度优化。
export BATCH_SIZE="${BATCH_SIZE:-16}"
# 最大训练轮数。
export MAX_EPOCHS="${MAX_EPOCHS:-100}"
# AdamW 初始学习率，测试时用于追溯训练配置。
export BASE_LR="${BASE_LR:-0.0001}"
# DataLoader 并行读取进程数；内存或共享内存不足时可降低到0排查。
export NUM_WORKERS="${NUM_WORKERS:-4}"
# 1开启在线Top-N，0关闭；权重排名只依据Dice。
export POLYP_TOPK_ENABLED="${POLYP_TOPK_ENABLED:-1}"
# 当前榜单最多保留的候选权重数；淘汰权重删除，历史指标保留。
export POLYP_TOPK_SIZE="${POLYP_TOPK_SIZE:-6}"
# 入榜门槛，单位为百分数，例如85.0表示Dice≥0.85。独立全局Best不受此门槛限制。
export POLYP_TOPK_DICE_THRESHOLD="${POLYP_TOPK_DICE_THRESHOLD:-0.0}"
# 1额外保存训练末轮last.pth，0关闭；不改变榜单。
export SAVE_LAST="${SAVE_LAST:-1}"
# export DATASET_NAME="ColonDB"
# 作者协议数据根，默认上四级data/polyp；需包含两个cascade_polyp专用目录。
# export PAPER_POLYP_ROOT="/absolute/path/to/polyp"
# 可选：显式覆盖作者联合训练池；paper模式不允许独立val。
# export PAPER_TRAIN_PATH="/absolute/path/to/cascade_polyp_TrainDataset"
# internal协议专用根；不影响paper协议。
# export POLYP_ROOT="/absolute/path/to/cascade_polyp_target"

# ==================== 服务器路径（通常无需修改） ====================
# 外部变量可覆盖服务器默认值，显式双空可沿用当前激活环境。
#210
export CONDA_BASE="${CONDA_BASE-/home/lzq/lzqEnvs/miniconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-/home/lzq/lzqEnvs/miniconda3/envs/cascade}"


# 公共资产默认相对于项目根向上四级；不同目录布局时才取消注释并配置。
# export DATA_ROOT="/absolute/path/to/data"
# export PRETRAINED_ROOT="/absolute/path/to/pretrained_pth"
# 仅训练可覆盖具体编码器预训练文件，不是完整分割模型checkpoint。
# export PRETRAINED_WEIGHT="/absolute/path/to/encoder_weight"
# Python可执行文件默认使用激活环境中的python；通常无需设置。
# export PYTHON_BIN="python"

# ==================== 启动逻辑（通常无需修改） ====================
# exec替换当前包装进程，原样传递追加参数；队列模式等待实际Python退出。
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train polyp "$@"
