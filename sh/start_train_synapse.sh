#!/usr/bin/env bash
# 该入口仅设置用户常改的参数并调用统一启动器；实际 Python 参数、日志及 nohup 由 launch.sh 管理。
set -euo pipefail

# ==================== 常用实验参数（优先修改这里） ====================
# 物理 GPU 编号；单个任务仅使用一张卡，队列会继承该值。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 可选 TransCASCADE 或 PVT-CASCADE；测试必须与训练一致，不能混用模型权重。
export MODEL_VARIANT="${MODEL_VARIANT:-TransCASCADE}"
# 随机种子；队列通过外部变量逐次传入，显式设置优先于这里的默认值。
export SEED="${SEED:-2222}"
# 网络输入的边长，需与训练配置一致；多器官任务通常使用224，息肉使用352。
export IMG_SIZE="${IMG_SIZE:-224}"
# 每次加载的二维图像数量，显存不足时可降低；息肉每批还有三尺度优化。
export BATCH_SIZE="${BATCH_SIZE:-24}"
# 最大训练轮数。
export MAX_EPOCHS="${MAX_EPOCHS:-150}"
# AdamW 初始学习率，测试时用于追溯训练配置。
export BASE_LR="${BASE_LR:-0.0001}"
# DataLoader 并行读取进程数；内存或共享内存不足时可降低到0排查。
export NUM_WORKERS="${NUM_WORKERS:-8}"
# 1开启在线Top-N，0关闭；权重排名只依据Dice。
export SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
# 当前榜单最多保留的候选权重数；淘汰权重删除，历史指标保留。
export SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-${TOP_N:-5}}"
# 入榜门槛，单位为百分数，例如85.0表示Dice≥0.85。Synapse若榜单为空则自动测试没有候选。
export SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-80.0}"
# 1额外保存训练末轮last.pth，0关闭；不改变榜单。
export SAVE_LAST="${SAVE_LAST:-1}"
# 1仅运行有限步冒烟测试，不可用于正式实验。
export SMOKE_TEST="${SMOKE_TEST:-0}"
# 仅冒烟模式使用，限制训练批次数。
export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-2}"
# 仅冒烟模式使用，限制评估病例数。
export MAX_VALID_CASES="${MAX_VALID_CASES:-1}"

# ==================== 服务器路径（通常无需修改） ====================
# 不设置则由统一启动器自动探测Conda；显式双空可沿用当前激活环境。
#210
export CONDA_BASE="${CONDA_BASE:-/home/lzq/lzqEnvs/miniconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/lzq/lzqEnvs/miniconda3/envs/cascade}"


# 公共资产默认相对于项目根向上四级；不同目录布局时才取消注释并配置。
# export DATA_ROOT="/absolute/path/to/data"
# export PRETRAINED_ROOT="/absolute/path/to/pretrained_pth"
# 仅训练可覆盖具体编码器预训练文件，不是完整分割模型checkpoint。
# export PRETRAINED_WEIGHT="/absolute/path/to/encoder_weight"
# Python可执行文件默认使用激活环境中的python；通常无需设置。
# export PYTHON_BIN="python"

# ==================== 启动逻辑（通常无需修改） ====================
# exec替换当前包装进程，原样传递追加参数；队列模式等待实际Python退出。
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train synapse "$@"
