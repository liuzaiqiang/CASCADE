#!/usr/bin/env bash
# 该入口仅设置用户常改的参数并调用统一启动器；实际 Python 参数、日志及 nohup 由 launch.sh 管理。
set -euo pipefail

# ==================== 测试参数 ====================
# 模型、输入尺寸、种子、类别、数据协议等从权重同级config.json读取；不设置训练默认值。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 完整分割模型.pth的绝对路径，必填；同级须保留config.json。
export CHECKPOINT="${CHECKPOINT:-}"
# 1保存分割叠加PNG，增加磁盘与I/O开销。
export SAVE_PNG="${SAVE_PNG:-1}"
# 1仅测试有限病例，不能作为正式结果。
export SMOKE_TEST="${SMOKE_TEST:-0}"
# 仅冒烟模式生效。
export MAX_TEST_CASES="${MAX_TEST_CASES:-1}"

# ==================== 服务器路径（通常无需修改） ====================
# 不设置则由统一启动器自动探测Conda；显式双空可沿用当前激活环境。
#210
export CONDA_BASE="${CONDA_BASE:-/home/lzq/lzqEnvs/miniconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/lzq/lzqEnvs/miniconda3/envs/cascade}"


# 公共资产默认相对于项目根向上四级；不同目录布局时才取消注释并配置。
# export DATA_ROOT="/absolute/path/to/data"
# export PRETRAINED_ROOT="/absolute/path/to/pretrained_pth"
# Python可执行文件默认使用激活环境中的python；通常无需设置。
# export PYTHON_BIN="python"

# ==================== 启动逻辑（通常无需修改） ====================
# exec替换当前包装进程，原样传递追加参数；队列模式等待实际Python退出。
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" test synapse "$@"
