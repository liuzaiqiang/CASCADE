#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# 原始入口默认TransCASCADE，MODEL_VARIANT=PVT-CASCADE可切换，注意预训练文件格式不同。IMG_SIZE默认224、BATCH_SIZE默认12、MAX_EPOCHS默认150、BASE_LR默认1e-4。SEED用于初始化和增强随机过程。验证使用既有valid列表，不在训练中测试。真实患者分组及GPU运行未完成核实；目前不支持有限步冒烟，先做独立预检。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train acdc "$@"
