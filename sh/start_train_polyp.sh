#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# DATASET_NAME默认ColonDB，实际读取共享目录polyp/target/ColonDB/train与val。默认352像素、batch16、100轮、学习率1e-4、AdamW；保留作者多尺度训练和四头结构损失。NUM_WORKERS默认4；SEED默认2222为工程补充配置，并非论文确认种子。内部ColonDB实验与原作者外部泛化协议不同。当前尚无真实数据有限步训练验收。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train polyp "$@"
