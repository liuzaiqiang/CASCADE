#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# CHECKPOINT显式指向训练产物PolypPVT-CASCADE.pth；DATASET_NAME与IMG_SIZE匹配训练。测试读取该数据集test目录；OUTPUT_DIR可覆盖独立预测输出根目录。保存最终参与指标计算的二值预测，而不是仅存软概率。作者逐图Min-Max仍保留，与统一指标实现的差异须在正式论文前处理。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" test polyp "$@"
