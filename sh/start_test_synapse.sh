#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# CHECKPOINT必须明确指向完整训练权重，并与同目录config.json对应。MODEL_VARIANT和IMG_SIZE须与训练一致；SAVE_PNG=1生成EMCAD同方式的叠加图，默认仅保存体数据及CSV，避免高成本的全切片绘图。独立验证时追加--eval_split valid_vol --volume_path /真实验证体目录；正式测试不可限制病例数量，也不接受冒烟权重。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" test synapse "$@"
