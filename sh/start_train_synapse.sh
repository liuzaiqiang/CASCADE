#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# 默认模型PVT-CASCADE；MODEL_VARIANT=TransCASCADE可明确切换。IMG_SIZE=224、BATCH_SIZE=24、MAX_EPOCHS=150、BASE_LR=1e-4，来自原Synapse代码的默认值，不能说已经核实为论文全部变体的最优值。SEED默认2222；NUM_WORKERS默认8；TOP_N默认3，仅根据独立验证Dice排序。SMOKE_TEST=1启用一个epoch、有限训练batch和验证病例，产物隔离，不能用于最终测试。共享病例级验证列表尚需用户在服务器上准备。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train synapse "$@"
