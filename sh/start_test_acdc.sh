#!/usr/bin/env bash
# 使用统一入口；本文件只选择任务和阶段，其他参数由环境变量或追加的Python参数显式控制。
# "$@"保证用户传入的路径或值保留原来的参数边界；不使用eval，不拼接未经引用的命令。
# CHECKPOINT必须显式给出；MODEL_VARIANT、IMG_SIZE必须匹配训练配置，不能用TransCASCADE权重初始化PVT网络。对于TransCASCADE，ViT变体、patch大小、skip数量也必须匹配。测试使用固定test列表，输出距离尚未核实真实spacing；不要将距离值直接标记为毫米。
# 通用环境参数见launch.sh；所有参数传递和日志以实际命令行打印内容为准。
# 默认由 launch.sh 使用 nohup 启动后台 Python 进程，脚本返回后无需保持 SSH 连接；PID 和日志路径由统一启动器打印。
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" test acdc "$@"
