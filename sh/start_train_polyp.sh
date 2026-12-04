#!/usr/bin/env bash
# 统一入口默认后台执行。此文件只负责阶段和任务，真正的参数组装位于launch.sh，避免六处默认值漂移。
# CUDA_DEVICE：物理GPU编号，默认0。CUDA_VISIBLE_DEVICES限制可见卡，Python中的cuda:0表示映射后的第一张卡，不一定是物理0。双卡服务器同时启动不同实验应显式指定0或1，不能把显存大小简单相加。
# CONDA_BASE / CONDA_ENV_PREFIX：两者同时指定时，统一启动器source已有conda.sh并激活目标环境；否则沿用终端当前环境。建议先conda activate cascade，避免误用EMCAD依赖或系统Python。
# PYTHON_BIN：默认python；可指定环境中的绝对解释器路径。DATA_ROOT、PRETRAINED_ROOT分别覆盖公共数据和编码器权重根，默认都从项目根上四级定位。PRETRAINED_WEIGHT仅训练时覆盖具体编码器权重；测试仅加载完整分割checkpoint。
# 输出目录由Python实际解析参数生成，日志、PID集中在项目根logs/；追加的命令行参数优先于默认参数。不要根据日志文件名判断覆盖后的真实参数，以COMMAND与config.json为准。
# DATASET_NAME默认ColonDB，可明确替换其他具有train/val/test目录的息肉数据集；POLYP_ROOT默认共享data/polyp/target，具体数据目录由名称拼接。IMG_SIZE默认352，BATCH_SIZE默认16，MAX_EPOCHS默认100，BASE_LR默认0.0001，SEED默认2222，NUM_WORKERS默认4。
# 原作者训练采用0.75、1.0、1.25三个尺度，每尺度一次参数更新，batch数量不能直接等同于单尺度模型的优化器更新次数。优化器默认AdamW，可以追加--optimizer SGD；训练按独立val选best，不等同于论文外部泛化协议。
# 训练产物不写入公共预训练目录；项目根model_pth下按实际超参数创建新实验目录，避免覆盖历史权重。启动成功只表示提交进程，不表示训练完成。
# set -euo pipefail：未处理命令失败、未定义变量或管道失败立即退出；exec替换当前包装Shell，所有附加参数按原样转交，不使用eval。
set -euo pipefail
# 服务器专属配置（可直接改下面两行；外部环境变量优先）。使用 - 而非 :- 保留显式空值。
# CONDA_BASE 是已有Conda安装根目录，CONDA_ENV_PREFIX 是本项目环境绝对路径；不是环境名称字符串。
# 两者都设为空则沿用已激活环境；仅一个为空则拒绝启动，防止误用base或其他模型的依赖。
export CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE:+$CONDA_BASE/envs/cascade}}"
# 最优权重仅按Dice筛选；训练Loss仍记录到日志。
# 1仅在最后一轮保存last.pth，0禁用额外最终权重；不改变best或Top-N的排名规则。
export SAVE_LAST="${SAVE_LAST:-1}"
# internal：单数据集独立train/val/test；paper：Kvasir+ClinicDB联合训练，再统一测试五个benchmark。
# PAPER_POLYP_ROOT默认上四级data/polyp，要求官方TrainDataset、TestDataset；不使用target内部划分混替。
export POLYP_PROTOCOL="${POLYP_PROTOCOL:-internal}"
# PAPER_TRAIN_PATH/PAPER_VAL_PATH可选。完整1448张默认固定末轮；独立val必须从训练池预先划出。
# export PAPER_POLYP_ROOT="/absolute/path/to/polyp"
# export PAPER_TRAIN_PATH="/absolute/path/to/train"
# export PAPER_VAL_PATH="/absolute/path/to/val"
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train polyp "$@"
