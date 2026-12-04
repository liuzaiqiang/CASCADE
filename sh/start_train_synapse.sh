#!/usr/bin/env bash
# 统一入口默认后台执行。此文件只负责阶段和任务，真正的参数组装位于launch.sh，避免六处默认值漂移。
# CUDA_DEVICE：物理GPU编号，默认0。CUDA_VISIBLE_DEVICES限制可见卡，Python中的cuda:0表示映射后的第一张卡，不一定是物理0。双卡服务器同时启动不同实验应显式指定0或1，不能把显存大小简单相加。
# CONDA_BASE / CONDA_ENV_PREFIX：两者同时指定时，统一启动器source已有conda.sh并激活目标环境；否则沿用终端当前环境。建议先conda activate cascade，避免误用EMCAD依赖或系统Python。
# PYTHON_BIN：默认python；可指定环境中的绝对解释器路径。DATA_ROOT、PRETRAINED_ROOT分别覆盖公共数据和编码器权重根，默认都从项目根上四级定位。PRETRAINED_WEIGHT仅训练时覆盖具体编码器权重；测试仅加载完整分割checkpoint。
# 输出目录由Python实际解析参数生成，日志、PID集中在项目根logs/；追加的命令行参数优先于默认参数。不要根据日志文件名判断覆盖后的真实参数，以COMMAND与config.json为准。
# MODEL_VARIANT默认PVT-CASCADE（本分支比较目标），可改TransCASCADE复现原训练入口。IMG_SIZE默认224，必须是32的倍数；BATCH_SIZE默认24，控制一次优化器更新的切片数，不是病例数；MAX_EPOCHS默认150；BASE_LR默认0.0001，对AdamW初始学习率及固定学习率生效；SEED默认2222，控制随机初始化与数据增强。
# NUM_WORKERS默认8，用于并行读取切片，内存或共享内存不足时可降低；Top-N默认开启、N=6、门槛0%；关闭才保存best.pth。18个训练病例、12个评价病例，不另外拆分，评价集用于选权重，不是独立盲测。
# SMOKE_TEST=1仅供训练调试，会把实际epoch设为1，MAX_TRAIN_BATCHES默认2、MAX_VALID_CASES默认1，限制训练和评价工作量；不允许使用冒烟权重做正式结果。SAVE_PNG=1仅测试时输出分割叠加图，可能增加I/O。
# 训练产物不写入公共预训练目录；项目根model_pth下按实际超参数创建新实验目录，避免覆盖历史权重。启动成功只表示提交进程，不表示训练完成。
# set -euo pipefail：未处理命令失败、未定义变量或管道失败立即退出；exec替换当前包装Shell，所有附加参数按原样转交，不使用eval。
set -euo pipefail
# 服务器专属配置（可直接改下面两行；外部环境变量优先）。使用 - 而非 :- 保留显式空值。
# CONDA_BASE 是已有Conda安装根目录，CONDA_ENV_PREFIX 是本项目环境绝对路径；不是环境名称字符串。
# 两者都设为空则沿用已激活环境；仅一个为空则拒绝启动，防止误用base或其他模型的依赖。
export CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE:+$CONDA_BASE/envs/cascade}}"
# Top-N配置：1启用动态榜单；0仅保存严格刷新Dice的best.pth。N表示保留数量，不是每N轮测试。
# 阈值为百分数（例如83.5表示Dice>=0.835）；默认0不套用EMCAD改进模型的84.10门槛。
# 只有满足门槛且榜单未满或严格超过末位Dice时，才额外执行12例全指标评价。
export SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
export SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-${TOP_N:-6}}"
export SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0.0}"
# 权重筛选方式：dice=评价集Dice最大；loss=训练epoch样本加权平均Loss最小。Synapse loss模式不使用测试Dice作为门槛。
export SELECTION_METRIC="${SELECTION_METRIC:-dice}"
# 1仅在最后一轮保存last.pth，0禁用额外最终权重；不改变best或Top-N的排名规则。
export SAVE_LAST="${SAVE_LAST:-1}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" train synapse "$@"
