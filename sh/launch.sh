#!/usr/bin/env bash
# CASCADE统一启动器：所有训练/测试入口只通过此处传递实际参数。默认使用 nohup 后台运行；启动器先同步预检，再记录真实 Python PID，用户退出 SSH 后任务仍可继续。
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set -euo pipefail
# MODE决定训练或测试入口；它不直接改变神经网络。训练执行优化与验证，测试读取指定完整权重。外层六个脚本传入固定的MODE，用户无需编辑。
# 设置 MODE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
MODE="${1:?train or test}"
# FAMILY选择数据任务的处理逻辑。Synapse和ACDC使用多类别体数据，Polyp使用二维RGB及二值掩膜。不同任务的输出头通道数和损失类型由实际Python入口确定。
# 设置 FAMILY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
FAMILY="${2:?synapse, acdc or polyp}"
shift 2
if [[ "$MODE" == test ]]; then
  export MPLBACKEND="${MPLBACKEND:-Agg}" PYTHONFAULTHANDLER=1
  for test_arg in "$@"; do
  if [[ "$test_arg" == --help || "$test_arg" == -h ]]; then
    printf "Usage: CHECKPOINT=/absolute/run/model.pth CUDA_DEVICE=0 bash sh/start_test_%s.sh [Python options]\n" "$FAMILY"
    printf "CHECKPOINT must sit beside config.json. Test results are written to a new timestamped folder directly beside CHECKPOINT. Model, image size, seed, classes and dataset protocol are automatically read from config.json. Explicit conflicting values fail. Polyp paper: optional DATASET_NAME selects a benchmark (default all). Synapse: SAVE_PNG=0 disables PNG, TEST_NUM_WORKERS=0 avoids shared memory. TEST_CHECK_ONLY=1 validates without inference. TEST_TRACEBACK_SECONDS=120 enables periodic Python stack dumps.\n"
    exit 0
  fi
  done
  [[ "${TEST_CHECK_ONLY:-0}" =~ ^[01]$ ]] || { echo "TEST_CHECK_ONLY must be 0 or 1" >&2; exit 2; }
  [[ "${TEST_TRACEBACK_SECONDS:-0}" =~ ^[0-9]+$ ]] || { echo "TEST_TRACEBACK_SECONDS must be a nonnegative integer" >&2; exit 2; }
  if [[ "$FAMILY" == polyp && -n "${MODEL_VARIANT:-}" && "$MODEL_VARIANT" != PVT-CASCADE ]]; then
    echo "Polyp test supports PVT-CASCADE only; unset MODEL_VARIANT or set MODEL_VARIANT=PVT-CASCADE" >&2; exit 2
  fi
  for test_arg in "$@"; do
    if [[ "$test_arg" == --check_only ]]; then export TEST_CHECK_ONLY=1; fi
  done
fi
# 先拒绝非法阶段，避免误入测试分支或者在后台执行非预期命令。
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "$MODE" == train || "$MODE" == test ]] || { echo "Unsupported mode: $MODE" >&2; exit 2; }
# 内部队列等待模式：训练和测试均可使用。单次启动默认0，仍保持原有nohup后台行为。
# 设置 CASCADE_QUEUE_WAIT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
CASCADE_QUEUE_WAIT="${CASCADE_QUEUE_WAIT:-0}"
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "$CASCADE_QUEUE_WAIT" =~ ^[01]$ ]] || { echo "Invalid CASCADE_QUEUE_WAIT" >&2; exit 2; }
# 项目根作为路径锚点，而不是终端当前目录；与EMCAD共享资产的四级相对规则一致。
# 设置 PROJECT_DIR，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
PROJECT_DIR="$(unset CDPATH; builtin cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null && builtin pwd -P)"
builtin cd -P -- "$PROJECT_DIR" >/dev/null
# DATA_ROOT为公共数据总目录。可从环境变量覆盖，不能把同一数据复制到各模型工程。
# 定位公共数据总目录；使用外部已配置值或此处指定的默认值。
export DATA_ROOT="${DATA_ROOT:-$(realpath -m "$PROJECT_DIR/../../../../data")}"
# PRETRAINED_ROOT为独立公共预训练目录；不是训练产物model_pth。模型内部默认从这里读取PVT或ViT权重。
# 定位公共编码器预训练目录；使用外部已配置值或此处指定的默认值。
export PRETRAINED_ROOT="${PRETRAINED_ROOT:-$(realpath -m "$PROJECT_DIR/../../../../pretrained_pth")}"
# 默认自动定位cascade；显式双空表示沿用当前环境（保留历史调试入口）。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "${CONDA_BASE+x}" == x && "${CONDA_ENV_PREFIX+x}" == x && -z "$CONDA_BASE" && -z "$CONDA_ENV_PREFIX" ]]; then
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  echo '[INFO] Explicit current-environment mode'
# 前述条件不满足时执行以下替代逻辑。
else
  # 在当前Shell中加载指定脚本的函数或环境设置，不创建隔离的子Shell。
  source "$PROJECT_DIR/sh/conda_paths.sh"
  cascade_resolve_conda
  # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
  [[ -d "$CONDA_ENV_PREFIX" ]] || { echo "Missing CASCADE environment: $CONDA_ENV_PREFIX; run sh/install_cascade.sh" >&2; exit 2; }
  # 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
  set +u
  # 在当前Shell中加载指定脚本的函数或环境设置，不创建隔离的子Shell。
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  # 激活指定环境，使后续python/pip使用该环境的解释器与依赖。
  conda activate "$CONDA_ENV_PREFIX"
  # 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
  set -u
  # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
  [[ "$(realpath "${CONDA_PREFIX:-/}")" == "$CONDA_ENV_PREFIX" ]] || { echo "Conda activation prefix mismatch" >&2; exit 2; }
fi
# Python解释器可指向独立CASCADE环境；禁用用户site-packages以减少依赖串扰。
# 屏蔽用户site-packages，避免环境串扰；使用外部已配置值或此处指定的默认值。
export PYTHONNOUSERSITE=1
# 设置 PYTHON_BIN，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
PYTHON_BIN="${PYTHON_BIN:-python}"
# 检查执行所需工具是否可用，缺失时由失败状态阻止后续操作。
command -v "$PYTHON_BIN" >/dev/null
# CUDA_DEVICE选择物理显卡；进入Python后可见设备编号从0重新编号，默认单卡。
# 限制Python可见的物理GPU，进程内重新编号；使用外部已配置值或此处指定的默认值。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
# 参数覆盖优先级：命令行追加参数 > 环境变量 > 任务默认值；训练目录由Python最终解析值决定。日志名字描述Shell默认值，COMMAND是实际启动参数。
# CHECKPOINT必须显式给出，测试不自动扫描model_pth。TOP_N仅Synapse训练使用；评价集与原作者相同，不人为生成额外划分。
# MAX_TRAIN_BATCHES和MAX_VALID_CASES仅SMOKE_TEST=1使用，限制实际工作量；这不是正式训练超参数。
# SAVE_PNG仅Synapse测试使用；OUTPUT_DIR仅Polyp测试环境变量入口使用，其余输出可通过Python命令行参数覆盖。
# SEED控制初始化、数据增强及随机采样；同一实验的多个独立seed不能按测试最佳值挑选。
# 随机种子必须记录。种子固定不等于所有CUDA算子严格确定性，后端版本、工作线程、算法选择也会影响复现。每次独立seed的结果都应保留。
# 设置 SEED，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
if [[ "$MODE" == train ]]; then
SEED="${SEED:-2222}"
# NUM_WORKERS只影响加载进程数量；Synapse默认沿用8，Polyp默认4。
# 训练尺寸、batch、epoch、学习率分别沿用原作者对应入口，不机械复制EMCAD设置。
# 依据当前选项匹配对应分支，避免混用不同任务的参数或运行模式。
case "$FAMILY" in
 synapse)
# 模型变体区分PVT编码器与CNN-ViT混合编码器；对应权重结构不同，不可混用。默认值参照原作者入口及本次PVT对比目标。
  # 设置 VARIANT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  VARIANT="${MODEL_VARIANT:-TransCASCADE}"
# IMG_SIZE定义网络输入高宽；BATCH_SIZE定义一次数据加载的样本数量；MAX_EPOCHS决定完整训练轮数；BASE_LR决定优化器初始学习率。修改任一值会改变实验配置，尤其Polyp每个batch含三尺度更新，显存和更新次数不能只按名义batch推断。
  # 设置 IMG_SIZE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  IMG_SIZE="${IMG_SIZE:-224}"; BATCH_SIZE="${BATCH_SIZE:-24}"; MAX_EPOCHS="${MAX_EPOCHS:-150}"; BASE_LR="${BASE_LR:-0.0001}"
# 数据加载子进程数可依服务器CPU和共享内存调整；0通常用于排查多进程读取问题。增加worker不会增大模型参数，但可能增加内存占用。
  # 设置 NUM_WORKERS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  NUM_WORKERS="${NUM_WORKERS:-8}"
# Bash数组保存实际传入Python的参数和对应值，双引号确保路径中的空格不会破坏参数边界。修改参数默认值后必须检查日志中的COMMAND。
  # 设置 COMMON，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  COMMON=(--model_variant "$VARIANT" --img_size "$IMG_SIZE" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --seed "$SEED")
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if [[ "$MODE" == train ]]; then
    # 按作者协议使用18个训练病例与12个test_vol病例选best；不要求valid_vol。
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=train_synapse.py
# 任务专属参数通过数组追加，保证其真正传入对应argparse入口；测试必须提供指定权重，不能依据测试结果自动挑选候选权重。
    # 设置 SYNAPSE_TOPK_ENABLED，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
    # 设置 SYNAPSE_TOPK_SIZE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-${TOP_N:-6}}"
    # 设置 SYNAPSE_TOPK_DICE_THRESHOLD，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-80}"


    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ "$SYNAPSE_TOPK_ENABLED" =~ ^[01]$ ]] || { echo "Invalid Top-N enable switch" >&2; exit 2; }
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$SYNAPSE_TOPK_ENABLED" == 1 ]]; then
      # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
      [[ "$SYNAPSE_TOPK_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid Top-N size" >&2; exit 2; }
    fi
    # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ARGS=(--num_workers "$NUM_WORKERS" --synapse_topk_enabled "$SYNAPSE_TOPK_ENABLED" --synapse_topk_size "$SYNAPSE_TOPK_SIZE" --synapse_topk_dice_threshold "$SYNAPSE_TOPK_DICE_THRESHOLD")
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
      # 在参数数组中追加选项，保持每个路径和参数值的独立边界。
      ARGS+=(--smoke_test --max_train_batches "${MAX_TRAIN_BATCHES:-2}" --max_valid_cases "${MAX_VALID_CASES:-1}")
    fi
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=test_synapse.py
# 任务专属参数通过数组追加，保证其真正传入对应argparse入口；测试必须提供指定权重，不能依据测试结果自动挑选候选权重。
    # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ARGS=(--checkpoint "${CHECKPOINT:-}")
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    [[ "${SAVE_PNG:-0}" =~ ^[01]$ ]] || { echo "SAVE_PNG must be 0 or 1" >&2; exit 2; }
    ARGS+=(--test_num_workers "${TEST_NUM_WORKERS:-0}")
    if [[ "${SAVE_PNG:-0}" == 1 ]]; then ARGS+=(--save_png); fi
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "${SMOKE_TEST:-0}" == 1 ]]; then ARGS+=(--smoke_test --max_cases "${MAX_TEST_CASES:-1}"); fi
  fi
  ;;
 acdc)
# 模型变体区分PVT编码器与CNN-ViT混合编码器；对应权重结构不同，不可混用。默认值参照原作者入口及本次PVT对比目标。
  # 设置 VARIANT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  VARIANT="${MODEL_VARIANT:-TransCASCADE}"
# IMG_SIZE定义网络输入高宽；BATCH_SIZE定义一次数据加载的样本数量；MAX_EPOCHS决定完整训练轮数；BASE_LR决定优化器初始学习率。修改任一值会改变实验配置，尤其Polyp每个batch含三尺度更新，显存和更新次数不能只按名义batch推断。
  # 设置 IMG_SIZE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  IMG_SIZE="${IMG_SIZE:-224}"; BATCH_SIZE="${BATCH_SIZE:-12}"; MAX_EPOCHS="${MAX_EPOCHS:-150}"; BASE_LR="${BASE_LR:-0.0001}"
# Bash数组保存实际传入Python的参数和对应值，双引号确保路径中的空格不会破坏参数边界。修改参数默认值后必须检查日志中的COMMAND。
  # 设置 COMMON，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  COMMON=(--model_variant "$VARIANT" --img_size "$IMG_SIZE" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --lr "$BASE_LR" --seed "$SEED")
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if [[ "$MODE" == train ]]; then
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=train_ACDC.py
    # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ARGS=(--acdc_topk_enabled "${ACDC_TOPK_ENABLED:-1}" --acdc_topk_size "${ACDC_TOPK_SIZE:-6}" --acdc_topk_dice_threshold "${ACDC_TOPK_DICE_THRESHOLD:-80.0}")
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=test_ACDC.py
    # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ARGS=(--checkpoint "${CHECKPOINT:-}")
  fi
  ;;
 polyp)
# 模型变体区分PVT编码器与CNN-ViT混合编码器；对应权重结构不同，不可混用。默认值参照原作者入口及本次PVT对比目标。
  # 设置 VARIANT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  VARIANT=PVT-CASCADE
# DATASET_NAME指定共享cascade_polyp_target目录下的具体息肉数据集；ColonDB、Kvasir与ClinicDB不能在未核实划分时混用或将内部训练当作外部泛化。
  # 设置 POLYP_PROTOCOL，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  POLYP_PROTOCOL="${POLYP_PROTOCOL:-paper}"
  # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
  [[ "$POLYP_PROTOCOL" == internal || "$POLYP_PROTOCOL" == paper ]] || { echo "Invalid POLYP_PROTOCOL" >&2; exit 2; }
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if [[ "$POLYP_PROTOCOL" == paper ]]; then
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$MODE" == train ]]; then DATASET_NAME=Kvasir_ClinicDB; else DATASET_NAME="${DATASET_NAME:-all}"; fi
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 DATASET_NAME，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    DATASET_NAME="${DATASET_NAME:-ColonDB}"
  fi
  # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
  [[ "$DATASET_NAME" =~ ^[A-Za-z0-9_-]+$ ]]
# IMG_SIZE定义网络输入高宽；BATCH_SIZE定义一次数据加载的样本数量；MAX_EPOCHS决定完整训练轮数；BASE_LR决定优化器初始学习率。修改任一值会改变实验配置，尤其Polyp每个batch含三尺度更新，显存和更新次数不能只按名义batch推断。
  # 设置 IMG_SIZE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  IMG_SIZE="${IMG_SIZE:-352}"; BATCH_SIZE="${BATCH_SIZE:-16}"; MAX_EPOCHS="${MAX_EPOCHS:-100}"; BASE_LR="${BASE_LR:-0.0001}"
# 数据加载子进程数可依服务器CPU和共享内存调整；0通常用于排查多进程读取问题。增加worker不会增大模型参数，但可能增加内存占用。
  # 设置 NUM_WORKERS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  NUM_WORKERS="${NUM_WORKERS:-4}"
# 该参数覆盖息肉数据根，不是某张图像的路径；子目录必须包含训练、验证或测试的images/masks，并由真实数据验证确保一一对应。
  # 设置 POLYP_ROOT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  POLYP_ROOT="${POLYP_ROOT:-$DATA_ROOT/polyp/cascade_polyp_target}"
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if [[ "$MODE" == train ]]; then
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=train_polyp.py
    # 设置 COMMON，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    COMMON=(--dataset_name "$DATASET_NAME" --img_size "$IMG_SIZE" --batchsize "$BATCH_SIZE" --epoch "$MAX_EPOCHS" --lr "$BASE_LR" --seed "$SEED" --num_workers "$NUM_WORKERS")
# 任务专属参数通过数组追加，保证其真正传入对应argparse入口；测试必须提供指定权重，不能依据测试结果自动挑选候选权重。
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$POLYP_PROTOCOL" == paper ]]; then
      # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
      ARGS=(--polyp_protocol paper --paper_root "${PAPER_POLYP_ROOT:-$DATA_ROOT/polyp}")
      # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
      if [[ -n "${PAPER_TRAIN_PATH:-}" ]]; then ARGS+=(--train_path "$PAPER_TRAIN_PATH"); fi
      # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
      if [[ -n "${PAPER_VAL_PATH:-}" ]]; then echo "Paper protocol does not use independent validation" >&2; exit 2; fi
    # 前述条件不满足时执行以下替代逻辑。
    else
      # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
      ARGS=(--polyp_protocol internal --train_path "$POLYP_ROOT/$DATASET_NAME/train" --val_path "$POLYP_ROOT/$DATASET_NAME/val")
    fi
    # 在参数数组中追加选项，保持每个路径和参数值的独立边界。
    ARGS+=(--polyp_topk_enabled "${POLYP_TOPK_ENABLED:-1}" --polyp_topk_size "${POLYP_TOPK_SIZE:-6}" --polyp_topk_dice_threshold "${POLYP_TOPK_DICE_THRESHOLD:-0.0}")
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 ENTRY，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ENTRY=test_polyp.py
    # 设置 COMMON，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    COMMON=(--dataset_name "$DATASET_NAME" --testsize "$IMG_SIZE" --data_root "$POLYP_ROOT")
# 任务专属参数通过数组追加，保证其真正传入对应argparse入口；测试必须提供指定权重，不能依据测试结果自动挑选候选权重。
    # 设置 ARGS，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    ARGS=(--pth_path "${CHECKPOINT:-}" --polyp_protocol "$POLYP_PROTOCOL")
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$POLYP_PROTOCOL" == paper && -n "${PAPER_POLYP_ROOT:-}" ]]; then ARGS+=(--paper_root "$PAPER_POLYP_ROOT"); fi
  fi
  ;;
 *) echo "Unsupported family: $FAMILY" >&2; exit 2;;
esac
else
  # 测试只传运行控制及权重；网络与数据参数由Python从config.json恢复。
  COMMON=()
  case "$FAMILY" in
    synapse)
      ENTRY=test_synapse.py
      ARGS=(--checkpoint "${CHECKPOINT:-}" --test_num_workers "${TEST_NUM_WORKERS:-0}")
      [[ "${SAVE_PNG:-0}" =~ ^[01]$ ]] || { echo "SAVE_PNG must be 0 or 1" >&2; exit 2; }
      if [[ "${SAVE_PNG:-0}" == 1 ]]; then ARGS+=(--save_png); fi
      if [[ "${SMOKE_TEST:-0}" == 1 ]]; then ARGS+=(--smoke_test --max_cases "${MAX_TEST_CASES:-1}"); fi
      ;;
    acdc) ENTRY=test_ACDC.py; ARGS=(--checkpoint "${CHECKPOINT:-}");;
    polyp) ENTRY=test_polyp.py; ARGS=(--pth_path "${CHECKPOINT:-}");;
    *) echo "Unsupported family: $FAMILY" >&2; exit 2;;
  esac
fi
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "$MODE" == train || "$MODE" == test ]]
# All test entries derive output from the actual checkpoint. Optional overrides must be a new direct child.
if [[ "$MODE" == test && -n "${OUTPUT_DIR:-}" ]]; then ARGS+=(--output_dir "$OUTPUT_DIR"); fi
# 测试不读取编码器预训练文件，只严格加载完整分割权重。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$MODE" == train ]]; then
  # 在参数数组中追加选项，保持每个路径和参数值的独立边界。
  ARGS+=(--save_last "${SAVE_LAST:-1}")
fi
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$MODE" == train && -n "${PRETRAINED_WEIGHT:-}" ]]; then ARGS+=(--pretrained_weight "$PRETRAINED_WEIGHT"); fi
# 仅Synapse提供有限步数冒烟入口；其他入口不能假装支持该参数。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "${SMOKE_TEST:-0}" == 1 && "$FAMILY" != synapse ]]; then echo "Smoke mode not implemented for $FAMILY" >&2; exit 2; fi
# 训练和测试统一后台运行；启动前的依赖/CUDA检查仍同步执行，失败时不会创建后台训练进程。
# 每次启动使用独立运行标识，同名日志、PID 不覆盖其他实验。数据集名加入息肉任务日志，便于按数据集定位。
# 检查执行所需工具是否可用，缺失时由失败状态阻止后续操作。
command -v nohup >/dev/null
# 设置 LOG_DIR，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
LOG_DIR="$PROJECT_DIR/logs"
# 创建所需目录（-p允许父目录已存在），用于日志、权重或安装缓存。
mkdir -p "$LOG_DIR"
# 设置 RUN_ID，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
if [[ "$MODE" == test ]]; then
  RUN_ID="test_${FAMILY}_$(date +%Y%m%d%H%M%S%N)_$$"
else
  RUN_ID="${MODE}_${FAMILY}_${DATASET_NAME:-$FAMILY}_${VARIANT}_img${IMG_SIZE}_bs${BATCH_SIZE}_lr${BASE_LR}_seed${SEED}_$(date +%Y%m%d%H%M%S%N)_$$"
fi
# 设置 LOG_FILE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
LOG_FILE="$LOG_DIR/$RUN_ID.log"
# 设置 PID_FILE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
PID_FILE="$LOG_DIR/$RUN_ID.pid"
export RUN_ID
# 将绝对日志和PID路径传给Python，权重目录config.json可直接追溯启动日志。
# 导出 CASCADE_LOG_FILE 供子进程继承；使用外部已配置值或此处指定的默认值。
export CASCADE_LOG_FILE="$LOG_FILE" CASCADE_PID_FILE="$PID_FILE"
# 使用 noclobber 创建日志：即便极端情况下出现重复运行标识，也拒绝覆盖原有日志。
(set -o noclobber; : > "$LOG_FILE")
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf 'LOG_FILE=%s\n' "$LOG_FILE"
# 每个队列阶段独立记录本次日志路径；不扫描latest文件，避免混用其他实验。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$CASCADE_QUEUE_WAIT" == 1 && -n "${CASCADE_QUEUE_LOG_RECEIPT:-}" ]]; then
  (set -o noclobber; printf '%s\n' "$LOG_FILE" > "$CASCADE_QUEUE_LOG_RECEIPT")
fi
{
 # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
 printf 'RUN_ID=%s\nDATA_ROOT=%s\nPRETRAINED_ROOT=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$RUN_ID" "$DATA_ROOT" "$PRETRAINED_ROOT" "$CUDA_VISIBLE_DEVICES"
 # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
 printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\nCONDA_PREFIX=%s\nPYTHON_BIN=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" "${CONDA_PREFIX:-}" "$(command -v "$PYTHON_BIN")"
 # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
 printf 'QUEUE_ID=%s\nQUEUE_ITEM=%s\nQUEUE_ITEM_STAMP=%s\nRUN_PURPOSE=%s\n' "${CASCADE_QUEUE_ID:-}" "${CASCADE_QUEUE_ITEM:-}" "${CASCADE_QUEUE_ITEM_STAMP:-}" "${RUN_PURPOSE:-}"
 # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
 printf 'COMMAND:'; printf ' %q' "$PYTHON_BIN" -u "$ENTRY" "${COMMON[@]}" "${ARGS[@]}" "$@"; printf '\n'
} | tee -a "$LOG_FILE"
# Test preflight uses the actual Python parser, including appended overrides.
if [[ "$MODE" == test ]]; then
  if "$PYTHON_BIN" -c 'import runpy,sys; sys.argv=sys.argv[1:]+["--check_only"]; runpy.run_path(sys.argv[0], run_name="__main__")' "$ENTRY" "${COMMON[@]}" "${ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1; then
    printf '[INFO] TEST_PREFLIGHT passed; see %s\n' "$LOG_FILE"
  else
    status=$?
    printf '%s\n' "$status" > "$LOG_DIR/$RUN_ID.exit_code"
    printf '[ERROR] TEST_PREFLIGHT failed (exit=%s). Check CHECKPOINT/config.json, model, size, protocol and data paths.\n' "$status" >&2
    tail -n 35 "$LOG_FILE" >&2
    printf 'HELP: bash sh/start_test_%s.sh --help\n' "$FAMILY" >&2
    exit "$status"
  fi
  if [[ "${TEST_CHECK_ONLY:-0}" == 1 ]]; then
    if [[ "$CASCADE_QUEUE_WAIT" == 1 ]]; then echo "[ERROR] TEST_CHECK_ONLY cannot substitute for a queued test" >&2; exit 2; fi
    printf 'TEST_CHECK_ONLY=1: no inference started. LOG_FILE=%s\n' "$LOG_FILE"
    exit 0
  fi
fi
# CUDA及多器官指标预检不在后台执行：依赖不兼容时立即显示错误并返回非零退出码。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
# 多器官任务在启动前使用同一个实际Python解释器执行ASSD数值回归，避免训练数小时后首次入榜才发现依赖异常。
# 不修改模型、损失、预测、指标公式或Top-N逻辑；不自动安装/修改正在使用的环境。
if "$PYTHON_BIN" -c '
import sys
import torch
print("TORCH:", torch.__version__, flush=True)
assert torch.cuda.is_available(), "CUDA required"
if sys.argv[1] in ("synapse", "acdc"):
    from importlib.metadata import version
    import numpy as np
    import medpy.metric.binary as binary
    medpy_version = version("MedPy")
    print("METRIC_PREFLIGHT: python={} numpy={} medpy={} binary={}".format(
        sys.executable, np.__version__, medpy_version, binary.__file__), flush=True)
    if medpy_version != "0.5.2":
        raise RuntimeError("MedPy 0.5.2 required; stop active CASCADE tasks and repair the selected environment with sh/install_cascade.sh")
    large = np.zeros((8, 8, 8), dtype=np.uint8)
    small = np.zeros_like(large)
    large[1:6, 1:6, 1:6] = 1
    small[2:5, 2:5, 2:5] = 1
    # 98与26个表面点：按全部表面点加权的对称平均距离，与MedPy 0.5.2定义一致。
    expected = (98 * binary.asd(large, small) + 26 * binary.asd(small, large)) / 124
    actual = binary.assd(large, small)
    if not (np.isfinite(actual) and actual > 0 and np.isclose(actual, expected)
            and np.isclose(actual, binary.assd(small, large)) and binary.assd(small, small) == 0):
        raise RuntimeError("MedPy ASSD numerical preflight failed; repair the selected environment before training")
    print("MEDPY ASSD UNEQUAL SURFACES PASS:", actual, flush=True)
' "$FAMILY" >> "$LOG_FILE" 2>&1; then
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf '[INFO] CUDA preflight passed\n' >> "$LOG_FILE"
# 前述条件不满足时执行以下替代逻辑。
else
  # 设置 status，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
  status=$?
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  if [[ "$MODE" == test ]]; then printf '%s\n' "$status" > "$LOG_DIR/$RUN_ID.exit_code"; fi
  printf '[ERROR] CUDA/metric preflight failed (exit=%s); see %s\n' "$status" "$LOG_FILE" >&2
  tail -n 20 "$LOG_FILE" >&2
  # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
  exit "$status"
fi
# Standalone tests need a living parent to reap the Python process and record its real exit status.
# Queue tests retain the existing wait path. Training is unchanged.
if [[ "$MODE" == test && "$CASCADE_QUEUE_WAIT" == 0 ]]; then
  nohup bash "$PROJECT_DIR/sh/test_supervisor.sh" "$LOG_FILE" "$PID_FILE" "$LOG_DIR/$RUN_ID.exit_code" "$PYTHON_BIN" -u "$ENTRY" "${COMMON[@]}" "${ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1 < /dev/null &
  SUPERVISOR=$!
  printf '%s\n' "$SUPERVISOR" > "$LOG_DIR/$RUN_ID.supervisor.pid"
  for ((attempt=0; attempt<100; attempt++)); do
    [[ -s "$PID_FILE" ]] && break
    kill -0 "$SUPERVISOR" 2>/dev/null || break
    sleep 0.02
  done
  if [[ ! -s "$PID_FILE" ]]; then
    printf '[ERROR] Test supervisor did not report Python PID; see %s\n' "$LOG_FILE" >&2
    exit 1
  fi
  PID="$(cat "$PID_FILE")"
  printf 'RUN_ID=%s\nPID=%s\nPID_FILE=%s\nLOG_FILE=%s\nEXIT_CODE_FILE=%s\nSUPERVISOR_PID=%s\n' "$RUN_ID" "$PID" "$PID_FILE" "$LOG_FILE" "$LOG_DIR/$RUN_ID.exit_code" "$SUPERVISOR"
  printf 'VIEW_LOG: tail -f %q\n' "$LOG_FILE"
  exit 0
fi
# nohup 忽略 SIGHUP；-u 关闭 Python 输出缓冲；标准输入断开终端，stdout/stderr 合并追加到同一日志。
# 不使用管道、不套额外后台 shell，$! 即 nohup exec 后实际 Python 进程的 PID，而非 tee 或包装 shell 的 PID。
# 后台启动任务并重定向输入输出，终端断开不应直接终止该进程。
nohup "$PYTHON_BIN" -u "$ENTRY" "${COMMON[@]}" "${ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1 < /dev/null &
# 设置 PID，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
PID=$!
# PID 文件与日志同名，统一存放在项目根 logs 中。历史 PID 文件不会被覆盖或清理。
(set -o noclobber; printf '%s\n' "$PID" > "$PID_FILE")
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf '[INFO] PID=%s\n[INFO] PID_FILE=%s\n' "$PID" "$PID_FILE" >> "$LOG_FILE"
# 队列内部等待：当前launch shell是Python的直接父进程，wait取得实际退出状态。
# 不使用kill -0轮询；不因进程刚创建便认为seed成功；单次模式保持下面原有启动检测。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$CASCADE_QUEUE_WAIT" == 1 ]]; then
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf 'RUN_ID=%s\nPID=%s\nPID_FILE=%s\nLOG_FILE=%s\n' "$RUN_ID" "$PID" "$PID_FILE" "$LOG_FILE"
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if wait "$PID"; then
    # 设置 status，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    status=0
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 status，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    status=$?
  fi
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf '%s\n' "$status" > "$LOG_DIR/$RUN_ID.exit_code"
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf '[INFO] TASK_EXIT_CODE=%s\n' "$status" >> "$LOG_FILE"
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf 'TASK_EXIT_CODE=%s\n' "$status"
  # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
  exit "$status"
fi
# 不再固定sleep 1；只做即时进程检查，完成后台提交后立即返回终端。
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if ! kill -0 "$PID" 2>/dev/null; then
  # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
  if wait "$PID"; then
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '[INFO] Process already completed successfully. PID=%s\n' "$PID"
  # 前述条件不满足时执行以下替代逻辑。
  else
    # 设置 status，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    status=$?
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '[ERROR] Process exited during startup (exit=%s). See %s\n' "$status" "$LOG_FILE" >&2
    tail -n 20 "$LOG_FILE" >&2
    # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
    exit "$status"
  fi
# 前述条件不满足时执行以下替代逻辑。
else
  # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
  printf '[INFO] Background process started (not a training success check).\n'
fi
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf 'RUN_ID=%s\nPID=%s\nPID_FILE=%s\nLOG_FILE=%s\n' "$RUN_ID" "$PID" "$PID_FILE" "$LOG_FILE"
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf 'VIEW_LOG: tail -f %q\n' "$LOG_FILE"
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf 'CHECK_PID: ps -p %s -o pid,ppid,stat,etime,args\n' "$PID"
