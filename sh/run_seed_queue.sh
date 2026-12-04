#!/usr/bin/env bash
# CASCADE 多种子串行训练/测试调度器。参考EMCAD run_seed_queue.sh的真实进程等待及失败策略。
# 调用现有单次训练入口，不改模型、损失、数据划分、评价或权重选择机制。
# 用法：bash sh/run_seed_queue.sh synapse 2222 3407 5678
#       DATASET_NAME=ColonDB CUDA_DEVICE=1 bash sh/run_seed_queue.sh polyp 2222 3407
#       bash sh/run_seed_queue.sh acdc 2222 3407
# 默认整条队列nohup后台执行；每个seed使用独立训练日志、配置和权重目录。
set -euo pipefail
# ==================== 常用队列配置（优先修改这里） ====================
# train仅训练；train-test每个种子训练后自动测试；test只测试显式权重。
export QUEUE_MODE="${QUEUE_MODE:-train}"
# 物理GPU编号；同一用户同一GPU的CASCADE队列互斥。
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 0遇到失败即停止，1继续其余种子，最终仍记录非零退出码。
export CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 以下参数留空/不设置时由对应单次训练入口提供任务专属默认值。
# export MODEL_VARIANT="PVT-CASCADE"
# export IMG_SIZE=224
# export BATCH_SIZE=12
# export MAX_EPOCHS=150
# export BASE_LR=0.0001
# export NUM_WORKERS=4
# export SAVE_LAST=1
# export SYNAPSE_TOPK_ENABLED=1
# export SYNAPSE_TOPK_SIZE=6
# export SYNAPSE_TOPK_DICE_THRESHOLD=0.0
# export ACDC_TOPK_ENABLED=1
# export ACDC_TOPK_SIZE=6
# export ACDC_TOPK_DICE_THRESHOLD=80.0
# export POLYP_TOPK_ENABLED=1
# export POLYP_TOPK_SIZE=6
# export POLYP_TOPK_DICE_THRESHOLD=0.0
# export POLYP_PROTOCOL=paper
# export DATASET_NAME=all
# export CHECKPOINT_MAP="/absolute/path/to/seed_checkpoint.tsv"
#210
export CONDA_BASE="${CONDA_BASE:-/home/lzq/lzqEnvs/miniconda3}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/lzq/lzqEnvs/miniconda3/envs/cascade}"


# export DATA_ROOT="/absolute/path/to/data"
# export PRETRAINED_ROOT="/absolute/path/to/pretrained_pth"
# ==================== 队列实现（通常无需修改） ====================
set +m
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
[[ "$CONTINUE_ON_ERROR" =~ ^[01]$ ]] || { echo "CONTINUE_ON_ERROR must be 0 or 1" >&2; exit 2; }
case "$QUEUE_MODE" in train|train-test|test) ;; *) echo "Invalid QUEUE_MODE" >&2; exit 2;; esac
[[ "$CUDA_DEVICE" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Queue requires one numeric physical GPU index" >&2; exit 2; }
if [[ "$QUEUE_MODE" != train ]]; then
    command -v python3 >/dev/null
    [[ "${SMOKE_TEST:-0}" != 1 ]] || { echo "Smoke run cannot be queued for formal testing" >&2; exit 2; }
fi
if [[ "$QUEUE_MODE" == test ]]; then
    : "${CHECKPOINT_MAP:?Set CHECKPOINT_MAP to a seed-tab-absolute-checkpoint TSV}"
    CHECKPOINT_MAP="$(realpath -e "$CHECKPOINT_MAP")"
    export CHECKPOINT_MAP
    [[ -f "$CHECKPOINT_MAP" ]]
fi
WORKER=0
if [[ "${1:-}" == --worker ]]; then
    WORKER=1
    shift
fi
if (( $# < 2 )); then
    echo "Usage: bash sh/run_seed_queue.sh <synapse|acdc|polyp> <seed1> [seed2 ...]" >&2
    exit 2
fi
FAMILY="${1,,}"
shift
case "$FAMILY" in
    synapse|acdc|polyp) LAUNCHER="$SCRIPT_DIR/start_train_${FAMILY}.sh" ;;
    *) echo "Unsupported training family: $FAMILY" >&2; exit 2 ;;
esac
[[ -f "$LAUNCHER" ]] || { echo "Missing launcher: $LAUNCHER" >&2; exit 2; }
TEST_LAUNCHER="$SCRIPT_DIR/start_test_${FAMILY}.sh"
if [[ "$QUEUE_MODE" != train ]]; then [[ -f "$TEST_LAUNCHER" ]]; fi
# 先验证全部种子，限制到NumPy随机种子可接受的32位无符号范围。
# 允许相同seed重复出现；每次按实际启动时间（秒级）命名，任务序号只用于状态追踪。仅拒绝前导零（0本身合法）。
for seed in "$@"; do
    if [[ ! "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] || (( 10#$seed > 4294967295 )); then
        echo "Invalid seed (expected integer 0..4294967295): $seed" >&2
        exit 2
    fi
done
# 每个训练启动器放在独立进程组，队列收到TERM时可通知该组（包含DataLoader子进程）。
# Linux util-linux 的setsid不需要GPU；关闭Bash job control以保证后台setsid直接exec。
command -v setsid >/dev/null
command -v nohup >/dev/null
command -v flock >/dev/null
LOG_ROOT="$PROJECT_DIR/logs"
mkdir -p "$LOG_ROOT"
if (( ! WORKER )); then
    # 在后台提交前非阻塞获取锁；锁FD由worker及子进程继承，最后一个持有者退出自动释放。
    LOCK_ROOT="/tmp/cascade-seed-queue-${UID}"
    (umask 077; mkdir -p "$LOCK_ROOT")
    [[ -O "$LOCK_ROOT" && ! -L "$LOCK_ROOT" ]] || { echo "Unsafe queue lock directory" >&2; exit 2; }
    exec 9>>"$LOCK_ROOT/gpu_${CUDA_DEVICE}.lock"
    flock -n 9 || { echo "GPU $CUDA_DEVICE already has an active CASCADE seed queue" >&2; exit 73; }
    # 只在外层创建独立队列标识；内部worker继承，禁止重复创建或覆盖已有日志。
    QUEUE_ID="seed_queue_${FAMILY}_$(date +%Y%m%d_%H%M%S%N)_$$"
    QUEUE_LOG="$LOG_ROOT/$QUEUE_ID.log"
    QUEUE_STATUS="$LOG_ROOT/$QUEUE_ID.status.tsv"
    QUEUE_EXIT="$LOG_ROOT/$QUEUE_ID.exit_code"
    QUEUE_PID_FILE="$LOG_ROOT/$QUEUE_ID.pid"
    (set -o noclobber; : > "$QUEUE_LOG")
    export QUEUE_ID QUEUE_LOG QUEUE_STATUS QUEUE_EXIT CONTINUE_ON_ERROR QUEUE_MODE
    nohup bash "$SCRIPT_PATH" --worker "$FAMILY" "$@" >> "$QUEUE_LOG" 2>&1 < /dev/null &
    QUEUE_PID=$!
    (set -o noclobber; printf '%s\n' "$QUEUE_PID" > "$QUEUE_PID_FILE")
    printf 'QUEUE_ID=%s\nQUEUE_PID=%s\nQUEUE_PID_FILE=%s\nQUEUE_LOG=%s\nQUEUE_STATUS=%s\nQUEUE_EXIT_CODE_FILE=%s\n' \
        "$QUEUE_ID" "$QUEUE_PID" "$QUEUE_PID_FILE" "$QUEUE_LOG" "$QUEUE_STATUS" "$QUEUE_EXIT"
    printf 'VIEW_LOG: tail -f %q\nSTOP: kill -TERM %s\n' "$QUEUE_LOG" "$QUEUE_PID"
    exit 0
fi
# 内部入口只接受外层创建的路径；不是日常启动参数。
: "${QUEUE_ID:?internal worker}" "${QUEUE_LOG:?internal worker}" "${QUEUE_STATUS:?internal worker}" "${QUEUE_EXIT:?internal worker}"
flock -n 9 || { echo "Queue lock missing" >&2; exit 73; }
export CASCADE_QUEUE_ID="$QUEUE_ID"
ACTIVE_PID=""
ACTIVE_SEED=""
QUEUE_ITEM=0
QUEUE_ITEM_STAMP=""
trap 'rc=$?; printf "%s\n" "$rc" > "$QUEUE_EXIT"; printf "[QUEUE EXIT] code=%s time=%s\n" "$rc" "$(date "+%F %T")"' EXIT
# 单条状态记录对应一个seed的开始或结束。空exit_code表示尚未结束，不等于成功。
printf 'seed\tstate\texit_code\ttime\tqueue_item\tstart_timestamp\n' > "$QUEUE_STATUS"
record_status() {
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date '+%F %T')" "$QUEUE_ITEM" "$QUEUE_ITEM_STAMP" >> "$QUEUE_STATUS"
}
stop_queue() {
    # TERM优先；信号处理期间忽略重复信号，禁止继续启动下一seed。
    trap '' TERM INT
    echo "[QUEUE] Stop requested; item=$QUEUE_ITEM active_seed=${ACTIVE_SEED:-none} launcher_pid=${ACTIVE_PID:-none}"
    if [[ -n "$ACTIVE_PID" ]]; then
        # 进程组尚未建立的极短窗口使用直接PID回退；只操作本队列自己创建的子进程。
        kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || kill -TERM "$ACTIVE_PID" 2>/dev/null || true
        wait "$ACTIVE_PID" 2>/dev/null || true
        record_status "$ACTIVE_SEED" CANCELLED 143
    fi
    exit 143
}
trap stop_queue TERM INT
echo "[QUEUE] mode=$QUEUE_MODE family=$FAMILY dataset=${DATASET_NAME:-default} seeds=$*"
echo "[QUEUE] launcher=$LAUNCHER gpu=${CUDA_DEVICE:-0} continue_on_error=$CONTINUE_ON_ERROR"
printf '[QUEUE] RUN_PURPOSE=%s\n' "${RUN_PURPOSE:-unspecified}"
FAILED=()
# 一个阶段必须等到实际Python退出才返回；独立进程组便于取消，日志receipt唯一对应本次运行。
run_stage() {
    local phase="$1" seed="$2" receipt="$3" source="${4:-}" rc
    echo "[QUEUE] PHASE_START item=$QUEUE_ITEM phase=$phase seed=$seed"
    record_status "$seed" "${phase^^}_STARTED" ""
    if [[ "$phase" == train ]]; then
        SEED="$seed" CASCADE_QUEUE_ITEM="$QUEUE_ITEM" CASCADE_QUEUE_ITEM_STAMP="$QUEUE_ITEM_STAMP" CASCADE_QUEUE_WAIT=1 CASCADE_QUEUE_LOG_RECEIPT="$receipt" setsid bash "$LAUNCHER" &
    else
        SEED="$seed" CASCADE_QUEUE_ITEM="$QUEUE_ITEM" CASCADE_QUEUE_ITEM_STAMP="$QUEUE_ITEM_STAMP" CASCADE_QUEUE_WAIT=1 CASCADE_QUEUE_LOG_RECEIPT="$receipt" setsid python3 "$PROJECT_DIR/tools/seed_queue_test.py" "$FAMILY" "$seed" "$source" "$QUEUE_MODE" "$TEST_LAUNCHER" &
    fi
    ACTIVE_PID=$!
    if wait "$ACTIVE_PID"; then rc=0; else rc=$?; fi
    ACTIVE_PID=""
    record_status "$seed" "${phase^^}_EXIT" "$rc"
    echo "[QUEUE] PHASE_EXIT item=$QUEUE_ITEM phase=$phase seed=$seed exit_code=$rc"
    return "$rc"
}
for seed in "$@"; do
    QUEUE_ITEM=$((QUEUE_ITEM + 1))
    ACTIVE_SEED="$seed"
    # 每次真正轮到该seed时重新获取服务器当前时间，而不是在队列开始时统一生成。
    QUEUE_ITEM_STAMP="$(date +%Y%m%d_%H%M%S)"
    # 正式训练通常相隔数小时；仅当模拟任务/纯测试在同一秒内完成或时钟回拨时，
    # 才追加已有任务序号防止覆盖。不sleep、不拒绝重复seed，也不改变实际种子。
    receipt_base="$LOG_ROOT/$QUEUE_ID.seed_${seed}.${QUEUE_ITEM_STAMP}"
    if [[ -e "$receipt_base.train_log" || -e "$receipt_base.test_log" ]]; then
        QUEUE_ITEM_STAMP="${QUEUE_ITEM_STAMP}_${QUEUE_ITEM}"
        receipt_base="$LOG_ROOT/$QUEUE_ID.seed_${seed}.${QUEUE_ITEM_STAMP}"
    fi
    train_receipt="$receipt_base.train_log"
    test_receipt="$receipt_base.test_log"
    record_status "$seed" STARTED ""
    echo "[QUEUE] START item=$QUEUE_ITEM seed=$seed start_timestamp=$QUEUE_ITEM_STAMP"
    status=0
    if [[ "$QUEUE_MODE" != test ]]; then
        run_stage train "$seed" "$train_receipt" || status=$?
    fi
    # 训练失败不测试；测试失败按同一失败策略处理。每个seed两阶段完成才标记COMPLETED。
    if (( status == 0 )) && [[ "$QUEUE_MODE" != train ]]; then
        source="$train_receipt"
        if [[ "$QUEUE_MODE" == test ]]; then source="$CHECKPOINT_MAP"; fi
        run_stage test "$seed" "$test_receipt" "$source" || status=$?
    fi
    ACTIVE_SEED=""
    if (( status == 0 )); then
        record_status "$seed" COMPLETED 0
        echo "[QUEUE] COMPLETE item=$QUEUE_ITEM seed=$seed time=$(date '+%F %T')"
    else
        record_status "$seed" FAILED "$status"
        FAILED+=("item=$QUEUE_ITEM:seed=$seed:exit=$status")
        echo "[QUEUE] FAILED item=$QUEUE_ITEM seed=$seed exit_code=$status"
        if [[ "$CONTINUE_ON_ERROR" == 0 ]]; then
            echo "[QUEUE] Remaining seeds not started."
            exit "$status"
        fi
    fi
done
if (( ${#FAILED[@]} > 0 )); then
    echo "[QUEUE] Completed with failures: ${FAILED[*]}"
    exit 1
fi
echo "[QUEUE] All seeds completed."
