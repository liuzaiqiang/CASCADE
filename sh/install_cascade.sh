#!/usr/bin/env bash
# CASCADE historical reproduction: Python 3.8 / torch 1.11.0 / cu113.
# Linux x86_64; one independent shared environment for both models.
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set -Eeuo pipefail
# Optional server-specific settings; empty means automatically discover.
# 指定Conda根目录，空值交给动态定位；使用外部已配置值或此处指定的默认值。
export CONDA_BASE="${CONDA_BASE:-}"
# 指定CASCADE独立环境的绝对路径；使用外部已配置值或此处指定的默认值。
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
# 指定安装后模型验收使用的物理GPU；使用外部已配置值或此处指定的默认值。
export INSTALL_GPU="${INSTALL_GPU:-0}"
# Automatically resume installer-managed environments; 0 requests validation only.
# 是否自动续装带管理标记的已有环境；使用外部已配置值或此处指定的默认值。
export CASCADE_REPAIR="${CASCADE_REPAIR:-1}"
# auto：完整源码存在时验收模型，否则只验收虚拟环境；full：强制完整源码；env：只验收环境。
export CASCADE_VALIDATION="${CASCADE_VALIDATION:-auto}"
# 可选：模型源码位于其他目录时，指定其绝对路径；默认使用安装脚本所在项目根目录。
export CASCADE_PROJECT_DIR="${CASCADE_PROJECT_DIR:-}"
# Community conda-forge mirrors only; bypass unrelated external plugin hooks.
# Disabling plugins requires the built-in classic solver (libmamba is a plugin).
# 关闭外部Conda插件，避免社区镜像terms.json请求；使用外部已配置值或此处指定的默认值。
export CONDA_NO_PLUGINS=true
# 使用内置classic求解器，避免依赖已关闭的libmamba插件；使用外部已配置值或此处指定的默认值。
export CONDA_SOLVER=classic
# 首选Conda社区镜像；使用外部已配置值或此处指定的默认值。
export CONDA_CHANNEL="${CONDA_CHANNEL:-https://mirrors.nju.edu.cn/anaconda/cloud/conda-forge}"
# 首选源失败后依序尝试的国内备用源；使用外部已配置值或此处指定的默认值。
export CONDA_FALLBACK_CHANNELS="${CONDA_FALLBACK_CHANNELS-https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
# 导出 MIRROR_PROBE_TIMEOUT 供子进程继承；使用外部已配置值或此处指定的默认值。
export MIRROR_PROBE_TIMEOUT="${MIRROR_PROBE_TIMEOUT:-12}"
# 普通Python依赖首选镜像；使用外部已配置值或此处指定的默认值。
export PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# pip安装失败后的备用源；使用外部已配置值或此处指定的默认值。
export PIP_FALLBACK_INDEXES="${PIP_FALLBACK_INDEXES-https://mirrors.aliyun.com/pypi/simple https://mirrors.ustc.edu.cn/pypi/simple}"
# Legacy CUDA wheel mirrors: try domestic sources sequentially, never change the pinned versions.
# 精确CUDA11.3 wheel首选下载根；使用外部已配置值或此处指定的默认值。
export TORCH_INDEX="${TORCH_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu113/}"
# 精确CUDA11.3 wheel备用下载根；使用外部已配置值或此处指定的默认值。
export TORCH_FALLBACK_INDEX="${TORCH_FALLBACK_INDEX-https://mirror.sjtu.edu.cn/pytorch-wheels/cu113/}"
# 每个镜像允许的下载尝试次数；使用外部已配置值或此处指定的默认值。
export WHEEL_ATTEMPTS="${WHEEL_ATTEMPTS:-4}"
# 单次下载最大持续秒数；使用外部已配置值或此处指定的默认值。
export WHEEL_ATTEMPT_TIMEOUT="${WHEEL_ATTEMPT_TIMEOUT:-1800}"
# Optional official fallback, disabled by default for restricted networks.
# 是否允许国外官方PyTorch下载源；使用外部已配置值或此处指定的默认值。
export ALLOW_OFFICIAL_TORCH="${ALLOW_OFFICIAL_TORCH:-0}"
# Local wheel directory supports offline PyTorch/MMCV packages.
# 可选本地wheel仓库，空值表示在线下载；使用外部已配置值或此处指定的默认值。
export WHEELHOUSE="${WHEELHOUSE:-}"
# 导出 CONDA_NUMBER_CHANNEL_NOTICES 供子进程继承；使用外部已配置值或此处指定的默认值。
export CONDA_NUMBER_CHANNEL_NOTICES=0
# 导出 CONDA_REMOTE_CONNECT_TIMEOUT_SECS 供子进程继承；使用外部已配置值或此处指定的默认值。
export CONDA_REMOTE_CONNECT_TIMEOUT_SECS="${CONDA_REMOTE_CONNECT_TIMEOUT_SECS:-15}"
# 导出 CONDA_REMOTE_READ_TIMEOUT_SECS 供子进程继承；使用外部已配置值或此处指定的默认值。
export CONDA_REMOTE_READ_TIMEOUT_SECS="${CONDA_REMOTE_READ_TIMEOUT_SECS:-60}"
# 导出 CONDA_REMOTE_MAX_RETRIES 供子进程继承；使用外部已配置值或此处指定的默认值。
export CONDA_REMOTE_MAX_RETRIES="${CONDA_REMOTE_MAX_RETRIES:-2}"
# 匹配CUDA与Torch版本的MMCV二进制wheel索引；使用外部已配置值或此处指定的默认值。
export MMCV_WHEELS="${MMCV_WHEELS:-https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html}"
# 设置 SCRIPT_PATH，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
# 设置 PROJECT_DIR，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
# 设置 LOG_ROOT，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/logs}"
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "${CASCADE_REPAIR}" =~ ^[01]$ && "$INSTALL_GPU" =~ ^[0-9]+$ && "$ALLOW_OFFICIAL_TORCH" =~ ^[01]$ && "$WHEEL_ATTEMPTS" =~ ^[1-9][0-9]*$ && "$WHEEL_ATTEMPT_TIMEOUT" =~ ^[1-9][0-9]*$ ]]
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "${1:-}" != --foreground ]]; then
    # 创建所需目录（-p允许父目录已存在），用于日志、权重或安装缓存。
    mkdir -p "$LOG_ROOT"
    # 设置 RUN_LOG_DIR，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_cascade_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    export RUN_LOG_DIR
    # 后台启动任务并重定向输入输出，终端断开不应直接终止该进程。
    nohup bash "$SCRIPT_PATH" --foreground "$@" > "$RUN_LOG_DIR/install.log" 2>&1 < /dev/null &
    # 设置 PID，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    PID=$!
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '%s\n' "$PID" > "$RUN_LOG_DIR/installer.pid"
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf 'PID=%s\nLOG_DIR=%s\nVIEW_LOG: tail -f %q\n' "$PID" "$RUN_LOG_DIR" "$RUN_LOG_DIR/install.log"
    # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
    exit 0
fi
shift
# Foreground invocation also works without an internal receipt.
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ -z "${RUN_LOG_DIR:-}" ]]; then
    # 创建所需目录（-p允许父目录已存在），用于日志、权重或安装缓存。
    mkdir -p "$LOG_ROOT"
    # 设置 RUN_LOG_DIR，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_cascade_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    export RUN_LOG_DIR
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '%s\n' "$$" > "$RUN_LOG_DIR/installer.pid"
    # 通过exec设置文件描述符或替换当前进程，保留所需的进程/锁关系。
    exec > >(tee -a "$RUN_LOG_DIR/install.log") 2>&1
fi
# 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
STEP=bootstrap
# 注册信号或退出处理器，使错误、停止请求和退出状态被正确记录或处理。
trap 'rc=$?; printf "[FAILED] step=%s line=%s exit=%s\n" "$STEP" "$LINENO" "$rc" >&2' ERR
# 注册信号或退出处理器，使错误、停止请求和退出状态被正确记录或处理。
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN_LOG_DIR/exit_code"; printf "[EXIT] %s\n" "$rc"' EXIT
# 注册信号或退出处理器，使错误、停止请求和退出状态被正确记录或处理。
trap 'exit 130' INT
# 注册信号或退出处理器，使错误、停止请求和退出状态被正确记录或处理。
trap 'exit 143' TERM
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
# 在当前Shell中加载指定脚本的函数或环境设置，不创建隔离的子Shell。
# 在安装任何软件包前检查安装文件与验收所需源码，避免下载结束后才发现路径错误。
STEP=00_project_preflight
echo "[STEP] $STEP"
printf 'INSTALL_PROJECT_DIR=%s\n' "$PROJECT_DIR"
case "$CASCADE_VALIDATION" in auto|full|env) ;; *) echo '[ERROR] CASCADE_VALIDATION must be auto, full, or env.' >&2; exit 2;; esac
# 依赖清单及安装辅助文件必须存在，不能将本地文件错误当作镜像源错误反复重试。
for required_file in requirements-cascade-cu113.txt sh/conda_paths.sh sh/cascade_wheels.sh; do
    if [[ ! -s "$PROJECT_DIR/$required_file" || ! -r "$PROJECT_DIR/$required_file" ]]; then
        printf '[ERROR] Missing or unreadable installer file: %s\n' "$PROJECT_DIR/$required_file" >&2
        echo '[ERROR] Sync the complete installer files from the CASCADE branch.' >&2
        exit 2
    fi
done
# 安装文件所在目录与模型源码目录分离，避免将不完整的部署目录当作模型根目录。
MODEL_PROJECT_DIR="${CASCADE_PROJECT_DIR:-$PROJECT_DIR}"
MODEL_PROJECT_DIR="$(realpath -m "$MODEL_PROJECT_DIR")"
printf 'MODEL_PROJECT_DIR=%s\nVALIDATION_REQUEST=%s\n' "$MODEL_PROJECT_DIR" "$CASCADE_VALIDATION"
# 显式列出模型验收依赖的文件；完整源码模式不得静默跳过测试。
model_required=(lib/networks.py lib/decoders.py lib/pvtv2.py lib/cnn_vit_backbone.py lib/vit_seg_configs.py lib/vit_seg_modeling_resnet_skip.py utils/utils.py utils/dataset_synapse.py utils/dataset_ACDC.py utils/dataloader.py tools/install_acceptance.py tests/test_synapse_topn.py tests/test_acdc_topn.py tests/test_polyp_topn.py train_synapse.py train_ACDC.py train_polyp.py test_synapse.py test_ACDC.py test_polyp.py trainer.py)
missing_model_files=()
for required_file in "${model_required[@]}"; do
    [[ -f "$MODEL_PROJECT_DIR/$required_file" && -r "$MODEL_PROJECT_DIR/$required_file" ]] || missing_model_files+=("$required_file")
done
VALIDATION_SCOPE=full
if [[ "$CASCADE_VALIDATION" == env ]]; then
    VALIDATION_SCOPE=env
elif (( ${#missing_model_files[@]} > 0 )); then
    printf '[MISSING MODEL FILE] %s\n' "${missing_model_files[@]}"
    if [[ "$CASCADE_VALIDATION" == full || -n "$CASCADE_PROJECT_DIR" ]]; then
        echo '[ERROR] Incomplete model project; sync the source tree or correct CASCADE_PROJECT_DIR.' >&2
        exit 2
    fi
    echo '[WARN] Model source tree is incomplete. Running environment-only acceptance; project tests will NOT be marked passed.'
    VALIDATION_SCOPE=env
fi
printf 'VALIDATION_SCOPE=%s\n' "$VALIDATION_SCOPE"
source "$PROJECT_DIR/sh/conda_paths.sh"
cascade_resolve_conda
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set +u
# 在当前Shell中加载指定脚本的函数或环境设置，不创建隔离的子Shell。
source "$CONDA_BASE/etc/profile.d/conda.sh"
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set -u
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
# 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
STEP=01_preflight
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
echo "[STEP] $STEP"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# 限制Python可见的物理GPU，进程内重新编号；使用外部已配置值或此处指定的默认值。
export CUDA_VISIBLE_DEVICES="$INSTALL_GPU"
# Prevent simultaneous installers from touching one prefix.
# 检查执行所需工具是否可用，缺失时由失败状态阻止后续操作。
command -v flock >/dev/null
# 创建所需目录（-p允许父目录已存在），用于日志、权重或安装缓存。
mkdir -p "$(dirname "$CONDA_ENV_PREFIX")"
# 通过exec设置文件描述符或替换当前进程，保留所需的进程/锁关系。
exec 9>"${CONDA_ENV_PREFIX}.cascade-install.lock"
# 尝试获取文件锁，防止多个进程同时修改同一安装环境或共享缓存。
flock -n 9 || { echo '[ERROR] Another installer is using this prefix.' >&2; exit 2; }
# 设置 MARKER，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
MARKER="$CONDA_ENV_PREFIX/.cascade-install-managed"
# 设置 NEEDS_INSTALL，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
NEEDS_INSTALL=1
# 设置 NEEDS_CONDA，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
NEEDS_CONDA=1
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ -f "$CONDA_ENV_PREFIX/conda-meta/history" && -x "$CONDA_ENV_PREFIX/bin/python" ]] || {
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[ERROR] Existing target is not a valid Conda environment; choose a new prefix.' >&2; exit 2;
    }
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$CASCADE_REPAIR" == 1 && -f "$MARKER" ]]; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[INFO] Resuming managed CASCADE environment; completed stages will be reused.'
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if "$CONDA_ENV_PREFIX/bin/python" -I -c 'import sys, importlib.metadata as m; assert sys.version_info[:3] == (3,8,20); assert all(m.version(k)==v for k,v in {"numpy":"1.24.4","scipy":"1.10.1","SimpleITK":"2.3.1","MedPy":"0.5.2"}.items())'; then
            # 设置 NEEDS_CONDA，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            NEEDS_CONDA=0
            # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
            echo '[SKIP] Conda native dependencies already installed.'
        fi
    # 前述条件不满足时执行以下替代逻辑。
    else
        # 设置 NEEDS_INSTALL，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        NEEDS_INSTALL=0
        # 设置 NEEDS_CONDA，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        NEEDS_CONDA=0
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[INFO] Existing unmanaged environment or validation-only mode: no package changes.'
    fi
fi
# HEAD probes target actual package metadata, not terms.json. A failed probe
# skips that mirror; the actual Conda transaction remains the decisive test.
probe_mirror() {
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local url="$1"
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if ! command -v curl >/dev/null 2>&1; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[WARN] curl unavailable; actual package transaction will test mirror.' >&2
        # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
        return 0
    fi
    curl -fsSLI --connect-timeout 5 --max-time "$MIRROR_PROBE_TIMEOUT" "$url" >/dev/null
}
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$NEEDS_CONDA" == 1 ]]; then
    # 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    STEP=02_conda_dependencies
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    echo "[STEP] $STEP"
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf 'CONDA_NO_PLUGINS=%s CONDA_SOLVER=%s\n' "$CONDA_NO_PLUGINS" "$CONDA_SOLVER"
    # 设置 specs，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    specs=(python=3.8.20 pip numpy=1.24.4 scipy=1.10.1 simpleitk=2.3.1 medpy=0.5.2)
    read -r -a fallback_channels <<< "$CONDA_FALLBACK_CHANNELS"
    # 设置 channels，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    channels=("$CONDA_CHANNEL" "${fallback_channels[@]}")
    # 设置 conda_ok，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    conda_ok=0
    # 依序遍历当前列表或计数范围；每次循环独立处理一个候选。
    for channel in "${channels[@]}"; do
        # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
        [[ -n "$channel" ]] || continue
        # 设置 channel，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        channel="${channel%/}"
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[CONDA PROBE] %s\n' "$channel"
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if ! probe_mirror "$channel/linux-64/repodata.json" || ! probe_mirror "$channel/noarch/repodata.json"; then
            # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
            printf '[WARN] Conda mirror probe failed: %s\n' "$channel" >&2
            # 跳过本次候选，继续处理列表中的下一项。
            continue
        fi
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[CONDA INSTALL] %s\n' "$channel"
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if [[ -f "$MARKER" ]]; then
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if conda install -y -p "$CONDA_ENV_PREFIX" --solver classic --override-channels -c "$channel" --strict-channel-priority "${specs[@]}"; then
                # 设置 conda_ok，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
                conda_ok=1
                # 结束当前循环，不再尝试后续候选。
                break
            fi
        # 前述条件不满足时执行以下替代逻辑。
        else
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if conda create -y -p "$CONDA_ENV_PREFIX" --solver classic --override-channels -c "$channel" --strict-channel-priority "${specs[@]}"; then
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                printf 'cascade-cu113\n' > "$MARKER"
                # 设置 conda_ok，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
                conda_ok=1
                # 结束当前循环，不再尝试后续候选。
                break
            fi
            # Never overwrite or remove a partially created unmarked prefix.
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                echo '[ERROR] Failed creation left a prefix; choose a fresh prefix after inspecting it.' >&2
                # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
                exit 2
            fi
        fi
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[WARN] Conda transaction failed: %s\n' "$channel" >&2
    done
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$conda_ok" != 1 ]]; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[ERROR] No configured Conda mirror completed the pinned environment transaction. Inspect probe/solver errors above; check server network/proxy or supply a reachable channel.' >&2
        # 终止当前脚本并返回状态码，避免在前置条件失败后继续执行。
        exit 2
    fi
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '[CONDA SUCCESS] %s\n' "$channel"
fi
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set +u
# 激活指定环境，使后续python/pip使用该环境的解释器与依赖。
conda activate "$CONDA_ENV_PREFIX"
# 调整Shell执行选项，控制异常退出、未定义变量、管道失败或临时兼容旧Conda脚本的行为。
set -u
# 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
[[ "$(realpath "$CONDA_PREFIX")" == "$CONDA_ENV_PREFIX" ]]
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
# 屏蔽用户site-packages，避免环境串扰；使用外部已配置值或此处指定的默认值。
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
# 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
pip_install_mirrors() {
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local source pip_output
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local -a fallback_indexes
    read -r -a fallback_indexes <<< "$PIP_FALLBACK_INDEXES"
    # 依序遍历当前列表或计数范围；每次循环独立处理一个候选。
    for source in "$PIP_INDEX" "${fallback_indexes[@]}"; do
        # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
        [[ -n "$source" ]] || continue
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[PIP INSTALL] %s\n' "$source"
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        # 保留实时安装日志，同时识别与镜像无关的确定性错误。
        pip_output="$(mktemp "$RUN_LOG_DIR/pip-attempt.XXXXXX")"
        if python -m pip install --index-url "$source" --timeout 45 --retries 2 "$@" 2>&1 | tee "$pip_output"; then
            rm -f "$pip_output"
            # 设置 PIP_INDEX，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            PIP_INDEX="$source"
            # 导出 PIP_INDEX_URL 供子进程继承；使用外部已配置值或此处指定的默认值。
            export PIP_INDEX_URL="$source"
            # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
            return 0
        fi
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        # 本地文件缺失和版本解析冲突不会因更换镜像而消失。
        if grep -Eq 'ResolutionImpossible|Could not open requirements file' "$pip_output"; then
            echo "[ERROR] Deterministic pip failure; not retrying other mirrors. Details: $pip_output" >&2
            return 2
        fi
        printf '[WARN] pip mirror failed: %s\n' "$source" >&2
    done
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    echo '[ERROR] All configured PyPI mirrors failed.' >&2
    # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
    return 2
}
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$NEEDS_INSTALL" == 1 ]]; then
    # 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    STEP=03_bootstrap
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    echo "[STEP] $STEP"
    # 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
    pip_install_mirrors pip==23.3.2 setuptools==69.5.1 wheel==0.43.0
    # 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    STEP=04_pytorch
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    echo "[STEP] $STEP"
    # Use exact Linux cp38 wheel names and fixed SHA256. The torch digest is
    # also present in the original mirror error; both are cross-checked
    # against public exact-wheel lock records.
    # 在当前Shell中加载指定脚本的函数或环境设置，不创建隔离的子Shell。
    source "$PROJECT_DIR/sh/cascade_wheels.sh"
    # 检查执行所需工具是否可用，缺失时由失败状态阻止后续操作。
    command -v curl >/dev/null
    # 检查执行所需工具是否可用，缺失时由失败状态阻止后续操作。
    command -v sha256sum >/dev/null
    # 设置 torch_wheel_dir，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    torch_wheel_dir="$CONDA_ENV_PREFIX/.cascade-wheel-cache"
    # 设置 torch_sources，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    torch_sources=("$TORCH_INDEX" "$TORCH_FALLBACK_INDEX")
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$ALLOW_OFFICIAL_TORCH" == 1 ]]; then torch_sources+=("https://download.pytorch.org/whl/cu113"); fi
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if python -I -c 'import importlib.metadata as m; assert m.version("torch")=="1.11.0+cu113" and m.version("torchvision")=="0.12.0+cu113"' 2>/dev/null; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo '[SKIP] Exact torch and torchvision already installed.'
    # 前述条件不满足时执行以下替代逻辑。
    else
        # 设置 torch_file，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        torch_file='torch-1.11.0+cu113-cp38-cp38-linux_x86_64.whl'
        # 设置 vision_file，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        vision_file='torchvision-0.12.0+cu113-cp38-cp38-linux_x86_64.whl'
        cascade_fetch_wheel "$torch_file" 'b6a799bdb6ee3d914e5e62bddb4276d4a10248c1af4f2d217738e5f9ee27485b' "$torch_wheel_dir" "${torch_sources[@]}"
        cascade_fetch_wheel "$vision_file" '37133e8c5b0ec2f01999e59116f6d0e36d9afb1c7f8f58bd0c3dc8996f835419' "$torch_wheel_dir" "${torch_sources[@]}"
        # 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
        python -m pip install --no-index --no-deps "$torch_wheel_dir/$torch_file" "$torch_wheel_dir/$vision_file"
    fi
    # 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    STEP=05_dependencies
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    echo "[STEP] $STEP"
    # Same constraints apply to every pip dependency transaction; never upgrade core numerical/CUDA stack.
    # Try an explicitly supplied local MMCV wheel before reaching OpenMMLab.
    # 设置 mmcv_ready，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    mmcv_ready=0
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if python -I -c 'import importlib.metadata as m; assert m.version("mmcv-full")=="1.6.2"' 2>/dev/null; then mmcv_ready=1; fi
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$mmcv_ready" == 0 && -n "$WHEELHOUSE" ]]; then
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if python -m pip install --no-deps --no-index --only-binary=mmcv-full --find-links "$WHEELHOUSE" mmcv-full==1.6.2; then mmcv_ready=1; fi
    fi
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ "$mmcv_ready" == 0 ]]; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[MMCV DOWNLOAD] %s\n' "$MMCV_WHEELS"
        # 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
        python -m pip install --timeout 30 --retries 2 --no-deps --no-index --only-binary=mmcv-full --find-links "$MMCV_WHEELS" mmcv-full==1.6.2
    fi
    # Torch/MMCV already installed from exact wheel sources; resolve remaining dependencies via domestic PyPI.
    # 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
    pip_install_mirrors -c "$PROJECT_DIR/requirements-cascade-cu113.txt" -r "$PROJECT_DIR/requirements-cascade-cu113.txt"
    # Keep verified wheels and partials until all model acceptance checks pass.
fi
# 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
STEP=06_dependency_validation
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
echo "[STEP] $STEP"
# 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
python -m pip check
# 无论源码是否完整，都必须真实导入关键依赖，并验证 CUDA、cuDNN、MMCV CUDA 算子和反向传播。
python -I -u - <<'PY'
import importlib
from importlib import metadata
import sys

# 验证核心固定版本，而非仅依赖 pip check 的声明元数据。
assert sys.version_info[:3] == (3, 8, 20), sys.version
for name, expected in {
    "torch": "1.11.0+cu113", "torchvision": "0.12.0+cu113",
    "mmcv-full": "1.6.2", "numpy": "1.24.4", "scipy": "1.10.1",
    "scikit-image": "0.21.0", "MedPy": "0.5.2", "SimpleITK": "2.3.1",
}.items():
    actual = metadata.version(name)
    assert actual == expected, (name, actual, expected)
    print("VERSION PASS:", name, actual, flush=True)

# 逐项导入，暴露二进制 ABI 或运行时依赖缺失问题。
for name in (
    "numpy", "scipy", "skimage", "sklearn", "pandas", "matplotlib",
    "seaborn", "PIL", "cv2", "albumentations", "timm", "einops",
    "ml_collections", "SimpleITK", "h5py", "nibabel", "medpy",
    "tensorboardX", "thop", "pthflops", "torchsummary", "warmup_scheduler",
    "loguru", "tqdm", "yaml", "tabulate", "torch", "torchvision", "mmcv", "mmcv.ops",
):
    importlib.import_module(name)
    print("IMPORT PASS:", name, flush=True)

import numpy as np
import torch
from mmcv.ops import nms
from medpy.metric.binary import dc, hd95, asd, assd
assert torch.version.cuda == "11.3", torch.version.cuda
assert torch.cuda.is_available(), "CUDA unavailable"
torch.cuda.set_device(0)
print("GPU:", torch.cuda.get_device_name(0), "cuDNN:", torch.backends.cudnn.version(), flush=True)
# NumPy/PyTorch 互操作及医学分割指标的最小数值检查。
a = np.ones((2, 2), dtype=np.float32)
assert np.array_equal(torch.from_numpy(a).numpy(), a)
mask = np.zeros((8, 8, 8), dtype=np.uint8)
mask[2:5, 2:5, 2:5] = 1
assert dc(mask, mask) == 1 and hd95(mask, mask) == 0
# 使用表面点数量不同的三维掩膜复现旧版 MedPy ASSD 异常；同时检查距离聚合方式。
large_mask = np.zeros_like(mask)
large_mask[1:6, 1:6, 1:6] = 1
small_mask = mask
# 5×5×5 与 3×3×3 立方体分别有 98 和 26 个表面点（connectivity=1）。
expected_assd = (98 * asd(large_mask, small_mask) + 26 * asd(small_mask, large_mask)) / 124
actual_assd = assd(large_mask, small_mask)
assert np.isfinite(actual_assd) and actual_assd > 0
assert np.isclose(actual_assd, expected_assd), (actual_assd, expected_assd)
assert np.isclose(actual_assd, assd(small_mask, large_mask))
assert assd(mask, mask) == 0
print("MEDPY ASSD UNEQUAL SURFACES PASS:", actual_assd, flush=True)
# 真实 GPU 卷积及梯度更新，而不只是检测显卡名称。
model = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss = model(torch.randn(2, 3, 32, 32, device="cuda")).square().mean()
loss.backward()
assert model.weight.grad is not None and torch.isfinite(model.weight.grad).all()
optimizer.step()
# 实际执行 MMCV 的 CUDA 扩展算子，验证编译版本匹配。
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device="cuda")
scores = torch.tensor([0.9, 0.8], device="cuda")
_, keep = nms(boxes, scores, 0.5)
assert keep.tolist() == [0], keep
torch.cuda.synchronize()
print("CASCADE ENVIRONMENT ACCEPTANCE PASS", flush=True)
PY

# 完整源码模式保留原项目回归测试和双模型 GPU 验收；环境模式不能伪造模型测试成功。
STEP=07_model_gpu_validation
echo "[STEP] $STEP"
if [[ "$VALIDATION_SCOPE" == full ]]; then
    cd "$MODEL_PROJECT_DIR"
    python -m compileall -q lib utils tools train_synapse.py train_ACDC.py train_polyp.py test_synapse.py test_ACDC.py test_polyp.py trainer.py
    python -m unittest discover -s tests -p 'test_*topn.py'
    python -u -m tools.install_acceptance
else
    echo '[SKIP] Project-specific tests and CASCADE model acceptance not run (environment-only mode).'
fi
# Clean only installer-owned wheel cache after full successful acceptance.
# 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
if [[ "$NEEDS_INSTALL" == 1 && -d "$CONDA_ENV_PREFIX/.cascade-wheel-cache" ]]; then
    # 清理此处明确指定的临时文件；不对其他实验目录或虚拟环境进行递归删除。
    find "$CONDA_ENV_PREFIX/.cascade-wheel-cache" -maxdepth 1 -type f \( -name "*.whl" -o -name "*.part" \) -delete
fi
# 设置 STEP，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
STEP=08_manifests
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
echo "[STEP] $STEP"
# 使用当前环境的pip处理指定版本依赖；安装失败会由退出码触发备用源或停止流程。
python -m pip freeze > "$RUN_LOG_DIR/pip-freeze.txt"
# 执行Conda操作；显式环境路径与频道限制确保不误改其他环境。
conda list --explicit > "$RUN_LOG_DIR/conda-explicit.txt"
# 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
# 将验收范围持久化，区分环境成功和完整模型验收成功。
printf '%s\n' "$VALIDATION_SCOPE" > "$RUN_LOG_DIR/validation_scope"
if [[ "$VALIDATION_SCOPE" == full ]]; then
    printf '[INSTALL SUCCESS] %s (environment + project model acceptance)\n' "$(date '+%F %T %Z')"
else
    printf '[ENV INSTALL SUCCESS] %s (environment only; project model acceptance NOT RUN)\n' "$(date '+%F %T %Z')"
fi
printf 'Activate: conda activate %q\nCONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_PREFIX" "$CONDA_BASE" "$CONDA_PREFIX"
