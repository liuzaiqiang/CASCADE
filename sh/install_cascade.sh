#!/usr/bin/env bash
# CASCADE historical reproduction: Python 3.8 / torch 1.11.0 / cu113.
# Linux x86_64; one independent shared environment for both models.
set -Eeuo pipefail
# Optional server-specific settings; empty means automatically discover.
export CONDA_BASE="${CONDA_BASE:-}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
export INSTALL_GPU="${INSTALL_GPU:-0}"
# Automatically resume installer-managed environments; 0 requests validation only.
export CASCADE_REPAIR="${CASCADE_REPAIR:-1}"
# Community conda-forge mirrors only; bypass unrelated external plugin hooks.
# Disabling plugins requires the built-in classic solver (libmamba is a plugin).
export CONDA_NO_PLUGINS=true
export CONDA_SOLVER=classic
export CONDA_CHANNEL="${CONDA_CHANNEL:-https://mirrors.nju.edu.cn/anaconda/cloud/conda-forge}"
export CONDA_FALLBACK_CHANNELS="${CONDA_FALLBACK_CHANNELS-https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
export MIRROR_PROBE_TIMEOUT="${MIRROR_PROBE_TIMEOUT:-12}"
export PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_FALLBACK_INDEXES="${PIP_FALLBACK_INDEXES-https://mirrors.aliyun.com/pypi/simple https://mirrors.ustc.edu.cn/pypi/simple}"
# Legacy CUDA wheel mirrors: try domestic sources sequentially, never change the pinned versions.
export TORCH_INDEX="${TORCH_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu113/}"
export TORCH_FALLBACK_INDEX="${TORCH_FALLBACK_INDEX-https://mirror.sjtu.edu.cn/pytorch-wheels/cu113/}"
export WHEEL_ATTEMPTS="${WHEEL_ATTEMPTS:-4}"
export WHEEL_ATTEMPT_TIMEOUT="${WHEEL_ATTEMPT_TIMEOUT:-1800}"
# Optional official fallback, disabled by default for restricted networks.
export ALLOW_OFFICIAL_TORCH="${ALLOW_OFFICIAL_TORCH:-0}"
# Local wheel directory supports offline PyTorch/MMCV packages.
export WHEELHOUSE="${WHEELHOUSE:-}"
export CONDA_NUMBER_CHANNEL_NOTICES=0
export CONDA_REMOTE_CONNECT_TIMEOUT_SECS="${CONDA_REMOTE_CONNECT_TIMEOUT_SECS:-15}"
export CONDA_REMOTE_READ_TIMEOUT_SECS="${CONDA_REMOTE_READ_TIMEOUT_SECS:-60}"
export CONDA_REMOTE_MAX_RETRIES="${CONDA_REMOTE_MAX_RETRIES:-2}"
export MMCV_WHEELS="${MMCV_WHEELS:-https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html}"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/logs}"
[[ "${CASCADE_REPAIR}" =~ ^[01]$ && "$INSTALL_GPU" =~ ^[0-9]+$ && "$ALLOW_OFFICIAL_TORCH" =~ ^[01]$ && "$WHEEL_ATTEMPTS" =~ ^[1-9][0-9]*$ && "$WHEEL_ATTEMPT_TIMEOUT" =~ ^[1-9][0-9]*$ ]]
if [[ "${1:-}" != --foreground ]]; then
    mkdir -p "$LOG_ROOT"
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_cascade_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    export RUN_LOG_DIR
    nohup bash "$SCRIPT_PATH" --foreground "$@" > "$RUN_LOG_DIR/install.log" 2>&1 < /dev/null &
    PID=$!
    printf '%s\n' "$PID" > "$RUN_LOG_DIR/installer.pid"
    printf 'PID=%s\nLOG_DIR=%s\nVIEW_LOG: tail -f %q\n' "$PID" "$RUN_LOG_DIR" "$RUN_LOG_DIR/install.log"
    exit 0
fi
shift
# Foreground invocation also works without an internal receipt.
if [[ -z "${RUN_LOG_DIR:-}" ]]; then
    mkdir -p "$LOG_ROOT"
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_cascade_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    export RUN_LOG_DIR
    printf '%s\n' "$$" > "$RUN_LOG_DIR/installer.pid"
    exec > >(tee -a "$RUN_LOG_DIR/install.log") 2>&1
fi
STEP=bootstrap
trap 'rc=$?; printf "[FAILED] step=%s line=%s exit=%s\n" "$STEP" "$LINENO" "$rc" >&2' ERR
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN_LOG_DIR/exit_code"; printf "[EXIT] %s\n" "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
source "$PROJECT_DIR/sh/conda_paths.sh"
cascade_resolve_conda
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
STEP=01_preflight
echo "[STEP] $STEP"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export CUDA_VISIBLE_DEVICES="$INSTALL_GPU"
# Prevent simultaneous installers from touching one prefix.
command -v flock >/dev/null
mkdir -p "$(dirname "$CONDA_ENV_PREFIX")"
exec 9>"${CONDA_ENV_PREFIX}.cascade-install.lock"
flock -n 9 || { echo '[ERROR] Another installer is using this prefix.' >&2; exit 2; }
MARKER="$CONDA_ENV_PREFIX/.cascade-install-managed"
NEEDS_INSTALL=1
NEEDS_CONDA=1
if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
    [[ -f "$CONDA_ENV_PREFIX/conda-meta/history" && -x "$CONDA_ENV_PREFIX/bin/python" ]] || {
        echo '[ERROR] Existing target is not a valid Conda environment; choose a new prefix.' >&2; exit 2;
    }
    if [[ "$CASCADE_REPAIR" == 1 && -f "$MARKER" ]]; then
        echo '[INFO] Resuming managed CASCADE environment; completed stages will be reused.'
        if "$CONDA_ENV_PREFIX/bin/python" -I -c 'import sys, importlib.metadata as m; assert sys.version_info[:3] == (3,8,20); assert all(m.version(k)==v for k,v in {"numpy":"1.24.4","scipy":"1.10.1","SimpleITK":"2.3.1","MedPy":"0.5.1"}.items())'; then
            NEEDS_CONDA=0
            echo '[SKIP] Conda native dependencies already installed.'
        fi
    else
        NEEDS_INSTALL=0
        NEEDS_CONDA=0
        echo '[INFO] Existing unmanaged environment or validation-only mode: no package changes.'
    fi
fi
# HEAD probes target actual package metadata, not terms.json. A failed probe
# skips that mirror; the actual Conda transaction remains the decisive test.
probe_mirror() {
    local url="$1"
    if ! command -v curl >/dev/null 2>&1; then
        echo '[WARN] curl unavailable; actual package transaction will test mirror.' >&2
        return 0
    fi
    curl -fsSLI --connect-timeout 5 --max-time "$MIRROR_PROBE_TIMEOUT" "$url" >/dev/null
}
if [[ "$NEEDS_CONDA" == 1 ]]; then
    STEP=02_conda_dependencies
    echo "[STEP] $STEP"
    printf 'CONDA_NO_PLUGINS=%s CONDA_SOLVER=%s\n' "$CONDA_NO_PLUGINS" "$CONDA_SOLVER"
    specs=(python=3.8.20 pip numpy=1.24.4 scipy=1.10.1 simpleitk=2.3.1 medpy=0.5.1)
    read -r -a fallback_channels <<< "$CONDA_FALLBACK_CHANNELS"
    channels=("$CONDA_CHANNEL" "${fallback_channels[@]}")
    conda_ok=0
    for channel in "${channels[@]}"; do
        [[ -n "$channel" ]] || continue
        channel="${channel%/}"
        printf '[CONDA PROBE] %s\n' "$channel"
        if ! probe_mirror "$channel/linux-64/repodata.json" || ! probe_mirror "$channel/noarch/repodata.json"; then
            printf '[WARN] Conda mirror probe failed: %s\n' "$channel" >&2
            continue
        fi
        printf '[CONDA INSTALL] %s\n' "$channel"
        if [[ -f "$MARKER" ]]; then
            if conda install -y -p "$CONDA_ENV_PREFIX" --solver classic --override-channels -c "$channel" --strict-channel-priority "${specs[@]}"; then
                conda_ok=1
                break
            fi
        else
            if conda create -y -p "$CONDA_ENV_PREFIX" --solver classic --override-channels -c "$channel" --strict-channel-priority "${specs[@]}"; then
                printf 'cascade-cu113\n' > "$MARKER"
                conda_ok=1
                break
            fi
            # Never overwrite or remove a partially created unmarked prefix.
            if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
                echo '[ERROR] Failed creation left a prefix; choose a fresh prefix after inspecting it.' >&2
                exit 2
            fi
        fi
        printf '[WARN] Conda transaction failed: %s\n' "$channel" >&2
    done
    if [[ "$conda_ok" != 1 ]]; then
        echo '[ERROR] No configured Conda mirror completed the pinned environment transaction. Inspect probe/solver errors above; check server network/proxy or supply a reachable channel.' >&2
        exit 2
    fi
    printf '[CONDA SUCCESS] %s\n' "$channel"
fi
set +u
conda activate "$CONDA_ENV_PREFIX"
set -u
[[ "$(realpath "$CONDA_PREFIX")" == "$CONDA_ENV_PREFIX" ]]
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
pip_install_mirrors() {
    local source
    local -a fallback_indexes
    read -r -a fallback_indexes <<< "$PIP_FALLBACK_INDEXES"
    for source in "$PIP_INDEX" "${fallback_indexes[@]}"; do
        [[ -n "$source" ]] || continue
        printf '[PIP INSTALL] %s\n' "$source"
        if python -m pip install --index-url "$source" --timeout 45 --retries 2 "$@"; then
            PIP_INDEX="$source"
            export PIP_INDEX_URL="$source"
            return 0
        fi
        printf '[WARN] pip mirror failed: %s\n' "$source" >&2
    done
    echo '[ERROR] All configured PyPI mirrors failed.' >&2
    return 2
}
if [[ "$NEEDS_INSTALL" == 1 ]]; then
    STEP=03_bootstrap
    echo "[STEP] $STEP"
    pip_install_mirrors pip==23.3.2 setuptools==69.5.1 wheel==0.43.0
    STEP=04_pytorch
    echo "[STEP] $STEP"
    # Use exact Linux cp38 wheel names and fixed SHA256. The torch digest is
    # also present in the original mirror error; both are cross-checked
    # against public exact-wheel lock records.
    source "$PROJECT_DIR/sh/cascade_wheels.sh"
    command -v curl >/dev/null
    command -v sha256sum >/dev/null
    torch_wheel_dir="$CONDA_ENV_PREFIX/.cascade-wheel-cache"
    torch_sources=("$TORCH_INDEX" "$TORCH_FALLBACK_INDEX")
    if [[ "$ALLOW_OFFICIAL_TORCH" == 1 ]]; then torch_sources+=("https://download.pytorch.org/whl/cu113"); fi
    if python -I -c 'import importlib.metadata as m; assert m.version("torch")=="1.11.0+cu113" and m.version("torchvision")=="0.12.0+cu113"' 2>/dev/null; then
        echo '[SKIP] Exact torch and torchvision already installed.'
    else
        torch_file='torch-1.11.0+cu113-cp38-cp38-linux_x86_64.whl'
        vision_file='torchvision-0.12.0+cu113-cp38-cp38-linux_x86_64.whl'
        cascade_fetch_wheel "$torch_file" 'b6a799bdb6ee3d914e5e62bddb4276d4a10248c1af4f2d217738e5f9ee27485b' "$torch_wheel_dir" "${torch_sources[@]}"
        cascade_fetch_wheel "$vision_file" '37133e8c5b0ec2f01999e59116f6d0e36d9afb1c7f8f58bd0c3dc8996f835419' "$torch_wheel_dir" "${torch_sources[@]}"
        python -m pip install --no-index --no-deps "$torch_wheel_dir/$torch_file" "$torch_wheel_dir/$vision_file"
    fi
    STEP=05_dependencies
    echo "[STEP] $STEP"
    # Same constraints apply to every pip dependency transaction; never upgrade core numerical/CUDA stack.
    # Try an explicitly supplied local MMCV wheel before reaching OpenMMLab.
    mmcv_ready=0
    if python -I -c 'import importlib.metadata as m; assert m.version("mmcv-full")=="1.6.2"' 2>/dev/null; then mmcv_ready=1; fi
    if [[ "$mmcv_ready" == 0 && -n "$WHEELHOUSE" ]]; then
        if python -m pip install --no-deps --no-index --only-binary=mmcv-full --find-links "$WHEELHOUSE" mmcv-full==1.6.2; then mmcv_ready=1; fi
    fi
    if [[ "$mmcv_ready" == 0 ]]; then
        printf '[MMCV DOWNLOAD] %s\n' "$MMCV_WHEELS"
        python -m pip install --timeout 30 --retries 2 --no-deps --no-index --only-binary=mmcv-full --find-links "$MMCV_WHEELS" mmcv-full==1.6.2
    fi
    # Torch/MMCV already installed from exact wheel sources; resolve remaining dependencies via domestic PyPI.
    pip_install_mirrors -c "$PROJECT_DIR/requirements-cascade-cu113.txt" -r "$PROJECT_DIR/requirements-cascade-cu113.txt"
    # Keep verified wheels and partials until all model acceptance checks pass.
fi
STEP=06_dependency_validation
echo "[STEP] $STEP"
python -m pip check
cd "$PROJECT_DIR"
# Syntax checks and CPU-only regression tests before GPU acceptance.
python -m compileall -q lib utils tools train_synapse.py train_ACDC.py train_polyp.py test_synapse.py test_ACDC.py test_polyp.py trainer.py
python -m unittest discover -s tests -p 'test_*topn.py'
STEP=07_model_gpu_validation
echo "[STEP] $STEP"
python -u -m tools.install_acceptance
# Clean only installer-owned wheel cache after full successful acceptance.
if [[ "$NEEDS_INSTALL" == 1 && -d "$CONDA_ENV_PREFIX/.cascade-wheel-cache" ]]; then
    find "$CONDA_ENV_PREFIX/.cascade-wheel-cache" -maxdepth 1 -type f \( -name "*.whl" -o -name "*.part" \) -delete
fi
STEP=08_manifests
echo "[STEP] $STEP"
python -m pip freeze > "$RUN_LOG_DIR/pip-freeze.txt"
conda list --explicit > "$RUN_LOG_DIR/conda-explicit.txt"
printf '[INSTALL SUCCESS] %s\nActivate: conda activate %q\nCONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$(date '+%F %T %Z')" "$CONDA_PREFIX" "$CONDA_BASE" "$CONDA_PREFIX"
