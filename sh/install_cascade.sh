#!/usr/bin/env bash
# CASCADE historical reproduction: Python 3.8 / torch 1.11.0 / cu113.
# Linux x86_64; one independent shared environment for both models.
set -Eeuo pipefail
# Optional server-specific settings; empty means automatically discover.
export CONDA_BASE="${CONDA_BASE:-}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
export INSTALL_GPU="${INSTALL_GPU:-0}"
# Explicit opt-in repair of an existing environment created by this installer.
export CASCADE_REPAIR="${CASCADE_REPAIR:-0}"
export CONDA_CHANNEL="${CONDA_CHANNEL:-conda-forge}"
export PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
export TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu113}"
export MMCV_WHEELS="${MMCV_WHEELS:-https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html}"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/logs}"
[[ "${CASCADE_REPAIR}" =~ ^[01]$ && "$INSTALL_GPU" =~ ^[0-9]+$ ]]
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
if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
    [[ -f "$CONDA_ENV_PREFIX/conda-meta/history" && -x "$CONDA_ENV_PREFIX/bin/python" ]] || {
        echo '[ERROR] Existing target is not a valid Conda environment; choose a new prefix.' >&2; exit 2;
    }
    if [[ "$CASCADE_REPAIR" == 1 ]]; then
        [[ -f "$MARKER" ]] || { echo '[ERROR] Refusing to modify unmanaged existing environment; choose a fresh prefix.' >&2; exit 2; }
    else
        NEEDS_INSTALL=0
        echo '[INFO] Existing environment: validate only; no package changes. If failed, use a new prefix or CASCADE_REPAIR=1 for installer-managed environments.'
    fi
fi
if [[ "$NEEDS_INSTALL" == 1 ]]; then
    STEP=02_conda_dependencies
    echo "[STEP] $STEP"
    # MedPy 0.5.1 Linux cp38 compiled package requires NumPy>=1.24 / SciPy>=1.10.
    # All four native packages solved together from one channel, no Boost/C++ build on host.
    specs=(python=3.8.20 pip numpy=1.24.4 scipy=1.10.1 simpleitk=2.3.1 medpy=0.5.1)
    if [[ -f "$MARKER" ]]; then
        conda install -y -p "$CONDA_ENV_PREFIX" --override-channels -c "$CONDA_CHANNEL" --strict-channel-priority "${specs[@]}"
    else
        conda create -y -p "$CONDA_ENV_PREFIX" --override-channels -c "$CONDA_CHANNEL" --strict-channel-priority "${specs[@]}"
        printf 'cascade-cu113\n' > "$MARKER"
    fi
fi
set +u
conda activate "$CONDA_ENV_PREFIX"
set -u
[[ "$(realpath "$CONDA_PREFIX")" == "$CONDA_ENV_PREFIX" ]]
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
if [[ "$NEEDS_INSTALL" == 1 ]]; then
    STEP=03_bootstrap
    echo "[STEP] $STEP"
    python -m pip install pip==23.3.2 setuptools==69.5.1 wheel==0.43.0
    STEP=04_pytorch
    echo "[STEP] $STEP"
    python -m pip install --extra-index-url "$TORCH_INDEX" 'torch==1.11.0+cu113' 'torchvision==0.12.0+cu113'
    STEP=05_dependencies
    echo "[STEP] $STEP"
    # Same constraints apply to every pip dependency transaction; never upgrade core numerical/CUDA stack.
    python -m pip install -c "$PROJECT_DIR/requirements-cascade-cu113.txt" -r "$PROJECT_DIR/requirements-cascade-cu113.txt" --only-binary=mmcv-full -f "$MMCV_WHEELS"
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
STEP=08_manifests
echo "[STEP] $STEP"
python -m pip freeze > "$RUN_LOG_DIR/pip-freeze.txt"
conda list --explicit > "$RUN_LOG_DIR/conda-explicit.txt"
printf '[INSTALL SUCCESS] %s\nActivate: conda activate %q\nCONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$(date '+%F %T %Z')" "$CONDA_PREFIX" "$CONDA_BASE" "$CONDA_PREFIX"
