#!/usr/bin/env bash
# CASCADE 原作者推荐 Python 3.8 / PyTorch 1.11.0 / torchvision 0.12.0。
# 采用原 requirements.txt 指定的 CUDA 11.3 wheel；不升级系统驱动、不修改 base 或 EMCAD 环境。
# 默认后台执行，安装日志和 PID 放项目根 logs/install_cascade_... 中。
set -Eeuo pipefail
# 可在这里配置服务器专用安装根与完整环境路径；留空时动态探测已有conda。
export CONDA_BASE="${CONDA_BASE:-}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
# INSTALL_LOG_ROOT 可覆盖安装日志根；通常与训练 logs 共用，方便追溯安装失败原因。
LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/logs}"
if [[ "${1:-}" != --foreground ]]; then
    mkdir -p "$LOG_ROOT"
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_cascade_$(date +%Y%m%d_%H%M%S)_XXXXXX")" || exit 1
    export RUN_LOG_DIR
    nohup bash "$SCRIPT_PATH" --foreground "$@" > "$RUN_LOG_DIR/install.log" 2>&1 < /dev/null &
    PID=$!
    printf '%s\n' "$PID" > "$RUN_LOG_DIR/installer.pid"
    printf 'PID=%s\nLOG_DIR=%s\nVIEW_LOG: tail -f %q\n' "$PID" "$RUN_LOG_DIR" "$RUN_LOG_DIR/install.log"
    exit 0
fi
shift
: "${RUN_LOG_DIR:?Internal background entry only}"
STEP=bootstrap
trap 'rc=$?; printf "[FAILED] step=%s line=%s exit=%s\n" "$STEP" "$LINENO" "$rc" >&2' ERR
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN_LOG_DIR/exit_code"; printf "[EXIT] %s\n" "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# 只允许 Linux x86_64；官方旧 CUDA wheel 不适用于所有架构或新型号。
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
# CONDA_BASE 默认从已有 conda 自动查询；没有加入 PATH 时可显式指定安装位置。
if [[ -z "${CONDA_BASE:-}" ]]; then
    CONDA_BASE="$(conda info --base)"
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
# 固定独立名称，防止把 CASCADE 的历史依赖装进 EMCAD 或 base。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/cascade}"
[[ "$CONDA_ENV_PREFIX" = /* && "$CONDA_ENV_PREFIX" != "$CONDA_BASE" ]] || { echo "Invalid CONDA_ENV_PREFIX" >&2; exit 2; }
export CONDA_ENV_PREFIX
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
# 所有下载源只作用于该安装进程，不永久修改 .condarc / pip.conf。
CONDA_CHANNEL="${CONDA_CHANNEL:-defaults}"
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu113}"
MMCV_WHEELS="${MMCV_WHEELS:-https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html}"
STEP=01_preflight
echo "[STEP] $STEP"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# 发现同名环境立即停止，不删除、不重装现有环境，即便它可能是此前失败留下的环境。
if [[ -e "$CONDA_ENV_PREFIX" || -L "$CONDA_ENV_PREFIX" ]]; then
    echo '[ERROR] target prefix already exists; existing environment left untouched.' >&2
    exit 1
fi
STEP=02_create_conda_env
echo "[STEP] $STEP"
conda create -y -p "$CONDA_ENV_PREFIX" --override-channels -c "$CONDA_CHANNEL" python=3.8.20 pip
conda activate "$CONDA_ENV_PREFIX"
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120
STEP=03_bootstrap
echo "[STEP] $STEP"
python -m pip install pip==23.3.2 setuptools==69.5.1 wheel==0.43.0
STEP=04_pytorch
echo "[STEP] $STEP"
# 固定旧版 NumPy，避免 NumPy 2 ABI 与 PyTorch 1.11 的冲突；torch 与 torchvision 必须成对安装。
python -m pip install numpy==1.23.5
python -m pip install --extra-index-url "$TORCH_INDEX" 'torch==1.11.0+cu113' 'torchvision==0.12.0+cu113'
STEP=05_dependencies
echo "[STEP] $STEP"
# 原作者没有锁定其余依赖版本。以下固定值属于兼容性选择，不是作者的原始精确环境。
# OpenCV 使用 headless 包避免服务器缺少 GUI 动态库；不同时安装另一个 opencv-python 包。
python -m pip install -r "$PROJECT_DIR/requirements-cascade-cu113.txt"
# 原始 requirements.txt 声明 mmcv-full；选择公开索引中的 1.6.2 Linux cp38 wheel，禁止退回源码编译。
python -m pip install --only-binary=mmcv-full -f "$MMCV_WHEELS" mmcv-full==1.6.2
python -m pip check
STEP=06_runtime_validation
echo "[STEP] $STEP"
cd "$PROJECT_DIR"
python - <<'PY'
import sys, importlib
import torch, torchvision, numpy as np
assert sys.version_info[:2] == (3, 8), sys.version
assert torch.__version__ == '1.11.0+cu113', torch.__version__
assert torchvision.__version__ == '0.12.0+cu113', torchvision.__version__
assert torch.version.cuda == '11.3', torch.version.cuda
assert np.__version__ == '1.23.5', np.__version__
for name in ('timm','ml_collections','tensorboardX','medpy','SimpleITK','h5py','nibabel','cv2','scipy','skimage','sklearn','albumentations','mmcv','thop','pthflops','torchsummary','lib.networks','lib.decoders','utils.utils'):
    importlib.import_module(name)
    print('IMPORT PASS:', name, flush=True)
assert torch.cuda.is_available(), 'CUDA unavailable'
for i in range(torch.cuda.device_count()):
    device = torch.device('cuda', i)
    layer = torch.nn.Conv2d(3, 8, 3, padding=1).to(device)
    x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    layer(x).square().mean().backward()
    torch.cuda.synchronize(device)
    assert torch.isfinite(x.grad).all()
    print('CUDA forward/backward PASS:', i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), flush=True)
print('cuDNN:', torch.backends.cudnn.version())
PY
STEP=07_manifests
echo "[STEP] $STEP"
python -m pip freeze > "$RUN_LOG_DIR/pip-freeze.txt"
conda list --explicit > "$RUN_LOG_DIR/conda-explicit.txt"
printf '[INSTALL SUCCESS] %s\nActivate: conda activate %q\nCONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$(date '+%F %T %Z')" "$CONDA_PREFIX" "$CONDA_BASE" "$CONDA_PREFIX"
