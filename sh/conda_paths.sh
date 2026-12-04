#!/usr/bin/env bash
# Shared Conda discovery; no server-specific absolute path required.
cascade_resolve_conda() {
    local candidate detected
    if [[ -z "${CONDA_BASE:-}" ]]; then
        detected=""
        if command -v conda >/dev/null 2>&1; then
            detected="$(conda info --base 2>/dev/null)" || detected=""
        fi
        if [[ -z "$detected" && -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
            detected="$("$CONDA_EXE" info --base 2>/dev/null)" || detected=""
        fi
        if [[ -z "$detected" ]]; then
            for candidate in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda /opt/miniconda3 /opt/anaconda3 /root/miniconda3; do
                if [[ -x "$candidate/bin/conda" && -f "$candidate/etc/profile.d/conda.sh" ]]; then
                    detected="$candidate"; break
                fi
            done
        fi
        CONDA_BASE="$detected"
    fi
    [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || {
        echo "[ERROR] Conda base not found; set CONDA_BASE explicitly." >&2; return 2;
    }
    CONDA_BASE="$(realpath "$CONDA_BASE")"
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/cascade}"
    [[ "$CONDA_ENV_PREFIX" = /* ]] || { echo "[ERROR] CONDA_ENV_PREFIX must be absolute" >&2; return 2; }
    CONDA_ENV_PREFIX="$(realpath -m "$CONDA_ENV_PREFIX")"
    [[ "$CONDA_ENV_PREFIX" != "$CONDA_BASE" && "$CONDA_ENV_PREFIX" != / ]] || {
        echo "[ERROR] Refusing base/root environment" >&2; return 2;
    }
    export CONDA_BASE CONDA_ENV_PREFIX
}
