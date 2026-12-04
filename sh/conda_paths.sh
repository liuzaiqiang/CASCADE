#!/usr/bin/env bash
# Shared Conda discovery; no server-specific absolute path required.
cascade_resolve_conda() {
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local candidate detected
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ -z "${CONDA_BASE:-}" ]]; then
        # 设置 detected，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        detected=""
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if command -v conda >/dev/null 2>&1; then
            # 设置 detected，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            detected="$(conda info --base 2>/dev/null)" || detected=""
        fi
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if [[ -z "$detected" && -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
            # 设置 detected，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            detected="$("$CONDA_EXE" info --base 2>/dev/null)" || detected=""
        fi
        # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
        if [[ -z "$detected" ]]; then
            # 依序遍历当前列表或计数范围；每次循环独立处理一个候选。
            for candidate in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda /opt/miniconda3 /opt/anaconda3 /root/miniconda3; do
                # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
                if [[ -x "$candidate/bin/conda" && -f "$candidate/etc/profile.d/conda.sh" ]]; then
                    # 设置 detected，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
                    detected="$candidate"; break
                fi
            done
        fi
        # 设置 CONDA_BASE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        CONDA_BASE="$detected"
    fi
    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || {
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo "[ERROR] Conda base not found; set CONDA_BASE explicitly." >&2; return 2;
    }
    # 设置 CONDA_BASE，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    CONDA_BASE="$(realpath "$CONDA_BASE")"
    # 设置 CONDA_ENV_PREFIX，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/cascade}"
    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ "$CONDA_ENV_PREFIX" = /* ]] || { echo "[ERROR] CONDA_ENV_PREFIX must be absolute" >&2; return 2; }
    # 设置 CONDA_ENV_PREFIX，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
    CONDA_ENV_PREFIX="$(realpath -m "$CONDA_ENV_PREFIX")"
    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ "$CONDA_ENV_PREFIX" != "$CONDA_BASE" && "$CONDA_ENV_PREFIX" != / ]] || {
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        echo "[ERROR] Refusing base/root environment" >&2; return 2;
    }
    export CONDA_BASE CONDA_ENV_PREFIX
}
