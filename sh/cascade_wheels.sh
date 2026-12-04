#!/usr/bin/env bash
# Exact cp38 Linux CUDA 11.3 wheels. Source-specific partial files survive reruns.
# Called after activation by install_cascade.sh; never install an unverified torch wheel.
cascade_sha_ok() {
    # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
    [[ -f "$1" ]] && printf '%s  %s\n' "$2" "$1" | sha256sum -c - >/dev/null 2>&1
}
cascade_fetch_wheel() {
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local filename="$1" expected="$2" cache="$3"
    shift 3
    # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
    local target="$cache/$filename" source part key url rc status attempt bytes prior_bytes
    # 创建所需目录（-p允许父目录已存在），用于日志、权重或安装缓存。
    mkdir -p "$cache"
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if cascade_sha_ok "$target" "$expected"; then
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[WHEEL CACHE HIT] %s\n' "$filename"
        # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
        return 0
    fi
    # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
    if [[ -n "$WHEELHOUSE" ]] && cascade_sha_ok "$WHEELHOUSE/$filename" "$expected"; then
        # 复制指定本地文件，供后续验证或安装使用。
        cp -- "$WHEELHOUSE/$filename" "$target.tmp"
        # 移动或替换指定文件，使已校验的结果使用正式文件名。
        mv -f -- "$target.tmp" "$target"
        # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
        printf '[WHEEL LOCAL VERIFIED] %s\n' "$filename"
        # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
        return 0
    fi
    # 依序遍历当前列表或计数范围；每次循环独立处理一个候选。
    for source in "$@"; do
        # 校验当前配置或文件状态，条件不满足时按脚本定义的失败策略处理。
        [[ -n "$source" ]] || continue
        # 设置 source，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        source="${source%/}"
        # 设置 key，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        key="$(printf '%s' "$source" | sha256sum)"
        # 设置 key，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        key="${key%% *}"
        # 设置 part，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        part="$cache/$filename.$key.part"
        # 设置 url，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
        url="$source/${filename//+/%2B}"
        # 依序遍历当前列表或计数范围；每次循环独立处理一个候选。
        for ((attempt=1; attempt<=WHEEL_ATTEMPTS; attempt++)); do
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if cascade_sha_ok "$part" "$expected"; then
                # 移动或替换指定文件，使已校验的结果使用正式文件名。
                mv -f -- "$part" "$target"
                # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
                return 0
            fi
            # 设置 prior_bytes，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            prior_bytes=0
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ -f "$part" ]]; then prior_bytes="$(stat -c %s "$part")"; fi
            # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
            printf '[WHEEL DOWNLOAD] %s source=%s attempt=%s resume_bytes=%s\n' "$filename" "$source" "$attempt" "$prior_bytes"
            # Domestic direct URLs must not silently redirect to overseas CDN.
            # The official CDN is followed only when explicitly enabled.
            # 声明函数内部变量，限制变量作用域，避免覆盖调用者同名状态。
            local -a redirects=()
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ "$source" == https://download.pytorch.org/* && "$ALLOW_OFFICIAL_TORCH" == 1 ]]; then
                # 设置 redirects，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
                redirects=(--location --max-redirs 3 --proto-redir '=https')
            fi
            # 设置 rc，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            rc=0
            # curl writes progress to stderr and HTTP status to stdout. No retry
            # from scratch: the next invocation resumes this source's .part.
            # 设置 status，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            status="$(curl --fail --show-error --progress-bar --proto '=https' "${redirects[@]}" \
                --connect-timeout 15 --speed-limit 1024 --speed-time 45 \
                --max-time "$WHEEL_ATTEMPT_TIMEOUT" --continue-at - \
                --output "$part" --write-out '%{http_code}' "$url")" || rc=$?
            # 设置 bytes，供后续路径解析、参数传递或状态判断使用；右侧表达式决定实际值。
            bytes=0
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ -f "$part" ]]; then bytes="$(stat -c %s "$part")"; fi
            # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
            printf '\n[WHEEL RESULT] curl=%s HTTP=%s bytes=%s\n' "$rc" "$status" "$bytes"
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if cascade_sha_ok "$part" "$expected"; then
                # 移动或替换指定文件，使已校验的结果使用正式文件名。
                mv -f -- "$part" "$target"
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                printf '[WHEEL SHA256 PASS] %s %s\n' "$filename" "$expected"
                # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
                return 0
            fi
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ "$status" == 3* ]]; then
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                printf '[WARN] Redirect refused for %s\n' "$source" >&2
                # 结束当前循环，不再尝试后续候选。
                break
            fi
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ "$status" == 404 || "$status" == 403 ]]; then break; fi
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            if [[ "$rc" == 0 || "$rc" == 33 || "$status" == 416 ]]; then
                # Full but corrupt, or incompatible Range response. Never keep
                # appending to a known-bad completed file.
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                printf '[WARN] Invalid hash or Range response; restart this source only.\n' >&2
                # 清理此处明确指定的临时文件；不对其他实验目录或虚拟环境进行递归删除。
                rm -f -- "$part"
                # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
                if [[ "$rc" == 0 && "$attempt" -ge 2 ]]; then break; fi
            # 判断此条件是否成立，按结果进入对应分支；不满足则继续备用处理。
            elif [[ "$bytes" -le "$prior_bytes" && "$attempt" -ge 2 ]]; then
                # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
                printf '[WARN] No download progress; switch mirror.\n' >&2
                # 结束当前循环，不再尝试后续候选。
                break
            fi
        done
    done
    # 将当前参数、状态或错误写入日志，便于定位执行到哪一步。
    printf '[ERROR] All sources failed for %s. Partial files retained in %s; rerun the same installer to resume.\n' "$filename" "$cache" >&2
    # 结束当前函数并返回指定状态码，调用者据此判断成功或失败。
    return 2
}
