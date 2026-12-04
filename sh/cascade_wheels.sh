#!/usr/bin/env bash
# Exact cp38 Linux CUDA 11.3 wheels. Source-specific partial files survive reruns.
# Called after activation by install_cascade.sh; never install an unverified torch wheel.
cascade_sha_ok() {
    [[ -f "$1" ]] && printf '%s  %s\n' "$2" "$1" | sha256sum -c - >/dev/null 2>&1
}
cascade_fetch_wheel() {
    local filename="$1" expected="$2" cache="$3"
    shift 3
    local target="$cache/$filename" source part key url rc status attempt bytes prior_bytes
    mkdir -p "$cache"
    if cascade_sha_ok "$target" "$expected"; then
        printf '[WHEEL CACHE HIT] %s\n' "$filename"
        return 0
    fi
    if [[ -n "$WHEELHOUSE" ]] && cascade_sha_ok "$WHEELHOUSE/$filename" "$expected"; then
        cp -- "$WHEELHOUSE/$filename" "$target.tmp"
        mv -f -- "$target.tmp" "$target"
        printf '[WHEEL LOCAL VERIFIED] %s\n' "$filename"
        return 0
    fi
    for source in "$@"; do
        [[ -n "$source" ]] || continue
        source="${source%/}"
        key="$(printf '%s' "$source" | sha256sum)"
        key="${key%% *}"
        part="$cache/$filename.$key.part"
        url="$source/${filename//+/%2B}"
        for ((attempt=1; attempt<=WHEEL_ATTEMPTS; attempt++)); do
            if cascade_sha_ok "$part" "$expected"; then
                mv -f -- "$part" "$target"
                return 0
            fi
            prior_bytes=0
            if [[ -f "$part" ]]; then prior_bytes="$(stat -c %s "$part")"; fi
            printf '[WHEEL DOWNLOAD] %s source=%s attempt=%s resume_bytes=%s\n' "$filename" "$source" "$attempt" "$prior_bytes"
            # Domestic direct URLs must not silently redirect to overseas CDN.
            # The official CDN is followed only when explicitly enabled.
            local -a redirects=()
            if [[ "$source" == https://download.pytorch.org/* && "$ALLOW_OFFICIAL_TORCH" == 1 ]]; then
                redirects=(--location --max-redirs 3 --proto-redir '=https')
            fi
            rc=0
            # curl writes progress to stderr and HTTP status to stdout. No retry
            # from scratch: the next invocation resumes this source's .part.
            status="$(curl --fail --show-error --progress-bar --proto '=https' "${redirects[@]}" \
                --connect-timeout 15 --speed-limit 1024 --speed-time 45 \
                --max-time "$WHEEL_ATTEMPT_TIMEOUT" --continue-at - \
                --output "$part" --write-out '%{http_code}' "$url")" || rc=$?
            bytes=0
            if [[ -f "$part" ]]; then bytes="$(stat -c %s "$part")"; fi
            printf '\n[WHEEL RESULT] curl=%s HTTP=%s bytes=%s\n' "$rc" "$status" "$bytes"
            if cascade_sha_ok "$part" "$expected"; then
                mv -f -- "$part" "$target"
                printf '[WHEEL SHA256 PASS] %s %s\n' "$filename" "$expected"
                return 0
            fi
            if [[ "$status" == 3* ]]; then
                printf '[WARN] Redirect refused for %s\n' "$source" >&2
                break
            fi
            if [[ "$status" == 404 || "$status" == 403 ]]; then break; fi
            if [[ "$rc" == 0 || "$rc" == 33 || "$status" == 416 ]]; then
                # Full but corrupt, or incompatible Range response. Never keep
                # appending to a known-bad completed file.
                printf '[WARN] Invalid hash or Range response; restart this source only.\n' >&2
                rm -f -- "$part"
                if [[ "$rc" == 0 && "$attempt" -ge 2 ]]; then break; fi
            elif [[ "$bytes" -le "$prior_bytes" && "$attempt" -ge 2 ]]; then
                printf '[WARN] No download progress; switch mirror.\n' >&2
                break
            fi
        done
    done
    printf '[ERROR] All sources failed for %s. Partial files retained in %s; rerun the same installer to resume.\n' "$filename" "$cache" >&2
    return 2
}
