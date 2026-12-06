#!/usr/bin/env bash
# Keep the parent alive for standalone testing; report the actual Python PID and exit status.
set -u
log="$1"; pidfile="$2"; exitfile="$3"; shift 3
"$@" &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
printf '[INFO] PID=%s\n[INFO] PID_FILE=%s\n' "$pid" "$pidfile"
# On supervisor cancellation, forward TERM to the real test process.
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
while true; do
  wait "$pid"; rc=$?
  if kill -0 "$pid" 2>/dev/null; then continue; fi
  break
done
printf '%s\n' "$rc" > "$exitfile"
printf '[INFO] TASK_EXIT_CODE=%s\n' "$rc"
case "$rc" in
  137) echo '[ERROR] SIGKILL: check kernel OOM logs, cgroup limits and external termination; not proof of OOM.' ;;
  139) echo '[ERROR] SIGSEGV: check CUDA/native library logs and kernel diagnostics.' ;;
  143) echo '[ERROR] SIGTERM: test process was terminated.' ;;
esac
exit "$rc"
