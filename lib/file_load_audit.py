"""文件实际加载审计：成功按文件/数据源去重，失败始终记录；不改变加载逻辑。"""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

# 进程内缓存减少每个batch的文件系统检查；跨worker/epoch靠独占标记去重。
_seen = set()
_pending = []
_audit_dir = None


def _append(root, record):
    line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    fd = os.open(str(root / "file_loads.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def _root():
    value = os.environ.get("CASCADE_FILE_AUDIT_DIR")
    return Path(value) if value else _audit_dir


def configure_file_audit(directory):
    global _audit_dir
    _audit_dir = Path(directory).resolve()
    (_audit_dir / ".file_load_seen").mkdir(exist_ok=True)
    os.environ["CASCADE_FILE_AUDIT_DIR"] = str(_audit_dir)
    # 数据清单、checkpoint配置等可能在实验目录创建前已读取；补存已打印的早期事件。
    for key, record in _pending:
        _persist(_audit_dir, key, record)
    _pending.clear()


def _persist(root, key, record):
    if record["status"] == "SUCCESS":
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        marker = root / ".file_load_seen" / digest
        try:
            fd = os.open(str(marker), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        os.close(fd)
    _append(root, record)
    return True


def _event(kind, path, group, status, details):
    # group只用于合并重复的数据样本成功日志；失败永远记录真实文件路径。
    root = _root()
    source = os.path.abspath(os.fspath(group if group is not None else path))
    key = kind + "|" + source
    cache_key = (str(root), key)
    if status == "SUCCESS" and cache_key in _seen:
        return
    record = {"timestamp": datetime.now().astimezone().isoformat(), "pid": os.getpid(),
              "status": status, "kind": kind, "path": os.path.abspath(os.fspath(path)),
              "source": source, **details}
    if status == "SUCCESS":
        _seen.add(cache_key)
    try:
        if root is None:
            _pending.append((key, record))
        elif not _persist(root, key, record):
            return
    except OSError as error:
        # 审计写入故障不能遮盖原始加载异常；stderr/stdout仍有明确警告。
        print("[FILE_LOAD_AUDIT_WARNING] " + str(error), flush=True)
    print("[FILE_LOAD_{}] {}".format(status, json.dumps(record, ensure_ascii=False, default=str)),
          flush=True)


@contextmanager
def audit_load(kind, path, *, group=None, **details):
    # 只有with块完整成功退出才标记SUCCESS；例如torch.load成功但load_state_dict失败不算成功。
    try:
        yield details
    except Exception as error:
        _event(kind, path, group, "FAILED", dict(details, error_type=type(error).__name__,
                                                 error=str(error)))
        raise
    else:
        _event(kind, path, group, "SUCCESS", details)
