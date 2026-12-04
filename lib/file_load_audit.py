"""文件实际加载审计：成功按文件/数据源去重，失败始终记录；不改变加载逻辑。"""
# 从 contextlib 引入 contextmanager，供本文件的file_load_audit.py逻辑调用。
from contextlib import contextmanager
# 从 datetime 引入 datetime，供本文件的file_load_audit.py逻辑调用。
from datetime import datetime
# 导入 hashlib，使后续代码可以访问对应库的接口。
import hashlib
# 导入 json，使后续代码可以访问对应库的接口。
import json
# 导入 os，使后续代码可以访问对应库的接口。
import os
# 从 pathlib 引入 Path，供本文件的file_load_audit.py逻辑调用。
from pathlib import Path

# 进程内缓存减少每个batch的文件系统检查；跨worker/epoch靠独占标记去重。
# 设置_seen（_seen）：计算或取得 set()，供当前 file_load_audit.py 中的后续语句使用。
_seen = set()
# 设置_pending（_pending）：计算或取得 []，供当前 file_load_audit.py 中的后续语句使用。
_pending = []
# 设置_audit_dir（_audit_dir）：计算或取得 None，供当前 file_load_audit.py 中的后续语句使用。
_audit_dir = None


# 定义 _append 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _append(root, record):
    # 设置line（line）：计算或取得 (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")，供当前 _append 中的后续语句使用。
    line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    # 设置fd（fd）：计算或取得 os.open(str(root / "file_loads.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)，供当前 _append 中的后续语句使用。
    fd = os.open(str(root / "file_loads.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 调用 os.write，执行当前 _append 所需的操作；参数决定处理对象和行为。
        os.write(fd, line)
    # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
    finally:
        # 调用 os.close，执行当前 _append 所需的操作；参数决定处理对象和行为。
        os.close(fd)


# 定义 _root 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _root():
    # 设置value（value）：计算或取得 os.environ.get("CASCADE_FILE_AUDIT_DIR")，供当前 _root 中的后续语句使用。
    value = os.environ.get("CASCADE_FILE_AUDIT_DIR")
    # 结束当前函数并将 Path(value) if value else _audit_dir 返回调用者，作为后续计算或判断的输入。
    return Path(value) if value else _audit_dir


# 定义 configure_file_audit 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def configure_file_audit(directory):
    # 声明 _audit_dir 使用模块级状态，使函数内赋值能够更新同一变量。
    global _audit_dir
    # 设置_audit_dir（_audit_dir）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    _audit_dir = Path(directory).resolve()
    (_audit_dir / ".file_load_seen").mkdir(exist_ok=True)
    # 设置os.environ["CASCADE_FILE_AUDIT_DIR"]（os.environ["CASCADE_FILE_AUDIT_DIR"]）：计算或取得 str(_audit_dir)，供当前 configure_file_audit 中的后续语句使用。
    os.environ["CASCADE_FILE_AUDIT_DIR"] = str(_audit_dir)
    # 数据清单、checkpoint配置等可能在实验目录创建前已读取；补存已打印的早期事件。
    # 遍历 _pending，每次将当前元素绑定给 key, record，然后执行循环体。
    for key, record in _pending:
        # 调用 _persist，执行当前 configure_file_audit 所需的操作；参数决定处理对象和行为。
        _persist(_audit_dir, key, record)
    # 调用 _pending.clear，执行当前 configure_file_audit 所需的操作；参数决定处理对象和行为。
    _pending.clear()


# 定义 _persist 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _persist(root, key, record):
    # 检查条件 record["status"] == "SUCCESS"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if record["status"] == "SUCCESS":
        # 设置digest（digest）：计算或取得 hashlib.sha256(key.encode("utf-8")).hexdigest()，供当前 _persist 中的后续语句使用。
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        # 设置marker（marker）：计算或取得 root / ".file_load_seen" / digest，供当前 _persist 中的后续语句使用。
        marker = root / ".file_load_seen" / digest
        # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
        try:
            # 设置fd（fd）：计算或取得 os.open(str(marker), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)，供当前 _persist 中的后续语句使用。
            fd = os.open(str(marker), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
        except FileExistsError:
            # 结束当前函数并将 False 返回调用者，作为后续计算或判断的输入。
            return False
        # 调用 os.close，执行当前 _persist 所需的操作；参数决定处理对象和行为。
        os.close(fd)
    # 调用 _append，执行当前 _persist 所需的操作；参数决定处理对象和行为。
    _append(root, record)
    # 结束当前函数并将 True 返回调用者，作为后续计算或判断的输入。
    return True


# 定义 _event 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def _event(kind, path, group, status, details):
    # group只用于合并重复的数据样本成功日志；失败永远记录真实文件路径。
    # 设置数据或实验根目录（root）：计算或取得 _root()，供当前 _event 中的后续语句使用。
    root = _root()
    # 设置source（source）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
    source = os.path.abspath(os.fspath(group if group is not None else path))
    # 设置key（key）：计算或取得 kind + "|" + source，供当前 _event 中的后续语句使用。
    key = kind + "|" + source
    # 设置cache_key（cache_key）：计算或取得 (str(root), key)，供当前 _event 中的后续语句使用。
    cache_key = (str(root), key)
    # 检查条件 status == "SUCCESS" and cache_key in _seen；仅条件成立时进入下方分支，否则继续检查后续分支。
    if status == "SUCCESS" and cache_key in _seen:
        # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
        return
    # 设置record（record）：初始化容器，随后按需要填充数据或记录。
    record = {"timestamp": datetime.now().astimezone().isoformat(), "pid": os.getpid(),
              "status": status, "kind": kind, "path": os.path.abspath(os.fspath(path)),
              "source": source, **details}
    # 检查条件 status == "SUCCESS"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if status == "SUCCESS":
        # 调用 _seen.add，执行当前 _event 所需的操作；参数决定处理对象和行为。
        _seen.add(cache_key)
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 检查条件 root is None；仅条件成立时进入下方分支，否则继续检查后续分支。
        if root is None:
            # 将本次结果追加到 _pending，保留现有列表记录供后续汇总。
            _pending.append((key, record))
        # 检查条件 not _persist(root, key, record)；仅条件成立时进入下方分支，否则继续检查后续分支。
        elif not _persist(root, key, record):
            # 结束当前函数并将 None 返回调用者，作为后续计算或判断的输入。
            return
    # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
    except OSError as error:
        # 审计写入故障不能遮盖原始加载异常；stderr/stdout仍有明确警告。
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("[FILE_LOAD_AUDIT_WARNING] " + str(error), flush=True)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("[FILE_LOAD_{}] {}".format(status, json.dumps(record, ensure_ascii=False, default=str)),
          # 设置flush（flush）：计算或取得 True)，供当前 _event 中的后续语句使用。
          flush=True)


# 应用装饰器 contextmanager，改变或声明该函数的调用方式。
@contextmanager
# 定义 audit_load 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def audit_load(kind, path, *, group=None, **details):
    # 只有with块完整成功退出才标记SUCCESS；例如torch.load成功但load_state_dict失败不算成功。
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        yield details
    # 捕获此处声明的异常类型并执行对应处理；未匹配的异常继续向上传播。
    except Exception as error:
        # 调用 _event，执行当前 audit_load 所需的操作；参数决定处理对象和行为。
        _event(kind, path, group, "FAILED", dict(details, error_type=type(error).__name__,
                                                 # 设置error（error）：计算或取得 str(error)))，供当前 audit_load 中的后续语句使用。
                                                 error=str(error)))
        raise
    # 上述条件不成立时执行此备用分支。
    else:
        # 调用 _event，执行当前 audit_load 所需的操作；参数决定处理对象和行为。
        _event(kind, path, group, "SUCCESS", details)
