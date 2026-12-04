"""训练期间只读评价保护：禁止梯度，冻结BN/Dropout，核验参数及缓冲区。"""
# 从 contextlib 引入 contextmanager，供本文件的read_only_evaluation.py逻辑调用。
from contextlib import contextmanager
# 导入 torch，使后续代码可以访问对应库的接口。
import torch

# 应用装饰器 contextmanager，改变或声明该函数的调用方式。
@contextmanager
# 定义 read_only_evaluation 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def read_only_evaluation(model):
    # 参数版本计数器能检测常规原地更新（包括优化器step）；记录梯度引用及版本，
    # 并逐值检查所有缓冲区（BN running_mean/var和num_batches_tracked等）。
    # 不复制整套参数到GPU，避免大模型评估显存翻倍。不是对任意.data绕过写入的全面审计。
    # 设置modes（modes）：计算或取得 [(module, module.training) for module in model.modules()]，供当前 read_only_evaluation 中的后续语句使用。
    modes = [(module, module.training) for module in model.modules()]
    # 设置params（params）：计算或取得 [(name, p, p._version, p.grad, None if p.grad is None else p.grad._version)，供当前 read_only_evaluation 中的后续语句使用。
    params = [(name, p, p._version, p.grad, None if p.grad is None else p.grad._version)
              for name, p in model.named_parameters()]
    # 设置buffers（buffers）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
    buffers = [(name, b, b.detach().clone()) for name, b in model.named_buffers()]
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():
            yield
    # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
    finally:
        # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
        try:
            # 设置current_params（current_params）：计算或取得 dict(model.named_parameters())，供当前 read_only_evaluation 中的后续语句使用。
            current_params = dict(model.named_parameters())
            # 设置current_buffers（current_buffers）：计算或取得 dict(model.named_buffers())，供当前 read_only_evaluation 中的后续语句使用。
            current_buffers = dict(model.named_buffers())
            # 检查条件 set(current_params) != {name for name, *_ in params} or set(current_buffers) != {name for name, *_ in buffers}；仅条件成立时进入下方分支，否则继续检查后续分支。
            if set(current_params) != {name for name, *_ in params} or set(current_buffers) != {name for name, *_ in buffers}:
                # 显式抛出异常 RuntimeError("Evaluation changed registered model state")，停止当前无效流程，保留报错信息供排查。
                raise RuntimeError("Evaluation changed registered model state")
            # 遍历 params，每次将当前元素绑定给 name, p, version, grad, grad_version，然后执行循环体。
            for name, p, version, grad, grad_version in params:
                # 检查条件 current_params[name] is not p or p._version != version or p.grad is not grad or (grad is not None and grad._version != g；仅条件成立时进入下方分支，否则继续检查后续分支。
                if current_params[name] is not p or p._version != version or p.grad is not grad or (grad is not None and grad._version != grad_version):
                    # 显式抛出异常 RuntimeError("Evaluation modified parameter/gradient: " + name)，停止当前无效流程，保留报错信息供排查。
                    raise RuntimeError("Evaluation modified parameter/gradient: " + name)
            # 遍历 buffers，每次将当前元素绑定给 name, b, before，然后执行循环体。
            for name, b, before in buffers:
                # 检查条件 current_buffers[name] is not b or not torch.equal(b, before)；仅条件成立时进入下方分支，否则继续检查后续分支。
                if current_buffers[name] is not b or not torch.equal(b, before):
                    # 显式抛出异常 RuntimeError("Evaluation modified buffer: " + name)，停止当前无效流程，保留报错信息供排查。
                    raise RuntimeError("Evaluation modified buffer: " + name)
        # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
        finally:
            # 逐模块恢复原状态，而不是无条件开启所有模块训练态。
            # 遍历 modes，每次将当前元素绑定给 module, training，然后执行循环体。
            for module, training in modes:
                # 设置module.training（module.training）：计算或取得 training，供当前 read_only_evaluation 中的后续语句使用。
                module.training = training
