"""训练期间只读评价保护：禁止梯度，冻结BN/Dropout，核验参数及缓冲区。"""
from contextlib import contextmanager
import torch

@contextmanager
def read_only_evaluation(model):
    # 参数版本计数器能检测常规原地更新（包括优化器step）；记录梯度引用及版本，
    # 并逐值检查所有缓冲区（BN running_mean/var和num_batches_tracked等）。
    # 不复制整套参数到GPU，避免大模型评估显存翻倍。不是对任意.data绕过写入的全面审计。
    modes = [(module, module.training) for module in model.modules()]
    params = [(name, p, p._version, p.grad, None if p.grad is None else p.grad._version)
              for name, p in model.named_parameters()]
    buffers = [(name, b, b.detach().clone()) for name, b in model.named_buffers()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        try:
            current_params = dict(model.named_parameters())
            current_buffers = dict(model.named_buffers())
            if set(current_params) != {name for name, *_ in params} or set(current_buffers) != {name for name, *_ in buffers}:
                raise RuntimeError("Evaluation changed registered model state")
            for name, p, version, grad, grad_version in params:
                if current_params[name] is not p or p._version != version or p.grad is not grad or (grad is not None and grad._version != grad_version):
                    raise RuntimeError("Evaluation modified parameter/gradient: " + name)
            for name, b, before in buffers:
                if current_buffers[name] is not b or not torch.equal(b, before):
                    raise RuntimeError("Evaluation modified buffer: " + name)
        finally:
            # 逐模块恢复原状态，而不是无条件开启所有模块训练态。
            for module, training in modes:
                module.training = training
