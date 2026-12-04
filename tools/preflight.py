"""Synthetic acceptance probe only; not a real-data experiment."""
# 导入 argparse，使后续代码可以访问对应库的接口。
import argparse
# 导入 tempfile，使后续代码可以访问对应库的接口。
import tempfile
# 从 pathlib 引入 Path，供本文件的preflight.py逻辑调用。
from pathlib import Path
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 从 torch 引入 nn，供本文件的preflight.py逻辑调用。
from torch import nn
# 从 lib.networks 引入 PVT_CASCADE，供本文件的preflight.py逻辑调用。
from lib.networks import PVT_CASCADE
# 从 utils.utils 引入 DiceLoss, CalParams，供本文件的preflight.py逻辑调用。
from utils.utils import DiceLoss, CalParams

# 定义 main 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def main():
    # 设置命令行参数解析器（parser）：计算或取得 argparse.ArgumentParser()，供当前 main 中的后续语句使用。
    parser = argparse.ArgumentParser()
    # 注册命令行选项 --task；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--task", choices=["synapse", "acdc", "polyp"], required=True)
    # 注册命令行选项 --batch；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--batch", type=int, required=True)
    # 注册命令行选项 --device；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--device", default="cuda")
    # 注册命令行选项 --size；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--size", type=int)
    # 注册命令行选项 --pretrained-weight；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--pretrained-weight")
    # 注册命令行选项 --synthetic-no-pretrain；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--synthetic-no-pretrain", action="store_true")
    # 注册命令行选项 --complexity；类型、默认值及约束由本次调用定义，供训练或测试入口解析。
    parser.add_argument("--complexity", action="store_true")
    # 设置解析后的运行参数（args）：解析实际命令行参数；运行时显式参数覆盖默认配置。
    args = parser.parse_args()
    # 设置classes（classes）：初始化容器，随后按需要填充数据或记录。
    classes = {"synapse": 9, "acdc": 4, "polyp": 1}[args.task]
    # 设置channels（channels）：计算或取得 3 if args.task == "polyp" else 1，供当前 main 中的后续语句使用。
    channels = 3 if args.task == "polyp" else 1
    # 设置size（size）：计算或取得 args.size or (352 if channels == 3 else 224)，供当前 main 中的后续语句使用。
    size = args.size or (352 if channels == 3 else 224)
    # 检查条件 size % 32 or args.batch < 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if size % 32 or args.batch < 1:
        # 显式抛出异常 ValueError("Size must be a multiple of 32 and batch positive")，停止当前无效流程，保留报错信息供排查。
        raise ValueError("Size must be a multiple of 32 and batch positive")
    # 设置当前计算设备（device）：计算或取得 torch.device(args.device)，供当前 main 中的后续语句使用。
    device = torch.device(args.device)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    torch.manual_seed(2222)
    # 检查条件 device.type == "cuda"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if device.type == "cuda":
        # 调用 torch.cuda.reset_peak_memory_stats，执行当前 main 所需的操作；参数决定处理对象和行为。
        torch.cuda.reset_peak_memory_stats(device)
    # 设置分割网络（model）：计算或取得 PVT_CASCADE(classes, pretrained=not args.synthetic_no_pretrain,，供当前 main 中的后续语句使用。
    model = PVT_CASCADE(classes, pretrained=not args.synthetic_no_pretrain,
                        # 设置pretrained_path（pretrained_path）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
                        pretrained_path=args.pretrained_weight).to(device)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("REGISTERED", sum(p.numel() for p in model.parameters()),
          "TRAINABLE", sum(p.numel() for p in model.parameters() if p.requires_grad))
    # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
    model.train()
    # 设置输入图像批次（images）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
    images = torch.randn(args.batch, channels, size, size, device=device)
    # 检查条件 classes == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if classes == 1:
        # 从 train_polyp 引入 structure_loss，供本文件的main逻辑调用。
        from train_polyp import structure_loss
        # 设置真实标签批次（labels）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        labels = torch.randint(0, 2, (args.batch, 1, size, size), device=device).float()
        # 设置criterion（criterion）：计算或取得 structure_loss，供当前 main 中的后续语句使用。
        criterion = structure_loss
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置真实标签批次（labels）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        labels = torch.randint(0, classes, (args.batch, size, size), device=device)
        # 设置Dice指标（dice）：计算或取得 DiceLoss(classes)，供当前 main 中的后续语句使用。
        dice = DiceLoss(classes)
        # 设置criterion（criterion）：将logits转换为相应的概率或归一化权重，归一化维度由调用参数决定。
        criterion = lambda logits, target: 0.3 * nn.functional.cross_entropy(logits, target) + 0.7 * dice(logits, target, softmax=True)
    # 设置优化器（optimizer）：计算或取得 torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)，供当前 main 中的后续语句使用。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    # 设置traced（traced）：计算或取得 set()，供当前 main 中的后续语句使用。
    traced = set()
    # 设置hooks（hooks）：计算或取得 [module.register_forward_hook(lambda m, a, o, key=name: traced.add(key))，供当前 main 中的后续语句使用。
    hooks = [module.register_forward_hook(lambda m, a, o, key=name: traced.add(key))
             for name, module in model.named_modules()
             if name in ("decoder.AG1", "decoder.AG2", "decoder.AG3", "decoder.CA1", "decoder.SA")]
    # 进入可能失败的操作区域，由后续异常处理或清理分支处理失败。
    try:
        # 清除上一优化步骤残留的参数梯度，防止非预期的梯度累积。
        optimizer.zero_grad()
        # 设置四头融合前后模型输出（outputs）：计算或取得 model(images)，供当前 main 中的后续语句使用。
        outputs = model(images)
        # 断言 len(outputs) == 4 and all(tuple(x.shape) == (args.batch, classes, size, size) and torch.isfinite(x).all() for x in outpu；不满足时立即报错，防止错误配置或张量继续传播。
        assert len(outputs) == 4 and all(tuple(x.shape) == (args.batch, classes, size, size) and torch.isfinite(x).all() for x in outputs)
        # 断言 len(traced) == 5, traced；不满足时立即报错，防止错误配置或张量继续传播。
        assert len(traced) == 5, traced
        # 设置参与反向传播的损失（loss）：计算或取得 sum(criterion(x, labels) for x in outputs)，供当前 main 中的后续语句使用。
        loss = sum(criterion(x, labels) for x in outputs)
        # 断言 torch.isfinite(loss)；不满足时立即报错，防止错误配置或张量继续传播。
        assert torch.isfinite(loss)
        # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
        loss.backward()
        # 设置parameter（parameter）：计算或取得 model.out_head4.weight，供当前 main 中的后续语句使用。
        parameter = model.out_head4.weight
        # 断言 parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0；不满足时立即报错，防止错误配置或张量继续传播。
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        # 遍历 model.named_parameters()，每次将当前元素绑定给 name, p，然后执行循环体。
        for name, p in model.named_parameters():
            # 检查条件 p.grad is not None and not torch.isfinite(p.grad).all()；仅条件成立时进入下方分支，否则继续检查后续分支。
            if p.grad is not None and not torch.isfinite(p.grad).all():
                # 显式抛出异常 FloatingPointError(name)，停止当前无效流程，保留报错信息供排查。
                raise FloatingPointError(name)
        # 设置previous（previous）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
        previous = parameter.detach().clone()
        # 利用当前反向传播所得梯度执行一次优化器更新，修改模型参数。
        optimizer.step()
        # 断言 not torch.equal(previous, parameter.detach())；不满足时立即报错，防止错误配置或张量继续传播。
        assert not torch.equal(previous, parameter.detach())
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("PASS forward/backward/head-update/hooks", float(loss.detach()), sorted(traced))
    # 不论前面的操作成功还是抛出异常，均执行此处的清理步骤。
    finally:
        # 遍历 hooks，每次将当前元素绑定给 hook，然后执行循环体。
        for hook in hooks:
            # 调用 hook.remove，执行当前 main 所需的操作；参数决定处理对象和行为。
            hook.remove()
    # 检查条件 device.type == "cuda"；仅条件成立时进入下方分支，否则继续检查后续分支。
    if device.type == "cuda":
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("PEAK_TRAIN_ALLOCATED_BYTES", torch.cuda.max_memory_allocated(device))
    del outputs, loss, optimizer
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
    with torch.no_grad():
        # 设置before（before）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
        before = sum(model(images[:1])).cpu()
    # 进入上下文 tempfile.TemporaryDirectory(prefix="cascade_smoke_") as directory；退出时由上下文管理器负责释放资源或恢复状态。
    with tempfile.TemporaryDirectory(prefix="cascade_smoke_") as directory:
        # 设置文件路径（path）：根据路径组成规则定位文件或目录；避免将公共输入与本次实验输出混淆。
        path = Path(directory) / "state.pth"
        # 将当前模型参数写入指定权重文件；保存位置及覆盖策略由此处参数决定，便于后续严格加载。
        torch.save(model.state_dict(), path)
        # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
        clone = PVT_CASCADE(classes, pretrained=False).to(device).eval()
        # 将checkpoint中的参数映射到模型对应层；strict参数决定是否拒绝缺失或多余参数键。
        clone.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
        with torch.no_grad():
            # 设置after（after）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
            after = sum(clone(images[:1])).cpu()
        # 调用 torch.testing.assert_close，执行当前 main 所需的操作；参数决定处理对象和行为。
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("PASS strict reload and identical inference")
    # 检查条件 args.complexity；仅条件成立时进入下方分支，否则继续检查后续分支。
    if args.complexity:
        # Author's THOP helper, single image, no preprocessing or metrics.
        # 调用 CalParams，执行当前 main 所需的操作；参数决定处理对象和行为。
        CalParams(model, images[:1])
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("THOP raw author convention; unsupported operators may be omitted")
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("SYNTHETIC ONLY; no claim about real-data loading or full training")

# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 main，执行当前 main 所需的操作；参数决定处理对象和行为。
    main()
