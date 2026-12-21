"""Installer acceptance: exact dependency versions, metrics, actual model GPU steps.
No dataset or pretrained weights required. Run with one visible GPU.
"""
# 导入 importlib，使后续代码可以访问对应库的接口。
import importlib
# 导入 importlib.metadata as metadata，使后续代码可以访问对应库的接口。
import importlib.metadata as metadata
# 导入 gc，使后续代码可以访问对应库的接口。
import gc
# 导入 sys，使后续代码可以访问对应库的接口。
import sys

# 导入 numpy as np，使后续代码可以访问对应库的接口。
import numpy as np
# 导入 torch，使后续代码可以访问对应库的接口。
import torch
# 导入 torchvision，使后续代码可以访问对应库的接口。
import torchvision
# 从 medpy.metric.binary 引入 dc, hd95, jc, asd, assd，供本文件的install_acceptance.py逻辑调用。
from medpy.metric.binary import dc, hd95, jc, asd, assd
# 从 lib.networks 引入 TransCASCADE, PVT_CASCADE，供本文件的install_acceptance.py逻辑调用。
from lib.networks import TransCASCADE, PVT_CASCADE
# 从 lib.vit_seg_configs 引入 get_r50_b16_config，供本文件的install_acceptance.py逻辑调用。
from lib.vit_seg_configs import get_r50_b16_config
# 从 utils.utils 引入 DiceLoss，供本文件的install_acceptance.py逻辑调用。
from utils.utils import DiceLoss


# 定义 check_versions 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def check_versions():
    # 断言 sys.version_info[:3] == (3, 8, 20), sys.version；不满足时立即报错，防止错误配置或张量继续传播。
    assert sys.version_info[:3] == (3, 8, 20), sys.version
    # 断言 torch.__version__ == "1.11.0+cu113", torch.__version__；不满足时立即报错，防止错误配置或张量继续传播。
    assert torch.__version__ == "1.11.0+cu113", torch.__version__
    # 断言 torchvision.__version__ == "0.12.0+cu113", torchvision.__version__；不满足时立即报错，防止错误配置或张量继续传播。
    assert torchvision.__version__ == "0.12.0+cu113", torchvision.__version__
    # 断言 torch.version.cuda == "11.3", torch.version.cuda；不满足时立即报错，防止错误配置或张量继续传播。
    assert torch.version.cuda == "11.3", torch.version.cuda
    for name, expected in {"numpy": "1.24.4", "scipy": "1.10.1", "MedPy": "0.5.2",
                           "SimpleITK": "2.3.1", "mmcv-full": "1.6.2"}.items():
        # 设置actual（actual）：计算或取得 metadata.version(name)，供当前 check_versions 中的后续语句使用。
        actual = metadata.version(name)
        # 断言 actual == expected, (name, actual, expected)；不满足时立即报错，防止错误配置或张量继续传播。
        assert actual == expected, (name, actual, expected)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("VERSION PASS:", name, actual, flush=True)
    for name in ("timm", "ml_collections", "tensorboardX", "medpy", "SimpleITK", "h5py",
                 "nibabel", "cv2", "scipy", "skimage", "sklearn", "albumentations",
                 "mmcv", "mmcv.ops", "thop", "pthflops", "torchsummary", "lib.networks",
                 "lib.decoders", "utils.utils", "utils.dataset_synapse", "utils.dataset_ACDC",
                 "utils.dataloader", "train_polyp"):
        # 调用 importlib.import_module，执行当前 check_versions 所需的操作；参数决定处理对象和行为。
        importlib.import_module(name)
        # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
        print("IMPORT PASS:", name, flush=True)
    # 设置分割掩膜（mask）：计算或取得 np.zeros((8, 8, 8), dtype=np.uint8)，供当前 check_versions 中的后续语句使用。
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    # 断言 dc(mask, mask) == 1 and jc(mask, mask) == 1；不满足时立即报错，防止错误配置或张量继续传播。
    assert dc(mask, mask) == 1 and jc(mask, mask) == 1
    # 断言 hd95(mask, mask) == 0 and asd(mask, mask) == 0；不满足时立即报错，防止错误配置或张量继续传播。
    assert hd95(mask, mask) == 0 and asd(mask, mask) == 0
    # 断言 hd95(mask, np.roll(mask, 1, axis=0)) > 0；不满足时立即报错，防止错误配置或张量继续传播。
    assert hd95(mask, np.roll(mask, 1, axis=0)) > 0
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("MEDPY Dice/IoU/HD95/ASD PASS", flush=True)
    # 使用表面点数量不同的三维掩膜复现旧版 MedPy ASSD 异常；同时检查距离聚合方式。
    large_mask = np.zeros_like(mask)
    large_mask[1:6, 1:6, 1:6] = 1
    small_mask = mask
    # 5×5×5 与 3×3×3 立方体分别有 98 和 26 个表面点（connectivity=1）。
    expected_assd = (98 * asd(large_mask, small_mask) + 26 * asd(small_mask, large_mask)) / 124
    actual_assd = assd(large_mask, small_mask)
    assert np.isfinite(actual_assd) and actual_assd > 0
    assert np.isclose(actual_assd, expected_assd), (actual_assd, expected_assd)
    assert np.isclose(actual_assd, assd(small_mask, large_mask))
    assert assd(mask, mask) == 0
    print("MEDPY ASSD UNEQUAL SURFACES PASS:", actual_assd, flush=True)
    # 设置当前特征张量（x）：计算或取得 torch.from_numpy(np.ones((2, 2), dtype=np.float32))，供当前 check_versions 中的后续语句使用。
    x = torch.from_numpy(np.ones((2, 2), dtype=np.float32))
    # 断言 np.array_equal(x.numpy(), np.ones((2, 2), dtype=np.float32))；不满足时立即报错，防止错误配置或张量继续传播。
    assert np.array_equal(x.numpy(), np.ones((2, 2), dtype=np.float32))
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("NUMPY-TORCH bridge PASS", flush=True)
    from utils.segmentation_png import check_png_renderer
    check_png_renderer()


# 定义 check_model 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def check_model(variant, task, classes, size, channels):
    if task == "Polyp":
        import argparse

        from lib.polyp_model import add_polyp_model_args, build_polyp_model

        parser = argparse.ArgumentParser()
        add_polyp_model_args(parser)
        options = parser.parse_args(["--model_variant", variant])
        model = build_polyp_model(options, size).cuda()
    # 检查条件 variant == "TransCASCADE"；仅条件成立时进入下方分支，否则继续检查后续分支。
    elif variant == "TransCASCADE":
        # 设置cfg（cfg）：计算或取得 get_r50_b16_config()，供当前 check_model 中的后续语句使用。
        cfg = get_r50_b16_config()
        # 设置cfg.n_classes（cfg.n_classes）：计算或取得 classes，供当前 check_model 中的后续语句使用。
        cfg.n_classes = classes
        # 设置cfg.n_skip（cfg.n_skip）：计算或取得 3，供当前 check_model 中的后续语句使用。
        cfg.n_skip = 3
        # 设置cfg.patches.grid（cfg.patches.grid）：计算或取得 (size // 16, size // 16)，供当前 check_model 中的后续语句使用。
        cfg.patches.grid = (size // 16, size // 16)
        # 设置分割网络（model）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        model = TransCASCADE(cfg, img_size=size, num_classes=classes).cuda()
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置分割网络（model）：将张量或模块转换到目标设备或数据类型，保证计算双方兼容。
        model = PVT_CASCADE(n_class=classes, pretrained=False).cuda()
    # 切换到训练模式，使BatchNorm与Dropout按训练行为工作；不等同于启用梯度计算。
    model.train()
    # 设置输入图像（image）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
    image = torch.randn(2, channels, size, size, device="cuda")
    # 检查条件 classes == 1；仅条件成立时进入下方分支，否则继续检查后续分支。
    if classes == 1:
        # 从 train_polyp 引入 structure_loss，供本文件的check_model逻辑调用。
        from train_polyp import structure_loss
        # 设置target（target）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        target = torch.randint(0, 2, (2, 1, size, size), device="cuda").float()
        # 设置loss_fn（loss_fn）：计算或取得 structure_loss，供当前 check_model 中的后续语句使用。
        loss_fn = structure_loss
    # 上述条件不成立时执行此备用分支。
    else:
        # 设置target（target）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        target = torch.randint(0, classes, (2, size, size), device="cuda")
        # 设置Dice指标（dice）：计算或取得 DiceLoss(classes)，供当前 check_model 中的后续语句使用。
        dice = DiceLoss(classes)
        # 设置loss_fn（loss_fn）：计算或取得 lambda logits, label: (0.3 * torch.nn.functional.cross_entropy(logits, label)，供当前 check_model 中的后续语句使用。
        loss_fn = lambda logits, label: (0.3 * torch.nn.functional.cross_entropy(logits, label)
                                         + 0.7 * dice(logits, label, softmax=True))
    # 设置优化器（optimizer）：计算或取得 torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)，供当前 check_model 中的后续语句使用。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    # 清除上一优化步骤残留的参数梯度，防止非预期的梯度累积。
    optimizer.zero_grad()
    # 设置四头融合前后模型输出（outputs）：计算或取得 model(image)，供当前 check_model 中的后续语句使用。
    outputs = model(image)
    # 断言 len(outputs) == 4；不满足时立即报错，防止错误配置或张量继续传播。
    assert len(outputs) == 4
    # 遍历 outputs，每次将当前元素绑定给 output，然后执行循环体。
    for output in outputs:
        # 断言 tuple(output.shape) == (2, classes, size, size), tuple(output.shape)；不满足时立即报错，防止错误配置或张量继续传播。
        assert tuple(output.shape) == (2, classes, size, size), tuple(output.shape)
        # 断言 torch.isfinite(output).all()；不满足时立即报错，防止错误配置或张量继续传播。
        assert torch.isfinite(output).all()
    # 设置参与反向传播的损失（loss）：计算或取得 sum(loss_fn(output, target) for output in outputs)，供当前 check_model 中的后续语句使用。
    loss = sum(loss_fn(output, target) for output in outputs)
    # 断言 torch.isfinite(loss)；不满足时立即报错，防止错误配置或张量继续传播。
    assert torch.isfinite(loss)
    # 根据当前损失反向传播，计算可训练参数的梯度；此行本身不更新参数。
    loss.backward()
    # 设置head（head）：计算或取得 (model.segmentation_head4[0].weight if variant == "TransCASCADE"，供当前 check_model 中的后续语句使用。
    head = (model.segmentation_head4[0].weight if variant == "TransCASCADE"
            else model.out_head4.weight)
    # 断言 head.grad is not None and torch.isfinite(head.grad).all()；不满足时立即报错，防止错误配置或张量继续传播。
    assert head.grad is not None and torch.isfinite(head.grad).all()
    # 断言 head.grad.abs().sum() > 0；不满足时立即报错，防止错误配置或张量继续传播。
    assert head.grad.abs().sum() > 0
    # 设置before（before）：将张量转换为适合CPU指标、日志或数组处理的表示；detach用于脱离梯度图。
    before = head.detach().clone()
    # 利用当前反向传播所得梯度执行一次优化器更新，修改模型参数。
    optimizer.step()
    # 断言 not torch.equal(before, head.detach())；不满足时立即报错，防止错误配置或张量继续传播。
    assert not torch.equal(before, head.detach())
    # 等待CUDA设备上的异步计算完成，确保后续检查或计时反映已执行的结果。
    torch.cuda.synchronize()
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("MODEL TRAIN STEP PASS:", variant, task, "shape", tuple(outputs[0].shape),
          "loss", float(loss.detach()), flush=True)
    del outputs, loss, loss_fn, optimizer, image, target, before, head
    # 切换到评估模式，固定BatchNorm运行统计并关闭Dropout的随机行为；梯度是否启用另行控制。
    model.eval()
    # 进入上下文 torch.no_grad()；退出时由上下文管理器负责释放资源或恢复状态。
    with torch.no_grad():
        # 设置prediction（prediction）：生成或选择随机值；可重复性取决于相关随机数生成器的种子与执行顺序。
        prediction = model(torch.randn(1, channels, size, size, device="cuda"))
        # 断言 len(prediction) == 4 and all(torch.isfinite(p).all() for p in prediction)；不满足时立即报错，防止错误配置或张量继续传播。
        assert len(prediction) == 4 and all(torch.isfinite(p).all() for p in prediction)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("MODEL EVAL PASS:", variant, task, flush=True)
    del prediction, model
    # 调用 gc.collect，执行当前 check_model 所需的操作；参数决定处理对象和行为。
    gc.collect()
    # 调用 torch.cuda.empty_cache，执行当前 check_model 所需的操作；参数决定处理对象和行为。
    torch.cuda.empty_cache()


# 定义 main 函数；形参决定调用者传入的数据、配置及可选行为，函数体负责完成该步骤。
def main():
    # 调用 check_versions，执行当前 main 所需的操作；参数决定处理对象和行为。
    check_versions()
    # 断言 torch.cuda.is_available(), "CUDA unavailable"；不满足时立即报错，防止错误配置或张量继续传播。
    assert torch.cuda.is_available(), "CUDA unavailable"
    # 断言 torch.cuda.device_count() >= 1；不满足时立即报错，防止错误配置或张量继续传播。
    assert torch.cuda.device_count() >= 1
    # 调用 torch.cuda.set_device，执行当前 main 所需的操作；参数决定处理对象和行为。
    torch.cuda.set_device(0)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
          "cuDNN:", torch.backends.cudnn.version(), flush=True)
    # 设置对应随机数生成器的种子，控制实验初始化或数据增强的随机序列。
    torch.manual_seed(2222)
    # 调用 torch.cuda.manual_seed_all，执行当前 main 所需的操作；参数决定处理对象和行为。
    torch.cuda.manual_seed_all(2222)
    # 遍历 ("TransCASCADE", "PVT-CASCADE")，每次将当前元素绑定给 variant，然后执行循环体。
    for variant in ("TransCASCADE", "PVT-CASCADE"):
        # 调用 check_model，执行当前 main 所需的操作；参数决定处理对象和行为。
        check_model(variant, "Synapse", 9, 224, 1)
        # 调用 check_model，执行当前 main 所需的操作；参数决定处理对象和行为。
        check_model(variant, "ACDC", 4, 224, 1)
        check_model(variant, "Polyp", 1, 352, 3)
    # 输出当前步骤的配置、指标或诊断信息，便于通过训练/测试日志追踪执行状态。
    print("CASCADE INSTALL MODEL ACCEPTANCE PASS (synthetic only)", flush=True)


# 检查条件 __name__ == "__main__"；仅条件成立时进入下方分支，否则继续检查后续分支。
if __name__ == "__main__":
    # 调用 main，执行当前 main 所需的操作；参数决定处理对象和行为。
    main()
