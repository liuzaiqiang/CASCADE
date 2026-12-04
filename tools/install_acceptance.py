"""Installer acceptance: exact dependency versions, metrics, actual model GPU steps.
No dataset or pretrained weights required. Run with one visible GPU.
"""
import importlib
import importlib.metadata as metadata
import gc
import sys

import numpy as np
import torch
import torchvision
from medpy.metric.binary import dc, hd95, jc, asd
from lib.networks import TransCASCADE, PVT_CASCADE
from lib.vit_seg_configs import get_r50_b16_config
from utils.utils import DiceLoss


def check_versions():
    assert sys.version_info[:3] == (3, 8, 20), sys.version
    assert torch.__version__ == "1.11.0+cu113", torch.__version__
    assert torchvision.__version__ == "0.12.0+cu113", torchvision.__version__
    assert torch.version.cuda == "11.3", torch.version.cuda
    for name, expected in {"numpy": "1.24.4", "scipy": "1.10.1", "MedPy": "0.5.1",
                           "SimpleITK": "2.3.1", "mmcv-full": "1.6.2"}.items():
        actual = metadata.version(name)
        assert actual == expected, (name, actual, expected)
        print("VERSION PASS:", name, actual, flush=True)
    for name in ("timm", "ml_collections", "tensorboardX", "medpy", "SimpleITK", "h5py",
                 "nibabel", "cv2", "scipy", "skimage", "sklearn", "albumentations",
                 "mmcv", "mmcv.ops", "thop", "pthflops", "torchsummary", "lib.networks",
                 "lib.decoders", "utils.utils", "utils.dataset_synapse", "utils.dataset_ACDC",
                 "utils.dataloader", "train_polyp"):
        importlib.import_module(name)
        print("IMPORT PASS:", name, flush=True)
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    assert dc(mask, mask) == 1 and jc(mask, mask) == 1
    assert hd95(mask, mask) == 0 and asd(mask, mask) == 0
    assert hd95(mask, np.roll(mask, 1, axis=0)) > 0
    print("MEDPY Dice/IoU/HD95/ASD PASS", flush=True)
    x = torch.from_numpy(np.ones((2, 2), dtype=np.float32))
    assert np.array_equal(x.numpy(), np.ones((2, 2), dtype=np.float32))
    print("NUMPY-TORCH bridge PASS", flush=True)


def check_model(variant, task, classes, size, channels):
    if variant == "TransCASCADE":
        cfg = get_r50_b16_config()
        cfg.n_classes = classes
        cfg.n_skip = 3
        cfg.patches.grid = (size // 16, size // 16)
        model = TransCASCADE(cfg, img_size=size, num_classes=classes).cuda()
    else:
        model = PVT_CASCADE(n_class=classes, pretrained=False).cuda()
    model.train()
    image = torch.randn(2, channels, size, size, device="cuda")
    if classes == 1:
        from train_polyp import structure_loss
        target = torch.randint(0, 2, (2, 1, size, size), device="cuda").float()
        loss_fn = structure_loss
    else:
        target = torch.randint(0, classes, (2, size, size), device="cuda")
        dice = DiceLoss(classes)
        loss_fn = lambda logits, label: (0.3 * torch.nn.functional.cross_entropy(logits, label)
                                         + 0.7 * dice(logits, label, softmax=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    optimizer.zero_grad()
    outputs = model(image)
    assert len(outputs) == 4
    for output in outputs:
        assert tuple(output.shape) == (2, classes, size, size), tuple(output.shape)
        assert torch.isfinite(output).all()
    loss = sum(loss_fn(output, target) for output in outputs)
    assert torch.isfinite(loss)
    loss.backward()
    head = (model.segmentation_head4[0].weight if variant == "TransCASCADE"
            else model.out_head4.weight)
    assert head.grad is not None and torch.isfinite(head.grad).all()
    assert head.grad.abs().sum() > 0
    before = head.detach().clone()
    optimizer.step()
    assert not torch.equal(before, head.detach())
    torch.cuda.synchronize()
    print("MODEL TRAIN STEP PASS:", variant, task, "shape", tuple(outputs[0].shape),
          "loss", float(loss.detach()), flush=True)
    del outputs, loss, loss_fn, optimizer, image, target, before, head
    model.eval()
    with torch.no_grad():
        prediction = model(torch.randn(1, channels, size, size, device="cuda"))
        assert len(prediction) == 4 and all(torch.isfinite(p).all() for p in prediction)
    print("MODEL EVAL PASS:", variant, task, flush=True)
    del prediction, model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    check_versions()
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.device_count() >= 1
    torch.cuda.set_device(0)
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
          "cuDNN:", torch.backends.cudnn.version(), flush=True)
    torch.manual_seed(2222)
    torch.cuda.manual_seed_all(2222)
    for variant in ("TransCASCADE", "PVT-CASCADE"):
        check_model(variant, "Synapse", 9, 224, 1)
        check_model(variant, "ACDC", 4, 224, 1)
    check_model("PVT-CASCADE", "Polyp", 1, 352, 3)
    print("CASCADE INSTALL MODEL ACCEPTANCE PASS (synthetic only)", flush=True)


if __name__ == "__main__":
    main()
