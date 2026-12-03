"""Synthetic acceptance probe only; not a real-data experiment."""
import argparse
import tempfile
from pathlib import Path
import torch
from torch import nn
from lib.networks import PVT_CASCADE
from utils.utils import DiceLoss, CalParams

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["synapse", "acdc", "polyp"], required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int)
    parser.add_argument("--pretrained-weight")
    parser.add_argument("--synthetic-no-pretrain", action="store_true")
    parser.add_argument("--complexity", action="store_true")
    args = parser.parse_args()
    classes = {"synapse": 9, "acdc": 4, "polyp": 1}[args.task]
    channels = 3 if args.task == "polyp" else 1
    size = args.size or (352 if channels == 3 else 224)
    if size % 32 or args.batch < 1:
        raise ValueError("Size must be a multiple of 32 and batch positive")
    device = torch.device(args.device)
    torch.manual_seed(2222)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = PVT_CASCADE(classes, pretrained=not args.synthetic_no_pretrain,
                        pretrained_path=args.pretrained_weight).to(device)
    print("REGISTERED", sum(p.numel() for p in model.parameters()),
          "TRAINABLE", sum(p.numel() for p in model.parameters() if p.requires_grad))
    model.train()
    images = torch.randn(args.batch, channels, size, size, device=device)
    if classes == 1:
        from train_polyp import structure_loss
        labels = torch.randint(0, 2, (args.batch, 1, size, size), device=device).float()
        criterion = structure_loss
    else:
        labels = torch.randint(0, classes, (args.batch, size, size), device=device)
        dice = DiceLoss(classes)
        criterion = lambda logits, target: 0.3 * nn.functional.cross_entropy(logits, target) + 0.7 * dice(logits, target, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    traced = set()
    hooks = [module.register_forward_hook(lambda m, a, o, key=name: traced.add(key))
             for name, module in model.named_modules()
             if name in ("decoder.AG1", "decoder.AG2", "decoder.AG3", "decoder.CA1", "decoder.SA")]
    try:
        optimizer.zero_grad()
        outputs = model(images)
        assert len(outputs) == 4 and all(tuple(x.shape) == (args.batch, classes, size, size) and torch.isfinite(x).all() for x in outputs)
        assert len(traced) == 5, traced
        loss = sum(criterion(x, labels) for x in outputs)
        assert torch.isfinite(loss)
        loss.backward()
        parameter = model.out_head4.weight
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        for name, p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError(name)
        previous = parameter.detach().clone()
        optimizer.step()
        assert not torch.equal(previous, parameter.detach())
        print("PASS forward/backward/head-update/hooks", float(loss.detach()), sorted(traced))
    finally:
        for hook in hooks:
            hook.remove()
    if device.type == "cuda":
        print("PEAK_TRAIN_ALLOCATED_BYTES", torch.cuda.max_memory_allocated(device))
    del outputs, loss, optimizer
    model.eval()
    with torch.no_grad():
        before = sum(model(images[:1])).cpu()
    with tempfile.TemporaryDirectory(prefix="cascade_smoke_") as directory:
        path = Path(directory) / "state.pth"
        torch.save(model.state_dict(), path)
        clone = PVT_CASCADE(classes, pretrained=False).to(device).eval()
        clone.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        with torch.no_grad():
            after = sum(clone(images[:1])).cpu()
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)
        print("PASS strict reload and identical inference")
    if args.complexity:
        # Author's THOP helper, single image, no preprocessing or metrics.
        CalParams(model, images[:1])
        print("THOP raw author convention; unsupported operators may be omitted")
    print("SYNTHETIC ONLY; no claim about real-data loading or full training")

if __name__ == "__main__":
    main()
