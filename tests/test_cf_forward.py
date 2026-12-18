"""
Forward/backward test of the adapted CompletionFormer on thesis-sized input:
16 image channels, 100 x 100 pixels, 100 sparse pixels (1 %).
Run from the repository root:  python tests/test_cf_forward.py [cpu|cuda]
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model.completionformer import CompletionFormer  # noqa: E402

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
B, C, H, W, N_SPARSE = 2, 16, 100, 100, 100

# Defaults of src/config.py for the options the model reads, plus rgb_channels.
# (model_name is only read by src/model/__init__.py, which is not used here.)
args = argparse.Namespace(prop_time=6, prop_kernel=3, preserve_input=False,
                          affinity="TGASS", affinity_gamma=0.5, conf_prop=True,
                          legacy=False, rgb_channels=C)


def make_batch(n_sparse):
    rgb = torch.randn(B, C, H, W)
    dep = torch.zeros(B, 1, H, W)                       # 0 = no input
    for i in range(B):
        idx = torch.randperm(H * W)[:n_sparse]
        dep[i, 0].view(-1)[idx] = torch.rand(n_sparse) * 60 + 1   # height + 1 m
    return {"rgb": rgb.to(device), "dep": dep.to(device)}


def first_conv(module):
    return next(m for m in module.modules() if isinstance(m, torch.nn.Conv2d))


model = CompletionFormer(args).to(device)
n_total = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"device: {device}")
print(f"parameters: {n_total / 1e6:.2f} M total, {n_train / 1e6:.2f} M trainable")
print(f"conv1_rgb weight: {tuple(first_conv(model.backbone.conv1_rgb).weight.shape)}")
print(f"conv1_dep weight: {tuple(first_conv(model.backbone.conv1_dep).weight.shape)}")

# --- Model 3 setting: 100 sparse pixels, training mode ---
shapes = []
hook = model.backbone.former.register_forward_hook(
    lambda m, i, o: shapes.extend(tuple(t.shape) for t in o))
model.train()
sample = make_batch(N_SPARSE)
label = torch.rand(B, 1, H, W, device=device) * 60 + 1
out = model(sample)
hook.remove()
print("PVT outputs fe2..fe7:", shapes)
print("pred:", tuple(out["pred"].shape), " pred_init:", tuple(out["pred_init"].shape))
assert out["pred"].shape == (B, 1, H, W), "output size differs from input size"

loss = F.l1_loss(out["pred"], label)
loss.backward()
print(f"L1 loss (random labels): {loss.item():.3f}")
for name in ("conv1_rgb", "conv1_dep"):
    g = first_conv(getattr(model.backbone, name)).weight.grad
    print(f"grad norm {name}: {g.norm().item():.3e}")
    assert g.norm() > 0, f"no gradient in {name}"
missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
print("trainable parameters without gradient:", missing or "none")

# --- Effect of the sparse input on pixels WITHOUT input ---
model.eval()
with torch.no_grad():
    s = make_batch(N_SPARSE)
    p_with = model(s)["pred"]
    p_without = model({"rgb": s["rgb"], "dep": torch.zeros_like(s["dep"])})["pred"]
no_input = s["dep"] == 0
diff = (p_with - p_without).abs()[no_input]
print(f"|pred(with input) - pred(empty input)| at non-input pixels: "
      f"mean {diff.mean().item():.3e}, max {diff.max().item():.3e}")

# --- Model 2 setting: empty sparse input ---
model.train()
model.zero_grad()
loss = F.l1_loss(model(make_batch(0))["pred"], label)
loss.backward()
print(f"Model 2 setting (empty input): L1 {loss.item():.3f}, backward ok")

print("\nALL CHECKS PASSED")