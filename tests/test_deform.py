"""
Checks the torchvision replacement for the DCNv2 extension
(src/model/modulated_deform_conv_func.py) against the behaviour NLSPN relies on.
Run from the repository root:  python tests/test_deform.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model.modulated_deform_conv_func import ModulatedDeformConvFunction as MDCF  # noqa: E402

torch.manual_seed(0)
failures = 0


def check(name, ok):
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    failures += 0 if ok else 1


# Call pattern of NLSPN._propagate_once: 1 channel, 3x3 kernel, padding 1,
# offset with 2*9 channels, mask (= affinity) with 9 channels.
x = torch.randn(2, 1, 10, 10)
w = torch.randn(1, 1, 3, 3)
b = torch.randn(1)

# 1) Zero offsets and mask 1 give an ordinary convolution.
off = torch.zeros(2, 18, 10, 10)
mask = torch.ones(2, 9, 10, 10)
out = MDCF.apply(x, off, mask, w, b, 1, 1, 1, 1, 1, 64)
check("zero offset, mask 1 == conv2d",
      torch.allclose(out, F.conv2d(x, w, b, padding=1), atol=1e-5))

# 2) Mask layout: kernel positions in row-major order. Keeping only position 1
#    (top middle) makes every output pixel copy the pixel above it.
w1 = torch.ones(1, 1, 3, 3)
mask = torch.zeros(2, 9, 10, 10)
mask[:, 1] = 1
out = MDCF.apply(x, off, mask, w1, None, 1, 1, 1, 1, 1, 64)
check("mask channel 1 = top-middle neighbour",
      torch.allclose(out[..., 1:, :], x[..., :-1, :], atol=1e-6))

# 3) Offset layout, call pattern of the confidence branch (1x1 kernel,
#    padding 0, 2 offset channels). Channel 0 = vertical, channel 1 =
#    horizontal, as assumed by the --legacy branch in nlspn_module.py.
w11 = torch.ones(1, 1, 1, 1)
m11 = torch.ones(2, 1, 10, 10)
off = torch.zeros(2, 2, 10, 10)
off[:, 0] = 1
out = MDCF.apply(x, off, m11, w11, None, 1, 0, 1, 1, 1, 64)
check("offset channel 0 = +1 row",
      torch.allclose(out[..., :-1, :], x[..., 1:, :], atol=1e-6))
off = torch.zeros(2, 2, 10, 10)
off[:, 1] = 1
out = MDCF.apply(x, off, m11, w11, None, 1, 0, 1, 1, 1, 64)
check("offset channel 1 = +1 column",
      torch.allclose(out[..., :, :-1], x[..., :, 1:], atol=1e-6))

# 4) Gradients w.r.t. input, offset and mask are correct
#    (NLSPN learns offsets and affinities through this operation).
xd = torch.randn(1, 1, 5, 5, dtype=torch.double, requires_grad=True)
offd = (torch.rand(1, 18, 5, 5, dtype=torch.double) * 0.8 + 0.1).requires_grad_()
maskd = torch.rand(1, 9, 5, 5, dtype=torch.double, requires_grad=True)
wd = torch.randn(1, 1, 3, 3, dtype=torch.double)
bd = torch.zeros(1, dtype=torch.double)
fn = lambda a, o, m: MDCF.apply(a, o, m, wd, bd, 1, 1, 1, 1, 1, 64)
check("gradcheck (input, offset, mask)",
      torch.autograd.gradcheck(fn, (xd, offd, maskd), eps=1e-6, atol=1e-4,
                               raise_exception=False))

# 5) The CUDA kernel (used in training) matches the CPU kernel.
if torch.cuda.is_available():
    off = torch.randn(2, 18, 10, 10)
    mask = torch.rand(2, 9, 10, 10)
    cpu = MDCF.apply(x, off, mask, w, b, 1, 1, 1, 1, 1, 64)
    gpu = MDCF.apply(x.cuda(), off.cuda(), mask.cuda(), w.cuda(), b.cuda(),
                     1, 1, 1, 1, 1, 64).cpu()
    check("CUDA == CPU (random offsets)", torch.allclose(cpu, gpu, atol=1e-4))
else:
    print("SKIP  CUDA == CPU (no GPU)")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
