"""
Compares the torchvision-based ModulatedDeformConvFunction with a direct,
loop-based implementation of the DCNv2 formula
    y(p) = sum_k w_k * m_k(p) * x(p + p_k + dp_k(p)) + b
(Zhu et al., 2019), with bilinear sampling and zeros outside the image.
Conventions tested: kernel position k = i * kw + j (row-major), offset
channel 2k = vertical (dy), 2k+1 = horizontal (dx), mask channel k.
Run from the repository root:  python tests/test_deform_reference.py
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model.modulated_deform_conv_func import ModulatedDeformConvFunction as MDCF  # noqa: E402


def bilinear(img, py, px):
    """Value of a 2D tensor at a fractional position; 0 outside the image."""
    H, W = img.shape
    if py <= -1 or py >= H or px <= -1 or px >= W:
        return 0.0
    y0, x0 = math.floor(py), math.floor(px)
    ly, lx = py - y0, px - x0

    def at(y, x):
        return img[y, x].item() if 0 <= y < H and 0 <= x < W else 0.0

    return ((1 - ly) * (1 - lx) * at(y0, x0) + (1 - ly) * lx * at(y0, x0 + 1)
            + ly * (1 - lx) * at(y0 + 1, x0) + ly * lx * at(y0 + 1, x0 + 1))


def reference(x, offset, mask, weight, bias, padding):
    """Direct DCNv2 formula. stride 1, dilation 1, groups 1, deformable_groups 1."""
    B, Cin, H, W = x.shape
    Cout, _, kh, kw = weight.shape
    Ho, Wo = H + 2 * padding - kh + 1, W + 2 * padding - kw + 1
    out = torch.zeros(B, Cout, Ho, Wo, dtype=x.dtype)
    for b in range(B):
        for o in range(Cout):
            for y in range(Ho):
                for xx in range(Wo):
                    s = bias[o].item() if bias is not None else 0.0
                    for i in range(kh):
                        for j in range(kw):
                            k = i * kw + j
                            py = y - padding + i + offset[b, 2 * k, y, xx].item()
                            px = xx - padding + j + offset[b, 2 * k + 1, y, xx].item()
                            m = mask[b, k, y, xx].item()
                            for c in range(Cin):
                                s += weight[o, c, i, j].item() * m * bilinear(x[b, c], py, px)
                    out[b, o, y, xx] = s
    return out


torch.manual_seed(0)
failures = 0
cases = [
    # name, B, Cin, Cout, H, W, kernel, padding
    ("propagation pattern (1 ch, 3x3, pad 1)", 2, 1, 1, 7, 6, 3, 1),
    ("confidence pattern (1 ch, 1x1, pad 0)", 2, 1, 1, 7, 6, 1, 0),
    ("general (3 -> 2 ch, 3x3, pad 1)", 1, 3, 2, 6, 5, 3, 1),
]
for name, B, Cin, Cout, H, W, k, pad in cases:
    x = torch.randn(B, Cin, H, W, dtype=torch.double)
    # offsets up to +-2.5 px, so some samples fall outside the image
    off = (torch.rand(B, 2 * k * k, H, W, dtype=torch.double) - 0.5) * 5
    mask = torch.rand(B, k * k, H, W, dtype=torch.double) * 2 - 0.5   # also negative, like affinities
    w = torch.randn(Cout, Cin, k, k, dtype=torch.double)
    b = torch.randn(Cout, dtype=torch.double)
    ref = reference(x, off, mask, w, b, pad)
    got = MDCF.apply(x, off, mask, w, b, 1, pad, 1, 1, 1, 64)
    err = (ref - got).abs().max().item()
    ok = err < 1e-9
    failures += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max abs difference {err:.2e}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)