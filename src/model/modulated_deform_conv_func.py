"""
Modulated deformable convolution (DCNv2) used by NLSPN.

Thesis adaptation: the original file wrapped the compiled extension in
src/model/deformconv (DCN.modulated_deform_conv_forward/backward), which
does not build with current PyTorch. This version calls
torchvision.ops.deform_conv2d, which implements the same operation with
the same offset layout (per kernel position: dy, dx) and mask layout.
The call signature used in nlspn_module.py is unchanged. im2col_step only
controls memory use of the old CUDA kernel and has no effect on the result.
"""
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d


class ModulatedDeformConvFunction:
    @staticmethod
    def apply(input, offset, mask, weight, bias, stride, padding, dilation,
              groups, deformable_groups, im2col_step=None):
        kh, kw = weight.shape[2:4]
        # torchvision infers the group counts from the tensor shapes.
        # Make sure they agree with what the caller passes.
        assert input.shape[1] == weight.shape[1] * groups
        assert offset.shape[1] == 2 * kh * kw * deformable_groups
        assert mask.shape[1] == kh * kw * deformable_groups
        return deform_conv2d(input, offset, weight, bias,
                             stride=_pair(stride), padding=_pair(padding),
                             dilation=_pair(dilation), mask=mask)
