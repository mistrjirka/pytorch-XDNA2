"""Linear over image flatten views with paired pixel-column coefficient maps."""
import math

import torch

_LIB = None


def _matrix_context(ctx, inputs, output, original=None):
    value, weight, bias, channels, pixels, transpose = inputs
    ctx.columns = channels, pixels
    ctx.transpose = transpose
    ctx.save_for_backward(value if weight.requires_grad else None,
                          weight if value.requires_grad else None,
                          original if weight.requires_grad else None)
    # dW reads coefficient geometry, not its values. Do not impose a saved-
    # value version check on a weight that only needs its own gradient.
    ctx.weight_geometry = weight.detach() if weight.requires_grad else None


def _matrix_backward(ctx, gradient):
    value, saved_weight, _ = ctx.saved_tensors
    channels, pixels = ctx.columns
    dx = dw = db = None
    if ctx.needs_input_grad[0]:
        dx = torch.ops.xdna._pixel_linear(gradient, saved_weight, None, channels, pixels, not ctx.transpose)
    if ctx.needs_input_grad[1]:
        dy, x = (value, gradient) if ctx.transpose else (gradient, value)
        dw = torch.ops.xdna._pixel_weight_gradient(dy, x, ctx.weight_geometry, channels, pixels)
    if ctx.needs_input_grad[2]:
        # TODO(D): use producer row statistics for this batch reduction. Bias
        # backward remains coverage work, not a whole-tensor host placement choice.
        db = gradient.sum((0, 2, 3))
    return dx, dw, db, None, None, None


def _weight_context(ctx, inputs, output):
    gradient, value, _, channels, pixels = inputs
    ctx.save_for_backward(gradient, value)
    ctx.columns = channels, pixels


def _weight_backward(ctx, gradient):
    dy, value = ctx.saved_tensors
    channels, pixels = ctx.columns
    ddy = (torch.ops.xdna._pixel_linear(value, gradient, None, channels, pixels, False)
           if ctx.needs_input_grad[0] else None)
    dx = (torch.ops.xdna._pixel_linear(dy, gradient, None, channels, pixels, True)
          if ctx.needs_input_grad[1] else None)
    return ddy, dx, None, None, None


class _FlattenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, bias, channels, pixels, original):
        output = torch.ops.xdna._pixel_linear(value, weight, bias, channels, pixels, False)
        # Folding copies the input. Save its original view too, so a later
        # mutation cannot bypass Linear's saved-input version check for dW.
        _matrix_context(ctx, (value, weight, bias, channels, pixels, False), output, original)
        return output

    @staticmethod
    def backward(ctx, gradient):
        return _matrix_backward(ctx, gradient)


def flatten_image_shape(value):
    if (value.dim() != 2 or not value.is_contiguous() or value.storage_offset()
            or value.is_neg() or value.is_conj()):
        return None
    base = value._base
    if (base is not None and base.dim() == 4 and base.is_contiguous() and not base.storage_offset()
            and base.dtype == value.dtype and not base.is_neg() and not base.is_conj()
            and value.shape[0] == base.shape[0] and value.numel() == base.numel()
            and tuple(base.shape[2:]) != (1, 1)):
        shape = base.shape
    else:
        from .device import _C
        shape = _C._compact_image_root(value)
        if not shape:
            return None
    return shape


def linear_from_flatten(value, weight, bias):
    if (weight.is_neg() or weight.is_conj() or weight.device != value.device or
            (bias is not None and bias.device != value.device)):
        return None
    shape = flatten_image_shape(value)
    if shape is None:
        return None
    channels, height, width = shape[1:]
    pixels = height * width
    physical = math.ceil(channels / 64) * 64 * pixels
    # A compact image view also has an explicit root. Use the same contraction
    # for this continuation, including dW/dbias: the ordinary 1x1 convolution
    # backward can materialize its full incoming gradient for bias reduction.
    # Plain rank-two operands without an image root retain the old path.
    if (pixels == 1 or physical > 4096 or weight.shape[0] > 2048) and weight.shape[1] == channels * pixels:
        if (weight.is_contiguous() and not weight.storage_offset() and
                (bias is None or (bias.shape == (weight.shape[0],) and bias.is_contiguous() and
                                  not bias.storage_offset() and not bias.is_neg() and not bias.is_conj()))):
            from .image_linear import linear_from_image_view
            mapped = linear_from_image_view(value, weight, bias, shape)
            if mapped is not None:
                return mapped
    if pixels <= 1 or physical > 4096 or weight.shape[0] > 2048 or weight.shape[1] != channels * pixels:
        return None
    image = value.view(shape)
    # TODO(B3): route the logical producer directly into its demanded fold.
    # This NPU materialize pass also handles pending affine/activation values.
    wide = torch.ops.xdna._fold_pixels(image * 1)
    result = _FlattenLinear.apply(wide, weight.view(weight.shape[0], weight.shape[1], 1, 1),
                                  bias, channels, pixels, value)
    return result.view(value.shape[0], weight.shape[0])


def install():
    global _LIB
    if _LIB is not None:
        return
    lib = torch.library.Library("xdna", "FRAGMENT")
    torch.library.register_autograd("xdna::_pixel_linear", _matrix_backward,
                                   setup_context=_matrix_context, lib=lib)
    torch.library.register_autograd("xdna::_pixel_weight_gradient", _weight_backward,
                                   setup_context=_weight_context, lib=lib)
    _LIB = lib
