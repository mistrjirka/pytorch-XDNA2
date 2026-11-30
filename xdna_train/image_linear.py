"""Image-root Linear above unchanged bounded matrix/packing contracts."""
import torch


def supported(shape, outputs):
    if len(shape) != 4 or any(type(n) is not int or n <= 0 for n in (*shape, outputs)):
        return False
    batch, channels, height, width = shape
    physical = ((channels + 63) // 64) * 64 * height * width
    if outputs * channels * height * width > 2**31 - 1:
        return False
    if batch * (height + 2) * (width + 2) > 1024 * 2048:
        return False
    for reduction in (physical, outputs, batch):
        rows = ((reduction + 63) // 64 + 2) * 66
        groups = (rows + 2047) // 2048
        if groups > 1024 or (groups * 2048 + 198) * 256 > 2**28:
            return False
    return True


class _ImageLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, weight, bias, original):
        shape = tuple(image.shape)
        outputs = weight.shape[0]
        ctx.shape, ctx.outputs = shape, outputs
        ctx.save_for_backward(image if weight.requires_grad else None,
                              weight if image.requires_grad else None,
                              original if weight.requires_grad else None)
        return torch.ops.xdna._image_linear(image, weight, bias, shape, outputs, 0)

    @staticmethod
    def backward(ctx, gradient):
        image, weight, _ = ctx.saved_tensors
        # The selected contraction accepts whole canonical operands. Leave
        # noncanonical gradients to the ordinary contiguous/view frontends.
        gradient = gradient.resolve_neg().resolve_conj().contiguous()
        dx = (torch.ops.xdna._image_linear(gradient, weight, None, ctx.shape, ctx.outputs, 1)
              if ctx.needs_input_grad[0] else None)
        dw = (torch.ops.xdna._image_linear(gradient, image, None, ctx.shape, ctx.outputs, 2)
              if ctx.needs_input_grad[1] else None)
        db = (torch.ops.xdna._image_linear(gradient, None, None, ctx.shape, ctx.outputs, 3)
              if ctx.needs_input_grad[2] else None)
        return dx, dw, db, None


def linear_from_image_view(value, weight, bias, shape):
    if not supported(tuple(shape), weight.shape[0]):
        return None
    image = value.view(shape)
    return _ImageLinear.apply(image, weight, bias, value).view(value.shape[0], weight.shape[0])
