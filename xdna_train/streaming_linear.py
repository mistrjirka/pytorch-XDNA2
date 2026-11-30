"""Autograd boundary of the one-tap streaming Linear stage.

The weight_root argument identifies a shared parameter to the planner; it
is not a second coefficient operand. The backward event has two optional
outputs so that dW can emit the exact bias sum from the same dY read.
"""
import torch


def _matrix(x, w, bias, shape, transpose, folded):
    return torch.ops.xdna._dense_linear(x, w, bias, w, shape, int(transpose), folded)


def _setup_matrix(ctx, inputs, output):
    x, w, bias, _, shape, direction, folded = inputs
    ctx.shape, ctx.transpose, ctx.folded = tuple(shape), bool(direction), folded
    # Saving the operands that the actual derivatives read also preserves
    # PyTorch's mutation check. Weight-only and bias-only gradients need
    # root/layout metadata, not the old values of the weight. Bias-only
    # likewise does not read x. Detached aliases preserve storage identity.
    ctx.save_for_backward(x if w.requires_grad else None, w if x.requires_grad else None)
    ctx.weight_root = w.detach() if w.requires_grad or (bias is not None and bias.requires_grad) else None
    ctx.input_metadata = x.detach() if bias is not None and bias.requires_grad and not w.requires_grad else None


def _backward_matrix(ctx, grad):
    x, w = ctx.saved_tensors
    gx = gw = gb = None
    need_w, need_b = ctx.needs_input_grad[1:3]
    if ctx.needs_input_grad[0]:
        gx = _matrix(grad, w, None, ctx.shape, not ctx.transpose, ctx.folded)
    if need_w or need_b:
        value = x if need_w else ctx.input_metadata
        image, dy = (grad, value) if ctx.transpose else (value, grad)
        gw, gb = torch.ops.xdna._dense_linear_backward(
            image, dy, ctx.weight_root, ctx.shape if ctx.folded else (), need_w, need_b)
    return gx, gw, gb, None, None, None, None


def _setup_gradients(ctx, inputs, output):
    x, dy, _, image_shape, need_w, _ = inputs
    ctx.shape, ctx.folded = tuple(x.shape), bool(image_shape)
    ctx.dy_shape = tuple(dy.shape)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x if need_w and dy.requires_grad else None,
                          dy if need_w and x.requires_grad else None)


def _backward_gradients(ctx, ddw, ddb):
    x, dy = ctx.saved_tensors
    gx = gdy = None
    if ddw is not None and ctx.needs_input_grad[0]:
        gx = _matrix(dy, ddw, None, ctx.shape, True, ctx.folded)
    if ddw is not None and ctx.needs_input_grad[1]:
        gdy = _matrix(x, ddw, None, ctx.shape, False, ctx.folded)
    if ddb is not None and ctx.needs_input_grad[1]:
        gdy = ddb.expand(ctx.dy_shape) if gdy is None else gdy + ddb
    return gx, gdy, None, None, None, None


def install_autograd(lib=None):
    torch.library.register_autograd('xdna::_dense_linear', _backward_matrix,
                                    setup_context=_setup_matrix, lib=lib)
    torch.library.register_autograd('xdna::_dense_linear_backward', _backward_gradients,
                                    setup_context=_setup_gradients, lib=lib)


def linear(value, weight, bias, image_shape=None):
    # A view of `value` (not value._base) keeps the caller's autograd edge,
    # including for detached leaves or flattened views of another writer.
    x = value if image_shape is None else value.view(image_shape)
    return _matrix(x, weight, bias, tuple(x.shape), False, image_shape is not None)
