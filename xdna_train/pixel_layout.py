"""Autograd rules for the mutually inverse pixel-layout movers."""
import torch

_LIB = None


def _fold_context(ctx, inputs, output):
    ctx.image_shape = tuple(inputs[0].shape[1:])


def _fold_backward(ctx, gradient):
    # A matrix gradient may use separate channel blocks. Fold its 1x1 grid
    # into one wide row before the inverse mover reads pixel channel groups.
    # TODO(B3): let the matrix producer write that demanded wide-row layout.
    wide = torch.ops.xdna._fold_pixels(gradient)
    return torch.ops.xdna._unfold_pixels(wide, *ctx.image_shape)


def _unfold_backward(ctx, gradient):
    return torch.ops.xdna._fold_pixels(gradient), None, None, None


def install():
    global _LIB
    if _LIB is not None:
        return
    lib = torch.library.Library("xdna", "FRAGMENT")
    torch.library.register_autograd("xdna::_fold_pixels", _fold_backward,
                                   setup_context=_fold_context, lib=lib)
    torch.library.register_autograd("xdna::_unfold_pixels", _unfold_backward, lib=lib)
    _LIB = lib
