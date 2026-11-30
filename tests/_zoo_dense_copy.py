"""Actual copy/dense zoo layer shapes, separate from hardware-limit witnesses."""

# CASES input receipts; these are the five compact image ingress candidates.
INPUTS = (
    ('vgg-input', (8, 3, 128, 128)), ('unet-input', (8, 3, 96, 96)),
    ('resnet-input', (32, 3, 64, 64)), ('style-input', (40, 3, 36, 36)),
    ('autoencoder-input', (16, 3, 128, 128)),
)
# tests/run_vgg_classifier_numeric_hw.py::SHAPES, in execution order.
VGG_CLASSIFIER = tuple((f'vgg-classifier-{layer}', (8, k, o, 1))
                       for layer, (o, k) in enumerate(((4096, 25088), (4096, 4096), (100, 4096)), 1))


def fixtures(name, mode):
    """(label, native recipe mode, shape); None means owned by another lane."""
    if name.startswith('copy'):
        if name == 'copy-nchw':
            return tuple((label, mode, shape) for label, shape in INPUTS)
        if name == 'copy-cat':
            # Lab02 #675/#690 and Lab04 #1028/#1032 etc. Shape alone does
            # not determine whether FlatCat stays attached; probe the device
            # compact materializer for the same three bands when selected.
            return (('lab02-flat-cat', 'copy-lab-flat-cat', (40, 262144, 262144, 131072)),
                    ('lab04-flat-cat', 'copy-lab-flat-cat', (64, 262144, 262144, 131072)))
        return ()
    if not name.startswith('dense-'):
        return None
    if name in ('dense-fwd-wide', 'dense-dx', 'dense-dw', 'dense-cold-state'):
        return tuple((label, 'vgg-'+mode if i==0 else mode, shape)
                     for i,(label,shape) in enumerate(VGG_CLASSIFIER))
    if name in ('dense-fold', 'dense-fold-inverse'):
        return (('vgg-classifier-1', 'vgg-'+mode, (8, 512, 7, 7)),)
    return ()
