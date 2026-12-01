"""Numerics fixture settings shared by CPU references and NPU arms."""
DEFAULT_ZOO_ADAM_LR = 1e-3
# The old VGG LR sent the BF16 and NPU losses from 4.65 to >13 at step 2; tiny
# gradient differences also flipped nearly full +/-LR Adam updates
# (gates/vgg-attribution.oyEIUM/sensitivity.json). Choose on CPU only:
# gates/vgg-zoo-lr.QS83d9/cpu-selection.json.
VGG11_128_ZOO_ADAM_LR = 1e-4


def zoo_adam_lr(model: str) -> float:
    return VGG11_128_ZOO_ADAM_LR if model == 'vgg11_128' else DEFAULT_ZOO_ADAM_LR


def uses_seeded_sum(model: str) -> bool:
    return model in ('tiny_k4', 'mobile_depthwise', 'regnet_grouped', 'aspp_dilated')


def zoo_loss_input(model: str, output):
    # The convolution coverage fixtures use a sum in the model's own dtype.
    return output if uses_seeded_sum(model) else output.float()


def vgg_fixture_identity() -> dict:
    return {'model': 'vgg11_128', 'optimizer': 'Adam', 'lr': VGG11_128_ZOO_ADAM_LR}
