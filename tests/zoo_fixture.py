"""Numerics fixture settings shared by CPU references and NPU arms."""
DEFAULT_ZOO_ADAM_LR = 1e-3
# The old VGG LR sent the BF16 and NPU losses from 4.65 to >13 at step 2; tiny
# gradient differences also flipped nearly full +/-LR Adam updates
# (gates/vgg-attribution.oyEIUM/sensitivity.json). Choose on CPU only:
# gates/vgg-zoo-lr.QS83d9/cpu-selection.json.
VGG11_128_ZOO_ADAM_LR = 1e-4


def zoo_adam_lr(model: str) -> float:
    return VGG11_128_ZOO_ADAM_LR if model == 'vgg11_128' else DEFAULT_ZOO_ADAM_LR


WIDE_STRIDE2_FIXTURES = frozenset(f'wide_stride2_{w}' for w in ('72','128','130','160','odd65','odd135'))


def uses_seeded_sum(model: str) -> bool:
    return model in WIDE_STRIDE2_FIXTURES or model in ('tiny_k4','mobile_depthwise','regnet_grouped','aspp_dilated','resnet_downsample')


def fixture_gradients(model_name, model):
    if model_name in WIDE_STRIDE2_FIXTURES:
        gradient = model.spatial_input.grad
        if gradient is None:
            raise RuntimeError(f'{model_name} did not publish the spatial input gradient')
        return {'spatial_input/dX': gradient}
    return {}


def zoo_loss_input(model: str, output):
    # The convolution coverage fixtures use a sum in the model's own dtype.
    return output if uses_seeded_sum(model) else output.float()


def vgg_fixture_identity() -> dict:
    return {'model': 'vgg11_128', 'optimizer': 'Adam', 'lr': VGG11_128_ZOO_ADAM_LR}
