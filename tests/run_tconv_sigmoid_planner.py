#!/usr/bin/env python3
"""Host-only planner fixture for K4 -> sigmoid -> BF16 MSE.

The positive assertion is for the compact lowering; it is not expected to
pass while the padded-tile route is disabled and the compact route is absent.
"""
import os

os.environ['XDNA_NPU_MODE'] = '0'


def tensor(sid, shape):
    strides, pitch = [], 1
    for dim in reversed(shape):
        strides.insert(0, pitch)
        pitch *= dim
    return dict(s=sid, sh=shape, st=strides, o=0, dt='BFloat16', x=1)


def graph():
    image = [16, 3, 128, 128]
    x, weight, bias = tensor(0, [16, 32, 64, 64]), tensor(1, [32, 3, 4, 4]), tensor(2, [3])
    conv, sigmoid, target = (tensor(i, image) for i in (3, 4, 5))
    loss, seed, grad = tensor(6, []), tensor(7, []), tensor(8, image)
    return [
        dict(seq=1, op='aten::convolution_overrideable.',
             args=[x, weight, bias, [2, 2], [1, 1], [1, 1], True, [0, 0], 1], w=[], out=[conv]),
        dict(seq=2, op='aten::sigmoid.out', args=[conv, sigmoid], w=[1], out=[sigmoid]),
        dict(seq=3, op='aten::mse_loss.', args=[sigmoid, target, 1], w=[], out=[loss]),
        dict(seq=4, op='aten::mse_loss_backward.', args=[seed, sigmoid, target, 1], w=[], out=[grad]),
    ]


def main():
    import xdna_train

    xdna_train.register_xdna_device()
    from xdna_train.device import _C

    plan = _C.plan_step_graph(graph())
    stages = {stage['node']: stage for stage in plan['stages']}
    assert stages[1]['kind'] == 'conv' and stages[1]['tconv'], plan['placement']
    assert stages[2]['kind'] == 'unary' and stages[1]['sub'] == stages[2]['sub'], plan['placement']
    placement = {seq: status for seq, _, status in plan['placement']}
    assert placement[3] == placement[4] == 'completed BF16 MSE', placement
    print('K4 tconv and sigmoid share one submission; both BF16 MSE events admitted')


if __name__ == '__main__':
    main()
