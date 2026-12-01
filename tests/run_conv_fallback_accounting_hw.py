"""Exercise the strict census at actual specialized CPU convolution calls."""
import argparse
import json
from pathlib import Path

import torch
import xdna_train
from npu_tolerance import within
from zoo_fallbacks import fallback_violations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    seed = torch.Generator().manual_seed(7)
    xdna_train.register_xdna_device()
    # Deliberately disable NPU execution despite using XDNA tensors. Also
    # run with XDNA_LAZY_GRAPH=0 so there is no planner placement receipt.
    xdna_train.set_npu_mode(0)
    from xdna_train.device import _C
    x, w, bias, dy = [torch.randn(shape, generator=seed).to(torch.bfloat16)
                       for shape in ((2,32,13,13), (32,32,4,4), (32,), (2,32,10,10))]
    X, W, B, DY = [t.to('xdna') for t in (x, w, bias, dy)]
    conv = torch.ops.aten.convolution
    forward = torch.ops.aten.convolution_overrideable.default
    backward = torch.ops.aten.convolution_backward_overrideable.default
    geometry = ([1,1], [0,0], [1,1], False, [0,0], 1)
    results = {}

    def collect(key, actual, bf16, fp32):
        stats = dict(_C.fallback_stats())
        assert set(stats) == {key} and stats[key]['non_scalar_calls'] == stats[key]['calls'] == 1, stats
        # No planner decline is needed to fail strict accounting.
        violations = fallback_violations({'1': {'cpu': stats, 'host': {}}}, 1)
        assert violations['1']['non_scalar_cpu'] == {key: 1}, violations
        checks = [within(t.cpu(), b, f) for t, b, f in zip(actual, bf16, fp32, strict=True) if t is not None]
        assert checks and all(check[0] for check in checks), (key, checks)
        results[key] = dict(stats=stats, checks=checks, host=dict(_C.host_placement_stats()), violations=violations)

    _C.reset_fallback_stats()
    collect('aten::convolution_overrideable.cpu_forward', (forward(X,W,B,*geometry),),
            (conv(x,w,bias,*geometry),), (conv(x.float(),w.float(),bias.float(),*geometry),))
    for mask, label in (((True,False,False),'dX'), ((False,True,False),'dW'), ((False,False,True),'dBias'),
                        ((True,True,True),'dX,dW,dBias')):
        _C.reset_fallback_stats()
        bias_size = [32] if mask[2] else None
        collect(f'aten::convolution_backward_overrideable.cpu[{label}]', backward(DY,X,W,*geometry,mask),
                torch.ops.aten.convolution_backward(dy,x,w,bias_size,*geometry,mask),
                torch.ops.aten.convolution_backward(dy.float(),x.float(),w.float(),bias_size,*geometry,mask))
    args.output.write_text(json.dumps(results,indent=2)+'\n')
    print('strict convolution census rejects forward, dX, dW, dBias and the mixed call; numerics pass', flush=True)


if __name__ == '__main__':
    main()
