#!/usr/bin/env python3
"""ResNet-style K1 head dW reuses the compact-loss gradient's dX raster."""
import json
import os
from pathlib import Path
import sys

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')
import torch
import torch.nn.functional as F
from npu_tolerance import within
from zoo_observations import tensor_hash


def run(out, batch):
    import xdna_train
    from xdna_train.device import _C

    rng = torch.Generator().manual_seed(283 + batch)
    image = torch.randn((batch,512,1,1), generator=rng)
    weights = torch.randn((100,512,1,1), generator=rng) / 32
    gradient = torch.randn((batch,100), generator=rng) / 64

    def evaluate(x,w,d):
        # Start at the FP32 loss-gradient boundary, before the original
        # rank-two narrow and its singleton-spatial convolution view.
        y = F.conv2d(x,w)
        dy = d.to(x.dtype).reshape(batch,100,1,1)
        dx,dw,_ = torch.ops.aten.convolution_backward(dy,x,w,None,[1,1],[0,0],[1,1],False,[0,0],1,[True,True,False])
        return y,dy,dx,dw

    def args(device,dtype):
        return (image.to(device,dtype,copy=True), weights.to(device,dtype,copy=True), gradient.to(device))

    reference = out/f'head-narrow-{batch}-cpu.pt'
    if not reference.exists():
        torch.save(tuple(evaluate(*args('cpu',dtype)) for dtype in (torch.bfloat16,torch.float32)),reference)
    b,f = torch.load(reference,weights_only=True)
    device = args('xdna',torch.bfloat16)
    xdna_train.synchronize()
    for step in range(3):
        print(f'HEAD_CASE batch={batch} step={step}',flush=True)
        _C.reset_fallback_stats()
        _C.record_program_streams(True)
        with xdna_train.lazy_graph_capture() as graph:
            result = evaluate(*device)
        # Flush as one step; observing each output separately splits the
        # narrow from its planned backward reader.
        xdna_train.synchronize()
        actual = tuple(v.cpu() for v in result)
        streams = _C.record_program_streams(False)
        placements = dict(_C.host_placement_stats())
        checks = {}
        for name,g,br,fr in zip(('logits','dy','dx','dw'),actual,b,f,strict=True):
            ok,error,bound = within(g,br,fr)
            checks[name] = dict(ok=ok,error=error,bound=bound,sha256=tensor_hash(g))
            if not ok:
                torch.save(g,out/f'head-{batch}-{step}-{name}-mismatch.pt')
        (out/f'head-{batch}-{step}.json').write_text(json.dumps(dict(streams=streams,checks=checks,placements=placements,
            graph=graph, fallbacks=dict(_C.fallback_stats()), reference=reference.name),indent=2)+'\n')
        assert all(v['ok'] for v in checks.values()), checks
        assert any(r['phase']=='npu_chain.bwd' for r in streams), streams
        assert any(r['phase'].startswith('npu_conv3x3w.dw') for r in streams), streams
        assert not placements.get('dW dY host packing'),placements
        print(f'HEAD_PASS batch={batch} step={step}',flush=True)


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    for batch in (16,32):
        run(out,batch)


if __name__=='__main__':
    main()
