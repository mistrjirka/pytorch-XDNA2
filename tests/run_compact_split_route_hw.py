#!/usr/bin/env python3
"""Strict final-decoder dX/dW parity and compact split use at B=8/16."""
import json
import os
from pathlib import Path
import resource
import sys

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')
import torch
import torch.nn.functional as F

from npu_tolerance import within
from zoo_observations import tensor_hash


def main():
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    torch.set_num_threads(4)
    from xdna_train.device import _C
    out = Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    for b in (8,16):
        rng = torch.Generator().manual_seed(93041+b)
        x = torch.randn(b,32,64,64,generator=rng) / 8
        w = torch.randn(32,3,4,4,generator=rng) / 16
        bias = torch.randn(3,generator=rng) / 16
        target = torch.rand(b,3,128,128,generator=rng)

        def fixture(device,dtype):
            args = tuple(v.to(device,dtype,copy=True).requires_grad_() for v in (x,w,bias))
            t = target.to(device)
            def run():
                y = F.conv_transpose2d(*args, stride=2,padding=1).sigmoid()
                loss = F.mse_loss(y.float(),t)
                return y,loss,*torch.autograd.grad(loss,args)
            return run

        reference = out/f'decoder-cpu-{b}.pt'
        if not reference.exists():
            torch.save(tuple(fixture('cpu',dt)() for dt in (torch.bfloat16,torch.float32)),reference)
        bf,fp = torch.load(reference,weights_only=True)
        run = fixture('xdna',torch.bfloat16)
        xdna_train.synchronize()
        for i in range(3):
            print(f'DECODER batch={b} iteration={i}',flush=True)
            _C.reset_fallback_stats()
            _C.record_program_streams(True)
            before = xdna_train.allocator_stats()['lazy_graph_phase_rows']
            with xdna_train.lazy_graph_capture() as graph:
                result = run()
            xdna_train.synchronize()
            attached = xdna_train.allocator_stats()['lazy_graph_phase_rows']-before
            checks = {}
            for label,t,v,f in zip(('output','loss','dx','dw','db'),result,bf,fp,strict=True):
                got = t.cpu()
                ok,error,bound = within(got,v,f)
                checks[label] = dict(ok=ok,error=error,bound=bound,sha256=tensor_hash(got))
                if not ok:
                    torch.save(got,out/f'decoder-{b}-{i}-{label}-failure.pt')
            streams = _C.record_program_streams(False)
            placements = dict(_C.host_placement_stats())
            report = dict(checks=checks,phase_rows=attached,placements=placements,streams=streams,graph=graph,
                          fallbacks=dict(_C.fallback_stats()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            (out/f'decoder-{b}-{i}.json').write_text(json.dumps(report,indent=2)+'\n')
            assert all(v['ok'] for v in checks.values()),checks
            assert attached==1 and not placements.get('dW X host packing'),placements
            keys = [v['key'] for submission in streams for v in submission['streams']]
            assert keys.count(f'compact_phase_split:b{b}_h128_w128')==1,keys
            assert any(key.startswith('dw:') and '_c1_' in key and '_xr64' in key for key in keys),keys


if __name__ == '__main__':
    main()
