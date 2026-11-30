#!/usr/bin/env python3
"""Cold canonical weights and a shared device raster in the K3 stem's dW."""
import json
import os
from pathlib import Path
import sys

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')
import torch
import torch.nn.functional as F
from npu_tolerance import within
from zoo_observations import tensor_hash


def run(out, hw, kernel=3):
    import xdna_train
    from xdna_train.device import _C

    rng = torch.Generator().manual_seed(hw)
    batch, stride = (8, 1) if kernel == 3 else (16, 2)
    spatial = (hw + 2 - kernel) // stride + 1
    image = torch.randn((batch,3,hw,hw), generator=rng)
    weight = torch.randn((32,3,kernel,kernel), generator=rng) / 8
    gradient = torch.randn((batch,32,spatial,spatial), generator=rng) / hw
    case = f'k{kernel}-{hw}'

    def evaluate(x, w, dy):
        y = F.conv2d(x,w,stride=stride,padding=1)
        dw, = torch.autograd.grad(y,(w,),dy)
        return y.detach(), dw.detach()

    refs_file = out/f'{case}-cpu.pt'
    if not refs_file.exists():
        refs = tuple(evaluate(image.to(dtype),weight.to(dtype,copy=True).requires_grad_(),gradient.to(dtype))
                     for dtype in (torch.bfloat16,torch.float32))
        torch.save(refs,refs_file)
    b,f = torch.load(refs_file,weights_only=True)
    x,w,g = image.to('xdna',torch.bfloat16),weight.to('xdna',torch.bfloat16).requires_grad_(),gradient.to('xdna',torch.bfloat16)
    xdna_train.synchronize()
    for step in range(3):
        print(f'STEM_CASE case={case} step={step}',flush=True)
        _C.reset_fallback_stats()
        _C.record_program_streams(True)
        with xdna_train.lazy_graph_capture() as graph:
            result = evaluate(x,w,g)
        xdna_train.synchronize()
        # dW without an optimizer consumer dispatches at its first observer.
        # Keep recording through that read, not merely through graph flush.
        actual = tuple(value.cpu() for value in result)
        streams = _C.record_program_streams(False)
        placements = dict(_C.host_placement_stats())
        falls = dict(_C.fallback_stats())
        checks = {}
        for name,value,br,fr in zip(('y','dw'),actual,b,f,strict=True):
            ok,error,bound=within(value,br,fr)
            checks[name]=dict(ok=ok,error=error,bound=bound,sha256=tensor_hash(value))
            if not ok:
                torch.save(value,out/f'{case}-{step}-{name}-mismatch.pt')
        receipt=dict(native=_C.__name__,streams=streams,graph=graph,checks=checks,placements=placements,
                     fallbacks=falls,cpu_reference=refs_file.name)
        (out/f'{case}-{step}.json').write_text(json.dumps(receipt,indent=2)+'\n')
        phases=[r['phase'] for r in streams]
        assert any(p.startswith('npu_conv3x3w.dw') for p in phases), phases
        if step==0:
            raster = 'npu_compact_copy_raster' if kernel == 3 else 'npu_stem_shift_rows'
            assert 'npu_parameter.canonical_pack' in phases and raster in phases, phases
        assert not placements.get('dW X host packing'), placements
        assert not any('convolution weight packing:' in k for k in placements), placements
        assert all(v['ok'] for v in checks.values()), checks
        print(f'STEM_PASS case={case} step={step}',flush=True)


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    for hw in (96,128):
        run(out,hw)
    run(out,128,kernel=4)


if __name__=='__main__':
    main()
