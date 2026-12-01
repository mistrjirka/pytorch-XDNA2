#!/usr/bin/env python3
"""Check selected convolution boundaries: NPU numerics or named failure, never CPU compute."""
import argparse
import json
from pathlib import Path

import torch
import xdna_train
from npu_tolerance import within


CASES = {
    'odd_height': (15,32,128,128,3,2,1,'odd grid K3/s2/p1'),
    'odd_width': (16,33,128,128,3,2,1,'odd grid K3/s2/p1'),
    'too_wide': (16,162,128,128,3,2,1,'wide grid K3/s2/p1'),
    'convnext_patch': (224,224,3,96,4,4,0,'K4/s4/p0 patch stem'),
    'convnext_96': (56,56,96,192,2,2,0,'K2/s2/p0 downsample'),
    'convnext_192': (28,28,192,384,2,2,0,'K2/s2/p0 downsample'),
    'convnext_384': (14,14,384,768,2,2,0,'K2/s2/p0 downsample'),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('cases',nargs='+',choices=CASES)
    opt=parser.parse_args()
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    from xdna_train.device import _C
    torch.set_num_threads(4)
    results={}
    for name in opt.cases:
        h,w,c,o,k,s,p,reason=CASES[name]
        rng=torch.Generator().manual_seed(7)
        x,wgt,dy=((torch.randn(shape,generator=rng)*scale).bfloat16() for shape,scale in (
            ((1,c,h,w),.25), ((o,c,k,k),1/(c*k*k)**.5), ((1,o,(h+2*p-k)//s+1,(w+2*p-k)//s+1),.25)))
        x_d,w_d,dy_d=(t.to('xdna') for t in (x,wgt,dy))
        axes=([s,s],[p,p],[1,1],False,[0,0],1)
        for direction, call in (
            ('forward',lambda: (torch.ops.aten.convolution_overrideable(x_d,w_d,None,*axes),)),
            ('backward',lambda: torch.ops.aten.convolution_backward_overrideable(dy_d,x_d,w_d,*axes,[True,True,False])[:2]),
        ):
            _C.reset_fallback_stats()
            _C.record_program_streams(True)
            row={}
            try:
                observed = call()
                xdna_train.synchronize()
                refs=[]
                for dt in (torch.bfloat16,torch.float32):
                    a,b=(z.to(dt).requires_grad_() for z in (x,wgt))
                    y=torch.nn.functional.conv2d(a,b,padding=p,stride=s)
                    refs.append((y,) if direction=='forward' else torch.autograd.grad(y,(a,b),dy.to(dt)))
                row['parity']=[within(z.cpu(),a.detach(),b.detach()) for z,a,b in zip(observed,*refs,strict=True)]
                row['status']='npu'
            except RuntimeError as err:
                row['status']='named error'
                row['error']=str(err).splitlines()[0]
            row['streams']=_C.record_program_streams(False)
            row['cpu']=dict(_C.fallback_stats())
            row['host']=dict(_C.host_placement_stats())
            results[f'{name}/{direction}']=row
            opt.out.write_text(json.dumps(results,indent=2)+'\n')
            print(name,direction,row['status'],row.get('parity',row.get('error')),row['cpu'],row['host'],flush=True)
            assert not any(v['non_scalar_calls'] for v in row['cpu'].values()),row['cpu']
            if row['status']=='named error':
                assert f'XDNA missing coverage: convolution {direction} {reason}' in row['error'],row['error']
            else:
                assert row['streams'] and all(p[0] for p in row['parity']),row


if __name__ == '__main__':
    main()
