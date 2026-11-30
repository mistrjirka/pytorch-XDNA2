"""Exercise device-owned shifted stem ingress and its dW reader."""
import argparse
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_LAZY_GRAPH='1',XDNA_PROFILE_MAPPED_CPU='1')
os.environ.setdefault('XDNA_LAZY_POINTWISE','1')
import torch
import torch.nn.functional as F
from npu_tolerance import within
import xdna_train
from xdna_train.device import _C


def run(out,kernels,nearest):
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    out.mkdir(parents=True,exist_ok=True)
    for k,s,p,h in ((7,2,3,32),(9,1,4,16)):
        if kernels and k not in kernels: continue
        seed=torch.Generator().manual_seed(k)
        x=torch.randn((8,3,h,h),generator=seed).bfloat16()/4
        weight=torch.randn((32,3,k,k),generator=seed).bfloat16()/16
        extent=h*(2 if nearest else 1)//s
        dy=torch.randn((8,32,extent,extent),generator=seed).bfloat16()/16
        def evaluate(device,dtype):
            param=weight.to(device,dtype).requires_grad_(True)
            a,d=x.to(device,dtype),dy.to(device,dtype)
            if nearest:a=F.interpolate(a,scale_factor=2,mode='nearest')
            y=F.conv2d(a,param,stride=s,padding=p)
            return y,torch.autograd.grad(y,param,d)[0]
        cpu_bf16=evaluate('cpu',torch.bfloat16)
        cpu_fp32=evaluate('cpu',torch.float32)
        xdna_train.reset_mapped_cpu_stats()
        _C.record_program_streams(True)
        actual=evaluate('xdna',torch.bfloat16)
        xdna_train.synchronize()
        got=tuple(t.detach().cpu() for t in actual)
        streams=_C.record_program_streams(False)
        cpu=xdna_train.mapped_cpu_stats()
        torch.save(dict(npu=got,cpu_bf16=cpu_bf16,cpu_fp32=cpu_fp32,x=x,weight=weight,dy=dy,
                        streams=streams,counters=cpu),out/f'k{k}{"-nearest2x" if nearest else ""}.pt')
        keys=[st['key'] for record in streams for st in record['streams']]
        assert any(k.startswith('halfword_copy:t_') and (not nearest or k.endswith('_2')) for k in keys),keys
        assert any(k.startswith('dw:') for k in keys),keys
        assert not cpu.get('npu_chain.stem_pack',{}).get('calls',0),cpu
        for name,n,b,f in zip(('FWD','dW'),got,cpu_bf16,cpu_fp32,strict=True):
            ok,err,bound=within(n,b,f)
            assert ok,(k,name,err,bound)
        print('K'+str(k),'FWD/dW parity, device stem ingress, no host pack',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--kernel',type=int,choices=(7,9),action='append')
    parser.add_argument('--nearest',action='store_true',help='fuse lazy nearest 2x into the shifted gather')
    args=parser.parse_args()
    run(args.output,args.kernel,args.nearest)
