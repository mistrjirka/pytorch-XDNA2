"""Focused scalar-norm/default-clipping fixture; root runs after batched build.

--plan-only uses the normal no-dispatch compiler capture. This script does not
prebuild images or keys. Real execution must use a matching prebuilt backend.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('rows','field','raw','dense','clip'),default='rows')
parser.add_argument('--plan-only',type=Path)
parser.add_argument('--dump',type=Path,help='save gradient, norm and dispatch receipts before checks')
args=parser.parse_args()
if args.case=='dense':
    os.environ.setdefault('XDNA_STREAMING_LINEAR','1')
    os.environ.setdefault('XDNA_LAZY_GRAPH','1')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])

shape=(1,65,2,3)
identity=torch.eye(65,dtype=torch.bfloat16).reshape(65,65,1,1)
weight=identity.to('xdna')
pattern=(torch.arange(torch.Size(shape).numel()).reshape(shape)%17-8).float()/32
expected=pattern.bfloat16()

def produce(value):
    if args.case in ('rows','clip'):
        return F.conv2d(value.to('xdna'),weight),value
    if args.case=='field':
        p=value.flatten().to('xdna');m=torch.zeros_like(value).flatten().to('xdna');v=m.clone()
        torch._fused_adam_([p],[torch.zeros_like(value).flatten().to('xdna')],[m],[v],[],[torch.tensor(1.)],
                          lr=0.,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        return p,value.flatten()
    if args.case=='dense':
        # A short batch and partial output/input panels exercise the native
        # map followed by a disjoint, compact logical publication to norm.
        x=(torch.arange(8*513).reshape(8,513)%17-8).bfloat16()/32
        dy=(torch.arange(8*130).reshape(8,130)%13-6).bfloat16()/32
        w=torch.zeros((130,513),dtype=torch.bfloat16)
        x_dev,dy_dev=x.to('xdna'),dy.to('xdna')
        param=w.to('xdna').requires_grad_(True)
        g=torch.autograd.grad(F.linear(x_dev,param),param,dy_dev)[0]
        return g,(dy.float().T@x.float()).bfloat16()
    # Actual raw Native dW, never its pending host reader. The power-of-two
    # inputs survive the original producer's BFP input representation exactly.
    x=torch.full((1,128,3,3),.25,dtype=torch.bfloat16)
    dy=torch.full((1,128,3,3),.125,dtype=torch.bfloat16)
    w=torch.zeros((128,128,3,3),dtype=torch.bfloat16)
    g=torch.ops.aten.convolution_backward(dy.to('xdna'),x.to('xdna'),w.to('xdna'),None,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
    reference=torch.ops.aten.convolution_backward(dy,x,w,None,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
    return g,reference

def observe(gradient):
    if args.case!='clip':return torch.linalg.vector_norm(gradient)
    p=torch.nn.Parameter(torch.zeros_like(gradient))
    p.grad=gradient
    # No foreach override: this is the installed Torch normal/default path.
    return torch.nn.utils.clip_grad_norm_([p],max_norm=.25)

if args.case!='dense':
    xdna_train.set_npu_mode(0)
    warm,_=produce(expected)
    observe(warm)
    xdna_train.synchronize()
xdna_train.set_npu_mode(2)
_C.record_program_streams(True)
_C.reset_fallback_stats()
start=xdna_train.allocator_stats()
gradient,reference=produce(expected)
result=observe(gradient)
xdna_train.synchronize()
end=xdna_train.allocator_stats()
records=_C.record_program_streams(False)
if args.plan_only:
    schedules=_C.take_program_schedules()
    assert schedules,'missing norm schedule'
    assert any('parameter_pack' in kernel['capabilities'] for schedule in schedules for kernel in schedule),schedules
    assert not records,'metadata-only fixture dispatched NPU work'
    args.plan_only.write_text(json.dumps(schedules,indent=2))
else:
    fallbacks=_C.fallback_stats()
    actual=result.cpu()
    target=torch.linalg.vector_norm(reference)
    observed=gradient.cpu()
    if args.dump:
        torch.save(dict(actual=actual,target=target,gradient=observed,reference=reference,
                        streams=records,fallbacks=fallbacks),args.dump)
    assert end['lazy_materialized']==start['lazy_materialized'],('norm/clipping materialized a producer',start,end)
    streams=[stream for record in records for stream in record['streams']]
    prefixes=(('dw:map1x1_r8_', 'dw:project_dense_513x130x0x0', 'float_reduce:reduce_n66690_m3_f0')
              if args.case=='dense' else ('parameter_pack:norm_v',))
    for key in prefixes:
        assert any(stream['key'].startswith(key) for stream in streams),streams
    if args.case!='clip':
        assert not any('linalg_vector_norm' in key for key in fallbacks),fallbacks
    # These binary fixtures have exact FP32 sums under every association;
    # require exact BF16 norms, including per-gradient rounding before the
    # global scalar norm. General nonbinary inputs need a separate bound.
    torch.testing.assert_close(actual,target,rtol=0,atol=0)
    if args.case=='clip':
        # Match clip_grad_norm_'s Python-float arithmetic: a Float32 tensor
        # numerator would promote this BF16 coefficient and change rounding.
        coefficient=torch.clamp(.25/(target+1e-6),max=1.)
        torch.testing.assert_close(observed,reference*coefficient,rtol=0,atol=0)
    else:
        torch.testing.assert_close(observed,reference,rtol=0,atol=0)
    print('PASS',args.case,'scalar-only NPU norm',actual.item(),flush=True)
