"""Ordinary phase views are captured before later writes to their parents."""
import argparse
import json
import os
from pathlib import Path
import tempfile
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_LAZY_GRAPH']='1'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
os.environ['XDNA_ASYNC_DW']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plan-only',type=Path)
args=parser.parse_args()
import torch
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
xdna_train.set_npu_mode(2)
root=Path(__file__).resolve().parents[1]
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(root/'xdna_train/_designs'),['/bin/false'])
y=torch.arange(4).reshape(1,1,4,1)%2
x=torch.arange(4).reshape(1,1,1,4)%2
reference=(.5+.25*y+.125*x).expand(2,64,4,4).clone().bfloat16()
dy=torch.full((2,64,2,2),.125,dtype=torch.bfloat16)
weight=torch.zeros((64,64,1,1),dtype=torch.bfloat16)
def backward(gradient,input,weight):
    return torch.ops.aten.convolution_backward(gradient,input,weight,None,[2,2],[0,0],[1,1],False,[0,0],1,[False,True,False])[1]
def calls(name):return xdna_train.mapped_cpu_stats().get(name,{}).get('calls',0)
expected=backward(dy,reference,weight)
source=reference.to('xdna');gradient=dy.to('xdna');w=weight.to('xdna')
_C.take_program_schedules();_C.record_program_streams(True);_C.record_submissions(True)
packs=calls('npu_conv3x3w.dw.pack')
result=backward(gradient,source,w)
xdna_train.synchronize()
submissions=_C.record_submissions(False)
if args.plan_only:
    assert not submissions,'ordinary phase capture dispatched NPU work'
    schedules=[s for s in _C.take_program_schedules() if s]
    assert any(any('dw' in item['capabilities'] for item in s) for s in schedules)
    args.plan_only.write_text(json.dumps({'schedules':schedules},indent=2))
    torch.testing.assert_close(result.cpu(),expected,rtol=0,atol=0)
    capture.cleanup()
else:
    assert calls('npu_conv3x3w.dw.run')==0,'ordinary dW ran before the lifetime stress'
    assert calls('npu_conv3x3w.dw.pack')-packs==2,'ordinary inputs were not captured at registration'
    source.copy_(torch.full_like(reference,7).to('xdna'))
    gradient.copy_(torch.full_like(dy,.5).to('xdna'))
    xdna_train.synchronize()
    assert calls('npu_conv3x3w.dw.run')==0,'source overwrite claimed dW'
    torch.testing.assert_close(result.cpu(),expected,rtol=0,atol=0)
    assert calls('npu_conv3x3w.dw.run')==1,'ordinary dW did not run exactly once'
    torch.testing.assert_close(result.cpu(),expected,rtol=0,atol=0)
    assert calls('npu_conv3x3w.dw.run')==1,'ordinary repeated read replayed dW'
    print('ORDINARY PHASE00 SNAPSHOT OK: two boundary packs, later writes, exact old dW',flush=True)
