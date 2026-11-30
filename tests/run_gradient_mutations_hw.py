"""Declared full-gradient mutation: original-event writes and saved old aliases."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_LAZY_GRAPH='1',XDNA_PROFILE_MAPPED_CPU='1')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',choices=('row','field','raw'),default='field')
parser.add_argument('--operation',choices=('add','scale','foreach'),default='add')
parser.add_argument('--rank1',action='store_true')
parser.add_argument('--plan-only',type=Path)
args=parser.parse_args()
if args.rank1 and args.source!='field':parser.error('rank1 case describes independently produced parameter fields')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(ROOT/'xdna_train/_designs'),['/bin/false'])
shape=(195,) if args.rank1 else (64,64,3,3) if args.source=='raw' else (2,4,2,2)
coefficient=torch.tensor(.5,dtype=torch.bfloat16).to('xdna')
identity=(torch.eye(shape[1],dtype=torch.bfloat16).reshape(shape[1],shape[1],1,1).to('xdna')
          if args.source=='row' else None)
if args.source=='raw':
    rawx=torch.full((1,64,3,3),65/64,dtype=torch.bfloat16).to('xdna')
    rawdy=torch.full((1,64,3,3),-65/64,dtype=torch.bfloat16).to('xdna')
    raww=torch.zeros(shape,dtype=torch.bfloat16).to('xdna')
arguments=dict(lr=.125,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)

def update(p,g,m,v,step):
    torch._fused_adam_([p],[g],[m],[v],[],[torch.tensor(float(step))],**arguments)

def produce():
    if args.source=='field':
        index=torch.arange(torch.Size(shape).numel()).reshape(shape)
        cpu_p=torch.tensor([.5,-.5,0.,.25],dtype=torch.bfloat16)[index%4]
        cpu_m=torch.zeros_like(cpu_p);cpu_v=torch.zeros_like(cpu_p);cpu_g=torch.full_like(cpu_p,.25)
        source=cpu_p.to('xdna');rhs=cpu_m.to('xdna');variance=cpu_v.to('xdna')
        update(source,cpu_g.to('xdna'),rhs,variance,1)
        update(cpu_p,cpu_g,cpu_m,cpu_v,1)
        return source,rhs,cpu_p,cpu_m
    if args.source=='raw':
        source=torch.ops.aten.convolution_backward(rawdy,rawx,raww,None,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
        taps=torch.tensor([[4,6,4],[6,9,6],[4,6,4]],dtype=torch.float32)
        expected=(taps*(-4225/4096)).bfloat16().reshape(1,1,3,3).expand(shape).clone()
        other=torch.full(shape,.125,dtype=torch.bfloat16)
        return source,other.to('xdna'),expected,other
    index=torch.arange(torch.Size(shape).numel()).reshape(shape)
    cpu=torch.tensor([-.25,.125,.25,.5],dtype=torch.bfloat16)[index%4]
    other=torch.full(shape,.125,dtype=torch.bfloat16)
    return F.conv2d(cpu.to('xdna'),identity),F.conv2d(other.to('xdna'),identity),cpu,other


def run(measured):
    reference_p=torch.full(shape,.75,dtype=torch.bfloat16)
    reference_m=torch.zeros_like(reference_p);reference_v=torch.zeros_like(reference_p)
    parameter=reference_p.to('xdna');moment=reference_m.to('xdna');variance=reference_v.to('xdna')
    observed=[];graphs=[]
    if measured:
        _C.record_program_streams(True);_C.record_submissions(True)
        xdna_train.reset_mapped_cpu_stats()
    before=xdna_train.allocator_stats()
    for step in (1,2):
        with xdna_train.lazy_graph_capture() as graph:
            source,rhs,expected,other=produce()
            old=source.clone()
            if args.operation=='add':
                source.add_(rhs);wanted=expected+other;wanted_rhs=other
            elif args.operation=='scale':
                source.mul_(coefficient);wanted=expected*.5;wanted_rhs=other
            else:
                torch._foreach_mul_([source,rhs],coefficient);wanted=expected*.5;wanted_rhs=other*.5
            update(parameter,source,moment,variance,step)
        xdna_train.synchronize();graphs.append(graph)
        update(reference_p,wanted,reference_m,reference_v,step)
        observed.extend(((old,expected),(source,wanted),(rhs,wanted_rhs)))
    after=xdna_train.allocator_stats()
    records=_C.record_program_streams(False) if measured else []
    submissions=_C.record_submissions(False) if measured else []
    if measured and args.plan_only:
        assert not records and not submissions,'metadata capture submitted device work'
        for counter in ('selected_program_submissions','weight_update_submissions','npu_adam_params','npu_adam_flat_params'):
            assert after.get(counter,0)==before.get(counter,0),(counter,before.get(counter),after.get(counter))
        plans=[_C.plan_step_graph(graph) for graph in graphs]
        mutations=[(op,where) for plan in plans for _,op,where in plan['placement']
                   if op in ('aten::add_.Tensor','aten::mul.out')]
        assert mutations and all(not where.startswith('host:') for _,where in mutations),mutations
        args.plan_only.write_text(json.dumps(dict(graphs=graphs,plans=plans,schedules=_C.take_program_schedules()),indent=2))
    elif measured:
        for counter in ('lazy_materialized','npu_adam_host_fills'):
            assert after[counter]==before[counter],(counter,before[counter],after[counter])
        calls=xdna_train.mapped_cpu_stats()
        for name in ('aten::add.rows','aten::add.rows_mixed','aten::mul.out','npu_conv3x3w.dw.unpack'):
            assert not calls.get(name,{}).get('calls',0),(name,calls.get(name))
        expected_updates=4 if args.source=='field' else 2
        updates=sum(after[k]-before[k] for k in ('npu_adam_params','npu_adam_flat_params'))
        assert updates==expected_updates,(updates,expected_updates)
        streams=[stream for record in records for stream in record['streams']]
        assert any(stream['family']=='conv3x3w' for stream in streams),'mutation used no NPU window stage'
    # Observers occur only after counters. Saved aliases must retain old values.
    difference=(parameter.cpu().view(torch.int16).int()-reference_p.view(torch.int16).int()).abs()
    assert not bool((difference>1).any()),('P',int(difference.max()))
    for actual,expected in ((moment,reference_m),(variance,reference_v),*observed):
        torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
    return records


xdna_train.set_npu_mode(0);run(False)
_C.take_program_schedules();xdna_train.set_npu_mode(2)
records=run(True)
if capture:capture.cleanup()
print(args.source,args.operation,'rank1' if args.rank1 else 'rank4','metadata/CPU PASS' if args.plan_only else
      'private NPU mutation rows, old aliases and strict optimizer state PASS',flush=True)
