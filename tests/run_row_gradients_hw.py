"""Completed canonical rows feed real flat/native G without host materialization."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),default='flat')
parser.add_argument('--view',action='store_true')
parser.add_argument('--read-rank',type=int,choices=(2,4),default=4)
parser.add_argument('--expression',choices=('identity','leaky'),default='identity')
parser.add_argument('--slope',type=float,default=.25)
parser.add_argument('--expression-depth',type=int,default=1)
parser.add_argument('--clone-inplace',action='store_true',help='clone each inplace activation, then consume final prologue in an identity conv')
parser.add_argument('--plan-only',type=Path)
args=parser.parse_args()
if args.expression_depth<1:parser.error('expression depth must be positive')
if args.clone_inplace and (args.expression!='leaky' or args.expression_depth<2 or args.slope!=.25):
    parser.error('clone-inplace requires leaky depth>=2 and slope .25 (BFP-exact identity-conv oracle)')
if args.read_rank!=4 and (args.case!='flat' or not args.view):
    parser.error('rank-changing read requires the flat bounded-view case')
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
shape=(2,65,3,5) if args.case=='flat' else (128,128,3,3)
if args.view:shape=(2,195,3,5) if args.case=='flat' else (128,195,3,3)

def gradient_expression(value,slope=None):
    if args.expression=='leaky':
        for _ in range(args.expression_depth):
            if args.clone_inplace:value=value.clone()
            value=F.leaky_relu(value,args.slope if slope is None else slope,inplace=args.clone_inplace)
    if args.clone_inplace:
        # Last activation must remain a single prologue of this conv rather
        # than become an optimizer-demand copy. Clone above preserves every
        # observed source root and mirrors the inplace+clone planner case.
        value=F.conv2d(value,weight if value.device.type=='xdna' else identity_weight)
    return value


def read_rows(value):
    if args.read_rank==2:
        # Storage coordinates of the actual 4D completed root, crossing the
        # C127/C128 physical-plane boundary without inventing a parent shape.
        return value.as_strided((2,6),(195*3*5,3),127*3*5+1)
    if not args.view:return value
    return value[:,127:129,:,::2] if args.case=='flat' else value[:,63:191]

index=torch.arange(torch.Size(shape).numel()).reshape(shape)
initial=read_rows((.75+(index%8).float()/32).bfloat16()).contiguous()
refs=([torch.full((17,),.875,dtype=torch.bfloat16)] if args.case=='flat' else [])+[initial]
rm=[torch.zeros_like(v) for v in refs]
rv=[torch.zeros_like(v) for v in refs]
ps=[v.to('xdna') for v in refs]
ms=[v.to('xdna') for v in rm]
vs=[v.to('xdna') for v in rv]
identity_weight=torch.eye(shape[1],dtype=torch.bfloat16).reshape(shape[1],shape[1],1,1)
weight=identity_weight.to('xdna')
canonical=torch.full((17,),.125,dtype=torch.bfloat16)

def update(p,g,m,v,step):
    torch._fused_adam_(p,g,m,v,[],[torch.tensor(float(step)) for _ in p],
        lr=.125,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)

# Learn the actual source/optimizer schemas before measuring their first NPU call.
xdna_train.set_npu_mode(0)
warm=F.conv2d(torch.full(shape,.25,dtype=torch.bfloat16).to('xdna'),weight)
wp=[v.to('xdna') for v in refs]
update(wp,([canonical.to('xdna')] if args.case=='flat' else [])+[read_rows(gradient_expression(warm))],
       [v.to('xdna') for v in rm],[v.to('xdna') for v in rv],1)
xdna_train.synchronize()
xdna_train.set_npu_mode(2)
_C.record_program_streams(True)
if args.clone_inplace:_C.reset_fallback_stats()
before=xdna_train.allocator_stats()
observed=[]
for step in (1,2):
    # Multiples of 1/64 with |x|<=.5 survive the source conv's shared-exponent
    # BFP conversion exactly; the CPU oracle must not emulate that converter.
    # With .25, all-negative values retain the same relative exponent after
    # every round, so the final identity conv introduces no BFP quantization.
    values=[-9,-13,-21,-26,-32,0] if args.clone_inplace else [-9,-13,-21,-26,-32,0,8,16,32]
    pattern=torch.tensor(values,dtype=torch.float32)/64
    expected=pattern[(index+step)%len(pattern)].bfloat16() if args.expression=='leaky' else (.125+(index%8).float()/32+step/32).bfloat16()
    if args.expression=='leaky' and args.slope==.2:
        exact=read_rows(gradient_expression(expected))
        broken=read_rows(gradient_expression(expected,float(torch.tensor(args.slope).bfloat16())))
        differences=int((exact!=broken).sum())
        assert differences>0,(args.case,step,'fixture cannot detect BF16-rounded slope')
        print('FP32 slope discriminating root values',step,differences,flush=True)
    x=expected.to('xdna')
    start=xdna_train.allocator_stats()
    source=F.conv2d(x,weight)
    expression=gradient_expression(source)
    gradient=read_rows(expression)
    gradients=([canonical.to('xdna')] if args.case=='flat' else [])+[gradient]
    update(ps,gradients,ms,vs,step)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    update(refs,([canonical] if args.case=='flat' else [])+[read_rows(gradient_expression(expected)).contiguous()],rm,rv,step)
    if not args.plan_only:
        assert after['lazy_materialized']==start['lazy_materialized'],(args.case,step,'gradient materialized')
        assert after['npu_adam_host_fills']==start['npu_adam_host_fills'],(args.case,step,'state host fill')
        updates=sum(after[k]-start[k] for k in ('npu_adam_params','npu_adam_flat_params'))
        assert updates==len(ps),(args.case,step,updates)
    observed.append((source,expected))
    if args.expression!='identity':observed.append((expression,gradient_expression(expected)))
records=_C.record_program_streams(False)
after=xdna_train.allocator_stats()
if args.plan_only:
    schedules=_C.take_program_schedules()
    assert schedules,'missing source/optimizer schedules'
    if args.expression!='identity':
        copies=sum('window/engine/combine' in kernel['capabilities'] for schedule in schedules for kernel in schedule)
        scalar=torch.tensor(args.slope,dtype=torch.float32)
        exact=bool(scalar.isfinite()) and (float(scalar.bfloat16())==float(scalar) or abs(float(scalar))>=torch.finfo(torch.float32).tiny) and float(scalar)<=1
        materialized_depth=args.expression_depth-int(args.clone_inplace)
        assert copies==(2*materialized_depth*((shape[1]+127)//128) if exact else 0),(args.case,'declared activation copies',copies)
    for key in ('npu_adam_params','npu_adam_flat_params','selected_program_submissions','weight_update_submissions'):
        assert after.get(key,0)==before.get(key,0),(key,before.get(key),after.get(key))
    assert not records,'metadata capture submitted NPU work'
    args.plan_only.write_text(json.dumps(schedules,indent=2))
else:
    if args.clone_inplace:
        fallbacks=_C.fallback_stats()
        assert not any('leaky_relu_' in name for name in fallbacks),('inplace activation fell back',fallbacks)
    streams=[s for record in records for s in record['streams']]
    finishes=[s for s in streams if s['key'].startswith('parameter_pack:row_gradient_') and '_finish0' in s['key']]
    windows=(initial.numel()+8191)//8192
    assert len(finishes)==2*windows,(args.case,'row G transfers',len(finishes))
    if args.expression!='identity':
        assert any('_l256' in s['key'] for s in streams),'missing activation copy stage'
    if args.clone_inplace:
        copies=sum('_l256' in s['key'] for s in streams)
        assert copies==2*(args.expression_depth-1)*((shape[1]+127)//128),('unexpected extra activation pass',copies)
for p,ref in zip(ps,refs):
    difference=(p.cpu().view(torch.int16).int()-ref.view(torch.int16).int()).abs()
    assert not bool((difference>1).any()),(args.case,'P',int(difference.max()))
for value,ref in zip(ms+vs,rm+rv):torch.testing.assert_close(value.cpu(),ref,rtol=0,atol=0)
for value,ref in observed:torch.testing.assert_close(value.cpu(),ref,rtol=0,atol=0)
print(args.case,'ROW GRADIENT METADATA/CPU PASS' if args.plan_only else 'ROW GRADIENT G/P/M/V PASS',flush=True)
