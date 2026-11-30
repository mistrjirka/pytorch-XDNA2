"""Stamped P/M/V fields feed optimizer G without a CPU field read."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),default='flat')
parser.add_argument('--order',choices=('same','flat_to_native','native_to_flat'),default='same')
parser.add_argument('--view',action='store_true')
parser.add_argument('--read-rank',type=int,choices=(4,5),default=4)
parser.add_argument('--expression',choices=('identity','leaky'),default='identity')
parser.add_argument('--slope',type=float,default=.25)
parser.add_argument('--expression-depth',type=int,default=1)
parser.add_argument('--plan-only',type=Path)
parser.add_argument('--ready-source-capture',action='store_true')
args=parser.parse_args()
if args.expression_depth<1:parser.error('expression depth must be positive')
if args.read_rank!=4 and (args.case!='flat' or not args.view or args.order!='same'):
    parser.error('rank-changing read requires the flat bounded-view case')
if args.ready_source_capture and not args.plan_only:
    parser.error('ready-source capture requires a plan output')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
xdna_train.set_npu_mode(2)
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    def disable_consumer_compilation():
        _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
    if not args.ready_source_capture:disable_consumer_compilation()

shape=(1025,) if args.case=='flat' else (128,128,3,3)
if args.order!='same':
    if (args.order=='flat_to_native')!=(args.case=='native'):parser.error('gradient order must match the destination case')
    shape=(128,128,3,3) if args.case=='native' else (128*128*9,)
source_shape=shape if args.order=='same' else ((128*128*9,) if args.case=='native' else (128,128,3,3))
if args.view:
    if args.order!='same':parser.error('bounded field reads use their actual source order')
    source_shape=(2,4,4,5) if args.case=='flat' else (128,256,3,3)
    shape=((2,1,2,2,2) if args.read_rank==5 else (2,2,2,2)) if args.case=='flat' else (128,128,3,3)

if args.expression!='identity' and not args.view:parser.error('field expressions require the four-dimensional view case')


def gradient_expression(value,slope=None):
    if args.expression=='leaky':
        for _ in range(args.expression_depth):value=F.leaky_relu(value,args.slope if slope is None else slope)
    return value


def read_field(value):
    if args.read_rank==5:
        # Keep the typed 4D field root; rank5 describes only this read and its
        # matching flat target parameter, with a real read-only zero stride.
        return value.as_strided((2,1,2,2,2),(80,0,20,10,2),21)
    if not args.view:return value
    return value[:,1:3,::2,1:5:2] if args.case=='flat' else value[:,63:191]

index=torch.arange(torch.Size(source_shape).numel()).reshape(source_shape)
pattern=((index%11-5).float()/16).bfloat16()
# Keep the unused member away from cancellation so its exact stability check
# detects writes, not the optimizer's allowed near-zero P rounding difference.
source_refs=[(pattern+.75).bfloat16(),(pattern+.5).bfloat16()]
source_m=[torch.zeros_like(pattern) for _ in source_refs]
source_v=[torch.zeros_like(pattern) for _ in source_refs]
sources=[v.to('xdna') for v in source_refs]
ms=[v.to('xdna') for v in source_m]
vs=[v.to('xdna') for v in source_v]
target_refs=[(read_field(pattern)+value).bfloat16().reshape(shape).contiguous() for value in (.25,.5,.75)]
target_m=[torch.zeros_like(value) for value in target_refs]
target_v=[torch.zeros_like(value) for value in target_refs]
targets=[v.to('xdna') for v in target_refs]
tm=[v.to('xdna') for v in target_m]
tv=[v.to('xdna') for v in target_v]
g=((index%5-2).float()/8).bfloat16()
if args.expression=='leaky' and args.slope==.2:
    # Adam's first M is G/2. Non-power-of-two values distinguish the FP32
    # slope on the selected M field; keep the legacy .25 fixture unchanged.
    g=(torch.tensor([-9,-13,0,13,26],dtype=torch.float32)/64)[index%5].bfloat16()

def update(p,grad,m,v,step):
    torch._fused_adam_(p,grad,m,v,[],[torch.tensor(float(step)) for _ in p],
        lr=.125,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)

if args.expression!='identity':
    xdna_train.set_npu_mode(0)
    gradient_expression(pattern.to('xdna')).cpu()
    xdna_train.synchronize()
    xdna_train.set_npu_mode(2)
_C.record_program_streams(True)
before=xdna_train.allocator_stats()
update(sources,[g.to('xdna'),(-g).to('xdna')],ms,vs,1)
xdna_train.synchronize()
update(source_refs,[g,-g],source_m,source_v,1)
setup_schedules=[]
if args.ready_source_capture:
    setup=xdna_train.allocator_stats()
    updates=sum(setup[k]-before[k] for k in ('npu_adam_params','npu_adam_flat_params'))
    assert updates==2,('source setup did not create real device fields',updates)
    assert _C.record_program_streams(False),'source setup did not submit device work'
    setup_schedules=_C.take_program_schedules()
    assert setup_schedules,'missing actual source setup schedule'
    disable_consumer_compilation()
    _C.record_program_streams(True)
    before=xdna_train.allocator_stats()
# The flat source is the second member, so its field starts beyond chunk0.
field_start=xdna_train.allocator_stats()
fields=[read_field(value) for value in (sources[1],ms[1],vs[1])]
field_refs=[read_field(value) for value in (source_refs[1],source_m[1],source_v[1])]
if args.order!='same':
    fields=[value.reshape(shape) for value in fields]
    field_refs=[value.reshape(shape) for value in field_refs]
if not args.plan_only:
    assert xdna_train.allocator_stats()['npu_adam_host_fills']==field_start['npu_adam_host_fills'],'field view crossed CPU'
for step,order in ((1,(0,1,2)),(2,(2,0,1))):
    start=xdna_train.allocator_stats()
    gradients=fields if args.expression=='identity' else [read_field(gradient_expression(value)) for value in (sources[1],ms[1],vs[1])]
    references=field_refs if args.expression=='identity' else [read_field(gradient_expression(value)) for value in (source_refs[1],source_m[1],source_v[1])]
    if args.expression=='leaky' and args.slope==.2:
        broken=[read_field(gradient_expression(value,float(torch.tensor(args.slope).bfloat16()))) for value in (source_refs[1],source_m[1],source_v[1])]
        differences=sum(int((a!=b).sum()) for a,b in zip(references,broken))
        assert differences>0,(args.case,step,'fixture cannot detect BF16-rounded slope')
        print('FP32 slope discriminating field values',step,differences,flush=True)
    update(targets,[gradients[i] for i in order],tm,tv,step)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    update(target_refs,[references[i].contiguous().clone() for i in order],target_m,target_v,step)
    if not args.plan_only:
        assert after['npu_adam_host_fills']==start['npu_adam_host_fills'],(args.case,step,'gradient crossed CPU')
        if args.expression!='identity':
            assert after['lazy_materialized']==start['lazy_materialized'],(args.case,step,'expression materialized on CPU')
        updates=sum(after[k]-start[k] for k in ('npu_adam_params','npu_adam_flat_params'))
        assert updates==3,(args.case,step,updates)
records=_C.record_program_streams(False)
after=xdna_train.allocator_stats()
if args.plan_only:
    schedules=_C.take_program_schedules()
    assert schedules,'missing actual optimizer schedules'
    if args.expression!='identity':
        copies=sum('window/engine/combine' in kernel['capabilities'] for schedule in schedules for kernel in schedule)
        assert copies==6*args.expression_depth*((source_shape[1]+127)//128),(args.case,'declared activation copies',copies)
    for key in ('npu_adam_params','npu_adam_flat_params','selected_program_submissions','weight_update_submissions'):
        assert after.get(key,0)==before.get(key,0),(key,before.get(key),after.get(key))
    assert not records,'metadata capture submitted NPU work'
    args.plan_only.write_text(json.dumps(setup_schedules+schedules,indent=2))
else:
    streams=[s for record in records for s in record['streams']]
    prefix='parameter_pack:row_gradient_' if args.expression!='identity' else ('parameter_pack:gradient_v' if args.order=='same' and not args.view else 'parameter_pack:field_gradient_v')
    assert any(s['key'].startswith(prefix) for s in streams),'missing real G format transfer'
    if args.expression!='identity':
        assert any('_l256' in s['key'] for s in streams),'missing activation copy stage'

for actual,expected in zip(targets,target_refs):
    difference=(actual.cpu().view(torch.int16).int()-expected.view(torch.int16).int()).abs()
    assert not bool((difference>1).any()),(args.case,'P',int(difference.max()))
for actual,expected in zip(tm+tv,target_m+target_v):
    torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
for actual,expected in zip(sources+ms+vs,source_refs+source_m+source_v):
    torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
print(args.case,'FIELD GRADIENT METADATA/CPU PASS' if args.plan_only else 'FIELD GRADIENT G/P/M/V PASS',flush=True)
