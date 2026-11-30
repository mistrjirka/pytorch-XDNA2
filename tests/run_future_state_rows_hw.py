"""A first optimizer update supplies field rows later in the same flush."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_LAZY_GRAPH']='1'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),default='flat')
parser.add_argument('--consumer',choices=('forward','dx','sigmoid','log_sigmoid','relu'),default='forward')
parser.add_argument('--expression',choices=('raw','leaky'),default='raw')
parser.add_argument('--view',choices=('whole','channel'),default='whole')
parser.add_argument('--plan-only',type=Path)
args=parser.parse_args()
if args.view=='channel' and args.consumer!='log_sigmoid' and not (args.consumer=='forward' and args.expression=='leaky'):
    parser.error('channel views require a saved-buffer or lazy-expression consumer')
if args.expression!='raw' and args.consumer!='forward':parser.error('future expressions use forward consumer prologues')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
xdna_train.set_npu_mode(2)
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(ROOT/'xdna_train/_designs'),['/bin/false'])
shape=(128,128,3,3) if args.case=='native' else ((2,4,2,2) if args.view=='channel' else (2,64,2,2))
saved=args.consumer in ('sigmoid','log_sigmoid','relu')
refs=[torch.full(shape,-.5 if args.expression=='leaky' else .0625 if saved else .5,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16)]
if args.view=='channel' and args.expression=='leaky':
    channels=torch.tensor([-.5,-.25,.125,.5],dtype=torch.bfloat16)[torch.arange(shape[1])%4]
    refs[0]=channels.reshape(1,-1,1,1).expand(shape).clone()
elif args.view=='channel':
    index=torch.arange(refs[0].numel()).reshape(shape)
    refs=[torch.where((index//(shape[2]*shape[3]))%3==0,.5,-.5).bfloat16(),
          ((index%8).float()/64).bfloat16(),((index%7).float()/128).bfloat16()]
values=[value.to('xdna') for value in refs]
def field_reads(tensors):
    if args.view=='whole':return tensors
    first=(63,31,95) if args.case=='native' else (1,0,2)
    return [value[:,channel:channel+2,:,:] for value,channel in zip(tensors,first)]
gradient=torch.full(shape,.25,dtype=torch.bfloat16)
g=gradient.to('xdna')
if args.consumer=='dx':
    weight=torch.eye(shape[1],dtype=torch.bfloat16).reshape(shape[1],shape[1],1,1).to('xdna')
    image=torch.ones(shape,dtype=torch.bfloat16).to('xdna')
elif args.consumer=='forward':
    channels=2 if args.view=='channel' else shape[1]
    weight=torch.full((1,channels,1,1),1/channels,dtype=torch.bfloat16).to('xdna')
arguments=dict(lr=.125,beta1=.5,beta2=.5,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
torch._fused_adam_([refs[0]],[gradient],[refs[1]],[refs[2]],[],[torch.tensor(1.)],**arguments)
chosen=(0,) if saved or args.case=='native' else (0,1,2)
field_count=3 if args.consumer=='log_sigmoid' else (2 if saved else len(chosen))
def saved_backward(tensors):
    if args.consumer=='sigmoid':return torch.ops.aten.sigmoid_backward(tensors[1],tensors[0])
    if args.consumer=='log_sigmoid':return torch.ops.aten.log_sigmoid_backward(tensors[1],tensors[0],tensors[2])
    return torch.ops.aten.threshold_backward(tensors[1],tensors[0],0)
wanted_saved=saved_backward(field_reads(refs)) if saved else None
_C.take_program_schedules()
_C.record_program_streams(True)
_C.record_submissions(True)
before=xdna_train.allocator_stats()
packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)
torch._fused_adam_([values[0]],[g],[values[1]],[values[2]],[],[torch.tensor(1.)],**arguments)
queued=xdna_train.allocator_stats()
assert queued['npu_adam_params']+queued['npu_adam_flat_params']==before['npu_adam_params']+before['npu_adam_flat_params'],\
    'optimizer executed before its future readers were recorded'
# No synchronization or read exists between the first state writer and readers.
if args.consumer=='dx':
    outputs=[torch.ops.aten.convolution_backward(values[role],image,weight,None,[1,1],[0,0],
             [1,1],False,[0,0],1,[True,False,False])[0] for role in chosen]
elif saved:
    reads=field_reads(values)
    viewed=xdna_train.allocator_stats()
    assert viewed['npu_adam_params']+viewed['npu_adam_flat_params']==before['npu_adam_params']+before['npu_adam_flat_params'],\
        'field view creation executed its future writer'
    outputs=[saved_backward(reads)]
else:
    sources=field_reads(values) if args.expression=='leaky' else values
    reads=[F.leaky_relu(sources[role],negative_slope=.25) if args.expression=='leaky' else sources[role] for role in chosen]
    declared=xdna_train.allocator_stats()
    assert declared['npu_adam_params']+declared['npu_adam_flat_params']==before['npu_adam_params']+before['npu_adam_flat_params'],\
        'expression creation executed its future field writer'
    outputs=[F.conv2d(value,weight) for value in reads]
xdna_train.synchronize()
after=xdna_train.allocator_stats()
records=_C.record_program_streams(False)
submissions=_C.record_submissions(False)
updates=after['npu_adam_params']+after['npu_adam_flat_params']-before['npu_adam_params']-before['npu_adam_flat_params']
if args.plan_only:
    assert updates==0 and not submissions,'metadata capture dispatched NPU work'
    schedules=[schedule for schedule in _C.take_program_schedules() if schedule]
    complete=[schedule for schedule in schedules if any(cap.startswith('window/engine/')
              for item in schedule for cap in item['capabilities'])]
    assert complete,schedules
    # The optimizer already declares one optional output pack. Every field
    # consumer must add its own prefix before the source exists physically.
    assert any(sum('parameter_pack' in item['capabilities'] for item in schedule)>=field_count+1
               for schedule in complete),schedules
    args.plan_only.write_text(json.dumps({'schedules':schedules},indent=2))
else:
    assert updates==1,'first state update did not execute on NPU'
    chain='lazy_graph_chains' if args.consumer=='forward' else 'lazy_graph_backward_chains'
    assert after[chain]>before[chain],'future field consumers did not execute on NPU'
    assert after['lazy_materialized']==before['lazy_materialized'],'future fields materialized on CPU'
    assert after['npu_adam_host_fills']==before['npu_adam_host_fills'],'future state fields crossed CPU'
    assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)==packs,'future fields were host packed'
    streams=[stream for record in records for stream in record['streams']]
    finishes=[stream for stream in streams if stream['key'].startswith('parameter_pack:rows_') and '_finish0' in stream['key']]
    assert len(finishes)>=field_count,'future format declaration lost a field prefix'
for role,output in zip(chosen,outputs):
    wanted=wanted_saved if saved else (refs[role] if args.consumer=='dx' else
        F.leaky_relu(refs[role][:,:1],negative_slope=.25) if args.expression=='leaky' else refs[role][:,:1])
    if args.consumer=='forward' and args.view=='channel':
        source=F.leaky_relu(field_reads(refs)[role],negative_slope=.25)
        wanted=F.conv2d(source,torch.full((1,source.size(1),1,1),1/source.size(1),dtype=torch.bfloat16))
    torch.testing.assert_close(output.cpu(),wanted,rtol=0,atol=0)
for actual,wanted in zip(values,refs):torch.testing.assert_close(actual.cpu(),wanted,rtol=0,atol=0)
if capture:capture.cleanup()
print(args.case,args.consumer,args.view,args.expression,'future field metadata/CPU fallback' if args.plan_only else
      'first update -> declared field prefixes -> real NPU consumers, exact values, no host row pack',flush=True)
