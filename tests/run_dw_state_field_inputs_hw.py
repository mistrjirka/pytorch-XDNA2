"""dW captures future field inputs before their owner is updated or released."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import weakref

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_LAZY_GRAPH']='1'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
# Hold the real deferred job across another flush. This is a lifetime stress
# condition, not the backend default or a second scheduling policy.
os.environ['XDNA_ASYNC_DW']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),default='flat')
parser.add_argument('--kernel',type=int,choices=(1,3,4,5),default=3)
parser.add_argument('--channels',type=int,choices=(3,64,65))
parser.add_argument('--transposed',action='store_true')
parser.add_argument('--stride',type=int,choices=(1,2),default=1)
parser.add_argument('--plan-only',type=Path)
args=parser.parse_args()
if args.kernel==4 and args.stride!=2:parser.error('four-tap fixture requires stride2')
if args.transposed and (args.kernel!=4 or args.stride!=2):parser.error('transposed fixture requires kernel4 stride2')
if args.case=='native' and args.channels is not None:parser.error('channels applies only to the flat fixture')
if args.channels is None:args.channels=3 if args.kernel==5 else 64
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
shape=(128,128,3,3) if args.case=='native' else (2,args.channels,4,4) if args.stride==2 or args.kernel==5 else (2,args.channels,2,2)
refs=[torch.full(shape,.5,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16)]
if args.stride==2 or args.kernel==5:
    y=torch.arange(shape[2]).reshape(1,1,-1,1)%2
    x=torch.arange(shape[3]).reshape(1,1,1,-1)%2
    refs[0]=(.5+.25*y+.125*x).expand(shape).clone().bfloat16()
values=[t.to('xdna') for t in refs]
first_gradient=torch.full(shape,.25,dtype=torch.bfloat16)
first_g=first_gradient.to('xdna')
options=dict(lr=.125,beta1=.5,beta2=.5,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
def backward(gradient,input,weight):
    padding=1 if args.kernel==4 else args.kernel//2
    return torch.ops.aten.convolution_backward(gradient,input,weight,None,[args.stride]*2,[padding]*2,[1,1],args.transposed,[0,0],1,[False,True,False])[1]
def field_image(tensor):
    # Native state stays 3x3. Read views never invent a new state root.
    if args.case=='native' and args.kernel==5:return tensor[:,63:65,:,:]
    return tensor[:,:,:2,:2] if args.case=='native' and args.kernel in (3,4) and args.stride==2 else tensor
def sampled_field(tensor):
    image=field_image(tensor)
    return image[:,:,::2,::2] if args.stride==2 else image
def field_input(tensors):
    return sampled_field(tensors[0]) if args.transposed else field_image(tensors[0])
def field_gradient(tensors):
    return field_image(tensors[1]) if args.transposed else sampled_field(tensors[1])
def calls(name):return xdna_train.mapped_cpu_stats().get(name,{}).get('calls',0)
def updates(stats):return stats['npu_adam_params']+stats['npu_adam_flat_params']
def no_host_fields(before,after,packed):
    assert after['npu_adam_host_fills']==before['npu_adam_host_fills'],'dW field crossed CPU'
    assert after['lazy_materialized']==before['lazy_materialized'],'dW field materialized on CPU'
    assert calls('npu_conv3x3w.dw.pack')==packed,'dW field was host packed'

channels=(field_input(refs).size(1),field_gradient(refs).size(1))
weight_channels=channels if args.transposed else tuple(reversed(channels))
weight=torch.zeros((*weight_channels,args.kernel,args.kernel),dtype=torch.bfloat16)
w=weight.to('xdna')
torch._fused_adam_([refs[0]],[first_gradient],[refs[1]],[refs[2]],[],[torch.tensor(1.)],**options)
wanted=backward(field_gradient(refs),field_input(refs),weight)
_C.take_program_schedules()
_C.record_program_streams(True)
_C.record_submissions(True)
before=xdna_train.allocator_stats()
packed=calls('npu_conv3x3w.dw.pack')
torch._fused_adam_([values[0]],[first_g],[values[1]],[values[2]],[],[torch.tensor(1.)],**options)
gradient=backward(field_gradient(values),field_input(values),w)
assert updates(xdna_train.allocator_stats())==updates(before),'dW recording executed its future writer'
xdna_train.synchronize()
after=xdna_train.allocator_stats()
records=_C.record_program_streams(False)
submissions=_C.record_submissions(False)
if args.plan_only:
    assert updates(after)==updates(before) and not submissions,'metadata capture dispatched NPU work'
    schedules=[s for s in _C.take_program_schedules() if s]
    dw=[s for s in schedules if any('dw' in item['capabilities'] for item in s)]
    assert len(dw)==1,schedules
    index=next(i for i,item in enumerate(dw[0]) if 'dw' in item['capabilities'])
    assert sum('parameter_pack' in item['capabilities'] for item in dw[0][:index])==3,dw
    args.plan_only.write_text(json.dumps({'schedules':schedules},indent=2))
    torch.testing.assert_close(gradient.cpu(),wanted,rtol=0,atol=0)
    capture.cleanup()
    print(args.case,args.kernel,'dW registration metadata, zero NPU dispatch',flush=True)
else:
    assert updates(after)-updates(before)==1,'source writer did not run on NPU'
    no_host_fields(before,after,packed)
    streams=[stream for record in records for stream in record['streams']]
    finishes=[s for s in streams if s['key'].startswith('parameter_pack:rows_') and '_finish0' in s['key']]
    assert len(finishes)>=2,'dW did not capture both field inputs at registration'
    assert not any(s['key'].startswith('dw:') for s in streams),'dW did not stay deferred'
    assert calls('npu_conv3x3w.dw.run')==0,'dW ran before the lifetime stress'
    second_gradient=torch.full(shape,.5,dtype=torch.bfloat16)
    second_g=second_gradient.to('xdna')
    second_options={**options,'beta1':0.,'beta2':0.}
    torch._fused_adam_([refs[0]],[second_gradient],[refs[1]],[refs[2]],[],[torch.tensor(2.)],**second_options)
    torch._fused_adam_([values[0]],[second_g],[values[1]],[values[2]],[],[torch.tensor(2.)],**second_options)
    xdna_train.synchronize()
    overwritten=xdna_train.allocator_stats()
    assert updates(overwritten)-updates(before)==2,'second source update did not run on NPU'
    no_host_fields(before,overwritten,packed)
    assert calls('npu_conv3x3w.dw.run')==0,'unrelated optimizer claimed the retained dW'
    for actual,expected in zip(values,refs):torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
    del actual
    owners=[weakref.ref(t) for t in values]
    del values
    assert all(owner() is None for owner in owners),'dW retains original field tensors'
    assert calls('npu_conv3x3w.dw.run')==0,'observing or releasing a field ran its old dW'
    before_read=xdna_train.allocator_stats()
    _C.record_program_streams(True)
    torch.testing.assert_close(gradient.cpu(),wanted,rtol=0,atol=0)
    finished=_C.record_program_streams(False)
    assert any(s['key'].startswith('dw:') for record in finished for s in record['streams']),'saved dW did not run on NPU'
    assert calls('npu_conv3x3w.dw.run')==1,'saved dW was not dispatched exactly once'
    no_host_fields(before_read,xdna_train.allocator_stats(),packed)
    torch.testing.assert_close(gradient.cpu(),wanted,rtol=0,atol=0)
    assert calls('npu_conv3x3w.dw.run')==1,'repeated host read replayed dW'
    print(args.case,args.kernel,'future fields -> registration rows -> overwrite/release -> exact deferred dW, zero host packs',flush=True)
