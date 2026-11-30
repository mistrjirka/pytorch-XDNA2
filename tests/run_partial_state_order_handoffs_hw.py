"""Writable selected P/M/V: private update, full-root overlay and saved aliases.

Root-owned hardware/ready-source metadata fixture; importing this file runs it.
"""
import argparse,json,os,tempfile
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),required=True)
capture_mode=parser.add_mutually_exclusive_group()
capture_mode.add_argument('--plan-only',type=Path,help='capture consumers after real completed setup')
capture_mode.add_argument('--setup-plan-only',type=Path,help='zero-dispatch false-compiler bootstrap schedule only')
capture_mode.add_argument('--root-consumer-plan-only',type=Path,help='run real setup AND partial updates, then false-compiler capture only whole-root weight consumers')
parser.add_argument('--root-consumer',choices=('none','forward','dx','both'),default='none')
parser.add_argument('--records',type=Path)
args=parser.parse_args()
if args.root_consumer_plan_only and args.root_consumer=='none':
    parser.error('--root-consumer-plan-only requires --root-consumer forward|dx|both')
if args.plan_only and args.root_consumer!='none':
    parser.error('--plan-only does not establish real partial updates; use --root-consumer-plan-only')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from xdna_tools.design_sources import program_source_identity
from npu_tolerance import within

torch.set_num_threads(4)
shape=(4096,) if args.case=='flat' else (128,256,3,3)
index=torch.arange(torch.Size(shape).numel()).reshape(shape)
reference=[(.75+(index%17-8).float()/64).bfloat16(),torch.zeros(shape,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16)]
state=[v.to('xdna') for v in reference]
initial_gradient=((index%7-3).float()/16).bfloat16()
def update(tensors,g,step,lr):
    torch._fused_adam_([tensors[0]],[g],[tensors[1]],[tensors[2]],[],[torch.tensor(float(step))],
                      lr=lr,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
xdna_train.set_npu_mode(2)
if args.setup_plan_only:
    args.setup_plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.setup_plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
_C.record_program_streams(True)
update(state,initial_gradient.to('xdna'),1,0.)
xdna_train.synchronize();update(reference,initial_gradient,1,0.)
setup_records=_C.record_program_streams(False)
setup_schedules=_C.take_program_schedules()
if args.setup_plan_only:
    assert not setup_records,'zero-dispatch bootstrap capture submitted work'
    args.setup_plan_only.write_text(json.dumps(setup_schedules,indent=2))
    print(args.case,'PARTIAL STATE BOOTSTRAP METADATA CAPTURE',flush=True)
    raise SystemExit(0)
assert setup_records,'fixture requires actual completed device field roots'
initial_parameter=reference[0].clone()
if args.plan_only:
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
image_shape=(1,128,4,8) if args.case=='flat' else shape
saved=[(F.leaky_relu(value.reshape(image_shape),.25),F.leaky_relu(expected.reshape(image_shape).clone(),.25))
       for value,expected in zip(state,reference)]
def selected(roots):
    if args.case=='flat':return [root.as_strided((129,),(3,),offset) for root,offset in zip(roots,(7,19,37))]
    return [root[:,offset:offset+128,:,:] for root,offset in zip(roots,(32,64,96))]
mask=[torch.zeros(shape,dtype=torch.bool) for _ in range(3)]
for value in selected(mask):value.fill_(True)
_C.record_program_streams(True)
for step in (2,3):
    actual=selected(state);views=selected(reference)
    expected=[value.clone().contiguous() for value in views]
    g=((torch.arange(expected[0].numel()).reshape(expected[0].shape)%11-5).float()/32).bfloat16()
    device_g=g.to('xdna')
    before=xdna_train.allocator_stats()
    update(actual,device_g,step,.125)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    update(expected,g,step,.125)
    for view,value in zip(views,expected):view.copy_(value)
    if not args.plan_only:
        for counter in ('npu_adam_host_fills','lazy_materialized'):
            assert before[counter]==after[counter],(args.case,step,counter,before[counter],after[counter])
        assert sum(after[k]-before[k] for k in ('npu_adam_params','npu_adam_flat_params'))==1
records=setup_records+_C.record_program_streams(False)
schedules=setup_schedules+_C.take_program_schedules()
consumer_outputs=[]
consumer_stats=[]
consumer_records=[]
if args.root_consumer!='none':
    weight_shape=(64,64,1,1) if args.case=='flat' else shape
    cout,cin,kernel,_=weight_shape
    padding=kernel//2
    weight=state[0].reshape(weight_shape)
    expected_weight=reference[0].reshape(weight_shape)
    stale_weight=initial_parameter.reshape(weight_shape)
    # Exact sparse BFP-friendly probes concentrate signal on changed weights:
    # flat P[7] is selected; native CI32 is the first selected P channel.
    # dX's one output-channel impulse probes changed AND untouched root words.
    x=torch.zeros((1,cin,4,4),dtype=torch.bfloat16)
    x[0,7 if args.case=='flat' else 32,1,1]=1
    dy=torch.zeros((1,cout,4,4),dtype=torch.bfloat16);dy[0,0,1,1]=1
    device_x=x.to('xdna');device_dy=dy.to('xdna')
    if args.root_consumer_plan_only:
        args.root_consumer_plan_only.parent.mkdir(parents=True,exist_ok=True)
        capture=tempfile.TemporaryDirectory(dir=args.root_consumer_plan_only.parent)
        _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
    def backward(g,input,w):
        return torch.ops.aten.convolution_backward(g,input,w,None,[1,1],[padding,padding],
            [1,1],False,[0,0],1,[True,False,False])[0]
    _C.record_program_streams(True)
    try:
        for direction in (('F','D') if args.root_consumer=='both' else ('F',) if args.root_consumer=='forward' else ('D',)):
            before=xdna_train.allocator_stats()
            output=F.conv2d(device_x,weight,padding=padding) if direction=='F' else backward(device_dy,device_x,weight)
            xdna_train.synchronize()
            after=xdna_train.allocator_stats()
            consumer_stats.append((direction,before,after))
            # No CPU observation of a device root/output before ALL consumer
            # submissions and their strict host-boundary snapshots complete.
            consumer_outputs.append((direction,output))
    finally:
        consumer_records=_C.record_program_streams(False)
        consumer_schedules=_C.take_program_schedules()
        records+=consumer_records;schedules+=consumer_schedules
        if args.records:args.records.write_text(json.dumps(records,indent=2))
        if args.root_consumer_plan_only:
            args.root_consumer_plan_only.write_text(json.dumps(consumer_schedules,indent=2))
    if args.root_consumer_plan_only:
        assert not consumer_records,'no-dispatch whole-root weight capture submitted work'
    else:
        for direction,before,after in consumer_stats:
            for counter in ('npu_adam_host_fills','lazy_materialized'):
                assert before[counter]==after[counter],(args.case,'root consumer',direction,counter,before[counter],after[counter])
            counter='npu_adam_f_reads' if direction=='F' else 'npu_adam_d_reads'
            assert after[counter]>before[counter],(args.case,direction,'no device weight objects')
        for direction,output in consumer_outputs:
            if direction=='F':
                bf=F.conv2d(x,expected_weight,padding=padding)
                fp=F.conv2d(x.float(),expected_weight.float(),padding=padding)
                stale=F.conv2d(x,stale_weight,padding=padding)
                changed=mask[0].reshape(weight_shape).flatten(1).any(1)
                got=output.cpu()
                checks=(('whole',got,bf,fp,stale),('changed channels',got[:,changed],bf[:,changed],fp[:,changed],stale[:,changed]))
            else:
                bf=backward(dy,x,expected_weight)
                fp=backward(dy.float(),x.float(),expected_weight.float())
                stale=backward(dy,x,stale_weight)
                checks=(('whole',output.cpu(),bf,fp,stale),)
            discriminates=False
            for label,got,bf,fp,stale in checks:
                ok,error,bound=within(got,bf,fp)
                assert ok,(args.case,direction,label,error,bound)
                discriminates|=not within(stale,bf,fp)[0]
            assert discriminates,(args.case,direction,'probe does not distinguish pre-partial stale weights')
if args.records:args.records.write_text(json.dumps(records,indent=2))
if args.plan_only:
    assert len(records)==len(setup_records),'no-dispatch selected consumer capture submitted work'
    args.plan_only.write_text(json.dumps(schedules,indent=2))
else:
    streams=[s for record in records for s in record['streams']]
    assert any('_oh' in s['key'] and '_b0_' in s['key'] for s in streams),'missing complete-root overlay'
    for role,(value,expected,changed) in enumerate(zip(state,reference,mask)):
        observed=value.cpu()
        # M/V and untouched P must retain exact BF16 bits. Selected P <=1 ULP.
        if role==0:
            torch.testing.assert_close(observed.view(torch.int16)[~changed],expected.view(torch.int16)[~changed],rtol=0,atol=0)
            delta=(observed.view(torch.int16)[changed].int()-expected.view(torch.int16)[changed].int()).abs()
            assert not bool((delta>1).any()),(args.case,'P',int(delta.max()))
        else:torch.testing.assert_close(observed.view(torch.int16),expected.view(torch.int16),rtol=0,atol=0)
    for value,expected in saved:torch.testing.assert_close(value.cpu(),expected,rtol=0,atol=0)
print(args.case,'PARTIAL STATE METADATA CAPTURE' if args.plan_only else 'PARTIAL STATE FULL ROOT P/M/V PASS',flush=True)
if args.root_consumer!='none':
    print(args.case,'WHOLE ROOT WEIGHT METADATA CAPTURE' if args.root_consumer_plan_only else 'WHOLE ROOT WEIGHT '+args.root_consumer+' PASS',flush=True)
