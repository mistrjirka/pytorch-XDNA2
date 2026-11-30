"""Whole-root P/M/V order and role handoffs without internal host observation."""
import argparse,json,os,tempfile
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat_to_native','native_to_flat','native_to_native','roleswap'),default='flat_to_native')
parser.add_argument('--plan-only',type=Path)
parser.add_argument('--ready-source-capture',action='store_true')
parser.add_argument('--saved',action='store_true')
parser.add_argument('--require-affine-field',action='store_true')
parser.add_argument('--dump',type=Path)
args=parser.parse_args()
if args.ready_source_capture and not args.plan_only:parser.error('ready source capture requires --plan-only')
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from xdna_tools.design_sources import program_source_identity

torch.set_num_threads(4)
source_shape=(128,256,3,3) if args.case=='native_to_native' else (128,128,3,3)
values=torch.Size(source_shape).numel()
if args.case=='flat_to_native':source_shape=(values,)
target_shape=(values,) if args.case=='native_to_flat' else ((256,128,3,3) if args.case=='native_to_native' else (128,128,3,3))
index=torch.arange(values).reshape(source_shape)
reference=[(.75+(index%17-8).float()/64).bfloat16(),torch.zeros(source_shape,dtype=torch.bfloat16),torch.zeros(source_shape,dtype=torch.bfloat16)]
state=[v.to('xdna') for v in reference]
gradient=((index%7+(1 if args.case=='roleswap' else -3)).float()/16).bfloat16()

def update(tensors,g,step,lr):
    torch._fused_adam_([tensors[0]],[g],[tensors[1]],[tensors[2]],[],[torch.tensor(float(step))],
                      lr=lr,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)

capture=None
if args.plan_only:
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    def disable_compilation():
        _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
    if not args.ready_source_capture:disable_compilation()

xdna_train.set_npu_mode(2)
_C.record_program_streams(True)
setup_before=xdna_train.allocator_stats()
# lr=0 preserves source P exactly while producing nonzero independent M/V.
update(state,gradient.to('xdna'),1,0.)
xdna_train.synchronize();update(reference,gradient,1,0.)
setup_records=_C.record_program_streams(False)
setup_schedules=_C.take_program_schedules()
if args.ready_source_capture:
    setup_after=xdna_train.allocator_stats()
    assert sum(setup_after[k]-setup_before[k] for k in ('npu_adam_params','npu_adam_flat_params'))==1
    assert setup_records,'setup did not create an actual device field'
    disable_compilation()

saved=[]
if args.saved:
    # Actual lazy readers of all three old fields; no .cpu() before updates.
    image_shape=(128,256,3,3) if values==128*256*9 else (128,128,3,3)
    saved=[(F.leaky_relu(value.reshape(image_shape),.25),F.leaky_relu(expected.reshape(image_shape).clone(),.25))
           for value,expected in zip(state,reference)]
_C.record_program_streams(True)
for step in (2,3):
    # M/V swap uses positive moments so both variance interpretations remain
    # in Adam's real domain; P never feeds a moment oracle through its tolerance.
    roles=(0,2,1) if args.case=='roleswap' and step==2 else (0,1,2)
    inputs=[state[r].reshape(target_shape) for r in roles]
    expected=[reference[r].reshape(target_shape) for r in roles]
    g=gradient.reshape(target_shape).contiguous()
    start=xdna_train.allocator_stats()
    update(inputs,g.to('xdna'),step,.125)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    update(expected,g,step,.125)
    if not args.plan_only:
        for counter in ('npu_adam_host_fills','lazy_materialized'):
            assert after[counter]==start[counter],(args.case,step,counter,start[counter],after[counter])
        assert sum(after[k]-start[k] for k in ('npu_adam_params','npu_adam_flat_params'))==1
records=setup_records+_C.record_program_streams(False)
schedules=setup_schedules+_C.take_program_schedules()
actual_state=[x.cpu() for x in state]
if args.dump:
    torch.save(dict(actual=actual_state,expected=reference,streams=records,schedules=schedules),args.dump)
if args.plan_only:
    consumer_records=records[len(setup_records):]
    assert not consumer_records,'no-dispatch consumer capture submitted work'
    if not args.ready_source_capture:assert not setup_records,'no-dispatch setup submitted work'
    args.plan_only.write_text(json.dumps(schedules,indent=2))
else:
    streams=[s for record in records for s in record['streams']]
    if args.require_affine_field or args.case=='roleswap':
        assert any(s['key'].startswith('parameter_pack:rowcopy_') for s in streams),'missing affine state field copy'
        assert not any(s['key'].startswith('parameter_pack:field_gradient_') for s in streams),'unexpected gather for equal-order state'
    else:
        assert any(s['key'].startswith('parameter_pack:field_gradient_') and '_b0_' in s['key'] for s in streams),'missing exact BF16 state capture'
    assert any(s['key'].startswith('adam:param_n') for s in streams),'missing captured-state application'
for i,(actual,expected) in enumerate(zip(actual_state,reference)):
    if i==0:
        delta=(actual.view(torch.int16).int()-expected.view(torch.int16).int()).abs()
        assert not bool((delta>1).any()),(args.case,i,int(delta.max()))
    else:torch.testing.assert_close(actual,expected,rtol=0,atol=0)
for actual,expected in saved:torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
print(args.case,'STATE ORDER METADATA/CPU PASS' if args.plan_only else 'STATE ORDER P/M/V PASS',flush=True)
