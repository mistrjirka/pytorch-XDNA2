"""Small real-field norm checks for zero, singleton and FP32 range boundaries."""
import argparse,json,os,tempfile
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plan-only',type=Path)
parser.add_argument('--case',help='Run one numeric boundary; default runs all.')
args=parser.parse_args()
import torch
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
capture=None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])

cases={
    'zeros':[0.,0.],
    'singleton_large':[-2.**66],
    'singleton_small':[-2.**-100],
    'subnormal_squares':[2.**-66,-2.**-66],
    'fold_subnormal_partial':[2.**-66]*259,
    'underflow_squares':[2.**-100,-2.**-100],
    'overflow_squares':[2.**66,-2.**66],
    'nan':[float('nan'),float('nan')],
}
if args.case:
    if args.case not in cases:parser.error('unknown numeric boundary: '+args.case)
    cases={args.case:cases[args.case]}

def run(measured):
    observations=[];records=[]
    for name,values in cases.items():
        if measured:_C.record_program_streams(True)
        reference=torch.tensor(values,dtype=torch.bfloat16)
        if name=='nan':
            # A bit-preserving uniform publisher avoids testing Adam's
            # unrelated nonfinite arithmetic before the norm sees its input.
            reference=reference.reshape(1,1,1,len(values))
            p=torch.full(reference.shape,float('nan'),dtype=torch.bfloat16,device='xdna')
        else:
            p=reference.to('xdna');m=torch.zeros_like(reference).to('xdna');v=torch.zeros_like(reference).to('xdna')
            torch._fused_adam_([p],[torch.zeros_like(reference).to('xdna')],[m],[v],[],[torch.tensor(1.)],
                lr=0.,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        xdna_train.synchronize()
        if measured:
            records.extend(_C.record_program_streams(False));_C.record_program_streams(True)
        before=xdna_train.allocator_stats()
        result=torch.linalg.vector_norm(p)
        xdna_train.synchronize()
        after=xdna_train.allocator_stats()
        norm_records=_C.record_program_streams(False) if measured else []
        records.extend(norm_records)
        if measured and not args.plan_only:
            assert after['lazy_materialized']==before['lazy_materialized'],(name,before,after)
            assert any(s['key'].startswith('parameter_pack:norm_v') for r in norm_records for s in r['streams']),(name,norm_records)
        actual=result.cpu();expected=torch.linalg.vector_norm(reference)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True,msg=name)
        # Observe the source only after the no-materialization check. This
        # distinguishes a norm defect from an upstream field-producer defect.
        torch.testing.assert_close(p.cpu(),reference,rtol=0,atol=0,equal_nan=True,msg=name+' source')
        if name=='zeros':assert actual.view(torch.int16).item()==0,'norm must return positive zero'
        observations.append(dict(case=name,value=float(actual)))
        if measured:print(name,float(actual),flush=True)
    return records,observations

xdna_train.set_npu_mode(0);run(False)
_C.take_program_schedules();xdna_train.set_npu_mode(2)
records,observations=run(True)
if args.plan_only:
    assert not records,'metadata-only capture submitted NPU work'
    args.plan_only.write_text(json.dumps(_C.take_program_schedules(),indent=2))
else:
    assert any(s['key'].startswith('parameter_pack:norm_v') for r in records for s in r['streams'])
    print('NPU norm numeric boundaries PASS',flush=True)
