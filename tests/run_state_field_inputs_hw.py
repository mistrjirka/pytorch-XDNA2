"""Optimizer state fields transfer between contexts without a CPU read."""
import argparse
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
import xdna_train
from xdna_train.device import _C

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native'),action='append')
parser.add_argument('--baseline',action='store_true')
parser.add_argument('--observe',action='store_true')
args=parser.parse_args()
if args.baseline and args.observe:parser.error('--baseline does not allow --observe')
torch.set_num_threads(4)
xdna_train.set_npu_mode(2)

for case in args.case or ('flat','native'):
    shape=(64,) if case=='flat' else (128,128,3,3)
    parameters=[torch.full(shape,value,dtype=torch.bfloat16).to('xdna') for value in (.5,.75,.625)]
    moments=[torch.zeros(shape,dtype=torch.bfloat16).to('xdna') for _ in range(4)]
    refs=[torch.full(shape,value,dtype=torch.bfloat16) for value in (.5,.75,.625)]
    moment_refs=[torch.zeros(shape,dtype=torch.bfloat16) for _ in range(4)]
    # C takes M from A and V from B. A then needs only C's newer M.
    updates=((0,0,1,.25,1,0),(1,2,3,-.125,1,0),(2,0,3,.5,1,2),(0,0,1,.25,2,1))
    for iteration,(parameter,first,second,gradient,step,copies) in enumerate(updates):
        g=torch.full(shape,gradient,dtype=torch.bfloat16)
        before=xdna_train.allocator_stats();_C.record_program_streams(True)
        torch._fused_adam_([parameters[parameter]],[g.to('xdna')],[moments[first]],[moments[second]],[],
            [torch.tensor(float(step))],lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,
            amsgrad=False,maximize=False)
        xdna_train.synchronize()
        records=_C.record_program_streams(False);after=xdna_train.allocator_stats()
        assert after['npu_adam_params']+after['npu_adam_flat_params']-before['npu_adam_params']-before['npu_adam_flat_params']==1,(case,iteration,after)
        torch._fused_adam_([refs[parameter]],[g],[moment_refs[first]],[moment_refs[second]],[],
            [torch.tensor(float(step))],lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,
            amsgrad=False,maximize=False)
        fills=after['npu_adam_host_fills']-before['npu_adam_host_fills']
        streams=[stream for record in records for stream in record['streams']]
        transfers=[stream for stream in streams if stream['key'].startswith('adam:param_n')]
        print(case,'update',iteration+1,'host fills',fills,'field windows',len(transfers),flush=True)
        if args.baseline:
            assert fills==copies,(case,iteration,fills,copies)
        else:
            assert fills==0,(case,iteration,'state crossed CPU',fills)
            assert len(transfers)==copies,(case,iteration,transfers,copies)
        if args.observe and iteration<2:
            selected=first if iteration==0 else second
            torch.testing.assert_close(moments[selected].cpu(),moment_refs[selected],rtol=0,atol=0)
    for actual,expected in zip(parameters,refs):
        difference=(actual.cpu().view(torch.int16).int()-expected.view(torch.int16).int()).abs()
        assert not bool((difference>1).any()),(case,'P',int(difference.max()))
    for actual,expected in zip(moments,moment_refs):
        torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
    print(case,'all P and independent M/V sources match CPU',flush=True)
print('STATE FIELD INPUTS BASELINE' if args.baseline else 'STATE FIELD INPUTS OK',flush=True)
