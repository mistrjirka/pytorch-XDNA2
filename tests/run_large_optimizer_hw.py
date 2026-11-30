"""A/B/A updates of a state above256MiB use bounded NPU windows and P handoffs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

os.environ['XDNA_LAZY_GRAPH']='0'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
import torch
import xdna_train
from xdna_train.device import _C

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args()
chunks=2048*2048*9//1024
windows=[min(8160,chunks-first) for first in range(0,chunks,8160)]
if args.prepare_only:
    streams=[]
    for count in dict.fromkeys(windows):
        streams.append(dict(family='adam',key=f'adam:n{count}_i0_o0_f0_d0',selectors={},
                            arguments=f'--chunks {count} --cin 0 --cout 0 --f-obs 0 --d-obs 0 --d-slot 10 --f-s2 0 --d-s2 0'))
        streams.append(dict(family='adam',key=f'adam:param_n{count}',selectors={},arguments=f'--parameter-chunks {count}'))
    # The real optimizer declares potential coefficient packing even when this
    # invocation has no weight consumer. Prepare its whole image requirement.
    from xdna_train._designs.program_outcome import program_requirement
    from xdna_tools.toolchain import managed_python
    requests=[program_requirement(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',
              engines=[dict(engine=name)])) for name in ('state','parameter_pack')]
    result=_C.compile_program_images(requests)
    assert result['status']=='ready',result
    iron=managed_python()
    if iron is None:raise RuntimeError('managed compiler unavailable')
    root=Path(__file__).resolve().parents[1]
    prepared=0
    for image in result['images']:
        directory=Path(image['directory'])
        request=json.loads((directory/'program.resources.json').read_text())['stream_contract']['request']
        if not any(engine['engine']=='state' for engine in request['engines']):continue
        for stream in streams:
            prepared+=1
            if (directory/(stream['key'].replace('adam:','adam_')+'.bin')).is_file():continue
            subprocess.run([sys.executable,str(root/'xdna_tools/_run_iron.py'),'--python',str(iron),
                str(root/'xdna_train/_designs/program_streams.py'),'--out',str(directory.parent.parent),
                '--request',json.dumps(request),'adam',*shlex.split(stream['arguments'])],check=True)
    assert prepared>=len(streams),'selected images omitted the optimizer engine'
    print('LARGE OPTIMIZER FOUR KEYS PREPARED',flush=True)
    raise SystemExit(0)

xdna_train.set_npu_mode(2)
torch.set_num_threads(8)
initial=torch.full((2048,2048,3,3),.5,dtype=torch.bfloat16)
parameter=initial.to('xdna')
moments=[[torch.zeros_like(initial).to('xdna') for _ in range(2)] for _ in range(2)]
reference=torch.tensor(.5,dtype=torch.bfloat16)
expected=[[torch.tensor(0.,dtype=torch.bfloat16) for _ in range(2)] for _ in range(2)]
counts=[0,0]
before=xdna_train.allocator_stats()
_C.record_program_streams(True)
for context,number in ((0,.25),(1,-.125),(0,.5)):
    counts[context]+=1
    gradient=torch.full_like(initial,number).to('xdna')
    torch._fused_adam_([parameter],[gradient],[moments[context][0]],[moments[context][1]],[],
        [torch.tensor(float(counts[context]),device='xdna')],lr=.125,beta1=.9,beta2=.999,
        weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
    xdna_train.synchronize()
    now=xdna_train.allocator_stats()
    assert now['npu_adam_host_fills']==before['npu_adam_host_fills'],'context handoff spilled P/M/V'
    torch._fused_adam_([reference],[torch.tensor(number,dtype=torch.bfloat16)],
        [expected[context][0]],[expected[context][1]],[],[torch.tensor(float(counts[context]))],
        lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
    print('LARGE OPTIMIZER UPDATE',context,counts[context],flush=True)
records=_C.record_program_streams(False)
streams=[stream for sub in records for stream in sub['streams'] if stream['family']=='adam']
copies=[stream for stream in streams if stream['key'].startswith('adam:param_n')]
updates=[stream for stream in streams if not stream['key'].startswith('adam:param_n')]
assert len(copies)==2*len(windows) and len(updates)==3*len(windows),(copies,updates)
for count in set(windows):
    assert sum(stream['key']==f'adam:param_n{count}' for stream in copies)==2*windows.count(count),copies
assert xdna_train.allocator_stats()['npu_adam_flat_params']-before['npu_adam_flat_params']==3

def verify(actual,wanted,label,ulp):
    bits=actual.cpu().view(torch.int16).flatten()
    target=int(wanted.view(torch.int16))
    for first in range(0,bits.numel(),1024*1024):
        difference=(bits[first:first+1024*1024].int()-target).abs()
        assert not bool((difference>ulp).any()),(label,first,int(difference.max()))
    print('LARGE OPTIMIZER ALL VALUES',label,bits.numel(),flush=True)

verify(parameter,reference,'P',1)
for context in range(2):
    for field,name in enumerate(('M','V')):
        verify(moments[context][field],expected[context][field],str(context)+name,0)
print('LARGE OPTIMIZER A/B/A COMPLETE',chunks*5120*2,'state bytes',len(copies),'P windows',flush=True)
