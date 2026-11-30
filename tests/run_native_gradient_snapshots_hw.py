#!/usr/bin/env python3
"""Saved native G stays immutable across backward, manual repack and context deletion."""
import argparse
import gc
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import weakref

os.environ['XDNA_NPU_MODE']='2'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD']='1'
os.environ['XDNA_ASYNC_DW']='0'
import torch
import xdna_train
from xdna_train.device import _C
from xdna_train._designs.program_outcome import program_requirement
from xdna_tools.toolchain import managed_python
from npu_tolerance import within

parser=argparse.ArgumentParser()
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--case',choices=('all','gradients','parameter-context','gradient-inputs','flat-parameter-context'),default='all')
parser.add_argument('--input-stride',type=int,choices=(1,2))
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]


def prepare():
    compiler=shutil.which('c++')
    if compiler is None: raise RuntimeError('C++ compiler unavailable')
    with tempfile.TemporaryDirectory() as folder:
        executable=Path(folder)/'streams'
        subprocess.run([compiler,'-std=c++17','-O1','-I',str(root/'xdna_train/_native'),
                        str(root/'tests/flat_parameter_view_streams.cpp'),'-o',str(executable)],check=True)
        modes=(('flat-state-context',) if args.case=='flat-parameter-context' else
               ('state-context',) if args.case=='parameter-context' else ('state-gradient-input',) if args.case=='gradient-inputs' else
               ('state-snapshot',) if args.case=='gradients' else ('state-snapshot','state-context','state-gradient-input','flat-state-context'))
        described=''.join(subprocess.run([str(executable),mode],capture_output=True,text=True,check=True).stdout for mode in modes)
    streams=[]
    for line in dict.fromkeys(described.splitlines()):
        family,key,arguments=line.split('\t')
        streams.append(dict(family=family,key=key,arguments=arguments,selectors={}))
    names=(('state',) if args.case=='flat-parameter-context' else
           ('state','parameter_pack') if args.case=='parameter-context' else ('dw','state','parameter_pack'))
    requests=[program_requirement(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',
                engines=[dict(engine=name)])) for name in names]
    result=_C.compile_program_images(requests)
    assert result['status']=='ready',result
    iron=managed_python()
    if iron is None: raise RuntimeError('managed compiler unavailable')
    prepared=set()
    for image in result['images']:
        directory=Path(image['directory'])
        record=json.loads((directory/'program.resources.json').read_text())
        request=record['stream_contract']['request']
        engines={entry['engine'] for entry in request['engines']}
        for stream in streams:
            engine='dw' if stream['family']=='conv3x3w_dw' else 'state'
            if engine not in engines: continue
            filename=stream['key'].replace('dw:','dw_').replace('adam:','adam_')+'.bin'
            if not (directory/filename).is_file():
                subprocess.run([sys.executable,str(root/'xdna_tools/_run_iron.py'),'--python',str(iron),
                    str(root/'xdna_train/_designs/program_streams.py'),'--out',str(directory.parent.parent),
                    '--request',json.dumps(request),stream['family'],*shlex.split(stream['arguments'])],check=True)
            prepared.add(stream['family'])
    assert prepared=={stream['family'] for stream in streams},prepared
    print('NATIVE G SNAPSHOT STREAMS PREPARED',flush=True)


def calls(name):
    return xdna_train.mapped_cpu_stats().get(name,{}).get('calls',0)


def make_parameter(value):
    parameter=torch.nn.Parameter(value.to('xdna'))
    optimizer=torch.optim.Adam([parameter],lr=1e-3,fused=True)
    optimizer.state[parameter]=dict(step=torch.tensor(0.,device='xdna'),
        exp_avg=torch.zeros_like(value).to('xdna'),exp_avg_sq=torch.zeros_like(value).to('xdna'))
    parameter.grad=torch.zeros_like(value).to('xdna')
    optimizer.step()
    xdna_train.synchronize()
    return parameter,optimizer


def gradient(parameter,x,dy,stride=1):
    with torch.no_grad():
        return torch.ops.aten.convolution_backward(dy,x,parameter,None,[stride,stride],[1,1],[1,1],
                                                   False,[0,0],1,[False,True,False])[1]


def close_state(actual,expected,label):
    a,b=actual.detach().cpu().double(),expected.double()
    ulp=torch.exp2(torch.floor(torch.log2(torch.maximum(a.abs(),b.abs()).clamp_min(1e-38)))-7)
    cancellation=2.**-16*b.square().mean().sqrt()
    assert not bool((((a-b).abs()>ulp)&((a-b).abs()>cancellation)).any()),label


def check_parameter_contexts():
    value=torch.full((128,128,3,3),.5,dtype=torch.bfloat16)
    def updates(measured):
        parameter=value.to('xdna')
        moments=[[torch.zeros_like(value).to('xdna') for _ in range(2)] for _ in range(2)]
        steps=[torch.tensor(0.,device='xdna') for _ in range(2)]
        rp=value.clone()
        expected=[[torch.zeros_like(value) for _ in range(2)] for _ in range(2)]
        counts=[0,0]
        before=calls('npu_adam.host_fill')
        if measured: _C.record_program_streams(True)
        for context,number in ((0,.25),(1,-.125),(0,.5)):
            gradient=torch.full_like(value,number)
            steps[context].add_(1)
            torch._fused_adam_([parameter],[gradient.to('xdna')],[moments[context][0]],
                [moments[context][1]],[],[steps[context]],lr=.125,beta1=.9,beta2=.999,
                weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
            xdna_train.synchronize()
            if measured:
                assert calls('npu_adam.host_fill')==before,'context P crossed the CPU'
            counts[context]+=1
            torch._fused_adam_([rp],[gradient],[expected[context][0]],[expected[context][1]],[],
                [torch.tensor(float(counts[context]))],lr=.125,beta1=.9,beta2=.999,
                weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        if measured:
            records=_C.record_program_streams(False)
            streams=[stream for sub in records for stream in sub['streams'] if stream['family']=='adam']
            assert len(streams)==3 and sum(stream['key'].endswith('_P') for stream in streams)==2,streams
        close_state(parameter,rp,'context P')
        for context in range(2):
            for field in range(2):
                close_state(moments[context][field],expected[context][field],('context',context,field))
    xdna_train.set_npu_mode(0)
    updates(False)
    xdna_train.set_npu_mode(2)
    updates(True)
    print('NATIVE P A/B/A device inputs, zero host fills, independent CPU P/M/V PASS',flush=True)


def check_gradient_inputs():
    torch.manual_seed(73)
    cases=(args.input_stride,) if args.input_stride else (1,2)
    def run_case(stride,measured):
        value=torch.full((128,128,3,3),.5,dtype=torch.bfloat16)
        x=torch.randn(8,128,8,8,dtype=torch.bfloat16)/16
        dy=torch.randn(8,128,8//stride,8//stride,dtype=torch.bfloat16)/16
        parameter=value.to('xdna')
        moments=[[torch.zeros_like(value).to('xdna') for _ in range(2)] for _ in range(2)]
        steps=[torch.tensor(0.,device='xdna') for _ in range(2)]
        order=(0,1,0) if stride==1 else (0,1)
        before=calls('npu_conv3x3w.dw.unpack')
        retries=_C.allocator_stats()['dw_drain_reissues']
        fills=calls('npu_adam.host_fill')
        if measured: _C.record_program_streams(True)
        g=gradient(parameter,x.to('xdna'),dy.to('xdna'),stride)
        for context in order:
            steps[context].add_(1)
            torch._fused_adam_([parameter],[g],[moments[context][0]],[moments[context][1]],[],[steps[context]],
                lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
            xdna_train.synchronize()
            if measured:
                assert calls('npu_conv3x3w.dw.unpack')==before,('raw G crossed CPU',stride,context)
                assert calls('npu_adam.host_fill')==fills,('context P crossed CPU',stride,context)
        # The completed immutable G also supplies a fresh, independent parameter.
        extra=value.to('xdna')
        extra_m=torch.zeros_like(value).to('xdna');extra_v=torch.zeros_like(value).to('xdna')
        torch._fused_adam_([extra],[g],[extra_m],[extra_v],[],[torch.tensor(1.,device='xdna')],
            lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        xdna_train.synchronize()
        if measured:
            assert calls('npu_conv3x3w.dw.unpack')==before,'fresh parameter unpacked ready G'
            assert calls('npu_adam.host_fill')==fills,'fresh parameter spilled another context'
            records=_C.record_program_streams(False)
            streams=[stream for sub in records for stream in sub['streams']]
            updates=[stream for stream in streams if stream['key'].startswith('adam:')]
            expected=['','_P_G0','_P_G0','_G0'] if stride==1 else ['','_P_G1','_G1']
            assert len(updates)==len(expected),updates
            assert '--copy-g' not in updates[0]['arguments'] and '--copy-p' not in updates[0]['arguments'],updates[0]
            assert all(stream['key'].endswith(mode) for stream,mode in zip(updates[1:],expected[1:])),updates
            dw=[stream for stream in streams if stream['key'].startswith('dw:')]
            reissues=_C.allocator_stats()['dw_drain_reissues']-retries
            assert reissues in (0,1) and len(dw)==stride*(1+reissues),('dW recomputed or missing',stride,dw)
            assert all(stream['key'].endswith('_g_R') for stream in dw),('pending producer did not drain native G',dw)
        got=g.cpu()
        bf=torch.ops.aten.convolution_backward(dy,x,value,None,[stride,stride],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
        fp=torch.nn.grad.conv2d_weight(x.float(),value.shape,dy.float(),stride=stride,padding=1)
        ok,error,bound=within(got,bf,fp)
        assert ok,('input G',stride,error,bound)
        rp=value.clone()
        reference=[[torch.zeros_like(value) for _ in range(2)] for _ in range(2)]
        counts=[0,0]
        for context in order:
            counts[context]+=1
            torch._fused_adam_([rp],[got],[reference[context][0]],[reference[context][1]],[],
                [torch.tensor(float(counts[context]))],lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        close_state(parameter,rp,('raw G P',stride))
        ep,em,ev=value.clone(),torch.zeros_like(value),torch.zeros_like(value)
        torch._fused_adam_([ep],[got],[em],[ev],[],[torch.tensor(1.)],lr=.125,beta1=.9,beta2=.999,
                          weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        close_state(extra,ep,('fresh G P',stride))
        close_state(extra_m,em,('fresh G M',stride))
        close_state(extra_v,ev,('fresh G V',stride))
        for context in set(order):
            for field in range(2):
                close_state(moments[context][field],reference[context][field],('raw G moment',stride,context,field))
        if measured:
            print('NATIVE G DEVICE INPUT PASS',stride,'shared contexts' if stride==1 else 'phase projection',flush=True)
    xdna_train.set_npu_mode(0)
    for stride in cases: run_case(stride,False)
    xdna_train.set_npu_mode(2)
    for stride in cases: run_case(stride,True)


def check_flat_parameter_contexts():
    torch.manual_seed(79)
    values=[torch.randn(65,65,3,3,dtype=torch.bfloat16)/16+.5,
            torch.randn(65,dtype=torch.bfloat16)/16+.5]
    def verify_moments(actual,expected,label):
        for context in range(2):
            for member in range(2):
                for field in range(2):
                    close_state(actual[context][field][member],expected[context][field][member],(label,context,member,field))
    def updates(measured):
        parameters=[value.to('xdna') for value in values]
        moments=[[[torch.zeros_like(value).to('xdna') for value in values] for _ in range(2)] for _ in range(2)]
        reference=[value.clone() for value in values]
        expected=[[[torch.zeros_like(value) for value in values] for _ in range(2)] for _ in range(2)]
        counts=[0,0]
        steps=[[torch.tensor(0.,device='xdna') for _ in values] for _ in range(2)]
        before=calls('npu_adam.host_fill')
        if measured:_C.record_program_streams(True)
        for context,number in ((0,.25),(1,-.125),(0,.5)):
            gradients=[torch.full_like(value,number) for value in values]
            for step in steps[context]:step.add_(1)
            torch._fused_adam_(parameters,[g.to('xdna') for g in gradients],moments[context][0],moments[context][1],[],steps[context],
                lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
            xdna_train.synchronize()
            if measured:assert calls('npu_adam.host_fill')==before,'flat context P crossed CPU'
            counts[context]+=1
            torch._fused_adam_(reference,gradients,expected[context][0],expected[context][1],[],
                [torch.tensor(float(counts[context])) for _ in values],lr=.125,beta1=.9,beta2=.999,
                weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        verify_moments(moments,expected,'flat independent moments')
        # Drop both old moment contexts without reading P. Its actual pending
        # value must retain the source, independently of arena-cache lifetime.
        moments=None
        gc.collect()
        before=calls('npu_adam.host_fill')
        fresh=[[torch.zeros_like(value).to('xdna') for value in values] for _ in range(2)]
        fm=[[torch.zeros_like(value) for value in values] for _ in range(2)]
        gradients=[torch.full_like(value,-.25) for value in values]
        torch._fused_adam_(parameters,[g.to('xdna') for g in gradients],fresh[0],fresh[1],[],
            [torch.tensor(1.,device='xdna') for _ in values],lr=.125,beta1=.9,beta2=.999,
            weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        xdna_train.synchronize()
        if measured:
            assert calls('npu_adam.host_fill')==before,'retired flat P crossed CPU'
            records=_C.record_program_streams(False)
            streams=[stream for sub in records for stream in sub['streams'] if stream['family']=='adam']
            copies=[stream for stream in streams if stream['key'].startswith('adam:param_n')]
            assert len(copies)==6 and sum(stream['key']=='adam:param_n38' for stream in copies)==3,copies
            assert sum(stream['key']=='adam:param_n1' for stream in copies)==3,copies
            assert len(streams)==10,streams
        torch._fused_adam_(reference,gradients,fm[0],fm[1],[],[torch.tensor(1.) for _ in values],
            lr=.125,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        for member in range(2):
            close_state(parameters[member],reference[member],('flat P',member))
            for field in range(2):close_state(fresh[field][member],fm[field][member],('fresh flat moment',member,field))
    xdna_train.set_npu_mode(0)
    updates(False)
    xdna_train.set_npu_mode(2)
    updates(True)
    print('FLAT P A/B/A + retired source, real DMA inputs, no P host fills, CPU P/M/V PASS',flush=True)


if args.prepare_only:
    prepare()
    raise SystemExit(0)
if args.case=='flat-parameter-context':
    check_flat_parameter_contexts()
    raise SystemExit(0)
if args.case=='gradient-inputs':
    check_gradient_inputs()
    raise SystemExit(0)
if args.case=='parameter-context':
    check_parameter_contexts()
    raise SystemExit(0)

torch.manual_seed(67)
value=torch.randn(128,128,3,3,dtype=torch.bfloat16)/16
x=torch.randn(8,128,8,8,dtype=torch.bfloat16)
dys=[torch.randn_like(x),torch.randn_like(x)]
# Learn the exact boxed operator schemas without creating an NPU process.
xdna_train.set_npu_mode(0)
warm,wo=make_parameter(value)
for dy in dys:
    warm.grad=gradient(warm,x.to('xdna'),dy.to('xdna'))
    wo.step()
    xdna_train.synchronize()
del warm,wo
gc.collect()
xdna_train.set_npu_mode(2)
parameter,optimizer=make_parameter(value)
nx=x.to('xdna')
base=calls('npu_conv3x3w.dw.unpack')
saved=[]
_C.record_program_streams(True)
for dy in dys:
    g=gradient(parameter,nx,dy.to('xdna'))
    saved.append(g.detach())
    parameter.grad=g
    before=_C.allocator_stats()['npu_adam_g_state']
    optimizer.step()
    xdna_train.synchronize()
    assert _C.allocator_stats()['npu_adam_g_state']==before+1,'native G was not consumed'
    assert calls('npu_conv3x3w.dw.unpack')==base,'saved native G forced CPU conversion'
manual=torch.full_like(value,-.125)
parameter.grad=manual.to('xdna')
optimizer.step()
xdna_train.synchronize()
assert calls('npu_conv3x3w.dw.unpack')==base,'manual repack forced saved G onto CPU'
records=_C.record_program_streams(False)
state_streams=[stream for sub in records for stream in sub['streams'] if stream['key'].startswith('dw:')]
assert len(state_streams)==2 and all(stream['key'].endswith('_g_R') for stream in state_streams),state_streams
actual=[g.cpu() for g in saved]
assert calls('npu_conv3x3w.dw.unpack')==base+2,'saved G was not converted only at its real read'
for got,dy in zip(actual,dys):
    bf=torch.ops.aten.convolution_backward(dy,x,value,None,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
    fp=torch.nn.grad.conv2d_weight(x.float(),value.shape,dy.float(),padding=1)
    ok,error,bound=within(got,bf,fp)
    assert ok,('saved G',error,bound)
rp,rm,rv=value.clone(),torch.zeros_like(value),torch.zeros_like(value)
for step,g in enumerate([torch.zeros_like(value),*actual,manual],1):
    torch._fused_adam_([rp],[g],[rm],[rv],[],[torch.tensor(float(step))],lr=1e-3,
                      beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
close_state(parameter,rp,'P')
close_state(optimizer.state[parameter]['exp_avg'],rm,'M')
close_state(optimizer.state[parameter]['exp_avg_sq'],rv,'V')
print('NATIVE G backward/manual-repack snapshots and CPU P/M/V PASS',flush=True)

# This pending computation must also work after its parameter/context disappears.
pending=gradient(parameter,nx,dys[0].to('xdna'))
xdna_train.synchronize()
owner=weakref.ref(parameter)
del g,parameter,optimizer
gc.collect()
assert owner() is None,'saved G retained its parameter'
replacement,replacement_optimizer=make_parameter(value)
_C.record_program_streams(True)
got=pending.cpu()
records=_C.record_program_streams(False)
assert torch.equal(got,actual[0]),'collected-state saved G changed'
state_streams=[stream for sub in records for stream in sub['streams'] if stream['key'].startswith('dw:')]
assert len(state_streams)==1 and state_streams[0]['key'].endswith('_g_R'),state_streams
assert torch.equal(pending.cpu(),got),'repeated saved read changed'
print('NATIVE G direct reader after parameter/context collection PASS',flush=True)
if args.case=='all':
    check_parameter_contexts()
    check_gradient_inputs()
    check_flat_parameter_contexts()
