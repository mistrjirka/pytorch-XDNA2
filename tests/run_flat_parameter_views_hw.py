#!/usr/bin/env python3
"""Flat Adam output supplies real forward/dX consumers without a host P fill."""
import argparse
import json
import shlex
import sys
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
os.environ['XDNA_NPU_MODE']='2'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD']='1'
import torch
import xdna_train
from xdna_train.device import _C
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS, ProgramSelection
from xdna_train._designs.program_catalogue import ProgramRequest,WindowRequest
from xdna_train._designs.program_outcome import program_requirement
from xdna_tools.toolchain import managed_python
from npu_tolerance import within

parser=argparse.ArgumentParser()
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--case',choices=('all','edge','transforms','four','composites','linear'),default='all')
parser.add_argument('--transposed-only',action='store_true')
parser.add_argument('--cin',type=int)
args=parser.parse_args()
if args.transposed_only and args.case!='four':
    parser.error('--transposed-only requires --case four')
directions=(True,) if args.transposed_only else (False,True) if args.case=='four' else (False,)
COMPOSITES={192:(128,64),20:(3,17),128:(1,127),256:(128,128)}
CASES=(((65,17,1),) if args.case=='linear' else ((192,17,3),(20,17,1),(128,128,3),(256,128,3)) if args.case=='composites' else
       ((3,17,4),) if args.case=='four' else ((17,4,5),(3,4,7)) if args.case=='transforms' else
       ((129,17,3),(17,129,3)) if args.case=='edge' else ((3,64,3),(64,64,3),(64,4,1)))
if args.cin is not None:
    CASES=tuple(case for case in CASES if case[0]==args.cin)
    if not CASES: parser.error('--cin does not match this case set')

def attributes(kernel):
    if args.case=='four': return 2,1
    return (2,3) if args.case=='transforms' and kernel==7 else (1,kernel//2)

def prepare():
    streams=[]
    root=Path(__file__).resolve().parents[1]
    compiler=shutil.which('c++')
    if compiler is None:
        raise RuntimeError('C++ compiler unavailable for real descriptor preparation')
    with tempfile.TemporaryDirectory() as directory:
        binary=Path(directory)/'streams'
        built=subprocess.run([compiler,'-std=c++17','-O1','-I',str(root/'xdna_train/_native'),
                              str(root/'tests/flat_parameter_view_streams.cpp'),'-o',str(binary)],capture_output=True,text=True)
        if built.returncode:
            raise RuntimeError(built.stderr)
        cases=[(*case,'x'.join(map(str,COMPOSITES[case[0]]))) if args.case=='composites' else
               (*case,*attributes(case[2])) if args.case=='transforms' else case for case in CASES]
        described=subprocess.run([str(binary)]+(['composites'] if args.case=='composites' else
                                 ['four'] if args.case=='four' else ['linear'] if args.case=='linear' else ['projected'] if args.case=='transforms' else []),
                                 input=''.join(' '.join(map(str,case))+'\n' for case in cases),
                                 capture_output=True,text=True,check=True)
    unique=set()
    for line in described.stdout.splitlines():
        key,command,encoded=line.split('\t')
        if key in unique:
            continue
        unique.add(key)
        if key.startswith(('adam:','dw:')):
            streams.append(dict(family='adam' if key.startswith('adam:') else 'conv3x3w_dw',key=key,arguments=command,selectors={}))
            continue
        fields={name:int(value) for name,value in (item.split('=') for item in encoded.rstrip(',').split(','))}
        assert set(fields)==set(WINDOW_STREAM_FIELDS)
        streams.append(dict(family='conv3x3w',key=key,arguments=command,selectors=fields))
    for chunks in ((32,64) if args.case=='all' else (32,)):
        streams.append(dict(family='adam',key=f'adam:n{chunks}_i0_o0_f0_d0',
            arguments=f'--chunks {chunks} --cin 0 --cout 0 --f-obs 0 --d-obs 0 --d-slot 10 --f-s2 0 --d-s2 0',selectors={}))
    for cin,cout,kernel in CASES:
        if args.case=='composites':
            if cin==256: continue  # Canonically contiguous groups reuse native F.
            sys.path.insert(0,str(root/'xdna_train/_designs'))
            from parameter_pack import ParameterPack
            options=dict(cin=cin,cout=cout,kernel=kernel,objects=1,projection='channels',
                         part_channels='x'.join(map(str,COMPOSITES[cin])),state_order=int(cin%128==cout%128==0 and kernel==3))
            total=ParameterPack(**options,count=1).tile_count
            for first in range(0,total,32):
                spec=ParameterPack(**options,first=first,count=min(32,total-first))
                command=' '.join(f'--{name.replace("_","-")} {value}' for name,value in {**options,'first':first,'count':spec.count}.items())
                streams.append(dict(family='parameter_pack',key='parameter_pack:'+spec.key.removeprefix('parameter_pack_'),
                                    arguments=command,selectors={}))
            continue
        if args.case=='four':
            sys.path.insert(0,str(root/'xdna_train/_designs'))
            from parameter_pack import ParameterPack
            for ci,co,transpose,mode,bias in ((cin,cout,0,7,0),(cin,cout,1,1,0),
                                              (cout,cin,1,1,1),(cout,cin,0,3,0)):
                options=dict(cin=ci,cout=co,kernel=4,objects=1,projection='four',transpose=transpose,
                             stride2=mode,reverse_bias=bias)
                total=ParameterPack(**options,count=1).tile_count
                for first in range(0,total,32):
                    spec=ParameterPack(**options,first=first,count=min(32,total-first))
                    command=' '.join(f'--{name.replace("_","-")} {value}' for name,value in {**options,'first':first,'count':spec.count}.items())
                    streams.append(dict(family='parameter_pack',key='parameter_pack:'+spec.key.removeprefix('parameter_pack_'),
                                        arguments=command,selectors={}))
            continue
        if args.case=='transforms':
            sys.path.insert(0,str(root/'xdna_train/_designs'))
            from parameter_pack import ParameterPack
            stride,padding=attributes(kernel)
            options=dict(cin=cin,cout=cout,kernel=kernel,objects=1,projection='stem' if kernel==7 else 'columns',
                         stride=stride if kernel==7 else 1,padding=padding if kernel==7 else 0)
            total=ParameterPack(**options,count=1).tile_count
            for first in range(0,total,32):
                spec=ParameterPack(**options,first=first,count=min(32,total-first))
                command=' '.join(f'--{name} {value}' for name,value in {**options,'first':first,'count':spec.count}.items())
                streams.append(dict(family='parameter_pack',key='parameter_pack:'+spec.key.removeprefix('parameter_pack_'),
                                    arguments=command,selectors={}))
            continue
        for transpose in (0,1):
            n,k=(cin,cout) if transpose else (cout,cin)
            total=((n+7)//8)*((k+15)//16)
            for first in range(0,total,32):
                count=min(32,total-first)
                key=f'c{cin}_o{cout}_k{kernel}_t{transpose}_b{first}_n{count}_s10_p0'
                command=(f'--cin {cin} --cout {cout} --kernel {kernel} --transpose {transpose} --first {first}'
                         f' --count {count} --objects 1 --slot 10 --stride2 0')
                streams.append(dict(family='parameter_pack',key='parameter_pack:'+key,arguments=command,selectors={}))
    # The actual forward metadata declares an optional copy kernel even when
    # this boundary needs no mover. Prepare that real request without a fake
    # copy stream, then lower the exact descriptors at its selected ABI.
    fragments=('prologue','epilogue') if args.case=='four' else ('prologue',)
    request=ProgramRequest((WindowRequest(ProgramSelection(('conv','copy'),fragments)),))
    images=_C.compile_program_images([program_requirement(request.to_dict())])
    assert images['status']=='ready',images
    image=Path(images['images'][0]['directory'])
    published=json.loads((image/'program.resources.json').read_text())['stream_contract']['request']
    iron=managed_python()
    if iron is None:
        raise RuntimeError('managed IRON compiler unavailable')
    for stream in streams:
        if stream['family']!='conv3x3w' or (image/(stream['key']+'.bin')).is_file():
            continue
        command=[sys.executable,str(root/'xdna_tools/_run_iron.py'),'--python',str(iron),
            str(root/'xdna_train/_designs/program_streams.py'),'--out',str(image.parent.parent),
            '--request',json.dumps(published),'conv3x3w',*shlex.split(stream['arguments'])]
        built=subprocess.run(command,capture_output=True,text=True)
        if built.returncode:
            raise RuntimeError(built.stdout[-4000:]+built.stderr[-4000:])
        compiled=json.loads(built.stdout.strip().splitlines()[-1])
        assert compiled['key']==stream['key'] and Path(compiled['directory'])==image,compiled
    result=_C.compile_program_streams(streams)
    assert result['status']=='ready',result
    print('FLAT PARAMETER VIEWS PREPARED',flush=True)

if args.prepare_only:
    prepare()
    raise SystemExit(0)

def fills():
    return xdna_train.mapped_cpu_stats().get('npu_adam.host_fill',{}).get('calls',0)

def state_close(actual,expected,label):
    a,b=actual.detach().cpu().double(),expected.double()
    magnitude=torch.maximum(a.abs(),b.abs()).clamp_min(1e-38)
    ulp=torch.exp2(torch.floor(torch.log2(magnitude))-7)
    cancellation=2.**-16*b.square().mean().sqrt()
    assert not bool((((a-b).abs()>ulp)&((a-b).abs()>cancellation)).any()),label

def run(cin,cout,kernel,measured,transposed=False):
    stride,padding=attributes(kernel)
    dx_consumer=args.case not in ('transforms','composites')
    value=torch.randn((cin,cout,kernel,kernel) if transposed else (cout,cin,kernel,kernel),dtype=torch.bfloat16)/16
    bias=torch.randn(cout,dtype=torch.bfloat16)/16 if args.case=='four' else None
    nbias=bias.to('xdna') if bias is not None else None
    convolution=torch.nn.functional.conv_transpose2d if transposed else torch.nn.functional.conv2d
    parameter=torch.nn.Parameter(value.to('xdna'))
    optimizer=torch.optim.Adam([parameter],lr=1e-3,fused=True)
    optimizer.state[parameter]=dict(step=torch.tensor(0.,device='xdna'),
        exp_avg=torch.zeros_like(value).to('xdna'),exp_avg_sq=torch.zeros_like(value).to('xdna'))
    rp,rm,rv=value.clone(),torch.zeros_like(value),torch.zeros_like(value)
    for step in (1,2):
        x=torch.randn(8,cin,8,8,dtype=torch.bfloat16)
        height=(8-1)*stride-2*padding+kernel if transposed else (8+2*padding-kernel)//stride+1
        dy=torch.randn(8,cout,height,height,dtype=torch.bfloat16)
        before=_C.allocator_stats()
        before_fills=fills()
        with torch.no_grad():
            if args.case=='composites':
                first=0
                pieces=[]
                for count in COMPOSITES[cin]:
                    pieces.append(x.narrow(1,first,count).contiguous().to('xdna'))
                    first+=count
                nx=torch.cat(pieces,1)
            else:
                nx=x.to('xdna')
            y=convolution(nx,parameter,nbias,stride=stride,padding=padding).cpu()
            after_forward_fills=fills()
            if dx_consumer:
                ndy=dy.to('xdna')
                dx=torch.ops.aten.convolution_backward(ndy,nx,parameter,None,[stride,stride],[padding,padding],
                    [1,1],transposed,[0,0],1,[True,False,False])[0].cpu()
        if measured and step==2:
            after=_C.allocator_stats()
            assert after['npu_adam_f_reads']>before['npu_adam_f_reads'],('no F view',cin,cout,kernel)
            if dx_consumer:
                assert after['npu_adam_d_reads']>before['npu_adam_d_reads'],('no D view',cin,cout,kernel)
            assert fills()==before_fills,('host parameter fill',cin,cout,kernel,before_fills,after_forward_fills,fills(),
                {name:stats for name,stats in xdna_train.mapped_cpu_stats().items() if 'convolution_backward' in name})
        by=convolution(x,rp,bias,stride=stride,padding=padding)
        fy=convolution(x.float(),rp.float(),bias.float() if bias is not None else None,stride=stride,padding=padding)
        outputs=[('F',y,by,fy)]
        if dx_consumer:
            bdx=torch.ops.aten.convolution_backward(dy,x,rp,None,[stride,stride],[padding,padding],[1,1],transposed,[0,0],1,[True,False,False])[0]
            fdx=torch.ops.aten.convolution_backward(dy.float(),x.float(),rp.float(),None,[stride,stride],[padding,padding],[1,1],transposed,[0,0],1,[True,False,False])[0]
            outputs.append(('D',dx,bdx,fdx))
        for label,got,bf,fp in outputs:
            ok,error,bound=within(got,bf,fp)
            assert ok,(label,cin,cout,kernel,step,error,bound)
        gradient=torch.randn_like(value)/16
        parameter.grad=gradient.to('xdna')
        optimizer.step()
        xdna_train.synchronize()
        torch._fused_adam_([rp],[gradient],[rm],[rv],[],[torch.tensor(float(step))],lr=1e-3,
            beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
    state_close(parameter,rp,('P',cin,cout,kernel))
    state_close(optimizer.state[parameter]['exp_avg'],rm,('M',cin,cout,kernel))
    state_close(optimizer.state[parameter]['exp_avg_sq'],rv,('V',cin,cout,kernel))
    if measured:
        print('FLAT PARAMETER '+('F/D' if dx_consumer else 'F')+' PASS',cin,cout,kernel,'transposed' if transposed else 'ordinary',flush=True)

def run_linear(measured):
    value=torch.randn(17,65,dtype=torch.bfloat16)/16
    parameter=torch.nn.Parameter(value.to('xdna'))
    optimizer=torch.optim.Adam([parameter],lr=1e-3,fused=True)
    optimizer.state[parameter]=dict(step=torch.tensor(0.,device='xdna'),
        exp_avg=torch.zeros_like(value).to('xdna'),exp_avg_sq=torch.zeros_like(value).to('xdna'))
    rp=value.clone();rm=torch.zeros_like(rp);rv=torch.zeros_like(rp)
    def calls(name): return xdna_train.mapped_cpu_stats().get(name,{}).get('calls',0)
    for step in (1,2):
        x=torch.randn(8,65,dtype=torch.bfloat16)
        dy=torch.randn(8,17,dtype=torch.bfloat16)
        nx=x.to('xdna').requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        before=_C.allocator_stats();unpacks=calls('npu_conv3x3w.dw.unpack');host_fills=fills()
        _C.record_program_streams(True)
        try:
            y=torch.nn.functional.linear(nx,parameter)
            y.backward(dy.to('xdna'))
            optimizer.step()
            xdna_train.synchronize()
        finally:
            records=_C.record_program_streams(False)
        if measured:
            assert calls('npu_conv3x3w.dw.unpack')==unpacks,('Linear gradient crossed CPU',step)
            streams=[stream for record in records for stream in record['streams']]
            assert any(stream['family']=='parameter_pack' for stream in streams),('Linear had no device packs',step)
            if step==2:
                after=_C.allocator_stats()
                assert after['npu_adam_f_reads']>before['npu_adam_f_reads'],'Linear forward read host weights'
                assert after['npu_adam_d_reads']>before['npu_adam_d_reads'],'Linear backward read host weights'
                assert fills()==host_fills,'Linear parameter/state crossed CPU'
        gradient=parameter.grad.cpu()
        for label,actual,bf,fp in (
            ('F',y.detach().cpu(),torch.nn.functional.linear(x,rp),torch.nn.functional.linear(x.float(),rp.float())),
            ('D',nx.grad.cpu(),dy@rp,dy.float()@rp.float()),
            ('G',gradient,dy.T@x,dy.float().T@x.float())):
            ok,error,bound=within(actual,bf,fp)
            assert ok,('Linear',step,label,error,bound)
        torch._fused_adam_([rp],[gradient],[rm],[rv],[],[torch.tensor(float(step))],lr=1e-3,
            beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        state_close(parameter,rp,('Linear P',step))
        state_close(optimizer.state[parameter]['exp_avg'],rm,('Linear M',step))
        state_close(optimizer.state[parameter]['exp_avg_sq'],rv,('Linear V',step))
    if measured:print('LINEAR FLAT G/F/D/P/M/V PASS',flush=True)

if args.case=='linear':
    torch.manual_seed(53)
    xdna_train.set_npu_mode(0);run_linear(False)
    xdna_train.set_npu_mode(2);run_linear(True)
    raise SystemExit(0)

torch.manual_seed(53)
xdna_train.set_npu_mode(0)
for case in CASES:
    for transposed in directions:
        run(*case,False,transposed)
xdna_train.set_npu_mode(2)
for case in CASES:
    for transposed in directions:
        run(*case,True,transposed)
