"""Backward uses three distinct NPU values, including arbitrary saved buffers."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('XDNA_PROFILE_MAPPED_CPU','1')
import torch
import xdna_train
from xdna_train.device import _C

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture-only',type=Path)
parser.add_argument('--case',choices=('c3','c65','fused64','view1','views1','gradient1','secondary1','cross2','tiled129','external1','natural3'))
parser.add_argument('--streams',type=Path)
args=parser.parse_args()
if args.streams:
    args.streams.mkdir()
if args.capture_only:
    args.capture_only.mkdir()
xdna_train.set_npu_mode(0 if args.capture_only else 2)
torch.manual_seed(913)

def same_bits(got,want):
    assert torch.equal(torch.isnan(got),torch.isnan(want)), 'NaN classes'
    keep=~torch.isnan(want)
    assert torch.equal(got.view(torch.int16)[keep],want.view(torch.int16)[keep]), 'derivative bits'

for name,channels in (('c3',3),('c65',65),('fused64',64),('view1',1),('views1',1),('gradient1',1),('secondary1',1),('cross2',2),('tiled129',129),('external1',1),('natural3',3)):
    if args.case and args.case!=name:
        continue
    weight=torch.randn(512 if name=='tiled129' else 192 if name=='cross2' else 4 if channels==1 else channels,64,1,1).bfloat16().to('xdna')
    images=[torch.randn(8,64,8,8).bfloat16().to('xdna') for _ in range(3)]
    if channels==64:
        identity=torch.eye(64).reshape(64,64,1,1).bfloat16().to('xdna')
        uniform=torch.full((8,64,8,8),0.25,dtype=torch.bfloat16).to('xdna')
    elif channels==1:
        uniform=torch.full((8,1,8,8),0.25,device='xdna',dtype=torch.bfloat16)
    if name=='external1':
        external_parent=torch.randn(8,4,8,8).bfloat16().to('xdna')
    def step():
        if name=='natural3':
            with torch.no_grad():
                original=torch.conv2d(images[0],weight)
                gradient=torch.conv2d(images[1],weight)
            original.requires_grad_()
            value,buffer=torch.ops.aten.log_sigmoid_forward.default(original)
            value.backward(gradient)
            xdna_train.synchronize()
            return gradient,original,buffer,original.grad
        with torch.no_grad():
            if name=='tiled129':
                parent=torch.conv2d(images[0],weight)
                gradient=parent[:,1:130]
                original=parent[:,127:256]
                buffer=parent[:,200:329]
            elif name=='cross2':
                parent=torch.conv2d(images[0],weight)
                original=parent[:,127:129]
                buffer=parent[:,126:128]
                gradient=parent[:,128:130]
            elif channels==1:
                gradient=uniform
                parent=external_parent if name=='external1' else torch.conv2d(images[0],weight)
                original=parent[:,1:2] if name in ('views1','gradient1','secondary1','external1') else parent[:,3:4]
                buffer=parent[:,3:4] if name in ('views1','gradient1','secondary1','external1') else torch.conv2d(images[1],weight[:1])
                if name=='secondary1':
                    _,saved=torch.ops.aten.log_sigmoid_forward.default(parent)
                    original=parent[:,1:2]
                    gradient=parent[:,2:3]
                    buffer=saved[:,3:4]
                elif name in ('gradient1','external1'):
                    gradient=parent[:,2:3]
            elif channels==64:
                original,buffer=[torch.conv2d(image,weight) for image in images[1:]]
                gradient=torch.ops.aten.convolution_backward.default(uniform,images[0],identity,None,
                    [1,1],[0,0],[1,1],False,[0,0],1,[True,False,False])[0]
            else:
                gradient,original,buffer=[torch.conv2d(image,weight) for image in images]
            # This buffer is deliberately unrelated to exp(-abs(original)).
            if channels!=65:
                result=torch.ops.aten.log_sigmoid_backward.default(gradient,original,buffer)
            else:
                target=torch.empty_like(original)
                result=torch.ops.aten.log_sigmoid_backward.grad_input(gradient,original,buffer,grad_input=target)
                assert result is target
            xdna_train.synchronize()
        return gradient,original,buffer,result
    if args.capture_only:
        with xdna_train.lazy_graph_capture() as graph:
            values=step()
        (args.capture_only/f'{name}.json').write_text(json.dumps(graph,indent=1))
        plan=_C.plan_step_graph(graph)
        placed=[where for _,op,where in plan['placement'] if op.startswith('aten::log_sigmoid_backward.')]
        assert placed and all(where.endswith(' epi') for where in placed),placed
        if channels==64:
            assert any(stage['kind']=='epi' and stage['grad']=='dx' for stage in plan['stages']),'dX was not fused'
        print(name,'THREE-READ METADATA OK',flush=True)
        continue
    # Learn only the framework schema before requiring the actual engine.
    xdna_train.set_npu_mode(0)
    try:
        step()
    finally:
        xdna_train.set_npu_mode(2)
    if name=='external1':
        with torch.no_grad():
            external_parent=torch.conv2d(images[0],weight)
            xdna_train.synchronize()
    before=_C.allocator_stats()
    packs_before=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)
    _C.record_program_streams(True)
    try:
        values=step()
    finally:
        records=_C.record_program_streams(False)
    if args.streams:
        (args.streams/f'{name}.json').write_text(json.dumps(records,indent=1))
    streams=[stream for record in records for stream in record['streams']]
    backward=[stream for stream in streams if stream.get('selectors',{}).get('log_sigmoid_backward')]
    assert backward and all(bool(stream['selectors'].get('mat'))==(channels!=64) for stream in backward),'wrong derivative producer'
    if channels==1 or name in ('cross2','tiled129'):
        count=sum(bool(stream.get('selectors',{}).get('channel_layout')) for stream in streams)
        assert count>=(3 if name in ('gradient1','secondary1','cross2','tiled129','external1') else 2 if name=='views1' else 1),'missing independent operand projections'
        if name=='tiled129':
            assert count==6 and len(backward)==2,('wide plane schedule',count,len(backward))
        assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'saved parent was not bound'
    if name=='cross2':
        assert any(stream.get('selectors',{}).get('channel_layout') and '_q128' in stream['key'] for stream in streams),'missing adjacent-block input'
    if name in ('gradient1','secondary1','cross2','tiled129','external1'):
        packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
        assert packs==(0 if name=='external1' else 1),('projected gradient was host packed',packs)
    gradient,original,buffer,result=[value.cpu() for value in values]
    expected=torch.ops.aten.log_sigmoid_backward.default(gradient,original,buffer)
    same_bits(result,expected)
    if name=='natural3':
        _,saved=torch.ops.aten.log_sigmoid_forward.default(original)
        same_bits(buffer,saved)
    else:
        natural=torch.exp(-original.float().abs()).bfloat16()
        assert not torch.equal(buffer,natural),'fixture did not change the buffer'
    _C.retire_idle_program_contexts()
    kind='AUTOGRAD WITH REAL FORWARD BUFFER' if name=='natural3' else 'THREE DISTINCT NPU INPUTS, ARBITRARY BUFFER'
    print(name,kind,'EXACT BITS',flush=True)
print('LOG SIGMOID BACKWARD METADATA OK' if args.capture_only else 'LOG SIGMOID BACKWARD GRAPH OK',flush=True)
