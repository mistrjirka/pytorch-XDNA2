#!/usr/bin/env python3
"""Focused wide-pool values/global indices and backward correctness.

Forward and backward residency/correctness are mandatory for both a cold
same-graph index producer and a retained index observed before new NUP dY.
An unsupported internal backward crossing is never an allowed host boundary.
Root owns preparation and hardware execution. No imports/device work before main.
"""
from pathlib import Path
import argparse
import json
import os


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-backward-resident',action='store_true',default=True)
    parser.add_argument('--case',choices=('cold','observed','both'),default='both')
    parser.add_argument('--require-stripe',action='store_true',help='require the stamped stripe route instead of the legacy tiled route')
    args=parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_LAZY_GRAPH='1',XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    import torch.nn.functional as F
    import xdna_train
    from xdna_train.device import _C
    torch.set_num_threads(4);xdna_train.set_npu_mode(2)
    shape=(1,64,4,130)
    reference=((torch.arange(64*4*130).reshape(shape)*13)%17).to(torch.bfloat16)/16
    # Explicit first/interior/tiny-tail ties: the modular background has
    # four distinct entries per window and alone cannot prove first-max.
    for y,x,block in ((0,0,[[.75,.75],[.25,.5]]),(0,64,[[.25,.75],[.75,.5]]),
                      (2,128,[[.25,.5],[.75,.75]])):
        reference[:,:,y:y+2,x:x+2]=torch.tensor(block,dtype=torch.bfloat16)
    identity=torch.eye(64,dtype=torch.bfloat16).reshape(64,64,1,1)
    expected,expected_indices=F.max_pool2d(reference,2,2,return_indices=True)
    gradient=torch.full_like(expected,.125)
    expected_backward=torch.ops.aten.max_pool2d_with_indices_backward(
        gradient,reference,[2,2],[2,2],[0,0],[1,1],False,expected_indices)
    a=reference.to('xdna');w=identity.to('xdna');g=gradient.to('xdna')
    phases=[]
    def execute(name,operation):
        phase=dict(name=name,before=xdna_train.allocator_stats(),cpu_before=xdna_train.mapped_cpu_stats())
        _C.record_program_streams(True);_C.record_submissions(True)
        graph=[]
        try:
            with xdna_train.lazy_graph_capture() as graph:result=operation()
            xdna_train.synchronize()
        finally:
            phase.update(graph=graph,after=xdna_train.allocator_stats(),cpu_after=xdna_train.mapped_cpu_stats(),
                records=_C.record_program_streams(False),submissions=_C.record_submissions(False),schedules=_C.take_program_schedules())
            phase['index_host_decodes']=phase['after']['pool_index_host_decodes']-phase['before']['pool_index_host_decodes']
            phases.append(phase);args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(dict(phases=phases),indent=2))
        assert phase['index_host_decodes']==0, ('training decoded pool indices on the CPU', phase)
        return result,phase
    def forward():
        x=F.conv2d(a,w);values,indices=F.max_pool2d(x,2,2,return_indices=True)
        return x,values,indices
    def is_resident(phase):
        changed=[name for name,entry in phase['cpu_after'].items()
                 if entry.get('calls',0)>phase['cpu_before'].get(name,{}).get('calls',0)
                 and ('max_pool2d' in name or 'cpu_mapped' in name)]
        resident=not changed and all(phase['before'][key]==phase['after'][key]
                                    for key in ('lazy_consumed','lazy_materialized'))
        phase['resident']=resident;phase['internal_cpu_crossings']=changed
        return resident
    def require_stripes(phase, modes):
        streams=[s for record in phase['records'] for s in record['streams']]
        actual=[int(s['key'].rsplit('_',1)[-1].split('x')[14]) & 1
                for s in streams if s['family']=='max_pool_stripe']
        assert actual==modes, ('missing or out-of-order stripe dispatch', actual, modes, streams)
        assert not any(s['selectors'].get('pool') for s in streams if s['family']=='conv3x3w'),streams

    if args.case in ('cold','both'):
        def cold():
            x,values,indices=forward();dy=F.conv2d(g,w)
            dx=torch.ops.aten.max_pool2d_with_indices_backward(dy,x,[2,2],[2,2],[0,0],[1,1],False,indices)
            return values,indices,dx
        (cold_values,cold_indices,cold_dx),phase=execute('cold forward and backward',cold)
        assert is_resident(phase),('cold internal pool backward residency',phase)
        streams=[s for record in phase['records'] for s in record['streams']]
        if args.require_stripe:
            require_stripes(phase,[0,1])
        else:
            assert any(s['family']=='conv3x3w' and s['selectors'].get('pool') for s in streams),streams
            assert any(s['family']=='conv3x3w' and s['selectors'].get('epilogue') for s in streams),streams
            assert any(s['family']=='conv3x3w' and s['selectors'].get('merge') for s in streams),streams
        torch.testing.assert_close(cold_values.cpu(),expected,rtol=0,atol=0)
        before=xdna_train.allocator_stats()['pool_index_host_decodes']
        torch.testing.assert_close(cold_indices.cpu(),expected_indices,rtol=0,atol=0)
        phase['explicit_index_host_decodes']=xdna_train.allocator_stats()['pool_index_host_decodes']-before
        assert phase['explicit_index_host_decodes']==1, phase
        torch.testing.assert_close(cold_dx.cpu(),expected_backward,rtol=0,atol=0)
        del cold_values,cold_indices,cold_dx
        args.output.write_text(json.dumps(dict(phases=phases,backward_residency='PASS'),indent=2))
        if args.case=='cold':
            print('cold same-graph wide pool forward/index/backward residency and exact correctness PASS',flush=True);return
    (x,values,indices),forward_phase=execute('wide pool indices',forward)
    for key in ('lazy_consumed','lazy_materialized'):
        assert forward_phase['before'][key]==forward_phase['after'][key],(key,forward_phase)
    for name in ('aten::max_pool2d_with_indices','aten::max_pool2d_with_indices.rows'):
        assert forward_phase['cpu_after'].get(name,{}).get('calls',0)==forward_phase['cpu_before'].get(name,{}).get('calls',0),(name,forward_phase)
    streams=[s for record in forward_phase['records'] for s in record['streams']]
    if args.require_stripe:
        require_stripes(forward_phase,[0])
    else:
        assert any(s['family']=='conv3x3w' and s['selectors'].get('pool') for s in streams),streams
        assert any(s['family']=='parameter_pack' and 'rowcopy_' in s['key'] for s in streams),streams
    # Observe the saved indices before backward: their actual private rows must
    # survive that observer, rather than being owned only by its pending closure.
    before=xdna_train.allocator_stats()['pool_index_host_decodes']
    torch.testing.assert_close(indices.cpu(),expected_indices,rtol=0,atol=0)
    forward_phase['explicit_index_host_decodes']=xdna_train.allocator_stats()['pool_index_host_decodes']-before
    assert forward_phase['explicit_index_host_decodes']==1, forward_phase
    torch.testing.assert_close(values.cpu(),expected,rtol=0,atol=0)
    del values
    def backward():
        dy=F.conv2d(g,w)
        return torch.ops.aten.max_pool2d_with_indices_backward(dy,x,[2,2],[2,2],[0,0],[1,1],False,indices)
    dx,backward_phase=execute('wide pool backward after index observer',backward)
    resident=is_resident(backward_phase)
    if args.require_stripe:
        require_stripes(backward_phase,[1])
    args.output.write_text(json.dumps(dict(phases=phases,backward_residency='PASS' if resident else 'OPEN'),indent=2))
    torch.testing.assert_close(dx.cpu(),expected_backward,rtol=0,atol=0)
    torch.testing.assert_close(indices.cpu(),expected_indices,rtol=0,atol=0)
    assert not args.require_backward_resident or resident,('internal wide pool backward residency OPEN',backward_phase)
    print('wide pool: resident forward, exact values/global saved indices, observer-surviving backward correctness PASS; backward residency',
          'PASS' if resident else 'OPEN',flush=True)


if __name__=='__main__':main()
