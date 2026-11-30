#!/usr/bin/env python3
"""Root-only adaptive capability smoke: real blocked producers, original FWD/BWD.
CPU oracle mode never imports the backend. No optimizer or frontend rewrite.
"""
from pathlib import Path
import argparse
import json
import os
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels',type=int,choices=(64,128,512),default=64)
    parser.add_argument('--non-power-bins', action='store_true',
                        help='exercise mixed 2- and 3-element bin extents on both axes')
    parser.add_argument('--float-input', action='store_true',
                        help='cast both real BF16 NPU producers to Float before adaptive forward/backward')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--cpu-oracle-only',action='store_true')
    modes.add_argument('--plan-only',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_LAZY_GRAPH='1',XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4);c=args.channels
    size, pooled = (5, 3) if args.non_power_bins else (4, 7)
    ref=(((torch.arange(c*size**2).reshape(1,c,size,size)*13)%17)-8).to(torch.bfloat16)/32
    gradient=((torch.arange(c*pooled**2).reshape(1,c,pooled,pooled)%5)-2).to(torch.bfloat16)/64
    oracle=(ref.float() if args.float_input else ref.clone()).requires_grad_()
    expected=F.adaptive_avg_pool2d(oracle,(pooled,pooled))
    expected_dx,=torch.autograd.grad(expected,oracle,gradient.to(oracle.dtype))
    assert torch.isfinite(expected).all() and torch.isfinite(expected_dx).all() and torch.count_nonzero(expected_dx)
    if args.cpu_oracle_only:
        print('C',c,'CPU original adaptive FWD/BWD oracle PASS');return
    import xdna_train
    from xdna_train.device import _C
    xdna_train.register_xdna_device();xdna_train.set_npu_mode(2)
    output=args.output or Path(tempfile.mkdtemp(prefix='adaptive-'))/'diagnostics.json'
    data=dict(channels=c,input_size=size,pooled_size=pooled,float_input=args.float_input,status='setup')
    def save():output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(data,indent=2))
    a=ref.to('xdna').requires_grad_();g=gradient.to('xdna')
    identity=torch.eye(c,dtype=torch.bfloat16).reshape(c,c,1,1).to('xdna')
    compiler=None
    try:
        if args.plan_only:
            from xdna_tools.design_sources import program_source_identity
            compiler=tempfile.TemporaryDirectory(prefix='adaptive-false-compiler-')
            _C.configure_program_compiler(compiler.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
        data.update(before=xdna_train.allocator_stats(),cpu_before=xdna_train.mapped_cpu_stats())
        _C.record_program_streams(True);_C.record_submissions(True);graph=[]
        try:
            with xdna_train.lazy_graph_capture() as graph:
                source=F.conv2d(a,identity)
                if args.float_input:source=source.float()
                result=F.adaptive_avg_pool2d(source,(pooled,pooled))
                dy=F.conv2d(g,identity)
                if args.float_input:dy=dy.float()
                dx,=torch.autograd.grad(result,source,dy)
            xdna_train.synchronize()
        finally:
            data.update(graph=graph,after=xdna_train.allocator_stats(),cpu_after=xdna_train.mapped_cpu_stats(),
                records=_C.record_program_streams(False),submissions=_C.record_submissions(False),schedules=_C.take_program_schedules())
            save()
            data['plan']=_C.plan_step_graph(graph) if graph else None;save()
        if args.plan_only:
            assert not data['records'] and not data['submissions'],'metadata dispatched'
            for key in ('lazy_graph_chains','lazy_graph_backward_chains'):
                assert data['after'][key]==data['before'][key],key
            data['status']='zero-dispatch PASS';save();return
        for key in ('lazy_consumed','lazy_materialized'):
            assert data['after'][key]==data['before'][key],(key,data)
        crossings={name:entry['calls']-data['cpu_before'].get(name,{}).get('calls',0)
                   for name,entry in data['cpu_after'].items() if 'adaptive_avg' in name and entry['calls']>data['cpu_before'].get(name,{}).get('calls',0)}
        assert not crossings,('internal adaptive CPU crossing',crossings)
        streams=[stream for record in data['records'] for stream in record['streams']]
        groups=c//(16 if args.float_input else 64)
        expected_compute=(pooled**2*groups+15)//16+(size**2*groups+15)//16
        if args.float_input:
            assert sum(n['op']=='aten::_to_copy.' for n in graph)==2,'missing original Float casts'
            # The row cast lowers one frame per spatial pixel and 64-channel block.
            expected_casts = (size**2 + pooled**2) * (c // 64)
            assert sum(s['family']=='float_loss' for s in streams)==expected_casts, 'missing device casts'
        assert sum(s['family']=='adaptive_pool' for s in streams)==expected_compute,'missing original FWD/BWD arithmetic'
        assert data['submissions'] and sum(s['family']=='conv3x3w' for s in streams)==2*((c+127)//128),'missing real producer parts'
        # All source/residency evidence precedes output observers.
        torch.testing.assert_close(result.cpu(),expected.detach(),rtol=0,atol=0)
        torch.testing.assert_close(dx.cpu(),expected_dx,rtol=0,atol=0)
        data['status']='strict resident original FWD/BWD exact PASS';save();print(c,data['status'])
    except BaseException as exc:
        data.update(status='FAIL',error=repr(exc));save();raise
    finally:
        if compiler:compiler.cleanup()


if __name__=='__main__':main()
