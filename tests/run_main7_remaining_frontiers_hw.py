#!/usr/bin/env python3
"""Four bounded current-frontend frontiers; internal CPU loss is NOT allowed.

Root owns backend/native/images/HW. --cpu-oracle-only never imports the backend.
--plan-only uses the real frontends with a false compiler and requires zero dispatch.
Default execution requires real identity NUP producers, correctness, and strict
internal residency. Raw preobserver diagnostics survive failures.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import tempfile

ROOT=Path(__file__).resolve().parents[1]
CASES=('adaptive','linear','mse','mse_bf16','cross_entropy')
SHAPES={'adaptive':(1,64,4,4),'linear':(1,512,7,7),'mse':(1,64,4,4),
        'mse_bf16':(2,3,8,8),'cross_entropy':(2,64,1,1)}


def inputs(torch,case,dtype,shape):
    count=1
    for n in shape:count*=n
    x=(((torch.arange(count).reshape(shape)*13)%17)-8).to(dtype)/32
    extra={}
    if case=='linear':
        # K=25088 remains genuinely large; sparse exact power-of-two weights
        # avoid a noisy large reduction, not the actual registered frontend.
        k=512*7*7;weight=torch.zeros(64,k,dtype=dtype)
        for row in range(64):
            weight[row,(row*383)%k]=.5
            weight[row,k-1-row*379]=-.25
        extra['weight']=weight.requires_grad_()
    if case=='mse':
        extra['target']=((torch.arange(count).reshape(shape)%7)-3).float()/32
    if case=='mse_bf16':
        # The autoencoder uses its BF16 image as the reconstruction target.
        extra['target']=x.clone()
    if case=='cross_entropy':extra['target']=torch.tensor([3,shape[1]-7],dtype=torch.long)
    if case in ('adaptive','linear'):
        grad_shape=(1,64,7,7) if case=='adaptive' else (1,64,1,1)
        size=1
        for n in grad_shape:size*=n
        extra['upstream']=((torch.arange(size).reshape(grad_shape)%5)-2).to(dtype)/64
    return x,extra


def boundary(F,case,y,extra,ce_bf16):
    # Keep these ordinary current Python frontends, including .float() and
    # flatten. No synthetic mm graph, alternate lowering, or CPU substitute.
    if case=='adaptive':return F.adaptive_avg_pool2d(y,(7,7))
    if case=='linear':return F.linear(y.flatten(1),extra['weight'])
    if case in ('mse','mse_bf16'):
        return F.mse_loss(y if case=='mse_bf16' else y.float(),extra['target'],reduction='mean')

    logits=y.flatten(1)
    return F.cross_entropy(logits if ce_bf16 else logits.float(),extra['target'],reduction='mean')


def producer_weight(torch,case,channels,dtype):
    # An exact half-scale projection makes the reconstruction error nonzero.
    factor=.5 if case=='mse_bf16' else 1
    return torch.eye(channels,dtype=dtype).reshape(channels,channels,1,1)*factor


def cpu_oracle(torch,F,case,dtype,shape,ce_bf16):
    x,extra=inputs(torch,case,dtype,shape)
    x.requires_grad_();channels=x.shape[1]
    y=F.conv2d(x,producer_weight(torch,case,channels,dtype))
    out=boundary(F,case,y,extra,ce_bf16)
    upstream=extra.get('upstream')
    if case=='linear':upstream=upstream.flatten(1)
    wrt=(y,extra['weight']) if case=='linear' else (y,)
    grads=torch.autograd.grad(out,wrt,grad_outputs=upstream)
    expected_shape=(1,64,7,7) if case=='adaptive' else (1,64) if case=='linear' else ()
    assert tuple(out.shape)==expected_shape
    assert tuple(grads[0].shape)==shape
    if case=='linear':assert tuple(grads[1].shape)==(64,25088)
    for value in (out,*grads):
        assert torch.isfinite(value).all() and torch.count_nonzero(value)>0
    return tuple(value.detach() for value in (out,*grads))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CASES,required=True)
    parser.add_argument('--ce-bf16',action='store_true',help='use the benchmark’s direct BF16 C100 logits')
    parser.add_argument('--autoencoder-size',action='store_true',help='use the benchmark’s full reconstruction tensor shape')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--cpu-oracle-only',action='store_true')
    modes.add_argument('--plan-only',action='store_true')
    parser.add_argument('--output',type=Path,help='JSON source/graph/records/CPU diagnostics, including on failure')
    args=parser.parse_args()
    if args.ce_bf16 and args.case!='cross_entropy':parser.error('--ce-bf16 requires --case cross_entropy')
    if args.autoencoder_size and args.case!='mse_bf16':parser.error('--autoencoder-size requires --case mse_bf16')
    shape=(16,3,128,128) if args.autoencoder_size else (2,100,1,1) if args.ce_bf16 else SHAPES[args.case]
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_LAZY_GRAPH='1',XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    references=[cpu_oracle(torch,F,args.case,dtype,shape,args.ce_bf16) for dtype in (torch.bfloat16,torch.float32)]
    if args.cpu_oracle_only:
        print(args.case,'independent CPU BF16/FP32 output and boundary-gradient oracles PASS',
              [(list(t.shape),float(t.float().norm())) for t in references[0]],flush=True)
        return

    import xdna_train
    from xdna_train.device import _C
    xdna_train.register_xdna_device();xdna_train.set_npu_mode(2)
    evidence=args.output or Path(tempfile.mkdtemp(prefix='main7-'+args.case+'-'))/'diagnostics.json'
    paths=(str(Path(__file__).resolve().relative_to(ROOT)),'xdna_train/dense_layers.py','xdna_train/pixel_linear.py',
           'xdna_train/device.py','xdna_train/_native/torch_xdna_device.cpp','xdna_train/_native/step_planner.inc')
    report=dict(case=args.case,mode='zero-dispatch metadata' if args.plan_only else 'strict actual',
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        source_mapping=dict(shape=shape,linear_weight=[64,25088] if args.case=='linear' else None,
            producer=('real F.conv2d(external BF16 input, half-scale channel identity)' if args.case=='mse_bf16'
                      else 'real F.conv2d(external BF16 input, channel identity)'),
            upstream='real identity NUP producer' if args.case in ('adaptive','linear') else 'autograd scalar seed',
            frontend={'adaptive':'F.adaptive_avg_pool2d(y,(7,7))','linear':'F.linear(y.flatten(1),weight)',
                      'mse':'F.mse_loss(y.float(),target)','mse_bf16':'F.mse_loss(y,target)','cross_entropy':('F.cross_entropy(y.flatten(1),labels)' if args.ce_bf16 else 'F.cross_entropy(y.flatten(1).float(),labels)')}[args.case],
            external=['producer inputs','identity weights','linear weight or loss target/labels'],
            internal=['producer result','flatten/cast/operator','operator backward and boundary gradients'],
            policy='Internal CPU loss/adaptive/dense work is unsupported MAIN7 work, never an allowed boundary.'),status='setup')
    def save():
        evidence.parent.mkdir(parents=True,exist_ok=True);evidence.write_text(json.dumps(report,indent=2))
    print('diagnostics:',evidence,flush=True);save()
    false_compiler=None
    try:
        x,extra=inputs(torch,args.case,torch.bfloat16,shape)
        a=x.to('xdna').requires_grad_()
        extra={name:value.detach().to('xdna').requires_grad_(name=='weight') for name,value in extra.items()}
        channels=x.shape[1]
        identity=producer_weight(torch,args.case,channels,torch.bfloat16).to('xdna')
        grad_identity=torch.eye(64,dtype=torch.bfloat16).reshape(64,64,1,1).to('xdna') if 'upstream' in extra else None
        if args.plan_only:
            from xdna_tools.design_sources import program_source_identity
            false_compiler=tempfile.TemporaryDirectory(prefix='main7-false-compiler-')
            _C.configure_program_compiler(false_compiler.name,program_source_identity(ROOT/'xdna_train/_designs'),['/bin/false'])
        report.update(status='execute',before=xdna_train.allocator_stats(),cpu_before=xdna_train.mapped_cpu_stats())
        _C.record_program_streams(True);_C.record_submissions(True);graph=[]
        try:
            with xdna_train.lazy_graph_capture() as graph:
                y=F.conv2d(a,identity)
                out=boundary(F,args.case,y,extra,args.ce_bf16)
                upstream=F.conv2d(extra['upstream'],grad_identity) if grad_identity is not None else None
                if args.case=='linear':upstream=upstream.flatten(1)
                wrt=(y,extra['weight']) if args.case=='linear' else (y,)
                grads=torch.autograd.grad(out,wrt,grad_outputs=upstream)
            xdna_train.synchronize()
        finally:
            report.update(graph=graph,records=_C.record_program_streams(False),submissions=_C.record_submissions(False),
                schedules=_C.take_program_schedules(),after=xdna_train.allocator_stats(),cpu_after=xdna_train.mapped_cpu_stats())
            save()  # Preserve actual evidence before planner diagnostics or observers.
            try:report['plan']=_C.plan_step_graph(graph) if graph else None
            except Exception as exc:report['plan_error']=repr(exc)
            report['cpu_deltas']={name:entry.get('calls',0)-report['cpu_before'].get(name,{}).get('calls',0)
                for name,entry in report['cpu_after'].items() if entry.get('calls',0)>report['cpu_before'].get(name,{}).get('calls',0)}
            save()
        if args.plan_only:
            assert not report['records'] and not report['submissions'],'metadata dispatched work'
            for key in ('lazy_graph_chains','lazy_graph_backward_chains','npu_adam_params','npu_adam_flat_params'):
                assert report['after'][key]==report['before'][key],key
            report['status']='zero-dispatch metadata PASS';save();return
        streams=[s for record in report['records'] for s in record['streams']]
        expected_wp=shape[3]+2;expected_chunks=(channels+63)//64
        producer_streams=[]
        for stream in streams:
            if stream['family']!='conv3x3w':continue
            words=shlex.split(stream['arguments']);options=dict(zip(words[::2],words[1::2]))
            selectors=stream.get('selectors') or {}
            if (options.get('--wp')!=str(expected_wp) or options.get('--chunks')!=str(expected_chunks)
                    or any(selectors.get(k,0) for k in ('merge','pool','maxp','epilogue'))):continue
            if channels>128:
                # Native streams_conv repeats the FULL input recipe once per
                # 128-output-channel block. chunks counts INPUT chunks (8),
                # not output-part width (2). SourceRows may split those eight
                # chunks into four 2:128 planes; literal inputs use stride512.
                direct=options.get('--in-cin')==str(channels) and '--srcs' not in options
                planes=options.get('--srcs')==','.join(['2:128']*(channels//128)) and '--in-cin' not in options
                if selectors.get('prologue')!=2 or not (direct or planes):continue
                if any(selectors.get(k,0) for k in ('split','fold','unfold','phase','coef','add','mat','combine')):continue
            producer_streams.append(stream)
        expected_parts=(channels+127)//128
        report.update(producer_streams=producer_streams,producer_expected_parts=expected_parts,
                      producer_observed_parts=len(producer_streams));save()
        covered=len(producer_streams)==expected_parts if channels>128 else bool(producer_streams)
        if args.ce_bf16:
            events={'aten::_log_softmax.','aten::nll_loss_forward.','aten::nll_loss_backward.','aten::_log_softmax_backward_data.'}
            assert events <= {n['op'] for n in graph},'missing original BF16 CE events'
            assert sum(s['family']=='float_ce' for s in streams)==4*shape[0],'missing device CE arithmetic'
        if args.case=='mse_bf16':
            assert {'aten::mse_loss.', 'aten::mse_loss_backward.'} <= {n['op'] for n in graph}
            compute=[s for r in report['records'] if r['phase']=='npu_bf16_mse'
                     for s in r['streams'] if s['family']=='float_loss']
            # Each map stage batches up to 16 128-pixel row tiles. Forward
            # also folds the FP32 tile partials down to a single scalar.
            tiles=shape[0]*shape[2]*((shape[3]+127)//128)
            expected_compute=2*((tiles+15)//16)
            while True:
                tiles=(tiles+127)//128
                expected_compute+=(tiles+15)//16
                if tiles==1:break
            assert len(compute)==expected_compute, 'missing device BF16 MSE arithmetic'
        assert report['submissions'] and covered,'source identity NUP output-part coverage missing (upstream alone is insufficient)'
        assert report['after']['lazy_graph_chain_stages']>report['before']['lazy_graph_chain_stages'],'producer did not execute'
        # Snapshot above is authoritative: observations below are external and
        # cannot hide an internal CPU crossing or count as producer execution.
        from npu_tolerance import within
        numeric=[]
        for name,actual,bf16,fp32 in zip(('output','dSource','dWeight'),(out,*grads),*references):
            ok,error,bound=within(actual.detach().cpu(),bf16,fp32)
            numeric.append(dict(name=name,ok=ok,error=error,bound=bound))
        report['numeric']=numeric;save()
        for entry in numeric:assert entry['ok'],entry
        for key in ('lazy_consumed','lazy_materialized'):
            assert report['after'][key]==report['before'][key],(key,report['before'][key],report['after'][key])
        tokens=('adaptive_avg','mse','softmax','nll_loss','cross_entropy','cpu_mapped','aten::mm','aten::addmm',
                'npu_conv3x3w.dw.pack','npu_conv3x3w.dw.unpack')
        # The mapped-CPU profiler also times executor metadata/preparation
        # and submission. Keep excluding only these exact profiling labels;
        # CPU fallbacks, materializations and pack/unpack remain failures.
        executor_timers={'npu_bf16_mse', 'npu_bf16_mse.metadata', 'npu_bf16_mse.prepare'}
        crossings={name:count for name,count in report['cpu_deltas'].items()
                   if name not in executor_timers and any(token in name for token in tokens)}
        assert not crossings,('internal operator/loss CPU residency remains OPEN',crossings)
        report['status']='strict resident boundary and numerical PASS';save()
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc));save();raise
    finally:
        if false_compiler:false_compiler.cleanup()
    print(args.case,report['status'],flush=True)


if __name__=='__main__':main()
