"""Saved P/M/V readers retain immutable interleaved fields before overwrite."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import weakref
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('flat','native','flat_singleton'),action='append')
parser.add_argument('--partial',action='store_true',help='Preserve different saved reads of each full field root')
parser.add_argument('--strided',action='store_true',help='Keep all batches in partial channel reads')
parser.add_argument('--graph',choices=(0,1),type=int,default=1)
parser.add_argument('--consume-rows',action='store_true',help='Read saved fields in real NPU convolutions before any CPU observation')
parser.add_argument('--capture-rows',type=Path,help='Capture real ready-field consumer requirements without consumer dispatch')
args=parser.parse_args()
if args.strided and not args.partial:parser.error('--strided requires --partial')
if args.capture_rows and (not args.consume_rows or not args.case or len(args.case)!=1):
    parser.error('--capture-rows requires --consume-rows and exactly one --case')
os.environ['XDNA_LAZY_GRAPH']=str(args.graph)
if args.consume_rows:os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
xdna_train.set_npu_mode(2)
beta1,beta2=(.5,.5) if args.consume_rows else (.9,.999)

for case in args.case or ('flat','native','flat_singleton'):
    shape=((128,128,3,3) if case=='native' else
           (2,64,1,1) if case=='flat_singleton' else (2,4,2,2) if args.partial else (2,64,2,2))
    refs=[torch.full(shape,-.5,dtype=torch.bfloat16),torch.zeros(shape,dtype=torch.bfloat16),
          torch.zeros(shape,dtype=torch.bfloat16)]
    if args.partial:
        channel=torch.arange(shape[1]).reshape(1,shape[1],1,1)
        refs[0]=torch.where(channel%3==0,.5,-.5).expand(shape).clone().bfloat16()
    values=[value.to('xdna') for value in refs]
    def saved_reads(tensors):
        if args.partial:
            first=(63,31,95) if case=='native' else (1,0,2)
            batches=shape[0] if args.strided else 1
            reads=[value[:batches,start:start+2] for value,start in zip(tensors,first)]
        else:reads=tensors
        result=[F.relu(value) for value in reads]
        result.append(F.leaky_relu(reads[0],negative_slope=.25))
        if args.partial:
            start=64 if case=='native' else 2
            result.append(F.leaky_relu(tensors[0][1:2,start:start+1],negative_slope=.25))
        return result
    gradient=torch.full(shape,.25,dtype=torch.bfloat16)
    g=gradient.to('xdna')
    initial=xdna_train.allocator_stats()
    for step in (1,2):
        before=xdna_train.allocator_stats();_C.record_program_streams(True)
        torch._fused_adam_([values[0]],[g],[values[1]],[values[2]],[],[torch.tensor(float(step))],
            lr=.125,beta1=beta1,beta2=beta2,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        xdna_train.synchronize()
        records=_C.record_program_streams(False);after=xdna_train.allocator_stats()
        assert after['npu_adam_params']+after['npu_adam_flat_params']-before['npu_adam_params']-before['npu_adam_flat_params']==1
        torch._fused_adam_([refs[0]],[gradient],[refs[1]],[refs[2]],[],[torch.tensor(float(step))],
            lr=.125,beta1=beta1,beta2=beta2,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        copies=[stream for record in records for stream in record['streams'] if stream['key'].startswith('adam:param_n')]
        assert len(copies)==(3 if step==2 else 0),(case,step,records)
        assert after['npu_adam_host_fills']==before['npu_adam_host_fills'],(case,step,'early CPU state read')
        if args.consume_rows:print(case,'optimizer update',step,'complete',flush=True)
        if step==1:
            saved=saved_reads(values)
            expected=saved_reads(refs)
            xdna_train.synchronize()
            ready=xdna_train.allocator_stats()
            assert ready['lazy_created']-after['lazy_created']>=len(saved),'saved readers were not lazy'
            assert ready['lazy_materialized']==after['lazy_materialized']
            assert ready['npu_adam_host_fills']==after['npu_adam_host_fills']
        else:
            assert after['lazy_materialized']==before['lazy_materialized'],'preservation materialized a saved reader'
    final=xdna_train.allocator_stats()
    assert final['npu_adam_params']+final['npu_adam_flat_params']-initial['npu_adam_params']-initial['npu_adam_flat_params']==2
    origin='lazy_graph_optimizer_executions' if args.graph else 'single_op_optimizer_executions'
    assert final[origin]-initial[origin]==2,(case,'wrong optimizer origin')
    if args.consume_rows:
        # Binary-exact moments isolate field layout/version/prologue binding
        # from the convolution engine's separate shared-exponent rounding.
        weights={width:torch.full((1,width,1,1),1/width,dtype=torch.bfloat16).to('xdna')
                 for width in {value.shape[1] for value in saved}}
        capture=None
        if args.capture_rows:
            from xdna_tools.design_sources import program_source_identity
            args.capture_rows.parent.mkdir(parents=True,exist_ok=True)
            capture=tempfile.TemporaryDirectory(dir=args.capture_rows.parent)
            _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
            _C.take_program_schedules()
            _C.record_submissions(True)
        chosen=(3,1,2,4) if args.partial else ((3,) if case=='native' else (3,1,2))
        for role in chosen:
            before=xdna_train.allocator_stats()
            packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)
            _C.record_program_streams(True)
            output=F.conv2d(saved[role],weights[saved[role].shape[1]])
            xdna_train.synchronize()
            records=_C.record_program_streams(False)
            after=xdna_train.allocator_stats()
            if not args.capture_rows:
                assert after['lazy_graph_chains']>before['lazy_graph_chains'],(case,role,'consumer did not execute on NPU')
                assert after['lazy_materialized']==before['lazy_materialized'],(case,role,'saved field was materialized on CPU')
                assert after['npu_adam_host_fills']==before['npu_adam_host_fills'],(case,role,'field crossed CPU')
                assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)==packs,(case,role,'field was host packed')
                converted=[s for record in records for s in record['streams'] if s['key'].startswith('parameter_pack:rows_')]
                assert converted and any('_finish0' in s['key'] for s in converted),(case,role,'declared field prefix did not run')
            else:
                assert after['lazy_graph_chains']==before['lazy_graph_chains'],(case,role,'capture ran a consumer chain')
            wanted=expected[role].mean(dim=1,keepdim=True) if args.partial else expected[role][:,:1]
            torch.testing.assert_close(output.cpu(),wanted,rtol=0,atol=0)
            print(case,'saved field',role,'consumer metadata/CPU fallback' if args.capture_rows else
                  'real NPU consumer, zero CPU materialization/packing, exact result',flush=True)
        if args.capture_rows:
            schedules=[schedule for schedule in _C.take_program_schedules() if schedule]
            assert schedules,'no real ready-field requirements captured'
            assert all(any('parameter_pack' in item['capabilities'] for item in schedule)
                       for schedule in schedules),'saved field consumer lost its declared prefix'
            assert not _C.record_submissions(False),'consumer capture dispatched NPU work'
            args.capture_rows.write_text(json.dumps({'schedules':schedules},indent=2))
            capture.cleanup()
    for actual,wanted in zip(values,refs):
        torch.testing.assert_close(actual.cpu(),wanted,rtol=0,atol=0)
    owners=[weakref.ref(value) for value in values]
    del actual,values,g
    assert all(owner() is None for owner in owners),'snapshot retained its original tensor'
    for actual,wanted in zip(saved,expected):
        torch.testing.assert_close(actual.cpu(),wanted,rtol=0,atol=0)
    print(case,'partial' if args.partial else 'whole','two NPU updates, three field snapshots, shared P snapshot, exact saved/current P/M/V',flush=True)
print('STATE FIELD SNAPSHOTS OK',flush=True)
