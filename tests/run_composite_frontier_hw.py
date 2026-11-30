"""Actual functional flat-composite piece -> dW -> fused Adam diagnostic.

Keep the original frontier: two identity-conv grids, functional cat and
joined+joined, then the first piece's noncontiguous 4-D view. No cat.out or
per-piece arithmetic substitution. Bootstrap/ready captures are metadata,
not hardware residency proof. Root owns native/images/keys and execution.
"""
import argparse,json,os,tempfile,time
from pathlib import Path
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',XDNA_PROFILE_MAPPED_CPU='1',XDNA_LAZY_GRAPH='1')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--width',type=int,choices=(33,65),default=33)
capture_mode=parser.add_mutually_exclusive_group()
capture_mode.add_argument('--plan-only',type=Path,help='false compiler before the complete original pipeline; zero dispatch')
capture_mode.add_argument('--bootstrap-plan-only',type=Path,help='false compiler before just the two identity producers; zero dispatch')
capture_mode.add_argument('--ready-source-plan-only',type=Path,help='real identity producers, then false compiler for ONE functional composite/dW/Adam consumer')
parser.add_argument('--records',type=Path,help='all actual typed stream records, also retained before a strict failure')
parser.add_argument('--diagnostics',type=Path,help='graphs/plans/schedules, submission fingerprints and preobserver counters')
args=parser.parse_args()
import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from xdna_tools.design_sources import program_source_identity
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def expected_gradient(width):
    # X=1/8, first-piece dY=2*(1/8)=1/4, batch=2. Every
    # product/sum and all nine final coefficients are exact in FP32/BF16.
    taps=torch.tensor([[(4-abs(row-1))*(width-abs(column-1))/16
                        for column in range(3)] for row in range(3)],dtype=torch.float32)
    return taps.bfloat16().reshape(1,1,3,3).expand(64,64,3,3).clone()


def adam(tensors,gradient,step):
    torch._fused_adam_([tensors[0]],[gradient],[tensors[1]],[tensors[2]],[],[torch.tensor(float(step))],
        lr=.125,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)


def first_piece(x,y):
    joined=torch.cat([x.flatten(1),y.flatten(1)],1)
    expression=joined+joined
    dy=expression[:,:x.numel()//x.size(0)].view(x.shape)
    # This row gap is intentional: the second feature grid still occupies
    # the remainder of each batch row. Do not normalize/contiguous this view.
    assert dy.stride(0)==joined.size(1) and not dy.is_contiguous()
    return joined,expression,dy


width=args.width
shape_a=(2,64,4,width);shape_b=(2,64,2,(width+1)//2)
a=torch.full(shape_a,.125,dtype=torch.bfloat16).to('xdna')
b=torch.full(shape_b,.25,dtype=torch.bfloat16).to('xdna')
identity=torch.eye(64,dtype=torch.bfloat16).reshape(64,64,1,1).to('xdna')
reference=[torch.full((64,64,3,3),.75,dtype=torch.bfloat16),
           torch.zeros((64,64,3,3),dtype=torch.bfloat16),torch.zeros((64,64,3,3),dtype=torch.bfloat16)]
state=[value.to('xdna') for value in reference]
gradient_reference=expected_gradient(width)
phases=[];records=[];capture=None
metadata_path=args.plan_only or args.bootstrap_plan_only or args.ready_source_plan_only
mapping=dict(piece_a=list(shape_a),piece_b=list(shape_b),flat_row_values=64*(4*width+2*((width+1)//2)),
             gradient_shape=list(shape_a),weight_shape=[64,64,3,3],external_inputs=['a','b','identity','initial P/M/V','step scalar'],
             internal_values=['x','y','functional cat','functional add','selected dy','dW gradient'])


def save():
    if args.records:
        args.records.parent.mkdir(parents=True,exist_ok=True)
        args.records.write_text(json.dumps(records,indent=2))
    payload=dict(width=width,source_mapping=mapping,phases=phases)
    for path in (args.diagnostics,metadata_path):
        if path:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(payload,indent=2))


def disable_compilation():
    global capture
    parent=metadata_path.parent
    parent.mkdir(parents=True,exist_ok=True)
    capture=tempfile.TemporaryDirectory(dir=parent)
    _C.configure_program_compiler(capture.name,program_source_identity(ROOT/'xdna_train/_designs'),['/bin/false'])


def execute(label,operation):
    before=xdna_train.allocator_stats();cpu_before=xdna_train.mapped_cpu_stats()
    _C.record_program_streams(True);_C.record_submissions(True)
    graph=[];started=time.monotonic()
    try:
        with xdna_train.lazy_graph_capture() as graph:
            result=operation()
        xdna_train.synchronize()
    finally:
        actual=_C.record_program_streams(False)
        fingerprints=_C.record_submissions(False)
        after=xdna_train.allocator_stats();cpu_after=xdna_train.mapped_cpu_stats()
        schedules=_C.take_program_schedules()
        records.extend(actual)
        phase=dict(label=label,elapsed=time.monotonic()-started,graph=graph,
                   plan=_C.plan_step_graph(graph) if graph else None,schedules=schedules,
                   records=actual,submissions=fingerprints,before=before,after=after,
                   cpu_before=cpu_before,cpu_after=cpu_after)
        phases.append(phase);save()
    return result,phase


def producers():
    return F.conv2d(a,identity),F.conv2d(b,identity)


def consume(x,y,step):
    joined,expression,dy=first_piece(x,y)
    gradient=torch.ops.aten.convolution_backward(dy,a,state[0],None,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False])[1]
    adam(state,gradient,step)
    return x,y,joined,expression,dy,gradient


def candidate(phase):
    graph=phase['graph']
    adds=[node for node in graph if node['op']=='aten::add.Tensor']
    assert len(adds)==1,('candidate changed',graph)
    add=adds[0];row=mapping['flat_row_values']
    # dense_views may canonicalize [B,N] to [B,N,1,1], while the
    # functional cat itself remains a virtual alias with no recorded node.
    # first_piece() still constructs the original functional Python case.
    for operand in add['args'][:2]:
        assert operand['sh'] in ([2,row],[2,row,1,1]) and operand['o']==0,('not one full-root add',add)
        assert operand['st']==([row,1] if len(operand['sh'])==2 else [row,1,1,1]),'add lost its full-root view'
    assert add['args'][0]['s']==add['args'][1]['s'],'joined+joined source changed'
    assert len(add['out'])==1 and add['out'][0]['s']!=add['args'][0]['s'],'functional add became an alias'
    assert add['out'][0]['sh'] in ([2,row],[2,row,1,1]),'add output is not the complete composite'
    assert not any(node['op']=='aten::cat.out' for node in graph),'do not substitute flat_parts.out'
    backwards=[node for node in graph if node['op']=='aten::convolution_backward_overrideable.']
    assert len(backwards)==1
    dy=backwards[0]['args'][0]
    assert dy['s']==add['out'][0]['s'] and dy['sh']==mapping['piece_a'] and dy['o']==0,'dY lost the add-output piece'
    assert dy['st']==[row,4*args.width,args.width,1],'dY lost the composite batch-row gap'
    producers=[node for node in graph if node['op']=='aten::convolution_overrideable.']
    if phase['label']!='one ready-source consumer':
        assert len(producers)==2,'original pipeline lost an identity source'
        for producer,shape in zip(producers,(mapping['piece_a'],mapping['piece_b'])):
            assert producer['args'][0]['sh']==shape and producer['out'][0]['sh']==shape
            assert producer['args'][1]['sh']==[64,64,1,1]
        assert producers[0]['args'][1]['s']==producers[1]['args'][1]['s'],'identity sources changed'
        assert backwards[0]['args'][1]['s']==producers[0]['args'][0]['s'],'dW lost its explicit external X'


def no_dispatch(phase):
    assert not phase['records'] and not phase['submissions'],('metadata submitted work',phase['label'])
    for counter in ('npu_adam_params','npu_adam_flat_params','lazy_graph_chains','lazy_graph_backward_chains'):
        assert phase['after'][counter]==phase['before'][counter],(phase['label'],counter)


def call_delta(phase,name):
    return phase['cpu_after'].get(name,{}).get('calls',0)-phase['cpu_before'].get(name,{}).get('calls',0)


def strict(phase,consumer=True,with_producers=True):
    before,after=phase['before'],phase['after']
    # For THIS candidate, lazy_consumed counts CPU segmented packing/rows
    # evaluation (conv_pack_input, run_ew/composite_piece_operand, rows_add).
    # Declared NPU chain row reads do not increment it. In particular, CPU
    # evaluation into mapped BO rows must not masquerade as no materialization.
    for counter in ('lazy_consumed','lazy_materialized','npu_adam_host_fills'):
        assert after[counter]==before[counter],(width,phase['label'],counter,before[counter],after[counter])
    for name in ('aten::add.Tensor','aten::add.lazy','aten::add.rows','aten::add.rows_mixed','aten::add.out',
                 'aten::convolution.cpu_mapped','aten::convolution_backward.cpu_mapped','npu_conv3x3w.dw.unpack'):
        assert call_delta(phase,name)==0,(width,phase['label'],name,call_delta(phase,name))
    # a is an explicit external X operand: at most its one dW host pack is
    # allowed. Do not ban all src_rows/host packing of explicit external inputs.
    assert call_delta(phase,'npu_conv3x3w.dw.pack')<=(1 if consumer else 0),('internal dY host pack',width,phase['label'])
    streams=[entry for record in phase['records'] for entry in record['streams']]
    assert phase['submissions'] and streams,('no actual NPU work',phase['label'])
    if with_producers:
        assert after['lazy_graph_chain_stages']-before['lazy_graph_chain_stages']>=2,'identity sources did not run on NPU'
        assert sum(entry['family']=='conv3x3w' for entry in streams)>=2
    if consumer:
        assert sum(after[key]-before[key] for key in ('npu_adam_params','npu_adam_flat_params'))==1,'optimizer did not run on NPU'
        assert any(entry['family']=='conv3x3w_dw' for entry in streams),'no actual dW stream'
        assert any(entry['family']=='adam' for entry in streams),'no actual optimizer stream'


xdna_train.set_npu_mode(2)
if args.plan_only or args.bootstrap_plan_only:disable_compilation()
if args.bootstrap_plan_only:
    _,phase=execute('bootstrap',producers)
    no_dispatch(phase)
    print(width,'COMPOSITE BOOTSTRAP METADATA CAPTURE',flush=True)
    raise SystemExit(0)
if args.ready_source_plan_only:
    ready,bootstrap=execute('real identity bootstrap',producers)
    strict(bootstrap,consumer=False)
    disable_compilation()
    _,phase=execute('one ready-source consumer',lambda:consume(*ready,1))
    candidate(phase);no_dispatch(phase)
    print(width,'COMPOSITE REAL-READY CONSUMER METADATA CAPTURE (one update, not a residency pass)',flush=True)
    raise SystemExit(0)

for step in (1,2):
    outputs,phase=execute('original joined pipeline step '+str(step),lambda:consume(*producers(),step))
    candidate(phase)
    if args.plan_only:no_dispatch(phase)
    else:strict(phase)
    adam(reference,gradient_reference,step)
if args.plan_only:
    print(width,'COMPOSITE FULL PIPELINE METADATA CAPTURE',flush=True)
    raise SystemExit(0)
# All internal residency checks and durable records precede ANY tensor observer.
x,y,joined,expression,dy,gradient=outputs
error=(state[0].cpu().view(torch.int16).int()-reference[0].view(torch.int16).int()).abs()
assert not bool((error>1).any()),('P',int(error.max()))
for actual,expected in ((state[1],reference[1]),(state[2],reference[2]),(gradient,gradient_reference)):
    torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
expected_join=torch.cat([torch.full(shape_a,.125,dtype=torch.bfloat16).flatten(1),
                         torch.full(shape_b,.25,dtype=torch.bfloat16).flatten(1)],1)
for actual,expected in ((x,torch.full(shape_a,.125,dtype=torch.bfloat16)),
                        (y,torch.full(shape_b,.25,dtype=torch.bfloat16)),(joined,expected_join),
                        (expression,expected_join+expected_join),(dy,torch.full(shape_a,.25,dtype=torch.bfloat16))):
    torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
print(width,'FUNCTIONAL COMPOSITE PIECE dW / TWO ADAM UPDATES STRICT NPU PASS',flush=True)
