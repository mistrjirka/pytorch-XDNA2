"""Real flatten -> Linear gradients and optimizer handoffs preserve coefficient order."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
import torch
import xdna_train
from xdna_train.device import _C
from npu_tolerance import within

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('odd','wide','encoder','dense4096'),action='append')
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--capture-only',action='store_true')
args=parser.parse_args()
CASES={'odd':(3,3,3,17),'wide':(129,2,3,65),'encoder':(129,2,3,65),'dense4096':(64,8,8,17)}
CASES={name:shape for name,shape in CASES.items() if not args.case or name in args.case}
xdna_train.register_xdna_device()
if args.prepare_only:
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        binary=Path(directory)/'streams'
        subprocess.run(['c++','-std=c++17','-O1','-I',str(root/'xdna_train/_native'),
                        str(root/'tests/pixel_linear_streams.cpp'),'-o',str(binary)],check=True)
        result=subprocess.run([str(binary)],input=''.join(f'{c} {h} {w} 8 {n}\n' for c,h,w,n in dict.fromkeys(CASES.values())),
                              capture_output=True,text=True,check=True)
    streams=[]
    for line in result.stdout.splitlines():
        family,key,arguments,encoded=line.split('\t')
        selectors={name:int(value) for field in encoded.split(',') if field for name,value in [field.split('=')]}
        streams.append(dict(family=family,key=key,arguments=arguments,selectors=selectors))
    result=_C.compile_program_streams(streams)
    assert result['status']=='ready',result
    print('PIXEL LINEAR ACTUAL KEYS READY',len(streams),flush=True)
    if 'encoder' in CASES:
        print('Encoder convolution keys are not included in this matrix-only preparation.',flush=True)
    raise SystemExit(0)


def calls(name):return xdna_train.mapped_cpu_stats().get(name,{}).get('calls',0)


def close(actual,expected,label):
    actual=actual.detach().cpu().float();reference=expected.float()
    spacing=(torch.nextafter(expected,torch.full_like(expected,float('inf'))).float()-reference).abs()
    difference=(actual-reference).abs()
    rms=difference.square().mean().sqrt().item()
    magnitude=reference.square().mean().sqrt().item()
    assert bool((difference<=spacing).all()) or rms<=max(1e-7,magnitude/65536),(label,rms,magnitude)


def run(name,shape,measured):
    channels,height,width,outputs=shape
    value=torch.randn(outputs,channels*height*width,dtype=torch.bfloat16)/16
    parameter=torch.nn.Parameter(value.to('xdna'))
    parameters=[parameter]
    references=[(value.clone(),torch.zeros_like(value),torch.zeros_like(value))]
    encoder=None
    if name=='encoder':
        coefficients=torch.randn(channels,64,3,3,dtype=torch.bfloat16)/16
        encoder=torch.nn.Parameter(coefficients.to('xdna'))
        parameters.append(encoder)
        references.append((coefficients.clone(),torch.zeros_like(coefficients),torch.zeros_like(coefficients)))
    optimizer=torch.optim.Adam(parameters,lr=1e-3,fused=True)
    for p,(reference,_,_) in zip(parameters,references):
        optimizer.state[p]=dict(step=torch.tensor(0.,device='xdna'),
            exp_avg=torch.zeros_like(reference).to('xdna'),exp_avg_sq=torch.zeros_like(reference).to('xdna'))
    rp,rm,rv=references[0]
    for step in (1,2):
        image=torch.randn(8,64 if encoder is not None else channels,height,width,dtype=torch.bfloat16)
        dy=torch.randn(8,outputs,dtype=torch.bfloat16)
        nx=image.to('xdna').requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        before=_C.allocator_stats()
        unpacks=calls('npu_conv3x3w.dw.unpack');packs=calls('npu_conv3x3w.dw.pack');fills=calls('npu_adam.host_fill')
        _C.record_program_streams(True)
        try:
            features=torch.nn.functional.conv2d(nx,encoder,padding=1) if encoder is not None else nx
            flat=features.flatten(1);flat.retain_grad()
            output=torch.nn.functional.linear(flat,parameter)
            output.backward(dy.to('xdna'))
            optimizer.step()
            xdna_train.synchronize()
        finally:
            records=_C.record_program_streams(False)
        if measured:
            actual=[stream for record in records for stream in record['streams']]
            produced=any(stream['family']=='conv3x3w_dw' for stream in actual)
            projected=any('_K1X' in stream['key'] or '--raw-pixel-channels ' in stream['arguments'] for stream in actual)
            assert produced and projected,(name,step,'no real pixel dW/G transport')
            assert calls('npu_conv3x3w.dw.unpack')==unpacks,(name,step,'CPU gradient unpack before Adam')
            if name=='dense4096' and step==1:
                assert _C.allocator_stats()['streamed_instruction_submissions']>before['streamed_instruction_submissions'],(name,'instruction-pressure path was not exercised')
            assert calls('npu_conv3x3w.dw.pack')==packs+(2 if encoder is not None else 1),(name,step,'non-boundary dW input pack',packs,calls('npu_conv3x3w.dw.pack'))
            assert any(stream['family']=='parameter_pack' and 'pixels' in stream['arguments'] for stream in actual),(name,step,'no mapped device coefficients')
            if step==2:
                after=_C.allocator_stats()
                forward_blocks=(outputs+127)//128+((channels+127)//128 if encoder is not None else 0)
                physical=(channels+63)//64*64*height*width
                backward_blocks=(physical+127)//128+(1 if encoder is not None else 0)
                assert after['npu_adam_f_reads']-before['npu_adam_f_reads']==forward_blocks,(name,'missing device F blocks',before,after)
                assert after['npu_adam_d_reads']-before['npu_adam_d_reads']==backward_blocks,(name,'missing device D blocks',before,after)
                assert calls('npu_adam.host_fill')==fills,(name,'P/M/V crossed CPU')
        gradient=parameter.grad.cpu()
        logical=features.detach().cpu().flatten(1)
        for label,actual,bf,fp in (
            ('F',output.detach().cpu(),torch.nn.functional.linear(logical,rp),torch.nn.functional.linear(logical.float(),rp.float())),
            ('D',flat.grad.cpu(),dy@rp,dy.float()@rp.float()),
            ('G',gradient,dy.T@logical,dy.float().T@logical.float())):
            ok,error,bound=within(actual,bf,fp)
            assert ok,(name,step,label,error,bound)
        if encoder is None:
            assert torch.equal(flat.grad.cpu(),nx.grad.cpu().flatten(1)),(name,step,'retained flatten gradient changed')
        else:
            re=references[1][0]
            grad_features=(dy@rp).view(8,channels,height,width)
            grad_features_fp=(dy.float()@rp.float()).view(8,channels,height,width)
            for label,actual,bf,fp in (
                ('encoder F',logical,torch.nn.functional.conv2d(image,re,padding=1).flatten(1),torch.nn.functional.conv2d(image.float(),re.float(),padding=1).flatten(1)),
                ('encoder D',nx.grad.cpu(),torch.nn.grad.conv2d_input(image.shape,re,grad_features,padding=1),torch.nn.grad.conv2d_input(image.shape,re.float(),grad_features_fp,padding=1)),
                ('encoder G',encoder.grad.cpu(),torch.nn.grad.conv2d_weight(image,re.shape,grad_features,padding=1),torch.nn.grad.conv2d_weight(image.float(),re.shape,grad_features_fp,padding=1))):
                ok,error,bound=within(actual,bf,fp)
                assert ok,(name,step,label,error,bound)
        for index,(p,(reference,moment,variance)) in enumerate(zip(parameters,references)):
            torch._fused_adam_([reference],[p.grad.cpu()],[moment],[variance],[],[torch.tensor(float(step))],lr=1e-3,
                beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
            close(p,reference,(name,index,'P',step))
            close(optimizer.state[p]['exp_avg'],moment,(name,index,'M',step))
            close(optimizer.state[p]['exp_avg_sq'],variance,(name,index,'V',step))
    if measured:print(name,'PIXEL LINEAR F/D/G/P/M/V AND VIEW GRADIENT PASS',flush=True)


torch.manual_seed(113)
xdna_train.set_npu_mode(0)
for name,shape in CASES.items():
    with xdna_train.lazy_graph_capture() as graph:
        run(name,shape,False)
    plan=_C.plan_step_graph(graph)
    mapped=[where for _,operation,where in plan['placement'] if operation=='xdna::_pixel_linear.']
    assert len(mapped)==4 and all(not where.startswith('host') for where in mapped),(name,'mapped matrix metadata',plan['placement'])
    assert len(plan.get('pixel_dw_geometry',[]))==2,(name,'missing original pixel dW recipes',plan)
if args.capture_only:
    print('PIXEL LINEAR CPU/METADATA PASS',flush=True)
    raise SystemExit(0)
xdna_train.set_npu_mode(2)
for name,shape in CASES.items():run(name,shape,True)
print('ALL OK',flush=True)
