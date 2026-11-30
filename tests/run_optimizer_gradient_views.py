"""CPU fused fallback reads gradient views without changing logical values."""
import os
from pathlib import Path
import tempfile
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
import xdna_train
from xdna_train.device import _C

torch.set_num_threads(4)
xdna_train.set_npu_mode(0)
from xdna_tools.design_sources import program_source_identity
compiler=tempfile.TemporaryDirectory()
_C.configure_program_compiler(compiler.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])

def update(name,p,g,m,v,step):
    operation=torch._fused_adam_ if name=='adam' else torch._fused_adamw_
    operation([p],[g],[m],[v],[],[torch.tensor(float(step))],lr=.125,beta1=.5,beta2=.75,
              weight_decay=.01,eps=1e-8,amsgrad=False,maximize=False)

_C.record_program_streams(True)
before=xdna_train.allocator_stats()
for name in ('adam','adamw'):
    for view in ('slice','transpose','channels_last'):
        shape=(2,4,4,5) if view=='slice' else (2,2,2,2)
        source=((torch.arange(torch.Size(shape).numel()).reshape(shape)%13-6).float()/16).bfloat16()
        if view=='channels_last':source=source.contiguous(memory_format=torch.channels_last)
        device=source.to('xdna')
        gradient=source[:,1:3,::2,1:5:2] if view=='slice' else source.transpose(1,2) if view=='transpose' else source
        actual_gradient=device[:,1:3,::2,1:5:2] if view=='slice' else device.transpose(1,2) if view=='transpose' else device
        parameter=torch.full(gradient.shape,.875,dtype=torch.bfloat16)
        if view=='channels_last':parameter=parameter.contiguous(memory_format=torch.channels_last)
        moment=torch.zeros_like(parameter);variance=torch.zeros_like(parameter)
        p=parameter.to('xdna');m=moment.to('xdna');v=variance.to('xdna')
        reference_gradient=gradient.contiguous() if parameter.is_contiguous() else gradient.clone()
        for step in (1,2):
            update(name,p,actual_gradient,m,v,step)
            update(name,parameter,reference_gradient,moment,variance,step)
            xdna_train.synchronize()
        for actual,expected in ((p,parameter),(m,moment),(v,variance)):
            torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0,msg=f'{name}/{view}: CPU fused view mismatch')
        torch.testing.assert_close(device.cpu(),source,rtol=0,atol=0)
after=xdna_train.allocator_stats()
for key in ('npu_adam_params','npu_adam_flat_params','selected_program_submissions','weight_update_submissions'):
    assert after.get(key,0)==before.get(key,0),(key,before.get(key),after.get(key))
assert not _C.record_program_streams(False),'CPU fallback submitted NPU work'
print('CPU Adam/AdamW slice/transpose/channels-last gradient views PASS',flush=True)
