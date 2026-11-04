"""Lazy full-frame instructions must still execute and replay on hardware."""
import os
os.environ['XDNA_CONV3X3W'] = '0'
os.environ['XDNA_LAZY_GRAPH'] = '0'
os.environ['XDNA_NPU_MODE'] = '2'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train import device

xdna_train.register_xdna_device()
torch.manual_seed(0)
x = torch.randn(4, 128, 146, 141).bfloat16()
w = (torch.randn(128, 128, 3, 3) * 0.02).bfloat16()
reference = F.conv2d(x.float(), w.float(), padding=1)
xd, wd = x.to('xdna'), w.to('xdna')
xdna_train.reset_mapped_cpu_stats()
outputs = [F.conv2d(xd, wd, padding=1).cpu().float() for _ in range(2)]
for output in outputs:
    error = ((output - reference).square().mean() / reference.square().mean()).sqrt().item()
    assert error < 0.03, error
assert torch.equal(outputs[0], outputs[1]), 'legacy replay changed the result'
assert xdna_train.mapped_cpu_stats().get('aten::convolution.cpu_mapped', {}).get('calls', 0) == 0, 'CPU fallback ran'
assert device._C.conv3x3w_npu_runs() == 0, 'the disabled window engine ran'
print('LEGACY FULL-FRAME LAZY UPLOAD AND REPLAY OK')
