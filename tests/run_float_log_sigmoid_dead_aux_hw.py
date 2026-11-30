#!/usr/bin/env python3
"""Cold Float log-sigmoid with a discarded auxiliary output; requires NPU."""
import os
os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_PROFILE_FALLBACK'] = '1'

import torch
import xdna_train

xdna_train.register_xdna_device()
xdna_train.set_npu_mode(2)
raw = torch.linspace(-4, 4, 257, dtype=torch.float32)
source = raw.to('xdna')
before = xdna_train.fallback_stats().get('aten::log_sigmoid_forward', {}).get('calls', 0)
# Do not retain the returned buffer: it must expire before graph execution.
value = torch.ops.aten.log_sigmoid_forward.default(source)[0]
xdna_train.synchronize()
after = xdna_train.fallback_stats().get('aten::log_sigmoid_forward', {}).get('calls', 0)
assert after == before, (before, after)
assert torch.allclose(value.cpu(), torch.nn.functional.logsigmoid(raw), rtol=1e-5, atol=1e-6)
print('FLOAT LOG SIGMOID DEAD AUX COLD PASS', flush=True)
