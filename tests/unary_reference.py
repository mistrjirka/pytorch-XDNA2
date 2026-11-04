"""Prepare exhaustive bf16 references without importing the NPU backend."""
import json
import os
from pathlib import Path
import struct
import sys
import numpy as np
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch

out = Path(sys.argv[1])
out.mkdir()
x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
grad = torch.linspace(-2.0, 2.0, 65536).bfloat16()
grad[:3] = torch.tensor([float('inf'), -float('inf'), float('nan')]).bfloat16()
arrays, cases = {}, []

def bits(tensor):
    return tensor.detach().view(torch.int16).numpy().view(np.uint16).copy()

def case(name, mode, input, saved, expected, lower=-0.10011, upper=0.7001, rows=16, channels=64, inclusive=0, present=3):
    index = len(cases)
    prefix = f'c{index}'
    arrays[prefix + '_input'] = bits(input)
    arrays[prefix + '_saved'] = bits(saved)
    arrays[prefix + '_expected'] = bits(expected)
    cases.append({'name': name, 'prefix': prefix, 'mode': mode, 'rows': rows, 'channels': channels, 'inclusive': inclusive, 'present': present,
                  'lower_bits': struct.unpack('<I', struct.pack('<f', lower))[0],
                  'upper_bits': struct.unpack('<I', struct.pack('<f', upper))[0]})

for name, mode, function in [('tanh', 0, torch.tanh), ('sigmoid', 1, torch.sigmoid)]:
    source = x.clone().requires_grad_()
    result = function(source)
    derivative, = torch.autograd.grad(result, source, grad)
    case(name, mode, x, torch.zeros_like(x), result)
    case(name + '_backward', mode + 3, grad, result, derivative)
for i, (lower, upper) in enumerate([(-0.10011, 0.7001), (0.6, -0.25), (float('nan'), 0.5), (-float('inf'), float('inf'))]):
    source = x.clone().requires_grad_()
    result = source.clamp(lower, upper)
    derivative, = torch.autograd.grad(result, source, grad)
    case(f'clamp_{i}', 2, x, torch.zeros_like(x), result, lower, upper)
    case(f'clamp_backward_{i}', 5, grad, x, derivative, lower, upper)

# Separate physical padding checks include 3/4-channel lab heads, but are not
# restricted to those models. Invalid lanes must be zero even with NaN inputs.
for mode in range(6):
    for channels in (3, 4, 35, 64):
        input = torch.linspace(-5, 5, 1024).bfloat16()
        saved = torch.sigmoid(input) if mode == 4 else torch.tanh(input) if mode == 3 else input.clone()
        if mode == 0: expected = torch.tanh(input)
        elif mode == 1: expected = torch.sigmoid(input)
        elif mode == 2: expected = input.clamp(-0.10011, 0.7001)
        elif mode == 3: expected = torch.ops.aten.tanh_backward(input, saved)
        elif mode == 4: expected = torch.ops.aten.sigmoid_backward(input, saved)
        else:
            source = saved.clone().requires_grad_()
            expected, = torch.autograd.grad(source.clamp(-0.10011, 0.7001), source, input)
        valid = (torch.arange(16)[:, None] < 15) & (torch.arange(64)[None, :] < channels)
        input.reshape(16, 64)[~valid] = float('nan')
        saved.reshape(16, 64)[~valid] = float('nan')
        expected.reshape(16, 64)[~valid] = 0
        case(f'padding_mode{mode}_channels{channels}', mode, input, saved, expected, rows=15, channels=channels)
# Exhaust every gradient bit pattern too, including subnormal gradients and
# non-finite gradients at zero derivatives. Saved values remain legal outputs.
for mode, name, backward in [(3, 'tanh', torch.ops.aten.tanh_backward),
                             (4, 'sigmoid', torch.ops.aten.sigmoid_backward)]:
    for index, value in enumerate((0.0, 0.5, 1.0, 0.00390625, 1e-39, float('nan'))):
        saved = torch.full_like(x, value)
        case(f'{name}_gradient_domain_{index}', mode, x, saved, backward(x, saved))
for index, (lower, upper) in enumerate(((0.0, float('inf')), (-float('inf'), -0.0))):
    source = x.clone().requires_grad_()
    result = source.clamp(lower, upper)
    derivative, = torch.autograd.grad(result, source, grad)
    case(f'clamp_zero_{index}', 2, x, torch.zeros_like(x), result, lower, upper)
    case(f'clamp_zero_backward_{index}', 5, grad, x, derivative, lower, upper)

for inclusive in (1, 2, 3):
    lower, upper = -0.10011, 0.7001
    after = x >= lower if inclusive & 1 else x > lower
    before = x <= upper if inclusive & 2 else x < upper
    expected = torch.where(after & before, grad, torch.zeros_like(grad))
    case(f'interval_inclusive_{inclusive}', 5, grad, x, expected, lower, upper, inclusive=inclusive)

for index, (lower, upper) in enumerate(((None, 0.7001), (-0.10011, None))):
    source = x.clone().requires_grad_()
    result = source.clamp(lower, upper)
    derivative, = torch.autograd.grad(result, source, grad)
    present = (1 if lower is not None else 0) | (2 if upper is not None else 0)
    lo, hi = lower if lower is not None else -float('inf'), upper if upper is not None else float('inf')
    case(f'clamp_unbounded_{index}', 2, x, torch.zeros_like(x), result, lo, hi, present=present)
    case(f'clamp_unbounded_backward_{index}', 5, grad, x, derivative, lo, hi, present=present)

np.savez(out / 'references.npz', **arrays)
(out / 'cases.json').write_text(json.dumps(cases, indent=2))
print('BF16 REFERENCES', len(cases), 'cases', flush=True)
