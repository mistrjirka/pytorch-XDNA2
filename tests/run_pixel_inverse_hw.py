"""Pixel fold/inverse and their autograd rules preserve every BF16 bit."""
import argparse
import ast
import os
from pathlib import Path

os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'
import torch
import xdna_train
from xdna_train.device import _C
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepare-only', action='store_true')
parser.add_argument('--case', type=int, choices=(64, 129, 448), action='append')
args = parser.parse_args()
channels_list = args.case or (64, 129, 448)
xdna_train.register_xdna_device()

if args.prepare_only:
    source = ast.parse((Path(__file__).resolve().parents[1] / 'xdna_train/_designs/conv3x3w.py').read_text())
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'stream_key')
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'actual_key', 'exec'), namespace)

    def stream(**values):
        return dict(family='conv3x3w', key=namespace['stream_key'](**values),
                    arguments=' '.join('--'+k.replace('_', '-')+' '+str(v) for k, v in values.items()),
                    selectors={field: int(values.get(field, 0)) for field in WINDOW_STREAM_FIELDS})

    for channels in channels_list:
        padded = (channels + 63) // 64 * 64
        folded = padded * 6
        stride = 64 if channels <= 64 else (channels + 127) // 128 * 128
        output_stride = min(128, stride)
        forward, inverse = [], []
        def windows(channels):
            full,tail=divmod(channels,128)
            if full: yield dict(chunks=2,**({'block_replay':full} if full>1 else {}))
            if tail: yield dict(chunks=1)
        for run in windows(padded):
            forward.append(stream(groups=4,wp=5,in_cin=stride,out_rs=folded,fold=2,**run))
            inverse.append(stream(groups=4,wp=5,in_cin=folded,out_rs=output_stride,unfold=2,pixel_stride=padded,**run))
        wide=[stream(groups=4,wp=3,in_cin=folded,out_rs=folded,fold=1,**run) for run in windows(folded)]
        result = _C.compile_program_streams(forward + inverse + forward + wide + inverse)
        assert result['status'] == 'ready', result
        print(channels, 'PIXEL INVERSE KEYS READY', flush=True)
    raise SystemExit(0)

xdna_train.set_npu_mode(2)
for channels in channels_list:
    shape = (4, channels, 2, 3)
    bits = torch.randint(-32768, 32768, shape, dtype=torch.int16,
                         generator=torch.Generator().manual_seed(channels))
    # Include signed zero, NaN payloads, infinity and subnormals explicitly.
    bits.flatten()[:6] = torch.tensor([0, -32768, 32705, -63, 32640, 1], dtype=torch.int16)
    original = bits.view(torch.bfloat16)
    gradient_bits = torch.randint(-32768, 32768, shape, dtype=torch.int16,
                                  generator=torch.Generator().manual_seed(channels+1))
    x = original.to('xdna').requires_grad_(True)
    gradient = gradient_bits.view(torch.bfloat16).to('xdna')
    packs_before = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
    _C.record_program_streams(True)
    try:
        folded = torch.ops.xdna._fold_pixels(x)
        restored = torch.ops.xdna._unfold_pixels(folded, channels, 2, 3)
        restored.backward(gradient)
        actual_gradient, actual = x.grad.cpu(), restored.cpu()
    finally:
        records = _C.record_program_streams(False)
    assert torch.equal(actual.contiguous().view(torch.int16), bits), (channels, 'roundtrip bits')
    assert torch.equal(actual_gradient.contiguous().view(torch.int16), gradient_bits), (channels, 'gradient bits')
    padded = torch.zeros(4, (channels+63)//64*64, 2, 3, dtype=torch.bfloat16)
    padded[:, :channels].copy_(original)
    expected_fold = padded.permute(0, 2, 3, 1).reshape(4, -1, 1, 1)
    assert torch.equal(folded.cpu().view(torch.int16), expected_fold.view(torch.int16)), (channels, 'folded bits')
    streams = [stream for record in records for stream in record['streams']]
    full,tail=divmod((channels+63)//64*64,128)
    unfolds=[s for s in streams if '--pixel-stride ' in s['arguments']]
    assert len(unfolds)==2*(bool(full)+bool(tail)),(channels,records)
    assert all(s['selectors'].get('unfold') for s in unfolds)
    if full>1: assert sum(s['key'].endswith(f'_R{full}') for s in unfolds)==2,(channels,unfolds)
    packs = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)-packs_before
    assert packs == 2, (channels, 'internal pixel rows were repacked', packs)
    print(channels, 'PIXEL INVERSE AND GRADIENT BIT-EXACT', flush=True)
print('ALL OK', flush=True)
