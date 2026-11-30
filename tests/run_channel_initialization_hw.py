"""Exact channel writes and direct gradient consumers of the assembled rows."""
import argparse
import json
import os
from pathlib import Path

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'
os.environ['XDNA_PROFILE_FALLBACK'] = '1'

import torch
import torch.nn as nn
import xdna_train
from npu_tolerance import within
from xdna_train.device import _C

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture-only', type=Path)
parser.add_argument('--head-only', action='store_true')
parser.add_argument('--linear-head',action='store_true')
parser.add_argument('--records', type=Path)
args = parser.parse_args()
torch.manual_seed(17)
xdna_train.register_xdna_device()
x = torch.randn(2, 64, 8, 8).bfloat16().to('xdna')
first = nn.Conv2d(64, 3, 1, bias=False).to('xdna', torch.bfloat16)
second = nn.Conv2d(64, 1, 1, bias=False).to('xdna', torch.bfloat16)
dy = torch.randn(2, 3, 8, 8).bfloat16().to('xdna')


def row_packs():
    return xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)


def host_zeros():
    return xdna_train.fallback_stats().get('aten::zero_', {}).get('calls', 0)


def bit_equal(actual, expected, label):
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label


def assemble(derivative=False, observer=False):
    a = first(x)
    if derivative:
        a = torch.ops.aten.tanh_backward(dy, a.tanh())
    b = second(x)
    if observer:
        a, b = a * a, b * b
    za = torch.empty(2, 4, 8, 8, device='xdna', dtype=torch.bfloat16).zero_()
    old = za.clone() if observer else None
    returned_a = torch.ops.aten._copy_from(a, za[:, :3], False)
    zb = torch.empty_like(za).zero_()
    returned_b = torch.ops.aten._copy_from(b, zb[:, 3:4], False)
    result = za + zb
    xdna_train.synchronize()
    assert returned_a.shape == a.shape and returned_b.shape == b.shape
    assert returned_a.untyped_storage()._cdata == za.untyped_storage()._cdata
    assert returned_b.untyped_storage()._cdata == zb.untyped_storage()._cdata
    return a, b, za, zb, result, old


head = nn.Conv2d(64, 4, 1, bias=False).to('xdna', torch.bfloat16)
train_x = x.detach().requires_grad_(True)


def head_backward():
    if args.linear_head:
        with torch.no_grad():
            a,b,_,_,gradient,_=assemble()
            dx,dw,_=torch.ops.aten.convolution_backward.default(gradient,x,head.weight,None,
                [1,1],[0,0],[1,1],False,[0,0],1,[True,True,False])
            xdna_train.synchronize()
        return {'rgb':a,'mask':b,'head':gradient},dx,dw
    head.zero_grad(set_to_none=True)
    train_x.grad = None
    gradient = {}
    output = head(train_x)
    rgb, mask = output[:, :3], output[:, 3:4]

    def save(name):
        def hook(value):
            gradient[name] = value
        return hook

    rgb.register_hook(save('rgb'))
    mask.register_hook(save('mask'))
    output.register_hook(save('head'))
    loss = rgb.tanh().square().mean() + mask.sigmoid().square().mean()
    loss.backward()
    loss.item()
    xdna_train.synchronize()
    return gradient, train_x.grad, head.weight.grad


cases = () if args.head_only else ((False, False), (True, False), (False, True))
captures = {}
xdna_train.set_npu_mode(0)
with torch.no_grad():
    for derivative, observer in cases:
        key = f'derivative_{int(derivative)}_observer_{int(observer)}'
        assemble(derivative, observer)  # These alias schemas still learn on their first call.
        with xdna_train.lazy_graph_capture() as graph:
            assemble(derivative, observer)
        captures[key] = graph
        plan = _C.plan_step_graph(graph)
        layouts = [stage for stage in plan['stages'] if stage['kind'] == 'layout']
        assert len(layouts) == 4, (key, plan['placement'])
head_backward()
with xdna_train.lazy_graph_capture() as graph:
    head_backward()
captures['head_backward'] = graph
head_plan = _C.plan_step_graph(graph)
assert sum(stage['kind'] == 'layout' for stage in head_plan['stages']) == 4
copy_storages = {node['args'][1]['s'] for node in graph if node['op'] == 'aten::_copy_from.'}
assembled = [node for node in graph if node['op'] == 'aten::add.Tensor' and
             isinstance(node['args'][0], dict) and isinstance(node['args'][1], dict) and
             {node['args'][0].get('s'), node['args'][1].get('s')} == copy_storages]
assert len(assembled) == 1, graph
assert any(stage['node'] == assembled[0]['seq'] and stage['kind'] == 'add'
           for stage in head_plan['stages']), head_plan['placement']
if args.capture_only:
    args.capture_only.mkdir()
    for key, graph in captures.items():
        (args.capture_only / (key + '.json')).write_text(json.dumps(graph))
    print('CHANNEL INITIALIZATION CAPTURE COMPLETE', flush=True)
else:
    xdna_train.set_npu_mode(2)
    with torch.no_grad():
        for derivative, observer in cases:
            packs_before, zeros_before = row_packs(), host_zeros()
            _C.record_program_streams(True)
            try:
                a, b, za, zb, result, old = assemble(derivative, observer)
            finally:
                records = _C.record_program_streams(False)
            streams = [stream for record in records for stream in record['streams']]
            placed = [stream for stream in streams if stream.get('selectors', {}).get('channel_layout')]
            assert len(placed) == 4, ('expected independent zero and copy producers', derivative, observer, records)
            assert all('--exports 1' in stream['arguments'] if stream['selectors'].get('mat')
                       else '--exports 2' in stream['arguments'] for stream in placed),placed
            packs = row_packs() - packs_before
            assert packs == 1 + int(derivative), ('unexpected internal row pack', derivative, observer, packs)
            assert host_zeros() == zeros_before, ('assembly zero ran on host', derivative, observer)
            ac, bc = a.cpu(), b.cpu()
            want_a = torch.zeros(2, 4, 8, 8, dtype=torch.bfloat16)
            want_a[:, :3] = ac
            want_b = torch.zeros_like(want_a)
            want_b[:, 3:4] = bc
            bit_equal(za.cpu(), want_a, 'placed RGB')
            bit_equal(zb.cpu(), want_b, 'placed mask')
            bit_equal(result.cpu(), want_a + want_b, 'ordinary addition')
            if old is not None:
                bit_equal(old.cpu(), torch.zeros_like(want_a), 'reader before copy')
            print('CHANNEL INITIALIZATION EXACT', derivative, observer, flush=True)
    packs_before, zeros_before = row_packs(), host_zeros()
    _C.record_program_streams(True)
    try:
        gradient, dx, dw = head_backward()
        # Two existing host loss gradients plus the image, not assembled C4 rows.
        assert row_packs() - packs_before == (1 if args.linear_head else 3), ('unexpected head row pack', row_packs() - packs_before)
        assert host_zeros() == zeros_before, 'head gradient zero ran on host'
        # Without an optimizer, the gradient reader finishes deferred dW.
        actual_dw = dw.cpu()
    finally:
        records = _C.record_program_streams(False)
        if args.records is not None:
            args.records.write_text(json.dumps(records, indent=1))
    streams = [stream for record in records for stream in record['streams']]
    assert sum(bool(stream.get('selectors', {}).get('channel_layout')) for stream in streams) == 4, records
    assert any(record['phase'] == 'npu_chain.bwd' for record in records), records
    weight_streams = [stream for stream in streams if stream['family'] == 'conv3x3w_dw']
    assert weight_streams and all('--d-rs 64' in stream['arguments'] for stream in weight_streams), records
    rgb, mask = gradient['rgb'].cpu(), gradient['mask'].cpu()
    want_rgb = torch.zeros(2, 4, 8, 8, dtype=torch.bfloat16)
    want_rgb[:, :3] = rgb
    want_mask = torch.zeros_like(want_rgb)
    want_mask[:, 3:4] = mask
    actual_gradient = gradient['head'].cpu()
    bit_equal(actual_gradient, want_rgb + want_mask, 'assembled head gradient')
    references = []
    for dtype in (torch.bfloat16, torch.float32):
        cpu_x = x.cpu().to(dtype).requires_grad_(True)
        cpu_w = head.weight.detach().cpu().to(dtype).requires_grad_(True)
        torch.nn.functional.conv2d(cpu_x, cpu_w).backward(actual_gradient.to(dtype))
        references.append((cpu_x.grad, cpu_w.grad))
    for label, actual, index in (('dX', dx.cpu(), 0), ('dW', actual_dw, 1)):
        ok, error, bound = within(actual, references[0][index], references[1][index])
        assert ok, (label, error, bound)
        print('HEAD', label, 'within standard NPU bound', error, bound, flush=True)
    print('CHANNEL INITIALIZATION HARDWARE COMPLETE', flush=True)
