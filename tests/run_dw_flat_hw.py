#!/usr/bin/env python3
"""Native partial-channel dW tees to flat G before Adam, without host unpack."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ['XDNA_ASYNC_DW'] = '1'
os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_NPU_MODE'] = '2'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD'] = '1'

import torch
import xdna_train
from xdna_train.device import _C
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS
from npu_tolerance import within

parser = argparse.ArgumentParser()
parser.add_argument('--prepare-only', action='store_true')
parser.add_argument('--capture-only', type=Path)
parser.add_argument('--case', choices=('all', 'columns_stem', 'expression'), default='all')
parser.add_argument('--plan-only',type=Path)
parser.add_argument('--projection',choices=('native','stem'),default='native')
args = parser.parse_args()
if args.projection!='native' and args.case!='expression':parser.error('projection selector belongs to the expression case')


def prepare():
    # This fixture supplies plain X/dY tensors directly, so its actual dW
    # operands are packed. No future source format is guessed from a model.
    streams = []
    for cin in (3, 195):
        chunks = (cin + 63) // 64
        for ci_pass in range((chunks + 1) // 2):
            key = f'g1_w10_c{chunks}_d1_p{ci_pass}_q0_F{cin}x64'
            arguments = (f'--groups 1 --wp 10 --chunks {chunks} --cochunks 1 --ci-pass {ci_pass} --co-pass 0'
                         f' --flat-cin {cin} --flat-cout 64')
            streams.append(dict(family='conv3x3w_dw', key='dw:' + key, arguments=arguments, selectors={}))
    streams.append(dict(family='conv3x3w_dw', key='dw:g1_w10_c1_d1_p0_q0',
                        arguments='--groups 1 --wp 10 --chunks 1 --cochunks 1 --ci-pass 0 --co-pass 0', selectors={}))
    streams.extend([
        dict(family='conv3x3w_dw', key='dw:g1_w6_c4_d2_p0_q0_s_F64x128',
             arguments='--groups 1 --wp 6 --chunks 4 --cochunks 2 --ci-pass 0 --co-pass 0 --s2 1 --flat-cin 64 --flat-cout 128', selectors={}),
        dict(family='conv3x3w_dw', key='dw:g1_w10_c1_d1_p0_q0_F64x4_K1',
             arguments='--groups 1 --wp 10 --chunks 1 --cochunks 1 --ci-pass 0 --co-pass 0 --flat-cin 64 --flat-cout 4 --flat-kernel 1', selectors={}),
    ])
    streams.extend([
        dict(family='conv3x3w_dw', key='dw:g1_w6_c1_d1_p0_q0_F3x64_K4R3',
             arguments='--groups 1 --wp 6 --chunks 1 --cochunks 1 --ci-pass 0 --co-pass 0 --flat-cin 3 --flat-cout 64 --flat-kernel 4 --flat-phase-stride 3', selectors={}),
        *[dict(family='conv3x3w_dw', key=f'dw:g1_w6_c4_d1_p{ci}_q0_F64x32_K4R64',
               arguments=f'--groups 1 --wp 6 --chunks 4 --cochunks 1 --ci-pass {ci} --co-pass 0 --flat-cin 64 --flat-cout 32 --flat-kernel 4 --flat-phase-stride 64', selectors={}) for ci in (0, 1)],
    ])
    # Whole member chunks:2+110+72+1+3+32+1 =>224 core chunks.
    streams.append(dict(family='adam', key='adam:n224_i0_o0_f0_d0',
                        arguments='--chunks 224 --cin 0 --cout 0 --f-obs 0 --d-obs 0 --d-slot 10 --f-s2 0 --d-s2 0',
                        selectors={}))
    streams.extend([
        dict(family='adam', key='adam:raw_c3_o64_k3_p0_q0_s0',
             arguments='--raw-cin 3 --raw-cout 64 --raw-kernel 3 --raw-ci-pass 0 --raw-co-pass 0 --raw-s2 0', selectors={}),
        dict(family='adam', key='adam:n32_i0_o0_f0_d0',
             arguments='--chunks 32 --cin 0 --cout 0 --f-obs 0 --d-obs 0 --d-slot 10 --f-s2 0 --d-s2 0', selectors={}),
    ])
    streams.extend([
        dict(family='conv3x3w', key='g2_w6_c1_i64_p_n',
             arguments='--groups 2 --wp 6 --chunks 1 --in-cin 64 --prologue 1 --narrow 1',
             selectors=dict(dict.fromkeys(WINDOW_STREAM_FIELDS,0),prologue=1)),
        dict(family='conv3x3w_dw', key='dw:g1_w10_c2_d1_p0_q0_F75x4_K1',
             arguments='--groups 1 --wp 10 --chunks 2 --cochunks 1 --ci-pass 0 --co-pass 0 --flat-cin 75 --flat-cout 4 --flat-kernel 1', selectors={}),
        dict(family='conv3x3w_dw', key='dw:g1_w6_c1_d1_p0_q0_xr64_F3x4_K7S2P3',
             arguments='--groups 1 --wp 6 --chunks 1 --cochunks 1 --ci-pass 0 --co-pass 0 --x-rs 64 --flat-cin 3 --flat-cout 4 --flat-kernel 7 --flat-stem-stride 2 --flat-stem-padding 3', selectors={}),
    ])
    if args.case == 'columns_stem':
        keys = {'g2_w6_c1_i64_p_n', 'dw:g1_w10_c2_d1_p0_q0_F75x4_K1',
                'dw:g1_w6_c1_d1_p0_q0_xr64_F3x4_K7S2P3', 'adam:n32_i0_o0_f0_d0'}
        streams = [stream for stream in streams if stream['key'] in keys]
    result = _C.compile_program_streams(streams)
    assert result['status'] == 'ready', result
    print('FLAT DW ACTUAL STREAMS READY', json.dumps(result), flush=True)


if args.prepare_only:
    prepare()
    raise SystemExit(0)


def calls(name):
    return xdna_train.mapped_cpu_stats().get(name, {}).get('calls', 0)


def weight_gradient(x, dy, weight, stride=1, transposed=False):
    padding = 1 if weight.shape[2] == 4 else weight.shape[2] // 2
    return torch.ops.aten.convolution_backward(
        dy, x, weight, None, [stride, stride], [padding, padding], [1, 1], transposed, [0, 0], 1, [False, True, False])[1]


def check_state(actual, expected, label):
    got, reference = actual.detach().cpu().double(), expected.double()
    difference = (got - reference).abs()
    magnitude = torch.maximum(got.abs(), reference.abs()).clamp_min(1e-38)
    ulp = torch.exp2(torch.floor(torch.log2(magnitude)) - 7)
    cancellation = 2.0 ** -16 * reference.square().mean().sqrt()
    assert not bool(((difference > ulp) & (difference > cancellation)).any()), label


def run(measured):
    shapes = [(64,3,3,3), (64,195,3,3), (128,64,3,3), (4,64,1,1), (64,3,4,4), (32,64,4,4)]
    strides = [1, 1, 2, 1, 2, 2]
    transposed = [False, False, False, False, False, True]
    initial = [torch.randn(shape, dtype=torch.bfloat16) / 16 for shape in shapes]
    initial.append(torch.randn(65, dtype=torch.bfloat16) / 16)
    parameters = [torch.nn.Parameter(p.to('xdna')) for p in initial]
    optimizer = torch.optim.Adam(parameters, lr=1e-3, fused=True)
    # Moment initialization is an input boundary, not part of the tested dW
    # handoff. Keep it outside the graph so no unrelated image-zero request is
    # introduced by treating a weight as an image.
    for parameter, value in zip(parameters, initial, strict=True):
        optimizer.state[parameter] = dict(step=torch.tensor(0., device='xdna'),
                                          exp_avg=torch.zeros_like(value).to('xdna'),
                                          exp_avg_sq=torch.zeros_like(value).to('xdna'))
    reference_p = [p.clone() for p in initial]
    reference_m, reference_v = [[torch.zeros_like(p) for p in initial] for _ in range(2)]
    for step in range(1, 3):
        optimizer.zero_grad(set_to_none=True)
        cpu_inputs = [(torch.randn(8, cout if tp else cin, 4 if tp else 8, 4 if tp else 8, dtype=torch.bfloat16),
                       torch.randn(8, cin if tp else cout, 8 if tp else 8 // stride, 8 if tp else 8 // stride,
                                   dtype=torch.bfloat16))
                      for (cout, cin, _, _), stride, tp in zip(shapes, strides, transposed, strict=True)]
        host_gradient = torch.randn(65, dtype=torch.bfloat16)
        unpack_before = calls('npu_conv3x3w.dw.unpack')
        flat_before = _C.allocator_stats()['npu_adam_flat_params']
        if measured:
            _C.record_program_streams(True)
        with torch.no_grad():
            for parameter, (x, dy), stride, tp in zip(parameters[:-1], cpu_inputs, strides, transposed, strict=True):
                parameter.grad = weight_gradient(x.to('xdna'), dy.to('xdna'), parameter, stride, tp)
            parameters[-1].grad = host_gradient.to('xdna')
            optimizer.step()
        xdna_train.synchronize()
        if measured:
            records = _C.record_program_streams(False)
            dw = [s for r in records for s in r['streams'] if s['key'].startswith('dw:')]
            assert len(dw) == 8 and all('_F' in s['key'] and '--flat-cin ' in s['arguments'] for s in dw), dw
            assert any('_s_F64x128' in s['key'] for s in dw) and any('_F64x4_K1' in s['key'] for s in dw), dw
            assert any('_F3x64_K4R3' in s['key'] for s in dw) and any('_F64x32_K4R64' in s['key'] for s in dw), dw
            assert calls('npu_conv3x3w.dw.unpack') == unpack_before, 'flat optimizer read the gradient on the host'
            assert _C.allocator_stats()['npu_adam_flat_params'] - flat_before == 7, 'missing flat parameter update'
        gradients = [p.grad.detach().cpu().clone() for p in parameters]
        for i, (x, dy) in enumerate(cpu_inputs):
            bf16 = weight_gradient(x, dy, initial[i], strides[i], transposed[i])
            fp32 = weight_gradient(x.float(), dy.float(), initial[i].float(), strides[i], transposed[i])
            ok, error, bound = within(gradients[i], bf16, fp32)
            assert ok, ('dW', step, i, error, bound)
        torch._fused_adam_(reference_p, gradients, reference_m, reference_v, [],
                           [torch.tensor(float(step)) for _ in parameters], lr=1e-3, beta1=.9, beta2=.999,
                           weight_decay=0., eps=1e-8, amsgrad=False, maximize=False)
        for i, parameter in enumerate(parameters):
            check_state(parameter, reference_p[i], ('P', step, i))
            check_state(optimizer.state[parameter]['exp_avg'], reference_m[i], ('M', step, i))
            check_state(optimizer.state[parameter]['exp_avg_sq'], reference_v[i], ('V', step, i))
        if measured:
            print('FLAT DW EXACT HANDOFF', step, 'native/phase/center projections, mixed host gradient, CPU P/M/V contract', flush=True)
    if measured:
        # The same image and producer still serve a plain gradient reader.
        x, dy = cpu_inputs[0]
        _C.record_program_streams(True)
        with torch.no_grad():
            plain = weight_gradient(x.to('xdna'), dy.to('xdna'), parameters[0]).cpu()
        records = _C.record_program_streams(False)
        streams = [s for record in records for s in record['streams'] if s['key'].startswith('dw:')]
        assert len(streams) == 1 and '_F' not in streams[0]['key'], streams
        ok, error, bound = within(plain, weight_gradient(x, dy, initial[0]),
                                   weight_gradient(x.float(), dy.float(), initial[0].float()))
        assert ok, ('plain raw reader', error, bound)


def run_fanout(measured):
    initial = [torch.randn(64,3,3,3,dtype=torch.bfloat16) / 16 for _ in range(2)]
    parameters = [torch.nn.Parameter(value.to('xdna')) for value in initial]
    optimizer = torch.optim.Adam(parameters, lr=1e-3, fused=True)
    for parameter, value in zip(parameters, initial, strict=True):
        optimizer.state[parameter] = dict(step=torch.tensor(0., device='xdna'),
            exp_avg=torch.zeros_like(value).to('xdna'), exp_avg_sq=torch.zeros_like(value).to('xdna'))
    reference_p = [value.clone() for value in initial]
    reference_m, reference_v = [[torch.zeros_like(value) for value in initial] for _ in range(2)]
    for step in (1, 2):
        x = torch.randn(8,3,8,8,dtype=torch.bfloat16)
        dy = torch.randn(8,64,8,8,dtype=torch.bfloat16)
        before_unpack, before_complete = calls('npu_conv3x3w.dw.unpack'), calls('npu_conv3x3w.dw.complete')
        _C.record_program_streams(True)
        with torch.no_grad():
            gradient = weight_gradient(x.to('xdna'), dy.to('xdna'), parameters[0])
        if step == 2:
            # A completed source no longer has a registry entry. Keep its
            # unread result, not a parameter or an executed CPU gradient.
            xdna_train.synchronize()
            if measured:
                deadline = time.monotonic() + 5
                while calls('npu_conv3x3w.dw.complete') == before_complete:
                    if time.monotonic() >= deadline:
                        raise AssertionError('raw dW did not finish before optimizer')
                    time.sleep(.01)
                assert calls('npu_conv3x3w.dw.unpack') == before_unpack
            _C.record_program_streams(False)
            _C.record_program_streams(True)
        for parameter in parameters:
            parameter.grad = gradient
        before_flat = _C.allocator_stats()['npu_adam_flat_params']
        optimizer.step()
        xdna_train.synchronize()
        records = _C.record_program_streams(False)
        if measured:
            streams = [stream for record in records for stream in record['streams']]
            dw = [stream for stream in streams if stream['key'].startswith('dw:')]
            copies = [stream for stream in streams if stream['key'].startswith('adam:raw_')]
            assert len(dw) == (1 if step == 1 else 0), dw
            assert len(copies) == step, copies
            assert _C.allocator_stats()['npu_adam_flat_params'] - before_flat == 2
            assert calls('npu_conv3x3w.dw.unpack') == before_unpack, 'fan-out unpacked G before Adam'
        g = gradient.cpu().clone()
        torch._fused_adam_(reference_p, [g,g], reference_m, reference_v, [],
            [torch.tensor(float(step)) for _ in parameters], lr=1e-3, beta1=.9, beta2=.999,
            weight_decay=0., eps=1e-8, amsgrad=False, maximize=False)
        for i, parameter in enumerate(parameters):
            check_state(parameter, reference_p[i], ('fanout P',step,i))
            check_state(optimizer.state[parameter]['exp_avg'], reference_m[i], ('fanout M',step,i))
            check_state(optimizer.state[parameter]['exp_avg_sq'], reference_v[i], ('fanout V',step,i))
        if measured:
            print('FLAT RAW/FANOUT PASS', step, flush=True)


def run_columns_and_stem(measured):
    kernels, strides = (5,7), (1,2)
    initial = [torch.randn(4,3,k,k,dtype=torch.bfloat16) / 16 for k in kernels]
    parameters = [torch.nn.Parameter(value.to('xdna')) for value in initial]
    optimizer = torch.optim.Adam(parameters, lr=1e-3, fused=True)
    for parameter, value in zip(parameters, initial, strict=True):
        optimizer.state[parameter] = dict(step=torch.tensor(0.,device='xdna'),
            exp_avg=torch.zeros_like(value).to('xdna'), exp_avg_sq=torch.zeros_like(value).to('xdna'))
    xs = [torch.randn(8,3,8,8,dtype=torch.bfloat16) for _ in parameters]
    dys = [torch.randn(8,4,8//stride,8//stride,dtype=torch.bfloat16) for stride in strides]
    x_stem = xs[1].to('xdna')
    # Only the real forward publisher can supply the reusable stem format.
    with torch.no_grad():
        forward = torch.nn.functional.conv2d(x_stem, parameters[1], stride=2, padding=3)
        forward.cpu()
    before_unpack = calls('npu_conv3x3w.dw.unpack')
    before_flat = _C.allocator_stats()['npu_adam_flat_params']
    _C.record_program_streams(True)
    with torch.no_grad():
        parameters[0].grad = weight_gradient(xs[0].to('xdna'), dys[0].to('xdna'), parameters[0])
        parameters[1].grad = weight_gradient(x_stem, dys[1].to('xdna'), parameters[1], 2)
        optimizer.step()
    xdna_train.synchronize()
    records = _C.record_program_streams(False)
    if measured:
        dw = [stream for record in records for stream in record['streams'] if stream['key'].startswith('dw:')]
        assert len(dw)==2 and any('_F75x4_K1' in stream['key'] for stream in dw), dw
        assert any('_xr64_F3x4_K7S2P3' in stream['key'] for stream in dw), dw
        assert calls('npu_conv3x3w.dw.unpack')==before_unpack
        assert _C.allocator_stats()['npu_adam_flat_params']-before_flat==2
    gradients = [parameter.grad.cpu().clone() for parameter in parameters]
    for i in range(2):
        bf16=weight_gradient(xs[i],dys[i],initial[i],strides[i])
        fp32=weight_gradient(xs[i].float(),dys[i].float(),initial[i].float(),strides[i])
        ok,error,bound=within(gradients[i],bf16,fp32)
        assert ok, ('columns/stem gradient',i,error,bound)
    reference_p=[value.clone() for value in initial]
    reference_m,reference_v=[[torch.zeros_like(value) for value in initial] for _ in range(2)]
    torch._fused_adam_(reference_p,gradients,reference_m,reference_v,[],[torch.tensor(1.) for _ in parameters],
        lr=1e-3,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
    for i,parameter in enumerate(parameters):
        check_state(parameter,reference_p[i],('columns/stem P',i))
        check_state(optimizer.state[parameter]['exp_avg'],reference_m[i],('columns/stem M',i))
        check_state(optimizer.state[parameter]['exp_avg_sq'],reference_v[i],('columns/stem V',i))
    if measured:
        print('FLAT COLUMNS/STEM PASS',flush=True)


def run_expression(measured):
    """Original-event raw dW prefix, including an integer-RNE witness."""
    stem=args.projection=='stem'
    shape=(4,3,7,7) if stem else (64,64,3,3)
    initial=torch.full(shape,.75,dtype=torch.bfloat16)
    parameter=initial.to('xdna');moment=torch.zeros_like(initial).to('xdna');variance=torch.zeros_like(initial).to('xdna')
    cpu_weight=torch.zeros(shape,dtype=torch.bfloat16)  # not the target P
    weight=cpu_weight.to('xdna')
    if stem:
        cpu_x=((65+torch.arange(3,dtype=torch.float32))/64).reshape(1,3,1,1).expand(1,3,8,8).bfloat16().contiguous()
        cpu_dy=(-(65+torch.arange(4,dtype=torch.float32))/64).reshape(1,4,1,1).expand(1,4,4,4).bfloat16().contiguous()
    else:
        cpu_x=torch.full((1,64,3,3),65/64,dtype=torch.bfloat16)
        cpu_dy=torch.full((1,64,3,3),-65/64,dtype=torch.bfloat16)
    x=cpu_x.to('xdna');dy=cpu_dy.to('xdna')
    cpu_source=weight_gradient(cpu_x,cpu_dy,cpu_weight,2) if stem else None
    reference_p=initial.clone();reference_m=torch.zeros_like(initial);reference_v=torch.zeros_like(initial)
    observed=[]
    def update(p,g,m,v,step):
        torch._fused_adam_([p],[g],[m],[v],[],[torch.tensor(float(step))],
            lr=.125,beta1=.5,beta2=.75,weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
    publisher_records=[]
    if stem:
        if measured:_C.record_program_streams(True)
        # Reuse the existing real forward publisher; CPU/no-dispatch fallback
        # cannot supply this format and must never be advertised as ready Stem.
        with torch.no_grad():
            forward=torch.nn.functional.conv2d(x,weight,stride=2,padding=3)
            torch.testing.assert_close(forward.cpu(),torch.zeros_like(cpu_dy),rtol=0,atol=0)
        if measured:
            publisher_records=_C.record_program_streams(False)
            if not args.plan_only:assert publisher_records,'no actual forward publication'
    if measured:_C.record_program_streams(True)
    for step in (1,2):
        start=xdna_train.allocator_stats();unpack=calls('npu_conv3x3w.dw.unpack')
        gradient=weight_gradient(x,dy,weight,2 if stem else 1)
        expression=torch.nn.functional.leaky_relu(gradient,.25)
        update(parameter,expression,moment,variance,step)
        xdna_train.synchronize()
        after=xdna_train.allocator_stats()
        if measured and not args.plan_only:
            assert calls('npu_conv3x3w.dw.unpack')==unpack,'expression read raw dW on the host'
            for counter in ('lazy_materialized','npu_adam_host_fills'):
                assert after[counter]==start[counter],(step,counter,start[counter],after[counter])
            assert after['npu_adam_flat_params']-start['npu_adam_flat_params']==1,'missing expression target update'
        # First observation is AFTER the real update. The raw G authority and
        # CPU reader remain intact rather than being retagged as the expression.
        source=gradient.cpu().clone()
        if stem:
            torch.testing.assert_close(source,cpu_source,rtol=0,atol=0)
        else:
            assert torch.equal(source[:,:,1,1],torch.full((64,64),-9.3125,dtype=torch.bfloat16)),source[:,:,1,1]
            unrounded=-38025/4096
            assert float(torch.tensor(unrounded,dtype=torch.bfloat16))==-9.3125 and -9.3125!=-9.25
        expected=torch.nn.functional.leaky_relu(cpu_source if stem else source,.25)
        update(reference_p,expected,reference_m,reference_v,step)
        observed.append((gradient,source))
    records=publisher_records+(_C.record_program_streams(False) if measured else [])
    if measured and args.plan_only:
        assert not records,'no-dispatch capture submitted NPU work'
        args.plan_only.write_text(json.dumps(_C.take_program_schedules(),indent=2))
    if measured and not args.plan_only:
        streams=[s for record in records for s in record['streams']]
        dw=[s for s in streams if s['key'].startswith('dw:')]
        assert any('_F' not in s['key'] for s in dw),'source dW was retagged as optimizer G'
        if stem:
            assert len(dw)==2 and all('_xr64' in s['key'] and '_F' not in s['key'] for s in dw),('real Stem source not selected',dw)
        assert any('_l256' in s['key'] for s in streams),'missing original activation materialization'
    difference=(parameter.cpu().view(torch.int16).int()-reference_p.view(torch.int16).int()).abs()
    assert not bool((difference>1).any()),('P',int(difference.max()))
    torch.testing.assert_close(moment.cpu(),reference_m,rtol=0,atol=0)
    torch.testing.assert_close(variance.cpu(),reference_v,rtol=0,atol=0)
    for actual,expected in observed:torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
    print('RAW DW EXPRESSION METADATA/CPU PASS' if args.plan_only else 'RAW DW EXPRESSION G/P/M/V PASS',flush=True)
    return records


if args.case=='expression':
    if args.prepare_only or args.capture_only:parser.error('expression uses --plan-only and actual declared prefix keys')
    if args.plan_only:
        import tempfile
        from xdna_tools.design_sources import program_source_identity
        args.plan_only.parent.mkdir(parents=True,exist_ok=True)
        capture=tempfile.TemporaryDirectory(dir=args.plan_only.parent)
        _C.configure_program_compiler(capture.name,program_source_identity(Path(__file__).resolve().parents[1]/'xdna_train/_designs'),['/bin/false'])
    xdna_train.set_npu_mode(0);run_expression(False)
    _C.take_program_schedules()
    xdna_train.set_npu_mode(2)
    records=run_expression(True)


if args.case!='expression':
    torch.manual_seed(43)
    xdna_train.set_npu_mode(0)
    if args.case == 'all':
        run(False)
        run_fanout(False)
    run_columns_and_stem(False)
    if args.capture_only:
        args.capture_only.mkdir()
        with xdna_train.lazy_graph_capture() as graph:
            if args.case == 'columns_stem':
                run_columns_and_stem(False)
            else:
                run(False)
        plan = _C.plan_step_graph(graph)
        expected = list(range(2 if args.case == 'columns_stem' else 7))
        assert any(step['flat'] == expected for step in plan['optimizer_steps']), plan['optimizer_steps']
        (args.capture_only / 'graph.json').write_text(json.dumps(graph))
        (args.capture_only / 'plan.json').write_text(json.dumps(plan))
        print('FLAT DW METADATA/CPU REFERENCE PASS', flush=True)
    else:
        xdna_train.set_npu_mode(2)
        if args.case == 'all':
            run(True)
            run_fanout(True)
        run_columns_and_stem(True)
        print('FLAT DW HARDWARE PASS', flush=True)
