#!/usr/bin/env python3
"""One synchronized zoo arm with passive capture and strict gradient checks."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch
from capture_zoo_numerics import capture_unet_step, model_zoo
from npu_tolerance import within
from zoo_fixture import fixture_gradients, uses_seeded_sum, vgg_fixture_identity, zoo_adam_lr, zoo_loss_input
from zoo_fallbacks import expected_affine_packs, fallback_violations
from zoo_observations import tensor_hash, write_checked_observation


def reference(root, platform, step):
    folder = root / platform / f'step-{step}'
    events = json.loads((folder / 'index.json').read_text())
    return {e['name']: torch.load(folder / f'{e["slots"][0][1]:05}.pt', weights_only=True)
            for e in events if e['kind'] in ('gradient', 'loss')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('references', type=Path)
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--model',choices=model_zoo.MODELS,default='style_net')
    parser.add_argument('--check-step', type=int, default=5)
    parser.add_argument('--steps',type=int,help='continue with unchecked steady steps')
    parser.add_argument('--pinned-design',help='load existing compiler assets for this identity only')
    parser.add_argument('--expected-design',help='check the imported runtime design identity before training')
    parser.add_argument('--strict-fallbacks', action='store_true', help='fail on non-scalar CPU fallbacks and unexpected host placements')
    parser.add_argument('--expect-affine-packs', action='store_true', help='require exactly the named affine operand packs in strict accounting')
    parser.add_argument('--record-fallbacks-only', action='store_true', help='capture fallback accounting without enforcing it (baseline only)')
    parser.add_argument('--capture-step', type=int, help='save the complete lowered submission trace for one unchecked step')
    args = parser.parse_args()
    total=args.steps or args.check_step
    if total<args.check_step: parser.error('steps must include the check step')
    if args.capture_step is not None and not 1 < args.capture_step <= total:
        parser.error('capture step must be in the requested step range, after step 1')
    if args.capture_step == args.check_step:
        parser.error('dispatch capture must not overlap a numerical checkpoint')
    for backend in ('cpu_bf16', 'cpu_fp32'):
        for step in (1, args.check_step):
            index = args.references / backend / f'step-{step}' / 'index.json'
            if not index.is_file():
                parser.error(f'missing numerical reference index: {index}')
    args.output.mkdir(parents=True, exist_ok=True)
    vgg_losses = None
    if args.model == 'vgg11_128':
        fixture = vgg_fixture_identity()
        loss_refs = []
        for backend in ('cpu_bf16', 'cpu_fp32'):
            root = args.references / backend
            receipt = root / 'fixture.json'
            if not receipt.is_file() or json.loads(receipt.read_text()) != fixture:
                parser.error(f'VGG reference fixture mismatch: {receipt}; expected {fixture}')
            losses = json.loads((root / 'losses.json').read_text())
            if not all(str(s) in losses for s in range(1, total+1)):
                parser.error(f'VGG reference lacks a loss through step {total}: {root}')
            loss_refs.append(losses)
        vgg_losses = {}
        (args.output / 'fixture.json').write_text(json.dumps(fixture) + '\n')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model, batch, loss_fn = model_zoo.MODELS[args.model]()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0
    import xdna_train
    from xdna_train.device import _C
    from xdna_tools.design_sources import program_source_identity
    design = program_source_identity(Path(xdna_train.__file__).resolve().parent / '_designs')
    if args.expected_design and design != args.expected_design:
        raise RuntimeError(f'imported design {design} does not match expected {args.expected_design}')
    xdna_train.register_xdna_device()
    account_fallbacks = args.strict_fallbacks or args.record_fallbacks_only
    if account_fallbacks and not hasattr(_C, 'host_placement_stats'):
        parser.error('strict zoo fallback checks require a native build with always-on accounting')
    xdna_train.set_npu_mode(2)
    if args.pinned_design:
        from xdna_tools.toolchain import cache_root
        design=args.pinned_design
        programs=cache_root()/'programs'
        if not (programs/design).is_dir(): raise RuntimeError(f'missing pinned program assets: {design}')
        receipt=args.output/'unexpected-compiler-request'
        deny='from pathlib import Path; import sys; Path(sys.argv[1]).touch(); sys.exit(1)'
        _C.configure_program_compiler(str(programs),design,[sys.executable,'-c',deny,str(receipt)])
    (args.output / 'identity.json').write_text(json.dumps(dict(native=_C.__name__, design=design)) + '\n')
    model.to('xdna', torch.bfloat16)
    batch_cpu = batch(torch.Generator().manual_seed(0))
    x, y = (v.to('xdna', torch.bfloat16 if v.is_floating_point() else v.dtype) for v in batch_cpu)
    optimizer = torch.optim.Adam(model.parameters(), zoo_adam_lr(args.model))
    # Coverage fixtures measure convolution, not their terminal sum. Supply
    # its exact dY; report the scalar during explicit output observation.
    sum_grad = y if uses_seeded_sum(args.model) else None
    any_failed = False
    fallback_steps = {}
    compact = account_fallbacks or args.model == 'vgg11_128'
    loss_samples = {}
    # Same opt-in native timeline as capture_model_crossings.py. Keep it off
    # for unprofiled timing arms; use the same setting for compared arms.
    profile_spans = os.getenv('XDNA_PROFILE_MAPPED_CPU', '').startswith('2')
    for step in range(1,total+1):
        checked = step in (1, args.check_step)
        trace = step == args.capture_step
        profile_step = (trace or profile_spans and args.capture_step is None) and not checked
        capture_bn=checked and args.model=='unet'
        observed = {}
        hooks = []
        if checked and not capture_bn:
            for name, module in model.named_modules():
                hooks.append(module.register_forward_hook(observe(name, observed)))
            _C.record_program_streams(True)
        xdna_train.synchronize()
        if account_fallbacks:
            _C.reset_fallback_stats()
        print(f'STYLE_BEGIN {step}', flush=True)
        if profile_step:
            xdna_train.reset_mapped_cpu_stats()
            _C.reset_fallback_stats()
            _C.mapped_cpu_timeline()
            start_ns = time.monotonic_ns()
        if trace:
            _C.record_program_streams(True)
            _C.record_submissions(True)
            switches_before = {k: v for k, v in xdna_train.allocator_stats().items() if k.startswith('npu_switch:')}
        start = time.perf_counter()
        cpu_start=time.process_time()
        optimizer.zero_grad(set_to_none=True)
        if capture_bn:
            tapped = capture_unet_step(model, x, y, loss_fn, optimizer, args.output / f'step-{step}', compact=compact)
            if compact:
                loss, tensors, modules, stream = tapped
            else:
                loss = tapped
        else:
            output = model(x)
            if sum_grad is not None:
                output.backward(sum_grad)
            else:
                loss = loss_fn(zoo_loss_input(args.model, output), y.float() if y.is_floating_point() else y)
                loss.backward()
            # Include the deferred optimizer and (where used) scalar item.
            optimizer.step()
        if profile_step:
            item_start_ns = time.monotonic_ns()
        try:
            if sum_grad is None:
                value = loss.item()
            if profile_step:
                sync_start_ns = time.monotonic_ns()
            xdna_train.synchronize()
        except RuntimeError as error:
            if account_fallbacks:
                partial = dict(step=step, cpu=dict(_C.fallback_stats()), host=dict(_C.host_placement_stats()),
                               error=str(error).splitlines()[0])
                (args.output / 'fallback-incomplete.json').write_text(json.dumps(partial) + '\n')
            raise
        elapsed = time.perf_counter() - start
        cpu_elapsed = time.process_time() - cpu_start
        if account_fallbacks:
            fallback_steps[step] = {'cpu': dict(_C.fallback_stats()), 'host': dict(_C.host_placement_stats())}
            (args.output / 'fallback-checks.json').write_text(json.dumps(fallback_steps) + '\n')
        if sum_grad is not None:
            loss = loss_fn(output.detach().cpu(), batch_cpu[1].to(y.dtype))
            value = loss.item()
        if profile_step:
            end_ns = time.monotonic_ns()
            record = dict(start_ns=start_ns, item_start_ns=item_start_ns,
                          sync_start_ns=sync_start_ns, end_ns=end_ns,
                          wall_s=(end_ns - start_ns) / 1e9, cpu_s=cpu_elapsed,
                          native_spans=_C.mapped_cpu_timeline(),
                          fallbacks=dict(_C.fallback_stats()),
                          executor_cost=xdna_train.executor_cost_stats())
            (args.output / f'host-timeline-{step}.json').write_text(json.dumps(record) + '\n')
        elif profile_spans:
            _C.mapped_cpu_timeline()  # discard spans outside the requested capture step
        if trace:
            switches_after = {k: v for k, v in xdna_train.allocator_stats().items() if k.startswith('npu_switch:')}
            plan = dict(lowered=_C.record_program_streams(False), bindings=_C.record_submissions(False),
                        schedule=_C.take_program_schedules(), image_transitions={
                            k: v-switches_before.get(k, 0) for k, v in switches_after.items() if v>switches_before.get(k, 0)})
            (args.output / f'step-{step}-dispatch-plan.json').write_text(json.dumps(plan) + '\n')
        if args.pinned_design and receipt.exists():
            raise RuntimeError(f'pinned design {design} requested a missing program asset')
        print(f'STYLE_END {step} {elapsed:.9f} {value:.9f} {cpu_elapsed:.9f}', flush=True)
        if vgg_losses is not None:
            sampled = torch.tensor(value, dtype=torch.float32)
            refs = [torch.tensor(r[str(step)], dtype=torch.float32) for r in loss_refs]
            vgg_losses[step] = dict(value=value, sha256=tensor_hash(sampled), parity=within(sampled, *refs), checked=checked)
            (args.output / 'loss-observations.json').write_text(json.dumps(vgg_losses) + '\n')
        elif compact:
            sampled = torch.tensor(value, dtype=torch.float32)
            loss_samples[step] = dict(value=value, sha256=tensor_hash(sampled), checked=checked)
            (args.output / 'loss-observations.json').write_text(json.dumps(loss_samples) + '\n')
        if not checked:
            continue
        if capture_bn and not compact:
            tapped=torch.load(args.output/f'step-{step}'/'values.pt',weights_only=True)
            tensors=dict(tapped['gradients'],loss=tapped['loss'])
            stream=json.loads((args.output/f'step-{step}'/'streams.json').read_text())
        elif not capture_bn:
            stream = _C.record_program_streams(False)
            for hook in hooks:
                hook.remove()
            tensors = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
            tensors['loss'] = loss.detach().cpu()
            tensors.update({name: t.detach().cpu() for name, t in fixture_gradients(args.model, model).items()})
            modules = {name: t.detach().cpu() for name, t in observed.items()}
            if not compact:
                torch.save(dict(values=tensors, module=modules, streams=stream), args.output / f'step-{step}.pt')
        expected_key = 'float_elementwise:div_out_155520'
        present = any(s['key'] == expected_key for job in stream for s in job['streams'])
        if args.model == 'style_net':
            assert present == args.direct, f'step {step} {expected_key} present={present}'
        bf16, fp32 = (reference(args.references, name, step) for name in ('cpu_bf16', 'cpu_fp32'))
        assert tensors.keys() == bf16.keys() == fp32.keys()
        checks = {key: within(tensors[key], bf16[key], fp32[key]) for key in tensors}
        (args.output / f'checks-{step}.json').write_text(json.dumps(checks) + '\n')
        bad = {key: value for key, value in checks.items() if not value[0]}
        if compact:
            write_checked_observation(args.output, args.references, step, tensors, modules, model, stream, checks)
        any_failed |= bool(bad)
        print('STYLE_CHECK', step, len(checks)-len(bad), '/', len(checks), bad, flush=True)
    if args.strict_fallbacks:
        expected = expected_affine_packs(args.model) if args.expect_affine_packs else None
        violations = fallback_violations(fallback_steps, total, expected_host=expected)
        if violations:
            print(f'STYLE_FALLBACK_CHECK failed: {violations}', flush=True)
            any_failed = True
    raise SystemExit(int(any_failed))


def observe(name, observed):
    def hook(_module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            return
        observed[f'{name}/fwd'] = output
        if output.requires_grad:
            output.register_hook(lambda grad: observed.__setitem__(f'{name}/dY', grad))
    return hook


if __name__ == '__main__':
    main()
