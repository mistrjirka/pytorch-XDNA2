#!/usr/bin/env python3
"""Conv Adam F/D publication across steps, user writes, state restore and SGD.

Exercises the K3 native tiled path (128->128 k3) and the K4 flat resident
path (3->32 and 32->32 k4) in two tiny models. Each phase asserts strict
gradient/parameter parity against CPU BF16/FP32 clones and records the
dispatch streams plus allocator_stats counters, so reuse vs rebuild is
evidence, not assumption:

- clean Adam steps: fused conv_adam / conv4_adam streams, device F/D reads,
  zero legacy packs (K4), no parameter_pack rebuild for fused weights;
- user write (weight.add_): numerics hold, rebuild is recorded;
- optimizer load_state_dict restore: numerics hold, republication recorded;
- SGD from scratch: no fused streams, per-use legacy packs remain.

Saves per-step tensors, CPU references, streams, counters and the checks.
One NPU run per build/input/config; analyze the saved files offline.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from npu_tolerance import within


def build_k3():
    return torch.nn.Sequential(
        torch.nn.Conv2d(128, 128, 3, padding=1, bias=False),
        torch.nn.ReLU(),
        torch.nn.Conv2d(128, 128, 3, padding=1, bias=True),
    )


def build_k4():
    # Sigmoid + MSE tail mirrors the autoencoder: the MSE executor needs a
    # published raster operand, which a bare tiny conv output does not give.
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 32, 4, bias=False),
        torch.nn.ReLU(),
        torch.nn.Conv2d(32, 32, 4, bias=True),
        torch.nn.Sigmoid(),
    )


def clone_to(model, device, dtype):
    import copy
    m = copy.deepcopy(model).to(device=device, dtype=dtype)
    for p, q in zip(model.parameters(), m.parameters()):
        q.data.copy_(p.data.to(device=device, dtype=dtype))
    return m


def counters():
    import xdna_train
    return {k: int(v) for k, v in dict(xdna_train.device._C.allocator_stats()).items()}


def run_step(model, x, y, optimizer, record, use_mse=True):
    import xdna_train
    from xdna_train.device import _C
    optimizer.zero_grad(set_to_none=True)
    if record:
        _C.record_program_streams(True)
    before = counters()
    out = model(x)
    # The tiny K4 graph has no NPU-covered MSE backward (its operands are
    # not published raster rows, so mse_loss_backward falls back to the
    # host and poisons every dY reader). A sum loss keeps the full step
    # (forward, dX, dW, dbias, fused update) on the device.
    loss = torch.nn.functional.mse_loss(out, y) if use_mse else out.sum()
    loss.backward()
    grads = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
    optimizer.step()
    xdna_train.synchronize()
    after = counters()
    streams = _C.record_program_streams(False) if record else []
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    params = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    return loss.detach().cpu().clone(), grads, params, streams, delta


def stream_keys(streams):
    return [s['key'] for job in streams for s in job['streams']]


def check(name, got, bf16, fp32, failures):
    ok, error, bound = within(got, bf16, fp32)
    print(f'CHECK {name}: {"pass" if ok else "FAIL"} error={error:.6f} bound={bound:.6f}', flush=True)
    if not ok:
        failures.append(name)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--models', nargs='+', choices=('k3', 'k4'), default=('k3', 'k4'))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(7)

    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)

    failures = []

    wanted = set(args.models)
    for tag, build, x_shape in (('k3', build_k3, (1, 128, 8, 8)), ('k4', build_k4, (2, 3, 16, 16))):
        if tag not in wanted:
            continue
        print(f'MODEL {tag}', flush=True)
        base = build()
        npu = clone_to(base, 'xdna', torch.bfloat16)
        cpu_bf16 = clone_to(base, 'cpu', torch.bfloat16)
        cpu_fp32 = clone_to(base, 'cpu', torch.float32)
        # Target shape from a dry CPU run, not hand arithmetic.
        with torch.no_grad():
            probe = base(torch.randn(x_shape))
        gen = torch.Generator().manual_seed(100 + len(tag))
        x_npu = torch.randn(x_shape, generator=gen, dtype=torch.bfloat16).to('xdna')
        y_npu = torch.randn(probe.shape, generator=gen, dtype=torch.bfloat16).to('xdna')
        x_bf16, y_bf16 = x_npu.cpu(), y_npu.cpu()
        x_fp32, y_fp32 = x_bf16.float(), y_bf16.float()
        opt_npu = torch.optim.Adam(npu.parameters(), lr=1e-3)
        opt_bf16 = torch.optim.Adam(cpu_bf16.parameters(), lr=1e-3)
        opt_fp32 = torch.optim.Adam(cpu_fp32.parameters(), lr=1e-3)
        fused_key = 'conv4_adam:' if tag == 'k4' else 'conv_adam:'
        use_mse = tag == 'k3'

        def cpu_step():
            outs = []
            for model, x, y, opt in ((cpu_bf16, x_bf16, y_bf16, opt_bf16),
                                     (cpu_fp32, x_fp32, y_fp32, opt_fp32)):
                opt.zero_grad(set_to_none=True)
                o = model(x)
                loss = torch.nn.functional.mse_loss(o, y) if use_mse else o.sum()
                loss.backward()
                grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
                opt.step()
                outs.append((loss.detach().clone(), grads,
                             {n: p.detach().clone() for n, p in model.named_parameters()}))
            return outs

        def verify(name, loss, grads, params, cpu):
            (loss_b, grads_b, params_b), (loss_f, grads_f, params_f) = cpu
            ok = check(f'{tag} {name} loss', loss, loss_b, loss_f, failures)
            for n in grads:
                ok &= check(f'{tag} {name} grad {n}', grads[n], grads_b[n], grads_f[n], failures)
            for n in params:
                ok &= check(f'{tag} {name} param {n}', params[n], params_b[n], params_f[n], failures)
            return ok

        # Clean Adam steps 1-2: reuse evidence plus strict parity.
        for step in (1, 2):
            loss, grads, params, streams, delta = run_step(npu, x_npu, y_npu, opt_npu, True, use_mse)
            cpu = cpu_step()
            torch.save(dict(loss=loss, grads=grads, params=params,
                            keys=stream_keys(streams), delta=delta,
                            cpu_loss=[c[0] for c in cpu],
                            cpu_grads=[c[1] for c in cpu], cpu_params=[c[2] for c in cpu]),
                       out / f'{tag}-step{step}.pt')
            ok = verify(f'step{step}', loss, grads, params, cpu)
            keys = stream_keys(streams)
            fused = [k for k in keys if k.startswith(fused_key)]
            print(f'STREAMS {tag} step{step}: {len(keys)} streams, fused={fused[:4]}', flush=True)
            if not fused:
                print(f'FAIL {tag} step{step}: no fused {fused_key} stream', flush=True)
                failures.append(f'{tag}-step{step}-fused')
            if step == 2:
                if tag == 'k4':
                    pub = delta.get('conv4_adam_published_packs', 0)
                    leg = delta.get('conv4_adam_legacy_packs', 0)
                    print(f'COUNTERS {tag} step2: published={pub} legacy={leg}', flush=True)
                    if not (pub > 0 and leg == 0):
                        failures.append(f'{tag}-step2-counters')
                else:
                    reads = delta.get('npu_adam_f_reads', 0) + delta.get('npu_adam_d_reads', 0)
                    print(f'COUNTERS {tag} step2: f+d reads={reads}', flush=True)
                    if reads <= 0:
                        failures.append(f'{tag}-step2-counters')
                # Only weight-coefficient packs would be fused-weight rebuilds;
                # bias tables, row copies and dW field gathers are separate
                # tiny/per-use traffic (no parameter_pack:c*o*k* key may appear).
                packs = [k for k in keys if k.startswith('parameter_pack:')
                         and not k.split(':')[1].startswith(('bias_', 'rowcopy_', 'field_'))]
                print(f'PACKS {tag} step2: weight={packs[:4]} ' +
                      f'all={[k for k in keys if k.startswith("parameter_pack:")][:4]}', flush=True)
                if packs:
                    print(f'FAIL {tag} step2: unexpected weight pack rebuilds {packs[:4]}', flush=True)
                    failures.append(f'{tag}-step2-packs')

        # User write: same constant on all models, then step 3.
        with torch.no_grad():
            for m in (npu, cpu_bf16, cpu_fp32):
                list(m.parameters())[0].add_(0.001)
        loss, grads, params, streams, delta = run_step(npu, x_npu, y_npu, opt_npu, True, use_mse)
        cpu = cpu_step()
        torch.save(dict(loss=loss, grads=grads, params=params,
                        keys=stream_keys(streams), delta=delta,
                        cpu_loss=[c[0] for c in cpu],
                        cpu_grads=[c[1] for c in cpu], cpu_params=[c[2] for c in cpu]),
                   out / f'{tag}-step3-write.pt')
        verify('step3-write', loss, grads, params, cpu)
        print(f'STREAMS {tag} step3-write: fused='
              f'{[k for k in stream_keys(streams) if k.startswith(fused_key)][:4]} delta={delta}', flush=True)

        # Optimizer restore: step 4 on both, save moments, step 5, restore
        # the saved moments on all three optimizers, step again in lockstep.
        run_step(npu, x_npu, y_npu, opt_npu, False, use_mse)
        cpu4 = cpu_step()
        saved_npu = {k: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv)
                         for sk, sv in v.items()} for k, v in opt_npu.state_dict()['state'].items()}
        saved_bf16 = {k: {sk: (sv.detach().clone() if torch.is_tensor(sv) else sv)
                          for sk, sv in v.items()} for k, v in opt_bf16.state_dict()['state'].items()}
        saved_fp32 = {k: {sk: (sv.detach().clone() if torch.is_tensor(sv) else sv)
                          for sk, sv in v.items()} for k, v in opt_fp32.state_dict()['state'].items()}
        loss, grads, params, streams, delta = run_step(npu, x_npu, y_npu, opt_npu, True, use_mse)
        cpu = cpu_step()
        for opt, saved in ((opt_npu, saved_npu), (opt_bf16, saved_bf16), (opt_fp32, saved_fp32)):
            state = opt.state_dict()
            for k, v in saved.items():
                state['state'][k] = v
            opt.load_state_dict(state)
        loss, grads, params, streams, delta = run_step(npu, x_npu, y_npu, opt_npu, True, use_mse)
        cpu = cpu_step()
        torch.save(dict(loss=loss, grads=grads, params=params,
                        keys=stream_keys(streams), delta=delta,
                        cpu_loss=[c[0] for c in cpu],
                        cpu_grads=[c[1] for c in cpu], cpu_params=[c[2] for c in cpu]),
                   out / f'{tag}-step6-restored.pt')
        verify('step6-restored', loss, grads, params, cpu)
        print(f'STREAMS {tag} step6-restored: fused='
              f'{[k for k in stream_keys(streams) if k.startswith(fused_key)][:4]} delta={delta}', flush=True)

        # Non-Adam from scratch: per-use packs remain, no fused streams.
        fresh = build()
        npu_sgd = clone_to(fresh, 'xdna', torch.bfloat16)
        cpu_sgd = clone_to(fresh, 'cpu', torch.bfloat16)
        cpu_sgd32 = clone_to(fresh, 'cpu', torch.float32)
        sgd = torch.optim.SGD(npu_sgd.parameters(), lr=1e-2)
        sgd_b = torch.optim.SGD(cpu_sgd.parameters(), lr=1e-2)
        sgd_f = torch.optim.SGD(cpu_sgd32.parameters(), lr=1e-2)
        x_s = x_npu
        loss, grads, params, streams, delta = run_step(npu_sgd, x_s, y_npu, sgd, True, use_mse)
        outs = []
        for model, x, y, opt in ((cpu_sgd, x_bf16, y_bf16, sgd_b), (cpu_sgd32, x_fp32, y_fp32, sgd_f)):
            opt.zero_grad(set_to_none=True)
            o = model(x)
            l = torch.nn.functional.mse_loss(o, y) if use_mse else o.sum()
            l.backward()
            outs.append((l.detach().clone(),
                         {n: p.grad.detach().clone() for n, p in model.named_parameters()}))
        (loss_b, grads_b), (loss_f, grads_f) = outs
        torch.save(dict(loss=loss, grads=grads, params=params,
                        keys=stream_keys(streams), delta=delta,
                        cpu_loss=[o[0] for o in outs], cpu_grads=[o[1] for o in outs]),
                   out / f'{tag}-sgd.pt')
        check(f'{tag} sgd loss', loss, loss_b, loss_f, failures)
        for n in grads:
            check(f'{tag} sgd grad {n}', grads[n], grads_b[n], grads_f[n], failures)
        keys = stream_keys(streams)
        fused = [k for k in keys if k.startswith(('conv_adam:', 'conv4_adam:'))]
        packs = [k for k in keys if k.startswith('parameter_pack:')]
        print(f'STREAMS {tag} sgd: fused={fused[:4]} packs={len(packs)}', flush=True)
        if fused:
            print(f'FAIL {tag} sgd: unexpected fused streams {fused[:4]}', flush=True)
            failures.append(f'{tag}-sgd-fused')

    (out / 'checks.json').write_text(json.dumps({n: False for n in failures}, indent=2) + '\n'
                                     if failures else '{}\n')
    print('VERSIONS_CHECK', 'FAIL' if failures else 'pass', failures, flush=True)
    raise SystemExit(int(bool(failures)))


if __name__ == '__main__':
    main()
