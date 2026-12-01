#!/usr/bin/env python3
"""Save one zoo's checked-step tensors for offline NPU/BF16/FP32 diagnosis.

CPU references include op records and snapshots before writes. The NPU U-Net
capture reads existing BN row buffers at publication and only reads Python
hook values after the step dispatches finish. Dispatch timings are in the gate
log (run with XDNA_LAZY_GRAPH_DEBUG=1); this is not a steady timing run.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from zoo_fixture import fixture_gradients, vgg_fixture_identity, zoo_adam_lr, zoo_loss_input

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))
import model_zoo


def tensors(value):
    return [(i, t) for i, t in enumerate(tree_flatten(value)[0]) if isinstance(t, torch.Tensor)]


class Capture(TorchDispatchMode):
    def __init__(self, model):
        self.phase = 'forward'
        self.modules = []
        self.events = []
        self.values = []
        self.indices = {}
        self.storages = {}
        self.hooks = []
        for path, module in model.named_modules():
            self.hooks.append(module.register_forward_pre_hook(self.enter(path)))
            self.hooks.append(module.register_forward_hook(self.leave(path)))

    def enter(self, path):
        def hook(_module, args):
            self.modules.append(path)
            self.emit('module', path, 'input', args)
        return hook

    def leave(self, path):
        def hook(_module, _args, output):
            self.emit('module', path, 'output', output)
            for index, tensor in tensors(output):
                if tensor.requires_grad:
                    tensor.register_hook(self.gradient(path, index))
            assert self.modules.pop() == path
        return hook

    def gradient(self, path, output):
        def hook(gradient):
            self.emit('module', path, f'dY:{output}', gradient)
        return hook

    def value(self, tensor):
        # Deduplicate observations, not tensors that are views with different
        # contents. A write changes the saved-observation generation below.
        storage = tensor.untyped_storage()._cdata
        key = (id(tensor), tensor._version)
        if key not in self.indices:
            index = len(self.values)
            self.indices[key] = index
            self.values.append(tensor)
            self.storages.setdefault(storage, {})[key] = index
        return self.indices[key]

    def emit(self, kind, name, role, value):
        slots = [[slot, self.value(tensor)] for slot, tensor in tensors(value)]
        if slots:
            self.events.append({'phase': self.phase, 'kind': kind, 'name': name,
                                'module': self.modules[-1] if self.modules else None,
                                'role': role, 'slots': slots})

    def preserve_writes(self, func, args, kwargs):
        for slot, argument in enumerate(func._schema.arguments):
            if not (argument.alias_info and argument.alias_info.is_write):
                continue
            actual = args[slot] if slot < len(args) else kwargs.get(argument.name)
            for _, tensor in tensors(actual):
                found = self.storages.pop(tensor.untyped_storage()._cdata, {})
                if found:
                    for key, index in found.items():
                        self.values[index] = self.values[index].detach().clone()
                        del self.indices[key]
                    self.events.append({'phase': self.phase, 'kind': 'snapshot', 'name': str(func),
                                        'indices': list(found.values())})

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.emit('op', str(func), 'input', (args, kwargs))
        self.preserve_writes(func, args, kwargs)
        result = func(*args, **kwargs)
        self.emit('op', str(func), 'output', result)
        return result

    def close_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for index, tensor in enumerate(self.values):
            torch.save(tensor.detach().cpu().contiguous().clone(), directory / f'{index:05}.pt')
        (directory / 'index.json').write_text(json.dumps(self.events) + '\n')


def capture_unet_step(model, x, y, loss_fn, optimizer, output, *, compact=False):
    import xdna_train
    from xdna_train.device import _C
    from run_bn_row_capture_hw import conv_dy_hook

    inputs, gradients, handles = {}, {}, []

    def identify(name):
        def hook(_module, args):
            inputs[args[0].untyped_storage()._cdata] = name
        return hook

    modules = dict(model.named_modules())
    for name, module in modules.items():
        if isinstance(module, torch.nn.BatchNorm2d):
            handles.append(module.register_forward_pre_hook(identify(name)))
        elif isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(conv_dy_hook(gradients, name)))
    output.mkdir(parents=True, exist_ok=True)
    _C.record_bn_rows(True)
    _C.record_program_streams(True)
    try:
        loss = loss_fn(model(x).float(), y.float())
        loss.backward()
        optimizer.step()
        xdna_train.synchronize()
    finally:
        rows = _C.record_bn_rows(False)
        streams = _C.record_program_streams(False)
        for handle in handles:
            handle.remove()
        if not compact:
            torch.save(dict(rows=rows, inputs=inputs), output / 'row-taps.pt')
            (output / 'streams.json').write_text(json.dumps(streams) + '\n')

    def cpu(t):
        return t.detach().cpu()

    conv_dy = {name: cpu(dy) for name, dy in gradients.items()}
    bn = {}
    same_storage = []
    for sequence, storage, dx_storage, bn_x, bn_dy, bn_dx in rows:
        name = inputs.get(storage)
        if name is None or name in bn:
            raise RuntimeError(f'Unmatched BN row observation at node {sequence}: {name}')
        stem, index = name.rsplit('.', 1)
        conv = f'{stem}.{int(index) - 1}'
        if dx_storage == gradients[conv].untyped_storage()._cdata:
            same_storage.append((name,conv))
        bn[name] = dict(sequence=sequence, x=bn_x, dy=bn_dy, dx=bn_dx)
    values = dict(gradients={name: cpu(p.grad) for name, p in model.named_parameters() if p.grad is not None},
                  loss=cpu(loss))
    if not compact:
        torch.save(dict(bn=bn, conv_dy=conv_dy, **values), output / 'values.pt')
    # A mismatch must leave both snapshots and every parameter gradient on disk.
    for name, conv in same_storage:
        if not torch.equal(bn[name]['dx'].view(torch.int16), conv_dy[conv].view(torch.int16)):
            if compact:
                torch.save({'bn': name, 'dx': bn[name]['dx'], 'conv': conv, 'dy': conv_dy[conv]},
                           output / 'bn-row-divergence.pt')
            raise RuntimeError(f'BN dX and conv dY differ for the same storage: {name}, {conv}')
    expected = {name for name, module in modules.items() if isinstance(module, torch.nn.BatchNorm2d)}
    if expected != bn.keys():
        raise RuntimeError(f'BN row capture incomplete: missing {sorted(expected - bn.keys())}')
    if compact:
        observations = {f'{name}/dY': dy for name, dy in conv_dy.items()}
        for name, taps in bn.items():
            observations[f'{name}/input'] = taps['x']
            observations[f'{name}/dY'] = taps['dy']
            observations[f'{name}/input_dY'] = taps['dx']
        return loss, dict(values['gradients'], loss=values['loss']), observations, streams
    return loss


def capture(model_name, directory, steps, backend, total_steps):
    torch.manual_seed(0)
    model, batch, loss_fn = model_zoo.MODELS[model_name]()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0
    x, y = batch(torch.Generator().manual_seed(0))
    if backend == 'xdna':
        import xdna_train
        from xdna_train.device import _C
        from xdna_tools.design_sources import program_source_identity
        xdna_train.register_xdna_device()
        xdna_train.set_npu_mode(2)
        identity = {'native': _C.__name__, 'design': program_source_identity(ROOT / 'xdna_train/_designs')}
        synchronize = xdna_train.synchronize
        record_streams = _C.record_program_streams
    else:
        identity = {'torch': torch.__version__}
        synchronize = lambda: None
        record_streams = lambda _enabled: []
    dtype = torch.float32 if backend == 'cpu_fp32' else torch.bfloat16
    device = 'xdna' if backend == 'xdna' else 'cpu'
    model.to(device=device, dtype=dtype)
    x, y = x.to(device=device, dtype=dtype), y.to(device=device, dtype=dtype if y.is_floating_point() else y.dtype)
    optimizer = torch.optim.Adam(model.parameters(), zoo_adam_lr(model_name))
    output = directory / backend
    output.mkdir(parents=True, exist_ok=True)
    (output / 'identity.json').write_text(json.dumps(identity) + '\n')
    vgg_losses = {} if model_name == 'vgg11_128' else None
    for step in range(1, total_steps + 1):
        print(f'NUMERICS_BEGIN step {step}', flush=True)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if backend == 'xdna' and step in steps:
            print(f'CAPTURE_BEGIN step {step}', flush=True)
            loss = capture_unet_step(model, x, y, loss_fn, optimizer, output / f'step-{step}')
            print(f'CAPTURE_END step {step} loss {loss.item()}', flush=True)
            print(f'NUMERICS_END step {step} wall_s {time.perf_counter()-start:.9f}', flush=True)
            continue
        recorder = Capture(model) if step in steps else None
        if recorder:
            record_streams(True)
        with recorder if recorder else contextlib.nullcontext():
            loss = loss_fn(zoo_loss_input(model_name, model(x)), y.float() if y.is_floating_point() else y)
            if recorder:
                recorder.emit('loss', 'loss', 'output', loss)
                recorder.phase = 'backward'
            loss.backward()
        if recorder:
            recorder.close_hooks()
            for path, param in model.named_parameters():
                recorder.emit('gradient', path, 'output', param.grad)
            for name, gradient in fixture_gradients(model_name, model).items():
                recorder.emit('gradient', name, 'output', gradient)
            synchronize()
            streams = record_streams(False)
            step_output = output / f'step-{step}'
            recorder.save(step_output)
            if streams:
                (step_output / 'streams.json').write_text(json.dumps(streams) + '\n')
            del recorder
        optimizer.step()
        synchronize()
        value = loss.item()
        if vgg_losses is not None:
            vgg_losses[step] = value
        print(backend, 'step', step, 'loss', value, flush=True)
        print(f'NUMERICS_END step {step} wall_s {time.perf_counter()-start:.9f}', flush=True)
    if vgg_losses is not None:
        (output / 'losses.json').write_text(json.dumps(vgg_losses) + '\n')
        (output / 'fixture.json').write_text(json.dumps(vgg_fixture_identity()) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=model_zoo.MODELS)
    parser.add_argument('output', type=Path)
    parser.add_argument('backend', choices=('cpu_bf16', 'cpu_fp32', 'xdna'))
    parser.add_argument('--check-step', type=int)
    parser.add_argument('--steps', type=int, help='continue with unchecked steps after the check')
    parser.add_argument('--vgg-loss-only', action='store_true', help='extend the CPU VGG loss trace without duplicating checkpoint tensors')
    args = parser.parse_args()
    if args.vgg_loss_only:
        if args.model!='vgg11_128' or args.backend=='xdna' or not args.steps or args.steps<1 or args.check_step is not None:
            parser.error('--vgg-loss-only needs CPU VGG and positive --steps without --check-step')
        torch.set_num_threads(4)
        capture(args.model,args.output,set(),args.backend,args.steps)
        return
    if args.check_step is None or args.check_step < 1:
        parser.error('check step must be positive')
    if args.backend == 'xdna' and args.model != 'unet':
        parser.error('native row capture currently supports only U-Net')
    total = args.steps if args.steps is not None else args.check_step
    if total < args.check_step:
        parser.error('steps must include the check step')
    torch.set_num_threads(4)
    capture(args.model, args.output, {1, args.check_step}, args.backend, total)


if __name__ == '__main__':
    main()
