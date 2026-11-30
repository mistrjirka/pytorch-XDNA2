"""Compact receipts for the VGG numerics arm, without extra device reads."""
import hashlib
import json

import torch
from npu_tolerance import within


def tensor_hash(tensor):
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(data.numpy())).hexdigest()


def module_reference(root, step, backend):
    folder = root / backend / f'step-{step}'
    events = json.loads((folder / 'index.json').read_text())
    return {(e['name'], e['role']): folder / f'{e["slots"][0][1]:05}.pt'
            for e in events if e['kind'] == 'module'}


def write_vgg_observation(output, root, step, tensors, modules, model, stream, checks):
    # NPU hooks retain views. The CPU recorder snapshots before writes, so
    # compare an in-place ReLU's predecessor against the post-write alias.
    aliases = {}
    for name, seq in (('features', model.features), ('classifier', model.classifier)):
        for i, layer in enumerate(seq):
            if i and isinstance(layer, torch.nn.ReLU) and layer.inplace:
                aliases[f'{name}.{i-1}'] = f'{name}.{i}'
    bf = module_reference(root, step, 'cpu_bf16')
    fp = module_reference(root, step, 'cpu_fp32')
    observations = {'modules': {}, 'values': {}}
    first = None
    for name, t in modules.items():
        module, role = name.rsplit('/', 1)
        key = ((aliases.get(module, module), 'output') if role == 'fwd' else (module, 'dY:0'))
        ref_bf = torch.load(bf[key], weights_only=True, mmap=True)
        ref_fp = torch.load(fp[key], weights_only=True, mmap=True)
        got_hash = tensor_hash(t)
        bf_hash = tensor_hash(ref_bf)
        observations['modules'][name] = {'sha256': got_hash, 'bf16_sha256': bf_hash,
                                         'parity': within(t, ref_bf, ref_fp)}
        if first is None and got_hash != bf_hash:
            first = name
    failures = {k: t for k, t in tensors.items() if not checks[k][0]}
    observations['values'] = {k: {'sha256': tensor_hash(t), 'parity': checks[k]} for k, t in tensors.items()}
    # The first BF16 divergence is saved only once across checked steps.
    first_path = output / 'first-divergence.pt'
    if first is not None and not first_path.exists():
        torch.save({'step': step, 'module': first, 'tensor': modules[first]}, first_path)
    if failures:
        torch.save(failures, output / f'failures-{step}.pt')
    (output / f'observations-{step}.json').write_text(json.dumps(observations) + '\n')
    (output / f'streams-{step}.json').write_text(json.dumps(stream) + '\n')
