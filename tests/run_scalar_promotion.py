"""CPU aliases retain Python-number promotion without weakening typed tensors."""
import torch
import xdna_train
from xdna_train.device import _C

xdna_train.register_xdna_device()
xdna_train.set_npu_mode(0)

with torch.no_grad():
    for dtype in (torch.bfloat16, torch.float32, torch.int64):
        for shape in ((), (1,)):
            host = torch.full(shape, 2, dtype=dtype)
            device = host.to('xdna')
            for operand in (1.003, torch.tensor(1.003, dtype=torch.float64)):
                for operation in (torch.add, torch.sub, torch.mul, torch.div):
                    expected = operation(host, operand)
                    # Replay also uses captured CPU argument snapshots.
                    for _ in range(2):
                        eager = _C.allocator_stats()['lazy_graph_eager']
                        actual = operation(device, operand)
                        assert _C.allocator_stats()['lazy_graph_eager'] == eager, 'unnecessary first-call learning'
                        xdna_train.synchronize()
                        actual = actual.cpu()
                        label = (dtype, shape, operation.__name__, type(operand))
                        assert actual.dtype == expected.dtype, (label, actual.dtype, expected.dtype)
                        assert torch.equal(actual.reshape(-1).view(torch.uint8),
                                           expected.reshape(-1).view(torch.uint8)), (label, actual, expected)
print('SCALAR PROMOTION EXACT', flush=True)
