"""Build selected unary arithmetic for the hardware contract test."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
from ml_dtypes import bfloat16

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / 'xdna_train/_designs'))
from dma_program import DmaFrame, DmaLocks, ProgramDma
from kernel_declarations import KernelSpec, declare_kernels
from program_resources import write_code_resources
from aie.dialects.aie import (AIEDevice, DMAChannelDir, LockAction, WireBundle,
                              buffer, core, device, flow, lock, tile, use_lock)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module

def operation_mask(raw):
    mask = int(raw, 0)
    if not 0 < mask < 128:
        raise argparse.ArgumentTypeError('select at least one of the seven unary operations')
    return mask


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('mask', type=operation_mask)
args = parser.parse_args()
out, mask = args.directory, args.mask
object_values = 2080 if mask & 64 else 1056
out.mkdir()
project = out / 'project'
project.mkdir()
source = Path(__file__).with_name('unary_math_hw.cc')
type_of = lambda count: np.ndarray[(count,), np.dtype[bfloat16]]
dma = ProgramDma()
kernels = []
with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def dev():
        shim, compute = tile(0, 0), tile(0, 2)
        x = buffer(compute, type_of(1024), name='x')
        obj = buffer(compute, type_of(object_values), name='object')
        y = buffer(compute, type_of(1024), name='y')
        xe, xf, be, bf, ye, yf = [lock(compute, lock_id=i, init=1 if i % 2 == 0 else 0) for i in range(6)]
        function = declare_kernels(source, {'x': type_of(1024), 'b': type_of(object_values), 'y': type_of(1024)}, {},
                                   [KernelSpec('unary_chunk', ('x', 'b', 'y'), ('-Oz', '-I'+str(repo/'xdna_train/_designs'), '-DUNARY_MASK='+str(mask)))])['unary_chunk']
        function.resolve()
        kernels.append(function)
        flow(shim, WireBundle.DMA, 0, compute, WireBundle.DMA, 0)
        flow(shim, WireBundle.DMA, 1, compute, WireBundle.DMA, 1)
        flow(compute, WireBundle.DMA, 0, shim, WireBundle.DMA, 0)
        @core(compute, stack_size=4096)
        def body():
            for _ in range_(4294967295):
                use_lock(xf, LockAction.AcquireGreaterEqual, value=1)
                use_lock(bf, LockAction.AcquireGreaterEqual, value=1)
                use_lock(ye, LockAction.AcquireGreaterEqual, value=1)
                function(x, obj, y)
                use_lock(xe, LockAction.Release, value=1)
                use_lock(be, LockAction.Release, value=1)
                use_lock(yf, LockAction.Release, value=1)
        @runtime_sequence(type_of(1024), type_of(object_values), type_of(1024), type_of(1), type_of(1))
        def sequence(input, object, output, unused0, unused1):
            def task(tile, direction, channel, data, count, locks=None, token=False):
                return dma.configure(tile, direction, channel,
                    [DmaFrame(data, count, locks=DmaLocks(*locks) if locks else None)], issue_token=token)
            tasks = (
                task(compute, DMAChannelDir.S2MM, 0, x, 1024, (xe, xf)),
                task(compute, DMAChannelDir.S2MM, 1, obj, object_values, (be, bf)),
                task(compute, DMAChannelDir.MM2S, 0, y, 1024, (yf, ye)),
                task(shim, DMAChannelDir.MM2S, 0, input, 1024),
                task(shim, DMAChannelDir.MM2S, 1, object, object_values),
                task(shim, DMAChannelDir.S2MM, 0, output, 1024, token=True),
            )
            dma.start(*tasks)
            dma.retire_drained(tasks, (tasks[-1],))
    ctx.module.operation.verify()
    (out / 'generated.mlir').write_text(str(ctx.module))
    for kernel in kernels:
        compile_external_kernel(kernel, str(project), 'aie2p')
    compile_mlir_module(ctx.module, insts_path=str(out / 'program.bin'), xclbin_path=str(out / 'program.xclbin'),
                        work_dir=str(project), options=['--alloc-scheme=basic-sequential'])
write_code_resources(project, out / 'program.resources.json', 'unary-arithmetic-proof')
(out / 'operations.json').write_text(json.dumps({'mask':mask}))
print('UNARY ARITHMETIC IMAGE BUILT', flush=True)
