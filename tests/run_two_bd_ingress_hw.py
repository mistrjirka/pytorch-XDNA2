#!/usr/bin/env python3
"""Isolate repeated shim MM2S B(static), Xe(strided) descriptor ordering."""
import argparse
import os
from pathlib import Path
import sys

B_BYTES, XE_BYTES, XE_STRIDE = 64, 96, 128
PREFERRED_IRON = Path.home()/'.cache/torch-xdna2/toolchains/9a51d1dd76956aa7/env/bin/python'


def generate(groups):
    import numpy as np
    from aie.extras.context import mlir_mod_ctx
    from aie.dialects.aie import AIEDevice, DMAChannelDir as D, WireBundle, buffer, device, flow, lock, tile
    from aie.dialects.aiex import runtime_sequence
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
    from dma_program import DmaFrame, DmaLocks, ProgramDma

    def array(n):
        return np.ndarray[(n,), np.dtype[np.int8]]

    total = groups * (B_BYTES + XE_BYTES)
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def loopback():
            shim, mem = tile(0, 0), tile(0, 1)
            slot = buffer(mem, array(total), name='receipt', address=0)
            free, ready = lock(mem, lock_id=0, init=1), lock(mem, lock_id=1, init=0)
            flow(shim, WireBundle.DMA, 1, mem, WireBundle.DMA, 5)
            flow(mem, WireBundle.DMA, 1, shim, WireBundle.DMA, 0)

            @runtime_sequence(array(B_BYTES), array(groups*XE_STRIDE), array(total))
            def sequence(b, xe, output):
                dma = ProgramDma()
                receive = dma.configure(mem, D.S2MM, 5, [DmaFrame(slot, total, locks=DmaLocks(free, ready))])
                send = dma.configure(mem, D.MM2S, 1, [DmaFrame(slot, total, locks=DmaLocks(ready, free))])
                sink = dma.configure(shim, D.S2MM, 0, [DmaFrame(output, total)], issue_token=True)
                source = dma.configure(shim, D.MM2S, 1, [
                    DmaFrame(arg, length, dimensions=((groups, stride), (1, 0), (1, 0), (length, 1)))
                    for arg, length, stride in ((b, B_BYTES, 0), (xe, XE_BYTES, XE_STRIDE))],
                    repeat_count=groups-1)
                tasks = (receive, send, sink, source)
                dma.start(*tasks)
                dma.retire_drained(tasks, [sink])
        ctx.module.operation.verify()
        return str(ctx.module)


def build(root, groups):
    from aie.utils.compile.utils import compile_mlir_module
    root.mkdir(parents=True, exist_ok=True)
    work = root / 'compile'
    work.mkdir(exist_ok=True)
    text = generate(groups)
    (root / 'probe.mlir').write_text(text)
    compile_mlir_module(text, xclbin_path=root/'program.xclbin', insts_path=root/'program.bin', work_dir=work)


def dispatch(root, groups):
    import numpy as np
    import pyxrt
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(root/'program.xclbin'))
    dev.register_xclbin(image)
    context = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(context, 'MLIR_AIE')

    def upload(index, data):
        flags = pyxrt.bo.cacheable if index == 1 else pyxrt.bo.host_only
        bo = pyxrt.bo(dev, max(4096, data.nbytes), flags, kernel.group_id(index))
        bo.write(data.tobytes(), 0)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return bo

    b = (np.arange(B_BYTES, dtype=np.uint8)*13 + 91).astype(np.uint8)
    xe = np.full((groups, XE_STRIDE), 255, dtype=np.uint8)
    xe[:, :XE_BYTES] = (np.arange(groups)[:, None] * 37 + np.arange(XE_BYTES)[None, :] * 3) % 255
    want = np.concatenate((np.broadcast_to(b, (groups, B_BYTES)), xe[:, :XE_BYTES]), axis=1).ravel()
    instructions = np.fromfile(root/'program.bin', np.uint32)
    dst = upload(5, np.full(want.shape, 255, dtype=np.uint8))
    state = kernel(3, upload(1, instructions), len(instructions), upload(3, b), upload(4, xe), dst).wait(6000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f'MM2S receipt dispatch: {state}')
    dst.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    np.testing.assert_array_equal(np.frombuffer(dst.read(want.nbytes, 0), np.uint8), want)
    print(f'PASS: {groups} exact B/Xe pairs in FIFO order')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--emit', action='store_true')
    modes.add_argument('--build-only', type=Path)
    modes.add_argument('--run-only', type=Path)
    parser.add_argument('--groups', type=int, choices=(1, 2, 64), default=64)
    parser.add_argument('--iron-python', type=Path, default=PREFERRED_IRON)
    opts = parser.parse_args()
    if ((opts.emit or opts.build_only) and Path(sys.prefix).resolve() != opts.iron_python.parent.parent.resolve()):
        os.execv(opts.iron_python, [str(opts.iron_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    if opts.emit:
        print(generate(opts.groups))
    elif opts.build_only:
        build(opts.build_only.resolve(), opts.groups)
    else:
        dispatch(opts.run_only.resolve(), opts.groups)
