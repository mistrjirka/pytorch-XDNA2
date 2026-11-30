"""Build a core-free XDNA2 shim/memtile DMA microbenchmark with pinned aiecc."""
import argparse
import json
from pathlib import Path

import numpy as np
from aie.dialects.aie import (
    AIEDevice, DMAChannelDir, EndOp, LockAction, WireBundle, buffer, device,
    dma_bd, dma_start, flow, lock, memtile_dma, next_bd, tile, use_lock,
)
from aie.dialects.aiex import (
    bds, dma_await_task, dma_configure_task, dma_start_task, runtime_sequence,
)
from aie.extras.context import mlir_mod_ctx
from aie.utils.compile.utils import compile_mlir_module

CHUNK = 16 * 1024  # words per memtile slot; two slots per lane
FILL = 0x36D9627B
RUN_BYTES = (0, 8, 16, 32, 64, 128, 256, 512, 4096)  # zero = contiguous


def words_type(words):
    return np.ndarray[(words,), np.dtype[np.int32]]


def build(out, cols, channels, mib, mode, run_bytes):
    total = mib * 1024**2 // 4
    lanes = cols * channels
    if total % (lanes * CHUNK):
        raise ValueError('each lane must transfer whole memtile slots')
    per_lane = total // lanes
    stride_bytes = max(256, 2*run_bytes) if run_bytes else 0
    span = total * stride_bytes // run_bytes if run_bytes else total
    dims = None
    if run_bytes:
        stride = stride_bytes // 4
        runs = per_lane // (run_bytes // 4)
        if run_bytes == 4096:
            # Split 1024 contiguous words across two dimensions to fit wrap fields.
            dims = [(runs, stride), (2, 512), (512, 1)]
        else:
            # Outermost shim dimension is bounded by the BD length, not a wrap.
            inner = min(512, runs)
            dims = [(runs//inner, inner*stride), (inner, stride), (run_bytes//4, 1)]
    read, write = DMAChannelDir.MM2S, DMAChannelDir.S2MM
    ingress, egress = mode != 'write', mode != 'read'
    slot_words = CHUNK
    initial = np.full(slot_words, FILL, np.int32) if mode == 'write' else None
    out.mkdir(parents=True, exist_ok=False)
    (out / 'project').mkdir()
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def design():
            shims = []
            for col in range(cols):
                shim, mt = tile(col, 0), tile(col, 1)
                shims.append(shim)
                # With CDO-initialized source slots at address zero, repeat dispatches
                # returned corrupt words near 128 KiB on this target. Keep these slots
                # above that range (at most 384 KiB occupied including the gap).
                slots = [[buffer(mt, words_type(slot_words), name=f'b{col}_{ch}_{s}', initial_value=initial,
                                 address=(128*1024 + (2*ch+s)*slot_words*4) if mode == 'write' else None)
                          for s in range(2)] for ch in range(channels)]
                if mode == 'copy':
                    free = [[lock(mt, init=1) for _ in range(2)] for _ in range(channels)]
                    full = [[lock(mt, init=0) for _ in range(2)] for _ in range(channels)]
                for ch in range(channels):
                    if ingress:
                        flow(shim, WireBundle.DMA, ch, mt, WireBundle.DMA, ch)
                    if egress:
                        flow(mt, WireBundle.DMA, ch, shim, WireBundle.DMA, ch)

                @memtile_dma(mt)
                def ring(block):
                    routes = [(d, ch) for d, enabled in ((write, ingress), (read, egress))
                              if enabled for ch in range(channels)]
                    for i, (direction, ch) in enumerate(routes):
                        base = len(routes) + 1 + 2*i
                        with block[i]:
                            dma_start(direction, ch, dest=block[base], chain=block[i+1])
                        for s in range(2):
                            with block[base+s]:
                                if mode == 'copy':
                                    acq, rel = (free, full) if direction == write else (full, free)
                                    use_lock(acq[ch][s], LockAction.AcquireGreaterEqual, value=1)
                                dma_bd(slots[ch][s], len=slot_words)
                                if mode == 'copy':
                                    use_lock(rel[ch][s], LockAction.Release, value=1)
                                next_bd(block[base+1-s])
                    with block[len(routes)]:
                        EndOp()

            @runtime_sequence(words_type(span if ingress else 1), words_type(span if egress else 1), words_type(1))
            def run(src, dst, unused):
                tasks, tails = [], []
                for col, shim in enumerate(shims):
                    for ch in range(channels):
                        offset = (col*channels+ch)*(span//lanes)
                        for direction, data, enabled in ((write, dst, egress), (read, src, ingress)):
                            if not enabled:
                                continue
                            token = direction == write or mode == 'read'
                            task = dma_configure_task(shim, direction, ch, issue_token=token)
                            with bds(task) as block, block[0]:
                                dma_bd(data, offset=offset, len=per_lane, dimensions=dims)
                                EndOp()
                            tasks.append(task)
                            if token:
                                tails.append(task)
                dma_start_task(*tasks)
                dma_await_task(*tails)

        ctx.module.operation.verify()
        (out / 'generated.mlir').write_text(str(ctx.module))
        compile_mlir_module(ctx.module, insts_path=str(out / 'program.bin'),
                            xclbin_path=str(out / 'program.xclbin'),
                            work_dir=str(out / 'project'), options=['--alloc-scheme=basic-sequential'])
    (out / 'config.json').write_text(json.dumps(dict(cols=cols, channels=channels, mib=mib,
                                                  mode=mode, run_bytes=run_bytes, stride_bytes=stride_bytes,
                                                  span_bytes=span*4, fill_word=FILL)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cols', type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument('--channels', type=int, choices=(1, 2), default=1)
    parser.add_argument('--mib', type=int, choices=(1, 64), default=64)
    parser.add_argument('--mode', choices=('read', 'write', 'copy'), default='copy')
    parser.add_argument('--run-bytes', type=int, choices=RUN_BYTES, default=0)
    args = parser.parse_args()
    build(args.out.resolve(), args.cols, args.channels, args.mib, args.mode, args.run_bytes)
