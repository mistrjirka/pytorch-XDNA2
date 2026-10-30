"""Broadcast then split through the same memtile/core channels and buffers.

Pinned router scans its first overlapping master set before a later exact
match. Put a passing unicast before the broadcast to avoid repeatedly
allocating equivalent master sets. One-hot IDs prevent grouped wildcard
packet masks from matching another active route. Keep failed cases separately.
"""
from pathlib import Path
import sys
import numpy as np
from aie.dialects.aie import AIEDevice, DMAChannelDir, LockAction, WireBundle, buffer, core, device, flow, lock, packetflow, tile, use_lock
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_mlir_module
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from dma_program import DmaFrame, DmaLocks, ProgramDma
from dma_resources import DmaChannel, DmaDirection
dma = ProgramDma()

def task(tile, direction, channel, frames, token=False, repeat=0):
    return dma.configure(tile, direction, channel, frames, issue_token=token, repeat_count=repeat)

def frame(data, count, offset=0, packet=None, locks=None, dims=None):
    sync = DmaLocks(locks[0], locks[2], locks[1], locks[3]) if locks else None
    return DmaFrame(data, count, offset, packet, sync, tuple(dims) if dims else None)

def stage(shim, mt, cores, source, target, inp, outp, core_locks, mt_in, mt_out, mt_locks, count, broadcast, host_offset=0):
    tasks = []
    free, full = mt_locks[:2]
    # Input locks count the four row parts: a zero-count acquire would wait for zero.
    tasks.append(task(mt, DMAChannelDir.S2MM, 4, [frame(mt_in, 16 if broadcast else 256, locks=(free, 4, full, 4))]))
    if broadcast:
        sends = [frame(mt_in, 16, packet=(0, 2), locks=(full, 4, free, 4))]
    else:
        sends = [frame(mt_in, 64, 64 * r, packet=(0, (4, 1, 8, 16)[r]), locks=(full, 1, free, 1)) for r in range(4)]
    tasks.append(task(mt, DMAChannelDir.MM2S, 0, sends))
    for r, ct in enumerate(cores):
        ie, iff, oe, of = core_locks[r]
        tasks.append(task(ct, DMAChannelDir.S2MM, 0, [frame(inp[r], count, locks=(ie, 1, iff, 1))]))
        tasks.append(task(ct, DMAChannelDir.MM2S, 0, [frame(outp[r], count, locks=(of, 1, oe, 1))]))
        me, mf = mt_locks[2 + 2 * r:4 + 2 * r]
        tasks.append(task(mt, DMAChannelDir.S2MM, r, [frame(mt_out, count, 64 * r, locks=(me, 1, mf, 1))]))
    drains = []
    for r in range(4):
        me, mf = mt_locks[2 + 2 * r:4 + 2 * r]
        drains.append(frame(mt_out, count, 64 * r, locks=(mf, 1, me, 1)))
    tasks.append(task(mt, DMAChannelDir.MM2S, 1, drains))
    tasks.append(task(shim, DMAChannelDir.MM2S, 0, [frame(source, 16 if broadcast else 256, host_offset)]))
    output = task(shim, DMAChannelDir.S2MM, 0, [frame(target, 4 * count, host_offset, dims=[(4, 64), (count, 1)])], token=True)
    tasks.append(output)
    return (tasks, output)

def finish_phase(tasks, outputs):
    dma.start(*tasks)
    dma.retire_drained(tasks, outputs)
out = Path(sys.argv[1])
out.mkdir(parents=True)
(out / 'project').mkdir()
small = np.ndarray[(64,), np.dtype[np.int32]]
large = np.ndarray[(256,), np.dtype[np.int32]]
a_ty = np.ndarray[(2112,), np.dtype[np.int32]]
b_ty = np.ndarray[(2048,), np.dtype[np.int32]]
c_ty = np.ndarray[(2432,), np.dtype[np.int32]]
with mlir_mod_ctx() as ctx:

    @device(AIEDevice.npu2)
    def device_body():
        shims = [tile(c, 0) for c in range(8)]
        mts = [tile(c, 1) for c in range(8)]
        cores = [[tile(c, r + 2) for r in range(4)] for c in range(8)]
        inp = [[buffer(ct, small, name=f'in_{c}_{r}', address=4096) for r, ct in enumerate(col)] for c, col in enumerate(cores)]
        outp = [[buffer(ct, small, name=f'out_{c}_{r}', address=4352) for r, ct in enumerate(col)] for c, col in enumerate(cores)]
        dy = [[buffer(ct, small, name=f'dy_{c}_{r}', address=4608) for r, ct in enumerate(col)] for c, col in enumerate(cores)]
        cls = [[tuple((lock(ct, lock_id=i, init=int(i % 2 == 0)) for i in range(6))) for ct in col] for col in cores]
        mi = [buffer(mt, large, name=f'mt_in_{c}', address=4096) for c, mt in enumerate(mts)]
        mo = [buffer(mt, large, name=f'mt_out_{c}', address=5120) for c, mt in enumerate(mts)]
        my = [buffer(mt, small, name=f'mt_dy_copy_{c}', address=6144) for c, mt in enumerate(mts)]
        mls = [tuple((lock(mt, lock_id=i, init=4 if i == 0 else int(i % 2 == 0)) for i in range(12))) for mt in mts]
        for c in range(8):
            flow(shims[c], WireBundle.DMA, 0, mts[c], WireBundle.DMA, 4)
            flow(shims[c], WireBundle.DMA, 1, mts[c], WireBundle.DMA, 5)
            flow(mts[c], WireBundle.DMA, 1, shims[c], WireBundle.DMA, 0)
            flow(mts[c], WireBundle.DMA, 3, shims[c], WireBundle.DMA, 1)
            packetflow(2, mts[c], WireBundle.DMA, 0, [{'dest': ct, 'port': WireBundle.DMA, 'channel': 0} for ct in cores[c]], keep_pkt_header=False)
            for r, ct in enumerate(cores[c]):
                packetflow((4, 1, 8, 16)[r], mts[c], WireBundle.DMA, 0, {'dest': ct, 'port': WireBundle.DMA, 'channel': 0}, keep_pkt_header=False)
                flow(ct, WireBundle.DMA, 0, mts[c], WireBundle.DMA, r)

                @core(ct, stack_size=2048)
                def body():
                    ie, iff, oe, of, de, df = cls[c][r]
                    for _ in range_(4294967295):
                        if c < 6:
                            use_lock(iff, LockAction.AcquireGreaterEqual, value=1)
                            use_lock(df, LockAction.AcquireGreaterEqual, value=1)
                            use_lock(oe, LockAction.AcquireGreaterEqual, value=1)
                            for i in range_(16):
                                outp[c][r][i] = inp[c][r][i] + dy[c][r][i] + c + r + 1
                            use_lock(ie, LockAction.Release, value=1)
                            use_lock(de, LockAction.Release, value=1)
                            use_lock(of, LockAction.Release, value=1)
                        use_lock(iff, LockAction.AcquireGreaterEqual, value=1)
                        use_lock(oe, LockAction.AcquireGreaterEqual, value=1)
                        for i in range_(64):
                            outp[c][r][i] = inp[c][r][i] * 2
                        use_lock(ie, LockAction.Release, value=1)
                        use_lock(of, LockAction.Release, value=1)
        for r in range(4):
            for c in range(6):
                flow(mts[r], WireBundle.DMA, 2, cores[c][r], WireBundle.DMA, 1)

        @runtime_sequence(a_ty, b_ty, c_ty)
        def sequence(a, b, c_out):
            # Force real odd-channel transfers above ID 31 to exercise bit five.
            for column in range(8):
                dma.resources.reserve(DmaChannel(column, 1, DmaDirection.S2MM, 1), 8)
            pending = []
            outputs = []
            for c in range(6):
                t, o = stage(shims[c], mts[c], cores[c], a, b, inp[c], outp[c], [x[:4] for x in cls[c]], mi[c], mo[c], mls[c], 16, True, 256 * c)
                pending += t
                outputs.append(o)
                for r, ct in enumerate(cores[c]):
                    de, df = cls[c][r][4:]
                    pending.append(task(ct, DMAChannelDir.S2MM, 1, [frame(dy[c][r], 16, locks=(de, 1, df, 1))]))
            for r in range(4):
                free, full = mls[r][10:]
                pending += [task(mts[r], DMAChannelDir.S2MM, 5, [frame(my[r], 16, locks=(free, 1, full, 1))]), task(mts[r], DMAChannelDir.MM2S, 2, [frame(my[r], 16, locks=(full, 1, free, 1))]), task(shims[r], DMAChannelDir.MM2S, 1, [frame(a, 16, 2048 + 16 * r)])]
            finish_phase(pending, outputs)
            pending = []
            outputs = []
            for c in range(8):
                t, o = stage(shims[c], mts[c], cores[c], b, c_out, inp[c], outp[c], [x[:4] for x in cls[c]], mi[c], mo[c], mls[c], 64, False, 256 * c)
                pending += t
                outputs.append(o)
                free, full = mls[c][10:]
                pending += [task(mts[c], DMAChannelDir.S2MM, 5, [frame(my[c], 16, locks=(free, 1, full, 1))], repeat=2), task(mts[c], DMAChannelDir.MM2S, 3, [frame(my[c], 16, locks=(full, 1, free, 1))], repeat=2), task(shims[c], DMAChannelDir.MM2S, 1, [frame(b, 48, 256 * c)])]
                copied = task(shims[c], DMAChannelDir.S2MM, 1, [frame(c_out, 16, 2048 + 48 * c, dims=[(3, 16), (1, 0), (4, 4), (4, 1)])], token=True, repeat=2)
                pending.append(copied)
                outputs.append(copied)
            finish_phase(pending, outputs)
    ctx.module.operation.verify()
    (out / 'generated.mlir').write_text(str(ctx.module))
    compile_mlir_module(ctx.module, insts_path=str(out / 'program.bin'), xclbin_path=str(out / 'program.xclbin'), work_dir=str(out / 'project'), options=['--alloc-scheme=basic-sequential'])
print('FULL-ARRAY REUSE PROBE BUILT', flush=True)
