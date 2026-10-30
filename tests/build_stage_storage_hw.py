"""Real dW -> Adam -> forward/dX packing, one core and one shared arena.

One dW core contributes its canonical six state chunks. Other G chunks are
zero. Adam and both packs process the complete 128x128 parameter. This checks
real engine composition, not full-array dW coverage or training integration.
"""
from pathlib import Path
import json
import sys
import numpy as np
from ml_dtypes import bfloat16
ROOT = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path.insert(0, str(ROOT))
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage
from arena_port import ArenaPort, frame_view
from dw_engine import declare_dw_kernels, emit_dw
from adam_engine import declare_adam_kernels, emit_adam, emit_pack
from adam import default_aie_kernels, pack_rows, state_chunks
from program_resources import write_code_resources
from aie.dialects.aie import (AIEDevice, DMAChannelDir, EndOp, LockAction, WireBundle, buffer,
                              core, device, dma_bd, flow, lock, next_bd, tile, use_lock)
from aie.dialects.aiex import (bds, dma_await_task, dma_configure_task, dma_free_task, dma_start_task,
                               npu_write32, runtime_sequence, v8bfp16ebs8)
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module
CHUNKS = state_chunks(128, 128)
STATE_BYTES = CHUNKS * 10240
F_BASE = 12288
F_BYTES = 21 * 9216
D_BASE = (F_BASE + F_BYTES + 4095) // 4096 * 4096
WORK_BYTES = (D_BASE + F_BYTES + 4095) // 4096 * 4096
SPECS = (StageStorage('dw', (FrameStorage('x', (66, 64), T.BF16, 2),
                            FrameStorage('dy', (64, 32), T.BF16, 2),
                            FrameStorage('out', (6144,), T.F32),
                            FrameStorage('scratch', (256,), T.BFP8)), 3072),
         StageStorage('adam', (FrameStorage('in', (5120,), T.BF16, 2),
                              FrameStorage('out', (3072,), T.BF16, 2),
                              FrameStorage('params', (8,), T.F32)), 8192))
plan = plan_stage_storage(SPECS, persistent_bytes=64)
if not isinstance(plan, StoragePlan):
    raise ValueError(plan)
pack_plan = pack_rows(128, 128, 21, 21)
units = {}
for kind, base in (('fwd', F_BASE), ('dx', D_BASE)):
    units[kind] = [((b + g['offs'][h][j]) * 10240 + 4096, base + addr + h * 4608 + j * 9216)
                   for g in pack_plan[kind] for h in range(2) for j in range(g['nt'])
                   for b, addr in g['rows'] if b is not None]


def task(tile_op, direction, channel, frames, repeat=0, token=False):
    result = dma_configure_task(tile_op, direction, channel, issue_token=token, repeat_count=repeat)
    with bds(result) as blocks:
        for i, (data, offset, count, locks, dims) in enumerate(frames):
            with blocks[i]:
                if locks:
                    use_lock(locks[0], LockAction.AcquireGreaterEqual, value=1)
                dma_bd(data, offset=offset, len=count, dimensions=dims)
                if locks:
                    use_lock(locks[1], LockAction.Release, value=1)
                if i + 1 < len(frames):
                    next_bd(blocks[i + 1])
                else:
                    EndOp()
    return result


def f(data, count, offset=0, locks=None, dims=None):
    return (data, offset, count, locks, dims)


def rings(ct, direction, arena, placement, count, locks):
    # Finite chains stop before a profile change. A tail follows full slot cycles.
    full, tail = divmod(count, placement.frame.depth)
    result = []
    if full:
        result.append(task(ct, direction, 0, [f(arena, placement.frame.frame_bytes, placement.slot_offset(i), locks) for i in range(placement.frame.depth)], repeat=full - 1))
    if tail:
        result.append(task(ct, direction, 0, [f(arena, placement.frame.frame_bytes, placement.slot_offset(i), locks) for i in range(tail)]))
    return result

out = Path(sys.argv[1])
# A fresh directory prevents ExternalFunction from reusing stale objects.
out.mkdir(parents=True)
prj = out / 'project'
prj.mkdir()
byte = lambda n: np.ndarray[(n,), np.dtype[np.int8]]
kernels = []
with mlir_mod_ctx() as ctx:

    @device(AIEDevice.npu2)
    def dev():
        sh, ct = (tile(0, 0), tile(0, 2))
        arena = buffer(ct, byte(plan.arena_bytes), name='arena', address=plan.arena_offset)
        cursors = buffer(ct, np.ndarray[(3,), np.dtype[np.int32]], name='cursors', address=plan.stack_bytes, initial_value=np.zeros(3, np.int32))
        ie, iff, de, df, oe, of = (lock(ct, lock_id=i, init=2 if i in (0, 2) else 1 if i == 4 else 0) for i in range(6))
        ready = lock(ct, lock_id=6, init=0)
        dw = declare_dw_kernels(ROOT / 'conv3x3w_dw_kernel.cc', {
            'x': np.ndarray[(66, 64), np.dtype[bfloat16]],
            'dy': np.ndarray[(64, 32), np.dtype[bfloat16]],
            'acc': np.ndarray[(6144,), np.dtype[np.float32]],
            'scratch': np.ndarray[(256,), np.dtype[v8bfp16ebs8]]}, default_aie_kernels(), 66)
        ad = declare_adam_kernels(ROOT / 'adam_kernel.cc', {
            'state': np.ndarray[(5120,), np.dtype[bfloat16]],
            'output': np.ndarray[(3072,), np.dtype[bfloat16]],
            'params': np.ndarray[(8,), np.dtype[np.float32]], 'i32': np.int32}, default_aie_kernels())
        kernels.extend([*dw.values(), *ad.values()])
        for kernel in kernels:
            kernel.resolve()
        dp, ap = (plan.stage('dw'), plan.stage('adam'))
        xp = ArenaPort(arena, dp.frame('x'), iff, ie, cursors, 0)
        yp = ArenaPort(arena, dp.frame('dy'), df, de, cursors, 1)
        cp = ArenaPort(arena, dp.frame('out'), oe, of, cursors, 2)
        sp = ArenaPort(arena, ap.frame('in'), iff, ie, cursors, 0)
        op = ArenaPort(arena, ap.frame('out'), oe, of, cursors, 2)
        flow(sh, WireBundle.DMA, 0, ct, WireBundle.DMA, 0)
        flow(sh, WireBundle.DMA, 1, ct, WireBundle.DMA, 1)
        flow(ct, WireBundle.DMA, 0, sh, WireBundle.DMA, 0)

        @core(ct, stack_size=plan.stack_bytes)
        def body():
            scratch = frame_view(arena, dp.frame('scratch'))
            params = frame_view(arena, ap.frame('params'))
            for _ in range_(4294967295):
                use_lock(ready, LockAction.AcquireGreaterEqual, value=1)
                xp.reset()
                yp.reset()
                cp.reset()
                emit_dw(xp, yp, cp, dw['zero_dw_f32'], dw['dw_window'], scratch, 1)
                sp.reset()
                op.reset()
                emit_adam(sp, op, ad['adam_chunk'], ad['adam_params'], params, CHUNKS)
                sp.reset()
                op.reset()
                emit_pack(sp, op, ad['pack_half'], len(units['fwd']), len(units['dx']))

        @runtime_sequence(byte(8448), byte(4096), byte(STATE_BYTES), byte(WORK_BYTES))
        def sequence(x, y, state, work):
            # A new dispatch must not zero the previous pack's live output.
            npu_write32(address=0x21F040, value=1)
            npu_write32(address=0x21F060, value=1)
            ci = task(ct, DMAChannelDir.S2MM, 0, [f(arena, 8448, dp.frame('x').offset, (ie, iff))])
            di = task(ct, DMAChannelDir.S2MM, 1, [f(arena, 4096, dp.frame('dy').offset, (de, df))])
            co = task(ct, DMAChannelDir.MM2S, 0, [f(arena, 24576, dp.frame('out').offset, (of, oe))])
            si = task(sh, DMAChannelDir.MM2S, 0, [f(x, 8448)])
            sy = task(sh, DMAChannelDir.MM2S, 1, [f(y, 4096)])
            so = task(sh, DMAChannelDir.S2MM, 0, [f(state, 4096, chunk * 10240) for chunk in (0, 1, 8, 9, 16, 17)], token=True)
            dma_start_task(co, so, ci, di, si, sy)
            dma_await_task(so)
            dma_free_task(co, so, ci, di, si, sy)
            # The old output is fully drained before its free count changes.
            npu_write32(address=0x21F040, value=2)
            ci = rings(ct, DMAChannelDir.S2MM, arena, ap.frame('in'), CHUNKS + 1, (ie, iff))
            co = rings(ct, DMAChannelDir.MM2S, arena, ap.frame('out'), CHUNKS, (of, oe))
            si = task(sh, DMAChannelDir.MM2S, 0, [f(work, 10240), f(state, STATE_BYTES)])
            so = task(sh, DMAChannelDir.S2MM, 0, [f(state, CHUNKS * 6144, 4096, dims=[(CHUNKS, 10240), (3, 2048), (2048, 1)])], token=True)
            dma_start_task(*co, so, *ci, si)
            dma_await_task(so)
            dma_free_task(*co, so, *ci, si)
            for kind in ('fwd', 'dx'):
                count = len(units[kind])
                ci = rings(ct, DMAChannelDir.S2MM, arena, ap.frame('in'), count, (ie, iff))
                co = rings(ct, DMAChannelDir.MM2S, arena, ap.frame('out'), count, (of, oe))
                dma_start_task(*co, *ci)
                for src, dst in units[kind]:
                    si = task(sh, DMAChannelDir.MM2S, 0, [f(state, 10240, src, dims=[(5, 10240), (2048, 1)])])
                    so = task(sh, DMAChannelDir.S2MM, 0, [f(work, 4608, dst), f(work, 1536, 10240)], token=True)
                    dma_start_task(so, si)
                    dma_await_task(so)
                    dma_free_task(so, si)
                dma_free_task(*co, *ci)
    ctx.module.operation.verify()
    (out / 'generated.mlir').write_text(str(ctx.module))
    for kernel in kernels:
        compile_external_kernel(kernel, str(prj), 'aie2p')
    compile_mlir_module(ctx.module, insts_path=str(out / 'program.bin'),
                        xclbin_path=str(out / 'program.xclbin'), work_dir=str(prj),
                        options=['--alloc-scheme=basic-sequential'])
write_code_resources(prj, out / 'program.resources.json', 'mixed-dw-adam-pack')
(out / 'layout.json').write_text(json.dumps({
    'chunks': CHUNKS, 'state_bytes': STATE_BYTES, 'work_bytes': WORK_BYTES,
    'forward_base': F_BASE, 'backward_base': D_BASE, 'weight_bytes': F_BYTES,
    'arena_bytes': plan.arena_bytes, 'required_bytes': plan.required_bytes,
    'forward_rounds': len(units['fwd']), 'backward_rounds': len(units['dx'])}, indent=2))
print('MIXED DW ADAM PACK BUILT', flush=True)
