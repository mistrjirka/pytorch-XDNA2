"""weight_update: dW, Adam and weight-pack stages in one program on XDNA2.

One core image holds the weight-gradient engine (columns 0-5), the Adam
engine and the forward/dX weight packs (all 32 cores) on the shared
broadcast/split data path. A step's dW passes and its optimizer submission
then run on one program, with no switch between them. Each stream enables
only its own stages through runtime parameters, so the core code is the same
for every shape. dW streams keep conv3x3w_dw's arguments (X, D, C) and
layouts, Adam streams keep adam's (S, P, O, F, D) and state order.

Core memory: the stages alias one arena; the stack is Adam's (its inline
float math spills). Conv-family engines cannot join this image: their 60 KB
window arena plus this stack exceeds 64 KB (a data-memory split, case A).

Build: python weight_update.py --out DIR dw --groups G --wp W --chunks C --cochunks D --ci-pass P --co-pass Q
       python weight_update.py --out DIR adam --chunks N --cin I --cout O --f-obs F --d-obs D
"""
import argparse
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import adam as adam_layout
import conv3x3w_dw as dw_layout
from adam_engine import declare_adam_kernels, emit_adam, emit_pack
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import create_broadcast_split_array
from dma_program import ProgramDma
from dw_engine import declare_dw_kernels, emit_dw
from program_build import build_stream
from split_transfers import (core_outputs, core_transfers, frame, input_rings, memory_outputs, memory_transfers,
                             output_depth, start_dispatch)
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage

DW_KERNEL = Path(__file__).resolve().parent / "conv3x3w_dw_kernel.cc"
ADAM_KERNEL = Path(__file__).resolve().parent / "adam_kernel.cc"
IMAGE = "weight_update.xclbin"

STEP, WIN, K_STEP, CO_ROW = dw_layout.STEP, dw_layout.WIN, dw_layout.K_STEP, dw_layout.CO_ROW
ACC, SPG = dw_layout.ACC, dw_layout.STEPS_PER_GROUP
GROUP_OUT_ROWS, GROUP_ROWS = dw_layout.GROUP_OUT_ROWS, dw_layout.GROUP_ROWS
DW_COLS, STATE_CHUNK = dw_layout.COLS, dw_layout.STATE_CHUNK_F32
CHUNK, IN_OBJ, OUT_OBJ, PRM = adam_layout.CHUNK, adam_layout.IN_OBJ, adam_layout.OUT_OBJ, adam_layout.PRM
OBJ, HALF, CORES, MAX_ITER = adam_layout.OBJ, adam_layout.HALF, adam_layout.CORES, adam_layout.MAX_ITER
# dw enable, dw steps, adam enable, adam rounds, forward pack steps, dX pack steps
PARAMETERS = 6

CORE_PLAN = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (WIN, K_STEP), T.BF16, 2),
                        FrameStorage("second", (STEP, CO_ROW), T.BF16, 2),
                        FrameStorage("out", (ACC,), T.F32),
                        FrameStorage("scratch", (4 * STEP,), T.BFP8),
                        FrameStorage("bias_sum", (CO_ROW,), T.F32)), 0xC00),
    StageStorage("state", (FrameStorage("in", (IN_OBJ,), T.BF16, 2),
                           FrameStorage("out", (OUT_OBJ,), T.BF16, 2),
                           FrameStorage("params", (PRM,), T.F32)), 0x2000)), persistent_bytes=64)
# The column's dY slot holds both 64-channel chunks of the pass, [chunk][pixel][64];
# each core row's 32 channels leave it as a strided slice.
MEMORY_PLAN = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (WIN, K_STEP), T.BF16, 2),
                        FrameStorage("second", (2, STEP, K_STEP), T.BF16, 2),
                        FrameStorage("out", (4, ACC), T.F32)), 0),
    StageStorage("state", (FrameStorage("in", (4, IN_OBJ), T.BF16, 2),
                           FrameStorage("out", (4, OUT_OBJ), T.BF16, 2)), 0)),
    persistent_bytes=0, capacity_bytes=524288)
if not isinstance(CORE_PLAN, StoragePlan) or not isinstance(MEMORY_PLAN, StoragePlan):
    raise ValueError("weight-update stages do not fit", CORE_PLAN, MEMORY_PLAN)
# Rows arrive row-major; the kernels read 8-channel blocks (byte units).
X_CORE_DIMS = ((WIN, 16), (K_STEP // 8, WIN * 16), (16, 1))
D_CORE_DIMS = ((STEP, 16), (CO_ROW // 8, STEP * 16), (16, 1))


def dy_slice(row):
    """Core row q's 32 output channels: chunk q // 2, channels 32 (q % 2)."""
    return (row // 2) * STEP * K_STEP * 2 + (row % 2) * CO_ROW * 2, ((STEP, K_STEP * 2), (CO_ROW * 2, 1)), STEP * CO_ROW * 2


def dy_interleaved_slice(row):
    """Physical co128 row; select the quarter without copying the dY BO."""
    return row * CO_ROW * 2, ((STEP, 2*K_STEP*2), (CO_ROW*2, 1)), STEP*CO_ROW*2


def array_type(n, dtype):
    return np.ndarray[(n,), np.dtype[dtype]]


def emit_image():
    """Allocate the data path and every core's stage loop. Call inside a device."""
    from aie.dialects.aie import LockAction, core, use_lock
    from aie.dialects.aiex import v8bfp16ebs8
    from aie.iron.controlflow import range_

    array = create_broadcast_split_array(CORE_PLAN, MEMORY_PLAN, input_depth=2, second_depth=2,
                                         output_depth=1, parameter_count=PARAMETERS)
    include = dw_layout.default_aie_kernels()
    dw = declare_dw_kernels(DW_KERNEL, {
        "x": np.ndarray[(WIN, K_STEP), np.dtype[bfloat16]], "dy": np.ndarray[(STEP, CO_ROW), np.dtype[bfloat16]],
        "acc": np.ndarray[(ACC,), np.dtype[np.float32]], "scratch": np.ndarray[(4 * STEP,), np.dtype[v8bfp16ebs8]]},
        include, WIN)
    ad = declare_adam_kernels(ADAM_KERNEL, {
        "state": np.ndarray[(IN_OBJ,), np.dtype[bfloat16]], "output": np.ndarray[(OUT_OBJ,), np.dtype[bfloat16]],
        "params": np.ndarray[(PRM,), np.dtype[np.float32]], "i32": np.int32}, include)
    kernels = [*dw.values(), *ad.values()]
    for kernel in kernels:
        kernel.resolve()
    cd, cs = CORE_PLAN.stage("dw"), CORE_PLAN.stage("state")
    for column in range(8):
        for binding in array.cores[column]:
            # The decorator runs the body at once, so the loop variable is current.
            @core(binding.tile, stack_size=CORE_PLAN.stack_bytes)
            def body():
                ie, iff, de, df, oe, of, ready = binding.locks
                xp = ArenaPort(binding.arena, cd.frame("in"), iff, ie, binding.cursors, 0)
                yp = ArenaPort(binding.arena, cd.frame("second"), df, de, binding.cursors, 1)
                cp = ArenaPort(binding.arena, cd.frame("out"), oe, of, binding.cursors, 2)
                sp = ArenaPort(binding.arena, cs.frame("in"), iff, ie, binding.cursors, 0)
                op = ArenaPort(binding.arena, cs.frame("out"), oe, of, binding.cursors, 2)
                scratch = frame_view(binding.arena, cd.frame("scratch"))
                params = frame_view(binding.arena, cs.frame("params"))
                for _ in range_(0xFFFFFFFF):
                    # Gate the dispatch before any output acquire (dW zeroes its
                    # output before reading input), then capture every count.
                    use_lock(ready, LockAction.AcquireGreaterEqual, value=1)
                    p = tuple(binding.parameters[i] for i in range(PARAMETERS))
                    for _ in range_(p[0]):
                        xp.reset(); yp.reset(); cp.reset()
                        emit_dw(xp, yp, cp, dw["zero_dw_f32"], dw["dw_window"], scratch, p[1])
                    for _ in range_(p[2]):
                        sp.reset(); op.reset()
                        emit_adam(sp, op, ad["adam_chunk"], ad["adam_params"], params, p[3])
                    sp.reset(); op.reset()
                    emit_pack(sp, op, ad["pack_half"], p[4], p[5])
    return array, kernels


def map_layout(layout, depth=None):
    """Alias the legacy arena while using compact 16-row map slots."""
    from dataclasses import replace
    from dw_flat_output import MAP_STEP

    return replace(layout, frames=tuple(replace(p, frame=replace(
        p.frame, depth=p.frame.depth if depth is None else depth,
        shape=(MAP_STEP, K_STEP) if p.frame.name == 'in' else
        (2, MAP_STEP, K_STEP) if len(p.frame.shape) == 3 else (MAP_STEP, CO_ROW)))
        if p.frame.name in ('in', 'second') else p for p in layout.frames))


def dw_map_sequence(array, dma, x, d, out, schedule, *, core_layout, memory_layout, complete_wave, bias=None):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dw_flat_output import MAP_GROUP, MAP_STEP

    step_count = schedule.steps_per_group
    depth=1 if step_count<MAP_GROUP//MAP_STEP else 2
    cd, md = map_layout(core_layout,depth), map_layout(memory_layout,depth)
    xdims = ((MAP_STEP, 16), (K_STEP // 8, MAP_STEP * 16), (16, 1))
    ddims = ((MAP_STEP, 16), (CO_ROW // 8, MAP_STEP * 16), (16, 1))

    def d_slice(row):
        return ((row // 2) * MAP_STEP * K_STEP * 2 + (row % 2) * CO_ROW * 2,
                ((MAP_STEP, K_STEP * 2), (CO_ROW * 2, 1)), MAP_STEP * CO_ROW * 2)

    # G narrows once in the core and leaves just the prefix of each output
    # slot. Keep the legacy frame offsets and per-row placement unchanged.
    tile_bytes = K_STEP * CO_ROW * 2
    if schedule.iterated:
        from dw_flat_output import MAP_ITER

        limit=min(MAP_ITER,4*256*depth//step_count)
        phases={}
        ci_chunks=schedule.output.ci_chunks
        first=min(DW_COLS,ci_chunks) if bias is not None else 0
        remaining=ci_chunks-first
        # A complete four-port stripe avoids opening idle/tail ports when
        # it fits one standing input-ring epoch. Keep six ports for larger
        # slabs so narrowing does not add drain epochs.
        pitch=4 if 0 < remaining <= 4*limit and remaining%4==0 else DW_COLS

        def add(co, start, end, ports, with_bias):
            widths=tuple(max(0,(end-start+ports-1-c)//ports) if c<ports else 0
                         for c in range(DW_COLS))
            phases.setdefault((with_bias,tuple(bool(n) for n in widths)),[]).append((co,start,ports,widths))

        # One sweep per 128 Co lanes (four hardware rows × CO_ROW),
        # then ceil(Ci chunks / (ports × limit)) ring-limited stripes.
        for co in range(schedule.output.co_blocks):
            if first:
                add(co,0,first,DW_COLS,True)
            span=pitch*limit
            for begin in range(first,ci_chunks,span):
                add(co,begin,min(begin+span,ci_chunks),pitch,False)
        for (with_bias,active),waves in phases.items():
            totals=[sum(widths[c] for _,_,_,widths in waves) for c in range(DW_COLS)]
            output_depth(array,1)
            for c in range(DW_COLS):
                for lid in (0,10):
                    npu_write32(address=lock_value_address(c,1,lid),value=depth*INPUT_PARTS)
                for r in range(4):
                    npu_write32(address=lock_value_address(c,r+2,0),value=depth)
                    npu_write32(address=lock_value_address(c,r+2,2),value=depth)
            start_dispatch(array,lambda c,r: (0,0,totals[c],step_count,int(with_bias and c==0),0)
                           if c<DW_COLS else (0,)*6)
            inp=[[] for _ in active]; out_rings=[[] for _ in active]; mo=md.frame('out'); co_frame=cd.frame('out')
            from dma_program import DmaLocks
            for c,enabled in enumerate(active):
                if not enabled:continue
                cores,mem=array.cores[c],array.memory[c]
                ml=mem.locks
                inp[c]=input_rings(dma,cores,mem,md,split=False,input_dims=xdims,
                                   second_dims=ddims,second_slices=d_slice,core_layout=cd)
                nbytes=tile_bytes+(64 if with_bias and c==0 else 0)
                sends=[]
                for row,core in enumerate(cores):
                    oe,of=core.locks[4:6]; free,full=ml[2+2*row:4+2*row]
                    # Match memory_outputs' ordinary per-row slot offsets.
                    off=mo.offset+row*(mo.frame.frame_bytes//4)
                    out_rings[c].append(dma.configure_ring(core.tile,D.MM2S,0,[frame(core.arena,nbytes,co_frame.offset,DmaLocks(of,oe))]))
                    out_rings[c].append(dma.configure_ring(mem.tile,D.S2MM,row,[frame(mem.arena,nbytes,off,DmaLocks(free,full))]))
                    sends.append(frame(mem.arena,nbytes,off,DmaLocks(full,free)))
                out_rings[c].append(dma.configure_ring(mem.tile,D.MM2S,1,sends))
            from dma_program import ResidentDmaWave
            # Different repeat counts need different iteration fields. Group
            # independent coefficient destinations by exact shim template.
            templates={}
            for wave in waves:
                co,ci,pitch,widths=wave
                from dense_state_order import panel
                _,width=panel(co*128,schedule.output.co_blocks*128,schedule.output.panel) if schedule.output.panel else (0,128)
                templates.setdefault((pitch,widths,width),[]).append(wave)
            resident=ResidentDmaWave(dma)
            counts=[0]*DW_COLS
            for co,ci,pitch,widths in (wave for run in templates.values() for wave in run):  # 4×256 ring passes per port
                tasks,drains=[],[]
                for c,n in enumerate(widths):
                    if not n:continue
                    for ring in inp[c]:dma.queue_ring(ring,n*step_count//depth)
                    for ring in out_rings[c]:dma.queue_ring(ring,n)
                    shim=array.shims[c]
                    for ch,(buf,(at,nvals,dims)) in enumerate(zip((x,d),schedule.input_run(co,ci+c,n,pitch))):
                        tasks.append((shim,D.MM2S,ch,(frame(buf,nvals,at,dims=dims),),n-1,False))
                    at,dims=schedule.output.drain_run(co,ci+c,n,pitch)
                    if with_bias and c==0:
                        stride=schedule.output.chunk_stride
                        sinks=[f for row in range(4) for f in (
                            frame(out,2048,at+row*2*stride,dims=((2,stride),(1024,1))),frame(bias,32,co*128+row*32))]
                    else:
                        sinks=[frame(out,8192,at,dims=dims)]
                    drains.append((shim,D.S2MM,0,tuple(sinks),n-1,True))
                    counts[c]+=n
                resident.launch((*drains,*tasks),range(len(drains)))
                for c in range(DW_COLS):
                    for ring in inp[c]:dma.ring_progress(ring,counts[c]*step_count//depth)
                    for ring in out_rings[c]:dma.ring_progress(ring,counts[c])
            resident.finish()
            complete_wave(tuple(r for bank in (inp,out_rings) for channel in bank for r in channel))
            # Restore the regular input credits for other dW handlers that
            # share this arena and still use the two-slot rings.
            if depth==1:
                for c in range(DW_COLS):
                    for lid in (0,10):
                        npu_write32(address=lock_value_address(c,1,lid),value=2*INPUT_PARTS)
                    for r in range(4):
                        npu_write32(address=lock_value_address(c,r+2,0),value=2)
                        npu_write32(address=lock_value_address(c,r+2,2),value=2)
        return
    # No spare axis when group occupies iteration: one coefficient slab
    # per physical port (the counted axes encode dY half, step and payload).
    # Sweep ceil(Ci chunks / DW_COLS) stripes per 128-lane Co block.
    for co, ci, count in schedule.waves(bias=bias is not None):
        sum_bias = bias is not None and ci == 0
        valid = [schedule.column_passes(ci, count, c) for c in range(DW_COLS)]
        output_depth(array, 1)
        for column in range(DW_COLS):
            npu_write32(address=lock_value_address(column, 1, 10), value=2 * INPUT_PARTS)
        start_dispatch(array, lambda c, r: (0, 0, valid[c], schedule.groups * step_count, int(sum_bias and c == 0), 0)
                       if c < DW_COLS else (0, 0, 0, 0, 0, 0))
        rings, upstream, drains = [], [], []
        for column, n in enumerate(valid):
            if not n:
                continue
            cores, memory, shim = array.cores[column], array.memory[column], array.shims[column]
            column_rings = input_rings(dma, cores, memory, md, split=False, input_dims=xdims,
                                       second_dims=ddims, second_slices=d_slice, core_layout=cd)
            rings.extend((ring, n) for ring in column_rings)
            extra = 64 if sum_bias and column == 0 else 0
            upstream += core_outputs(dma, cores, cd, n, output_bytes=tile_bytes + extra)
            upstream += memory_outputs(dma, memory, md, n, output_bytes=tile_bytes + extra)
            at, dims = schedule.output.drain(co, ci, column, n)
            if extra:
                # Column 0, first ci only: interleave one G row (two
                # coefficient chunks) and one 32-channel bias quarter.
                stride = schedule.output.chunk_stride
                sinks = [f for row in range(4) for f in (
                    frame(out, 2048, at + row * 2 * stride, dims=((2, stride), (1024, 1))),
                    frame(bias, 32, co * 128 + row * 32))]
            else:
                sinks = [frame(out, 8 * 1024, at, dims=dims)]
            drains.append(dma.configure(shim, D.S2MM, 0, sinks, repeat_count=n - 1, issue_token=True))
        dma.start(*upstream, *drains)
        from dma_program import ResidentDmaWave
        resident=ResidentDmaWave(dma)
        assert all(n<=1 for n in valid)
        for group,count,strides in schedule.group_waves():  # shim iteration and input-ring queue bounds
            for ring,_ in rings:
                dma.queue_ring(ring,count*step_count//2)
            tasks=[]
            for column,n in enumerate(valid):  # fixed hardware ports
                if not n:
                    continue
                inputs=schedule.group_inputs(co,ci,column,group,count,strides)
                for channel,(buffer,(at,length,dims)) in enumerate(zip((x,d),inputs,strict=True)):
                    tasks.append((array.shims[column],D.MM2S,channel,
                                  (frame(buffer,length,at,dims=dims),),count-1,True))
            resident.launch(tasks,range(len(tasks)))
            for ring,_ in rings:
                dma.ring_progress(ring,max((group+count)*step_count-5,0)//2)
        resident.finish()
        dma.retire_drained(upstream + [ring for ring, _ in rings] + drains, drains)
        # One completion token per core per dispatch. Consume it before the
        # next wave updates the RTPs; a shim drain alone is not that fence.
        complete_wave(())


def chunk_offset(chunk, rs, bs):
    """Element offset of a 64-channel chunk in direct rows: chunks fill a row of
    rs channels; with bs > 0 the rows are 128-channel blocks bs elements apart
    (a stage output wider than one block)."""
    at = chunk * K_STEP
    return (at // rs) * bs + at % rs if bs else at


def dw_sequence(array, dma, x, d, cc, *, groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs, d_rs, s2, g_state,
                x_elems, d_elems, c_elems, x_bs=0, d_bs=0, core_layout=None, memory_layout=None,
                bias=None):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address

    steps = groups * SPG
    nch = chunks // 4 if s2 else chunks
    cd = core_layout if core_layout is not None else CORE_PLAN.stage("dw")
    md = memory_layout if memory_layout is not None else MEMORY_PLAN.stage("dw")
    output_depth(array, 1)
    # DMA-only copies leave this shared input's free count in whole slots
    # (2). dW acquires four row parts per frame, so restore its own drained
    # depth before dispatch. Otherwise an unfold -> dW transition deadlocks.
    for column in range(DW_COLS):
        npu_write32(address=lock_value_address(column, 1, 10),
                    value=md.frame("second").frame.depth * INPUT_PARTS)
    start_dispatch(array, lambda column, row: (int(column < DW_COLS), steps, 0, 0,
                                                  int(bias is not None and column == 0), 0))
    # A dW pass can read thousands of steps: its input side runs as standing rings
    # (two slots: a ring pass is two steps), one queue entry per group.
    rings, upstream = [], []
    # One useful co64 plane can be streamed directly; the two inactive
    # core rows read the same plane from the memtile, not another shim BD.
    single = cochunks == 1
    # An existing 128-lane publisher already stores both co64 chunks of
    # this pass beside one another. Read that row as-is; distribute the
    # quarters in the memtile instead of interleaving chunks in the shim.
    co128 = (cochunks > 1 and d_rs >= 2*K_STEP and
             (2*co_pass+2 <= cochunks or d_rs == 2*K_STEP) and
             (not d_bs or d_rs % (2*K_STEP) == 0) and
             (d_bs or (2*co_pass+2)*K_STEP <= d_rs))
    affine_dy = single or co128
    x_group_stride = GROUP_OUT_ROWS*x_rs if x_rs else chunks*GROUP_ROWS*K_STEP
    dy_group_stride = GROUP_OUT_ROWS*d_rs if d_rs else cochunks*GROUP_ROWS*K_STEP
    group_stride_ok = (affine_dy and x_group_stride//2 < (1<<20) and
                       dy_group_stride//2 < (1<<20))
    passes = SPG // 2  # two input slots per one standing-ring pass
    groups_per_entry = 256 // passes  # queue repeat field: 0..255
    shim_group_limit = dw_layout.MAX_ITER  # six-bit BD iteration field

    def group_waves():
        g = 0
        while g < groups:
            # The terminal source token proves all but MARGIN input steps
            # are consumed. Those remaining steps can hold one ring entry
            # at the boundary. First wave has all four entries; following
            # waves have three. Another queued shim task does not add ring
            # credits, and splitting off a boundary feed costs another BD.
            entries = 3 if g else 4
            limit = min(shim_group_limit, entries * groups_per_entry) if group_stride_ok else 1
            ng = min(limit,groups-g)
            yield g,ng
            g += ng
    second = md
    if single:
        from dataclasses import replace
        second = replace(md, frames=tuple(replace(f, frame=replace(f.frame,shape=(STEP,K_STEP)))
                         if f.frame.name=='second' else f for f in md.frames))
    for column in range(DW_COLS):
        rings += _dw_rings(dma, array, column, cd, second, single=single, co128=co128)
        upstream += core_outputs(dma, array.cores[column], cd, 1) + memory_outputs(dma, array.memory[column], md, 1)
    dma.start(*upstream)

    def x_frame(column, g, ng):
        if s2:
            phase, dy = dw_layout.S2_COLS[column]
            chunk = phase * (chunks // 4) + ci_pass
        else:
            chunk, dy = 2 * ci_pass + column // 3, column % 3
            chunk = chunk if chunk < chunks else 0
        rs = x_rs or K_STEP
        base = ((g * GROUP_OUT_ROWS + dy * wp) * x_rs + chunk_offset(chunk, x_rs, x_bs) if x_rs else
                (g * chunks + chunk) * GROUP_ROWS * K_STEP + dy * wp * K_STEP)
        dims=((SPG, STEP * rs), (WIN, rs), (K_STEP, 1))
        if ng>1: dims=((ng,x_group_stride),*dims)
        return frame(x, SPG * WIN * K_STEP, base, dims=dims)

    def d_frame(g, ng):
        if affine_dy:
            lanes=2*K_STEP if co128 else K_STEP
            rs = d_rs or K_STEP
            base = g*dy_group_stride + (wp+1)*rs + chunk_offset(2*co_pass, d_rs, d_bs) if d_rs else (g*GROUP_ROWS+wp+1)*rs
            # Flatten steps within a group without a counted channel axis.
            # 512 little groups avoid a 2,048-count inner BD dimension.
            dims=((GROUP_OUT_ROWS//4,4*rs),(4,rs),(lanes,1))
            if ng>1: dims=((ng,dy_group_stride),*dims)
            return frame(d,GROUP_OUT_ROWS*lanes,base,dims=dims)
        first = 2 * co_pass
        rs = d_rs or K_STEP
        # A missing second chunk is read one row later instead: its rows are
        # discarded, and a zero stride would wrap in the hardware encoding.
        stride = K_STEP if first + 1 >= cochunks else (
            chunk_offset(first + 1, d_rs, d_bs) - chunk_offset(first, d_rs, d_bs) if d_rs else GROUP_ROWS * K_STEP)
        base = ((g * GROUP_OUT_ROWS + wp + 1) * d_rs + chunk_offset(first, d_rs, d_bs) if d_rs else
                ((g * cochunks + first) * GROUP_ROWS + wp + 1) * K_STEP)
        return frame(d, 2 * STEP * K_STEP, base, dims=((SPG, STEP * rs), (2, stride), (STEP, rs), (K_STEP, 1)))

    # Two groups in flight per shim input channel (queue depth 4). A finished
    # shim read of step j proves the core and memory-tile inputs finished
    # step j - MARGIN: data waits only in their two-slot rings and one frame
    # in transit. Ring entries of older groups then leave the queues.
    from dma_program import ResidentDmaWave
    margin = 5
    resident = ResidentDmaWave(dma)
    for g,ng in group_waves():
        if g:
            proven = max(g*SPG-margin, 0)//2
            for ring in rings:
                dma.ring_progress(ring, proven)
        for ring in rings:
            dma.queue_ring(ring, passes*ng)
        specs = []
        for column in range(DW_COLS):
            specs.append((array.shims[column], D.MM2S, 0, (x_frame(column,g,ng),), ng-1, True))
            specs.append((array.shims[column], D.MM2S, 1, (d_frame(g,ng),), ng-1 if affine_dy else SPG-1, True))
        resident.launch(specs, range(len(specs)))
    resident.finish()

    drains = []
    if g_state and s2:
        real = cochunks // 2 * nch * 72
        for wave in range(3):  # (row, dx) blocks 4 wave .. 4 wave + 3 of every column
            wave_drains = []
            for column in range(DW_COLS):
                phase, dy = dw_layout.S2_COLS[column]
                ky = 2 * dy - 1 + phase // 2
                for i in range(4 * wave, 4 * wave + 4):
                    r, dx = divmod(i, 3)
                    kx = 2 * dx - 1 + phase % 2
                    first = ((co_pass * nch + ci_pass) * 9 + 3 * ky + kx) * 8 + 2 * r if 0 <= kx < 3 else real
                    wave_drains.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                        cc, 2048, first * STATE_CHUNK, dims=((2, STATE_CHUNK), (2, 512), (512, 1)))], issue_token=True))
            dma.start(*wave_drains)
            if wave < 2:
                dma.retire_drained(wave_drains, wave_drains)
            drains = wave_drains
    else:
        for column in range(DW_COLS):
            if g_state:
                ch, dy = 2 * ci_pass + column // 3, column % 3
                first = ((co_pass * chunks + ch) * 9 + 3 * dy) * 8
                for r in range(4):
                    # A row's [dx][half][1024] to chunks 8 apart (dx) and 1 apart
                    # (half); 1024 as 2 x 512: a dimension holds < 1024 words.
                    drains.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                        cc, 2 * 2 * 512, (first + 2 * r) * STATE_CHUNK,
                        dims=((3, 8 * STATE_CHUNK), (2, STATE_CHUNK), (2, 512), (512, 1)))],
                        repeat_count=2, issue_token=True))
            else:
                drains.append(dma.configure(array.shims[column], D.S2MM, 0,
                                            [frame(cc, 4 * ACC, column * 4 * ACC)], issue_token=True))
        dma.start(*drains)
    dma.retire_drained(upstream + rings + drains, drains)


def dw_conv_bias_sequence(array, dma, bias, *, core_layout, memory_layout):
    """Drain the attached bias quarter from each row of column 0.

    Run *after* all primary G drains and optional tees: the worker reuses
    its released G slot for the bias prefix, but the memory tile retains G
    until this second (64-byte-per-row) transfer starts.
    """
    from aie.dialects.aie import DMAChannelDir as D

    nbytes = CO_ROW * 2
    upstream = core_outputs(dma, array.cores[0], core_layout, 1, output_bytes=nbytes)
    upstream += memory_outputs(dma, array.memory[0], memory_layout, 1, output_bytes=nbytes)
    # The shared bias/completion port is byte-addressed; keep the full
    # four-core BF16 payload at region 0, not the completion region.
    drain = dma.configure(array.shims[0], D.S2MM, 0, [frame(bias, 4 * nbytes)], issue_token=True)
    dma.start(*upstream, drain)
    dma.retire_drained(upstream + [drain], [drain])


def _dw_rings(dma, array, column, cd, md, *, single=False, co128=False):
    """A dW column's input rings: X and the row's dY slice into each core,
    the memory tile's X and dY fills and its broadcast-then-slices send."""
    return input_rings(dma, array.cores[column], array.memory[column], md, split=False, input_dims=X_CORE_DIMS,
                       second_dims=D_CORE_DIMS,
                       second_slices=dy_interleaved_slice if co128 else (lambda row:dy_slice(row%2)) if single else dy_slice,
                       core_layout=cd)


def adam_sequence(array, dma, s, p, o, f, d, *, chunks, cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2,
                  s_elems, p_elems, scratch, core_layout=None, memory_layout=None):
    from aie.dialects.aie import DMAChannelDir as D

    rounds = chunks // CORES
    plan = adam_layout.pack_rows(cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    groups = {kind: [plan[kind][c::8] for c in range(8)] for kind in ("fwd", "dx")}
    col_steps = {kind: [sum(2 * g["nt"] for g in groups[kind][c]) for c in range(8)] for kind in groups}
    output_depth(array, 2)
    start_dispatch(array, lambda column, row: (0, 0, 1, rounds, col_steps["fwd"][column], col_steps["dx"][column]))
    cs = core_layout if core_layout is not None else CORE_PLAN.stage("state")
    ms = memory_layout if memory_layout is not None else MEMORY_PLAN.stage("state")

    # Adam: each core's first object is the step's scalars, then its rounds.
    upstream, sources, drains = [], [], []
    for column in range(8):
        upstream += core_transfers(dma, array.cores[column], cs, rounds + 1, rounds)
        upstream += memory_transfers(dma, array.memory[column], ms, rounds + 1, rounds, split=True)
    dma.start(*upstream)
    for column in range(8):
        sources.append(dma.configure(array.shims[column], D.MM2S, 0, [frame(p, 4 * IN_OBJ)]))
    dma.start(*sources)
    # At most two round blocks in flight per shim channel (queue depth 4).
    blocks = []
    # ceil(rounds / MAX_ITER): 64 shim iterations per block.
    for r0 in range(0, rounds, MAX_ITER):
        nr = min(MAX_ITER, rounds - r0)
        if len(blocks) == 2:
            dma.retire_drained(*blocks.pop(0))
        tasks = []
        for column in range(8):
            base = (r0 * CORES + column * 4) * IN_OBJ
            tasks.append(dma.configure(array.shims[column], D.MM2S, 0, [frame(
                s, nr * 4 * IN_OBJ, base, dims=((nr, CORES * IN_OBJ), (4 * IN_OBJ // CHUNK, CHUNK), (CHUNK, 1)))]))
            tasks.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                o, 4 * OUT_OBJ, base + 2 * CHUNK,
                dims=((nr, CORES * IN_OBJ), (4, IN_OBJ), (OUT_OBJ // CHUNK, CHUNK), (CHUNK, 1)))],
                repeat_count=nr - 1, issue_token=True))
        dma.start(*tasks)
        blocks.append((tasks, tasks[1::2]))
    # A drained output proves its round's input was read and its chains ran.
    last_tasks, last_drains = blocks.pop()
    for block in blocks:
        dma.retire_drained(*block)
    dma.retire_drained(upstream + sources + last_tasks, last_drains)

    # Two pack directions. Each column retains up to two eight-BD
    # templates (full and padded), filling at most its 16 shim BDs.
    P0 = 2 * CHUNK
    for kind, target, port in (("fwd", f, 3), ("dx", d, 4)):
        columns = [c for c in range(8) if col_steps[kind][c]]
        if not columns:
            continue
        upstream = []
        for column in columns:
            upstream += core_transfers(dma, array.cores[column], cs, col_steps[kind][column], col_steps[kind][column],
                                       output_bytes=HALF)
            upstream += memory_transfers(dma, array.memory[column], ms, col_steps[kind][column],
                                         col_steps[kind][column], split=True, output_bytes=HALF)
        dma.start(*upstream)
        templates = {}
        model = getattr(dma, 'resident_cost', None)
        # One round per ceil(groups / 8 columns); each group is two halves
        # of one or nine kernel taps. Each push visits four worker rows.
        for gi in range(max(len(groups[kind][c]) for c in columns)):
            active = [c for c in columns if gi < len(groups[kind][c])]
            nt = groups[kind][active[0]][gi]["nt"]
            for half in range(2):  # two halves of a packed object
                for tap in range(nt):  # one tap or the nine 3x3 taps
                    drains = []
                    for column in active:  # at most eight independent shims
                        grp = groups[kind][column][gi]
                        rows = grp['rows']
                        padded = tuple(b is None for b, _ in rows)
                        key = column,padded
                        # Four source row descriptors and four sink descriptors.
                        reads = tuple(P0 if b is None else (b+grp['offs'][half][tap])*IN_OBJ+P0 for b,_ in rows)
                        writes = tuple(2*scratch if b is None else addr+half*HALF+tap*OBJ for b,addr in rows)
                        bindings = (tuple((0,2*at) for at in reads),
                                    tuple((1 if pad else port,at) for pad,at in zip(padded,writes,strict=True)))
                        if model is not None:
                            model['waves'] += 1
                        if key not in templates:
                            shim = array.shims[column]
                            source = dma.configure(shim,D.MM2S,0,[frame(s,5*CHUNK,at,dims=((5,IN_OBJ),(CHUNK,1))) for at in reads])
                            sink = dma.configure(shim,D.S2MM,0,[frame(p,HALF//2,scratch) if pad else frame(target,HALF,at)
                                                for pad,at in zip(padded,writes,strict=True)],issue_token=True)
                            tasks = source,sink
                            dma.start(*tasks)
                            if model is not None:
                                model['templates'] += 1
                        else:
                            tasks,old = templates[key]
                            patches = tuple(tuple(None if a==b else b for a,b in zip(prev,new,strict=True))
                                            for prev,new in zip(old,bindings,strict=True))
                            if model is not None:
                                model['refills'] += 1
                                model['patches'] += sum(x is not None for chain in patches for x in chain)
                                model['task_pushes'] += 2
                                model['refill_syncs'] += 1
                            if getattr(dma,'probe_fixed',False):
                                templates[key] = tasks,bindings
                                continue
                            dma.replay_shim_chain(tasks[0],patches[0])
                            dma.replay_shim_chain(tasks[1],patches[1])
                        templates[key] = tasks,bindings
                        drains.append(tasks[1])
                    # A terminal token proves both chains complete before any
                    # address patch; all active columns start before we wait.
                    for sink in drains:  # at most eight terminal channels
                        dma.sync_shim_token(sink)
        dma.free_synced(upstream + [task for pair,_ in templates.values() for task in pair])


class RawProgram:
    """A raw-dialect program with the interface `program_build` expects.

    The image and every stream regenerate the same core code; only the runtime
    sequence differs, so a stream-only lowering matches its image.
    """
    aiecc_flags = ["--alloc-scheme=basic-sequential"]

    def __init__(self, sequence, argument_types):
        self._sequence, self._argument_types = sequence, argument_types

    @property
    def compilable(self):
        return self

    def _generate(self, compile_into=None):
        from aie.dialects.aie import AIEDevice, device
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from aie.utils.compile.utils import compile_external_kernel

        kernels = []
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                array, used = emit_image()
                kernels.extend(used)
                dma = ProgramDma()

                @runtime_sequence(*self._argument_types)
                def sequence(*arguments):
                    self._sequence(array, dma, *arguments)
            ctx.module.operation.verify()
            if compile_into is not None:
                compile_into.mkdir(parents=True, exist_ok=True)
                for kernel in kernels:
                    compile_external_kernel(kernel, str(compile_into), "aie2p")
            return str(ctx.module)

    def generate_mlir(self):
        return self._generate()

    def compile(self, xclbin_path, inst_path):
        from aie.utils.compile.utils import compile_mlir_module

        work = Path(xclbin_path).with_suffix(".prj")
        module = self._generate(work)
        compile_mlir_module(module, insts_path=inst_path, xclbin_path=xclbin_path, work_dir=str(work),
                            options=self.aiecc_flags)


def direct_tail(wp):
    """Rows a direct dW operand keeps after its last 2048-row group: the last
    step's windows start 2 wp rows in and span STEP + 2 rows (dw_stream.h
    direct_tail)."""
    return max(GROUP_ROWS - GROUP_OUT_ROWS, 2 * wp + 2) + STEP


def dw_program(groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs=0, d_rs=0, s2=0, g_state=0, x_bs=0, d_bs=0):
    # A packed operand holds GROUP_ROWS rows per group (3 window rows of at
    # most 66). Direct rows have no such bound: the kernel reads windows at
    # dy * wp, so only the tail past the last group grows with wp.
    assert wp >= 3 and groups >= 1
    assert (x_rs and d_rs) or wp <= (GROUP_ROWS - GROUP_OUT_ROWS - 2) // 2, "packed dW operands: wp <= 66"
    assert not g_state or (chunks % (8 if s2 else 2) == 0 and cochunks % 2 == 0)
    tail = direct_tail(wp)  # rows a direct operand keeps after its last group
    assert (not x_bs or (x_rs and x_bs >= (groups * GROUP_OUT_ROWS + tail) * x_rs)) and \
        (not d_bs or (d_rs and d_bs >= (groups * GROUP_OUT_ROWS + tail) * d_rs))
    # Direct rows: the last chunk's block start plus one block's read extent.
    last_block = lambda n, rs, bs: (n - 1) * K_STEP // rs * bs if bs else 0
    x_elems = (last_block(chunks, x_rs, x_bs) + (groups * GROUP_OUT_ROWS + tail) * x_rs if x_rs else
               groups * chunks * GROUP_ROWS * K_STEP)
    d_elems = (last_block(cochunks, d_rs, d_bs) + (groups * GROUP_OUT_ROWS + tail) * d_rs if d_rs else
               groups * cochunks * GROUP_ROWS * K_STEP)
    nch = chunks // 4 if s2 else chunks
    c_elems = dw_layout.state_chunks(64 * nch, 64 * cochunks) * STATE_CHUNK if g_state else DW_COLS * 4 * ACC
    options = dict(groups=groups, wp=wp, chunks=chunks, cochunks=cochunks, ci_pass=ci_pass, co_pass=co_pass,
                   x_rs=x_rs, d_rs=d_rs, s2=s2, g_state=g_state, x_elems=x_elems, d_elems=d_elems, c_elems=c_elems,
                   x_bs=x_bs, d_bs=d_bs)
    key = "dw_" + dw_layout.stream_key(groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs, d_rs, s2, g_state,
                                       x_bs, d_bs)
    types = (array_type(x_elems, bfloat16), array_type(d_elems, bfloat16), array_type(c_elems, np.float32))
    return key, RawProgram(lambda array, dma, x, d, c: dw_sequence(array, dma, x, d, c, **options), types)


# A flat arena (cin = cout = 0): the Adam stage only, for parameters without
# a packed weight layout (biases, norms, other kernel shapes). F and D are
# never written; XRT still wants real buffers, so they get placeholder bytes
# (adam_layout.h kFlatPlaceholder).
FLAT_PLACEHOLDER = 64


def adam_program(chunks, cin, cout, f_obs, d_obs, d_slot=adam_layout.SLOT, f_s2=0, d_s2=0):
    assert chunks % CORES == 0 and cin % 128 == 0 and cout % 128 == 0 and (cin > 0) == (cout > 0)
    assert d_slot in (9, adam_layout.SLOT) and f_s2 in (0, 1, 3, 5, 7) and d_s2 >= 0
    f_need = adam_layout.s2_fwd_slots(cin // 64, f_s2)[1] if f_s2 else adam_layout.SLOT * cin // 64
    d_need = adam_layout.s2_dx_slots(cout // 64, d_s2 - 1)[1] if d_s2 else d_slot * cout // 64
    assert chunks >= adam_layout.state_chunks(cin, cout) and f_obs >= f_need and d_obs >= d_need
    plan = adam_layout.pack_rows(cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    steps = max((sum(2 * g["nt"] for g in plan[kind][c::8]) for kind in ("fwd", "dx") for c in range(8)), default=0)
    # P keeps the old staging size, which the backend allocates: the scalars,
    # then a padded row's discarded half objects.
    s_elems, p_elems = chunks * IN_OBJ, 4 * IN_OBJ + 8 * steps * 4 * OUT_OBJ
    assert not steps or p_elems >= 4 * IN_OBJ + HALF // 2
    options = dict(chunks=chunks, cin=cin, cout=cout, f_obs=f_obs, d_obs=d_obs, d_slot=d_slot, f_s2=f_s2, d_s2=d_s2,
                   s_elems=s_elems, p_elems=p_elems, scratch=4 * IN_OBJ)
    key = "adam_" + adam_layout.stream_key(chunks, cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    types = (array_type(s_elems, bfloat16), array_type(p_elems, bfloat16), array_type(s_elems, bfloat16),
             array_type(max(plan["F"], FLAT_PLACEHOLDER), np.uint8), array_type(max(plan["D"], FLAT_PLACEHOLDER), np.uint8))
    return key, RawProgram(lambda array, dma, s, p, o, f, d: adam_sequence(array, dma, s, p, o, f, d, **options),
                           types)


def build(out_dir, kind, keep_prj=False, **options):
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device

    set_current_device(from_name("npu2", n_cols=None))
    key, design = (dw_program if kind == "dw" else adam_program)(**options)
    return build_stream(design, Path(out_dir), key, IMAGE, keep_prj=keep_prj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-prj", action="store_true")
    kinds = ap.add_subparsers(dest="kind", required=True)
    dw = kinds.add_parser("dw")
    for name in ("groups", "wp", "chunks", "cochunks", "ci-pass", "co-pass"):
        dw.add_argument(f"--{name}", type=int, required=True)
    for name in ("x-rs", "d-rs", "s2", "g-state", "x-bs", "d-bs"):
        dw.add_argument(f"--{name}", type=int, default=0)
    ad = kinds.add_parser("adam")
    for name in ("chunks", "cin", "cout", "f-obs", "d-obs"):
        ad.add_argument(f"--{name}", type=int, required=True)
    ad.add_argument("--d-slot", type=int, default=adam_layout.SLOT)
    ad.add_argument("--f-s2", type=int, default=0)
    ad.add_argument("--d-s2", type=int, default=0)
    a = vars(ap.parse_args())
    out, kind, keep = a.pop("out"), a.pop("kind"), a.pop("keep_prj")
    print(build(out, kind, keep, **a))


if __name__ == "__main__":
    main()
