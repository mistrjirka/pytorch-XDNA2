"""Window engines on the broadcast/split profile.

Replay the compatibility builder's stream schedule using arena ports, standing
DMA rings and worker-tail completion barriers. Shapes are runtime data. Keep
this entry point separate until the complete cache and mixed-engine programs
are verified. It does not change production placement or program boundaries.
"""
from pathlib import Path
import fcntl
import inspect
import json
import shutil
import numpy as np
from ml_dtypes import bfloat16

import conv3x3w as cw
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import create_broadcast_split_array, lock_value_address
from dma_program import DmaLocks, ProgramDma
from program_resources import write_code_resources
import split_transfers as transfers
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage
from window_kernels import declare_window_kernels
from window_worker import WORKER_KERNELS, create_window_worker
from aie.dialects.aie import AIEDevice, DMAChannelDir as D, LockAction, WireBundle, buffer, core, device, flow, lock, use_lock
from aie.dialects.aiex import npu_write32, runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module


def build_shared_window(out, *, image="program.xclbin", key="program", keep_prj=True, **stream):
    bound = inspect.signature(cw.stream_schedule).bind(**stream)
    bound.apply_defaults()
    stream = bound.arguments
    schedule = cw.stream_schedule(**stream)
    # Keep completion markers off saved tensors and their sub-buffers. The
    # existing any-BO patcher binds region one of S to a private scratch BO.
    # This preserves the five-tensor XRT ABI without extending real tensors.
    COMPLETION_BASE = 1 << 27  # bf16 elements, one 256 MiB address region
    S_TYPE = np.ndarray[(COMPLETION_BASE + 64,), np.dtype[bfloat16]]
    completion_binding = {"argument": 4, "region_bytes": COMPLETION_BASE * 2, "bytes": 128}

    K, WIN, PARAMETERS = cw.K_STEP, cw.WIN_ROWS, cw.RTP_LEN
    WINDOW_ELEMENTS = cw.ROWS * WIN * K              # one memory-tile window frame (a column's 4 windows)
    OBJECT_RECORDS = K * cw.N // 8                   # one B object
    TILE_ELEMENTS = cw.ROWS * cw.M_CORE * cw.N       # one gathered output frame (a column's 4 tiles)
    OBJ = OBJECT_RECORDS * 9
    WINDOW = WIN * K * 2
    TILE = cw.M_CORE * cw.N * 2
    # The core reorders its tile into the compatibility stream order by
    # iteration: 16 runs of one 512-element block (rows of the block before its
    # 8-channel column blocks). Its free lock counts these parts.
    PARTS = TILE // 1024
    # Persistent per core: cursors (32 B), parameters, then the fragments' state
    # (AIE2P aligned buffers start on 32 bytes).
    STATE, GEO, SUMS = (4,), (4,), (4 + 256,)
    STATE_AT = 32 + 4 * PARAMETERS
    GEO_AT, SUMS_AT = STATE_AT + 32, STATE_AT + 64
    PERSISTENT = SUMS_AT + 4 * SUMS[0]

    core_plan = plan_stage_storage((
        StageStorage("window", (FrameStorage("in", (WIN, K), T.BF16, 1),
                                 FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                                 FrameStorage("out", (cw.M_CORE, cw.N), T.BF16, 1)), 0xA00),),
        persistent_bytes=PERSISTENT)
    memory_plan = plan_stage_storage((
        StageStorage("window", (FrameStorage("in", (cw.ROWS * WIN, K), T.BF16, 1),
                                 FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                                 FrameStorage("out", (TILE_ELEMENTS,), T.BF16, 1)), 0),),
        persistent_bytes=0, capacity_bytes=524288)
    if not isinstance(core_plan, StoragePlan) or not isinstance(memory_plan, StoragePlan):
        raise ValueError("window profile does not fit", core_plan, memory_plan)
    cc, mc = core_plan.stage("window"), memory_plan.stage("window")


    def transferred(op):
        """Elements (B: records) one shim op moves."""
        if op.chain is not None and op.chain.parts is not None:
            return sum(int(np.prod(tap.sizes)) for _, tap in op.chain.parts)
        taps = op.chain.taps if op.chain is not None else [op.tap]
        return sum(int(np.prod(tap.sizes)) for tap in taps)


    def group_frame_bounds(ops, units):
        """One queue start per group's complete demand, not per shim fill.

        A narrow iteration fills B twice. Starting each fill separately can
        use all four queue entries while one depth-two slot ring crosses the
        preceding group's odd object count. Pre-counting the group avoids
        that fragmentation without changing the shim schedule.
        """
        counts, result = {}, {}
        for op in ops:
            if op.kind == "group":
                result[op.group] = {}
            elif op.kind in ("fill", "drain"):
                n = transferred(op) // units[op.fifo[0]]
                counts[op.fifo] = counts.get(op.fifo, 0) + n
                result[op.group][op.fifo] = counts[op.fifo]
        return result

    def frames_per_column():
        """Objects per FIFO end over the stream: (A, C) per column and B."""
        windows, tiles, copies, objects = [0] * cw.COLS, [0] * cw.COLS, [0] * cw.COLS, 0
        for op in schedule.ops:
            if op.kind not in ("fill", "drain"):
                continue
            kind, column = op.fifo
            n = transferred(op)
            unit = {"A": WINDOW_ELEMENTS, "C": TILE_ELEMENTS, "B": OBJECT_RECORDS,
                    "M_IN": cw.MERGE_OBJ, "M_OUT": cw.MERGE_OBJ}[kind]
            if n % unit:
                raise ValueError(f"{kind} transfer of {n} is not whole frames of {unit}")
            if kind == "A":
                windows[column] += n // unit
            elif kind == "C":
                tiles[column] += n // unit
            elif kind == "B":
                objects += n // unit
            elif kind == "M_IN":
                copies[column] += n // unit
        for column in range(cw.COLS):
            sent = sum(transferred(op) for op in schedule.ops
                       if op.kind == "drain" and op.fifo == ("M_OUT", column))
            if sent != copies[column] * cw.MERGE_OBJ:
                raise ValueError("copy fills and drains must cover the same number of frames")
            if copies[column] and (windows[column] or tiles[column] or objects):
                raise ValueError("aliased copy frames require a drained window stage")
        return windows, tiles, objects, copies


    class WindowPort(ArenaPort):
        """A depth-one window has a fixed address, not a dynamic slot cursor."""

        def reset(self):
            pass

        def acquire(self, count):
            if count != 1 or self.placement.frame.depth != 1:
                raise ValueError("the window port needs one fixed slot")
            use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=1)
            return frame_view(self.arena, self.placement, 0)

        def release(self, count):
            if count != 1:
                raise ValueError("the window port releases one slot")
            use_lock(self.release_lock, LockAction.Release, value=1)

    class TilePort(ArenaPort):
        """An output tile whose DMA drains it in PARTS runs."""

        def acquire(self, count):
            use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=PARTS)
            return frame_view(self.arena, self.placement, 0)

        def release(self, count):
            use_lock(self.release_lock, LockAction.Release, value=PARTS)


    class DispatchGate:
        """The worker's dispatch barrier on the profile's ready lock.

        The host writes the stage parameters, then sets the ready lock to 1; the
        core takes it before reading them. Every DMA chain starts at slot 0, so
        the cursors reset with it. The worker may still read parameters after
        its last output tile (BDROP), as on the compatibility FIFOs.
        """

        def __init__(self, ready, ports):
            self.ready, self.ports = ready, ports

        def wait_for_value(self, value):
            use_lock(self.ready, LockAction.AcquireGreaterEqual, value=value)
            for port in self.ports:
                port.reset()

        def release_with_value(self, value):
            pass


    dma = ProgramDma()


    def frame(data, count, offset=0, locks=None, dims=None, packet=None):
        return transfers.frame(data, count, offset, locks, dims, packet)


    class ChannelRing:
        """Standing descriptors of one channel, driven by FIFO frame counts.

        Starts always cover whole slot rings. Only the final tail starts at slot
        zero separately. Completed output groups bound queue occupancy, without
        rewriting descriptors which another start can still use.
        """

        def __init__(self, end, tile, direction, channel, count, depth, slot_frames, factor=1):
            self.end, self.total, self.depth, self.factor = end, count, depth, factor
            whole, tail = divmod(count, depth)
            self.whole, self.tail, self.queued, self.tail_queued = whole, tail, 0, False
            self.ring = dma.configure_ring(tile, direction, channel,
                [f for slot in range(depth) for f in slot_frames(slot)]) if whole else None
            self.last = dma.configure_ring(tile, direction, channel,
                [f for slot in range(tail) for f in slot_frames(slot)]) if tail else None

        @property
        def tasks(self):
            return [t for t in (self.ring, self.last) if t is not None]

        def ensure(self, frames):
            if frames > self.total:
                raise ValueError("queued frames exceed the stream's FIFO contract")
            needed = min((frames + self.depth - 1) // self.depth, self.whole)
            if needed > self.queued:
                dma.queue_ring(self.ring, (needed - self.queued) * self.factor)
                self.queued = needed
            if frames > self.whole * self.depth and not self.tail_queued:
                dma.queue_ring(self.last, self.factor)
                self.tail_queued = True

        def progress(self, frames):
            if self.ring is not None:
                dma.ring_progress(self.ring, min(frames // self.depth, self.whole) * self.factor)
            if self.last is not None and frames == self.total:
                dma.ring_progress(self.last, self.factor)


    def slot_tasks(end, tile, direction, channel, count, depth, slot_frames, factor=1):
        return [ChannelRing(end, tile, direction, channel, count, depth, slot_frames, factor)] if count else []


    def column_stage(column, windows, tiles, objects, copies):
        """Memory-tile and core tasks of one column for the whole stream."""
        tasks = []
        memory, ml = array.memory[column], array.memory[column].locks
        mi, mo = mc.frame("in"), mc.frame("out")
        if copies:
            # A DMA-only stage may alias the drained window arena. Two 512-byte
            # slots use input 5 -> output 3, with no core or object-broadcast use.
            for direction, channel, locks in ((D.S2MM, 5, DmaLocks(ml[10], ml[11])),
                                               (D.MM2S, 3, DmaLocks(ml[11], ml[10]))):
                tasks += slot_tasks(("M_IN" if direction == D.S2MM else "M_OUT", column),
                                    memory.tile, direction, channel, copies, 2, lambda slot, locks=locks: [
                    frame(memory.arena, cw.MERGE_OBJ * 2, mi.offset + slot * cw.MERGE_OBJ * 2, locks)])
            return tasks
        part, row_bytes = mi.frame.frame_bytes // 4, mo.frame.frame_bytes // 4
        tasks += slot_tasks(("A", column), memory.tile, D.S2MM, 4, windows, mi.frame.depth, lambda slot: [
            frame(memory.arena, mi.frame.frame_bytes, mi.slot_offset(slot), DmaLocks(ml[0], ml[1], 4, 4))])
        tasks += slot_tasks(("A", column), memory.tile, D.MM2S, 0, windows, mi.frame.depth, lambda slot: [
            frame(memory.arena, part, mi.slot_offset(slot) + row * part, DmaLocks(ml[1], ml[0]),
                  packet=(0, transfers.PACKET_ROWS[row])) for row in range(4)])
        for row in range(4):
            tasks += slot_tasks(("C", column), memory.tile, D.S2MM, row, tiles, mo.frame.depth, lambda slot, row=row: [
                frame(memory.arena, row_bytes, mo.slot_offset(slot) + row * row_bytes, DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))])
        tasks += slot_tasks(("C", column), memory.tile, D.MM2S, 1, tiles, mo.frame.depth, lambda slot: [
            frame(memory.arena, row_bytes, mo.slot_offset(slot) + row * row_bytes, DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row]))
            for row in range(4)])
        inp, second, out = cc.frame("in"), cc.frame("second"), cc.frame("out")
        # The core stores a window as 8-channel blocks of all its rows (the
        # compatibility FIFOs' dims_from_stream).
        window_dims = ((WIN, 16), (K // 8, WIN * 16), (16, 1))
        for binding in array.cores[column]:
            ie, iff, de, df, oe, of, _ = binding.locks
            tasks += slot_tasks(("A", column), binding.tile, D.S2MM, 0, windows, inp.frame.depth, lambda slot, b=binding, ie=ie, iff=iff: [
                frame(b.arena, WINDOW, inp.slot_offset(slot), DmaLocks(ie, iff), window_dims)])
            tasks += slot_tasks(("B", 0), binding.tile, D.S2MM, 1, objects, second.frame.depth, lambda slot, b=binding, de=de, df=df: [
                frame(b.arena, OBJ, second.slot_offset(slot), DmaLocks(de, df))])
            tasks += slot_tasks(("C", column), binding.tile, D.MM2S, 0, tiles, 1,
                lambda slot, binding=binding, of=of, oe=oe: [
                    frame(binding.arena, 1024, out.slot_offset(0), DmaLocks(of, oe),
                          ((PARTS, 1024), (8, 16), (8, 128), (16, 1)))], factor=PARTS)
        if column == 0:  # the object broadcast's memory-tile buffer
            ms = mc.frame("second")
            tasks += slot_tasks(("B", 0), memory.tile, D.S2MM, 5, objects, ms.frame.depth, lambda slot: [
                frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[10], ml[11], 4, 4))])
            tasks += slot_tasks(("B", 0), memory.tile, D.MM2S, 2, objects, ms.frame.depth, lambda slot: [
                frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[11], ml[10], 4, 4))])
        return tasks


    def tap_slice(data, tap, begin, end):
        """Rectangular BDs for a logical interval of a DMA-only copy pattern.

        A chained BD cannot repeat its fourth dimension with the pinned compiler.
        Expand that dimension and retain at most three counted dimensions per BD.
        """
        sizes, strides = tuple(tap.sizes), tuple(tap.strides)
        result = []

        def visit(axis, base, lo, hi):
            extent = int(np.prod(sizes[axis:]))
            if lo == 0 and hi == extent and axis > 0:
                result.append(frame(data, extent, base, dims=list(zip(sizes[axis:], strides[axis:]))))
            elif axis == len(sizes) - 1:
                result.append(frame(data, hi - lo, base + lo * strides[axis], dims=[(hi - lo, strides[axis])]))
            else:
                step = int(np.prod(sizes[axis + 1:]))
                first, last = lo // step, hi // step
                if lo % step:
                    stop = min(hi, (first + 1) * step)
                    visit(axis + 1, base + first * strides[axis], lo % step, stop - first * step)
                    if stop == hi:
                        return
                    first += 1
                if first < last:
                    if axis == 0:  # chained BDs cannot repeat their fourth dimension
                        for i in range(first, last):
                            visit(axis + 1, base + i * strides[axis], 0, step)
                    else:
                        # Keep complete adjacent rows in one rectangle. A BD
                        # per row bloats large copy streams beyond the driver's
                        # instruction-buffer limit even though the data fits.
                        dims = [(last - first, strides[axis]), *zip(sizes[axis + 1:], strides[axis + 1:])]
                        result.append(frame(data, (last - first) * step, base + first * strides[axis], dims=dims))
                if hi % step:
                    visit(axis + 1, base + last * strides[axis], 0, hi % step)

        visit(0, int(tap.offset), begin, end)
        return result


    def copy_group(ops, tensors, counts, channels):
        """Bound long copy stages by terminal drains, not by image size.

        Keep each input/output pair within a shim's 16 descriptors. Each chunk
        drains before the next reuses those descriptors; internal descriptors are
        standing rings. No tensor goes through the host.
        """
        pairs = {}
        for op in ops:
            if op.chain is not None:
                raise ValueError("copy schedules use rectangular fills and drains")
            kind, column = op.fifo
            pair = pairs.setdefault(column, {})
            if kind in pair:
                raise ValueError("a copy group needs one fill and one drain per column")
            pair[kind] = op
        left = {column: transferred(pair["M_IN"]) // cw.MERGE_OBJ for column, pair in pairs.items()}
        offsets = {column: 0 for column in pairs}
        while any(left.values()):
            tasks, drains = [], []
            for column, pair in pairs.items():
                if not left[column]:
                    continue
                n = min(512, left[column])
                while True:
                    slices = {kind: tap_slice(tensors[op._rt_data], op.tap,
                                             offsets[column] * cw.MERGE_OBJ, (offsets[column] + n) * cw.MERGE_OBJ)
                              for kind, op in pair.items()}
                    if sum(map(len, slices.values())) <= 16:
                        break
                    n //= 2
                    if not n:
                        raise ValueError("one copy frame exceeds a shim's descriptor bank")
                for kind, frames in slices.items():
                    end = (kind, column)
                    counts[end] = counts.get(end, 0) + n
                    for channel in channels:
                        if channel.end == end:
                            channel.ensure(counts[end])
                    output = kind == "M_OUT"
                    task = dma.configure(array.shims[column], D.S2MM if output else D.MM2S, 1,
                                         frames, issue_token=output)
                    tasks.append(task)
                    if output:
                        drains.append(task)
                offsets[column] += n
                left[column] -= n
            dma.start(*tasks)
            dma.retire_drained(tasks, drains)
            for channel in channels:
                if channel.end in counts:
                    channel.progress(counts[channel.end])


    def completion_tasks(completion):
        """A 4-byte marker per core, after the entire worker including its tail.

        Tile drains do not cover BDROP or the phase/pool loop's late RTP reads.
        These markers share the drained output channels and use a separate core
        lock. Awaiting their shim drains proves the worker no longer reads this
        dispatch's parameters. Marker bytes have no numerical meaning.
        """
        tasks, drains = [], []
        for column in range(cw.COLS):
            memory, ml = array.memory[column], array.memory[column].locks
            out = mc.frame("out")
            row_bytes = out.frame.frame_bytes // cw.ROWS
            for row, binding in enumerate(array.cores[column]):
                done = completed[column, row]
                tasks.append(dma.configure(binding.tile, D.MM2S, 0, [
                    frame(binding.arena, 4, cc.frame("out").offset, DmaLocks(done, done, 1, 0))]))
                tasks.append(dma.configure(memory.tile, D.S2MM, row, [
                    frame(memory.arena, 4, out.offset + row * row_bytes,
                          DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))]))
            tasks.append(dma.configure(memory.tile, D.MM2S, 1, [
                frame(memory.arena, 4, out.offset + row * row_bytes,
                      DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row])) for row in range(cw.ROWS)]))
            drain = dma.configure(array.shims[column], D.S2MM, 0,
                                  [frame(completion, 8, COMPLETION_BASE + column * 8)], issue_token=True)
            tasks.append(drain)
            drains.append(drain)
        return tasks, drains


    def shim_task(op, tensors):
        """One schedule fill/drain as a shim task of the profile's channels."""
        kind, column = op.fifo
        shim = array.shims[column]
        direction, channel = {"A": (D.MM2S, 0), "B": (D.MM2S, 1), "C": (D.S2MM, 0),
                              "M_IN": (D.MM2S, 1), "M_OUT": (D.S2MM, 1)}[kind]

        def bd(data, tap, whole):
            sizes, strides = list(tap.sizes), list(tap.strides)
            n = int(np.prod(sizes[1:])) if whole else int(np.prod(sizes[-3:]))
            return frame(data, n, int(tap.offset), dims=list(zip(sizes, strides)))

        token = op.wait or kind in ("C", "M_OUT")
        if op.chain is None:  # one BD; its leading size repeats it (IRON's single-BD task)
            repeat = max(op.tap.sizes[0] - 1, 0)
            return dma.configure(shim, direction, channel, [bd(tensors[op._rt_data], op.tap, True)],
                                 repeat_count=repeat, issue_token=token)
        if op.chain.parts is not None:
            frames = [bd(tensors[t], tap, False) for t, tap in op.chain.parts]
        else:
            frames = [bd(tensors[op._rt_data], tap, False) for tap in op.chain.taps]
        return dma.configure(shim, direction, channel, frames, issue_token=op.chain.wait or token)


    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    project = out / f".{key}.prj"
    project.mkdir(exist_ok=True)
    windows, tiles, objects, copies = frames_per_column()
    units = {"A": WINDOW_ELEMENTS, "C": TILE_ELEMENTS, "B": OBJECT_RECORDS,
             "M_IN": cw.MERGE_OBJ, "M_OUT": cw.MERGE_OBJ}
    planned_bounds = group_frame_bounds(schedule.ops, units)
    dummy_objects = dict(schedule.params[0])[cw.RTP_BDROP]
    array, kernels, completed = None, None, {}
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def dev():
            nonlocal array, kernels
            array = create_broadcast_split_array(core_plan, memory_plan, input_depth=1, second_depth=2,
                                                 output_depth=1, parameter_count=PARAMETERS)
            # Keep this test-only until the full profile port is verified. It is
            # the unused memory-tile output channel, not another core route.
            for column in cw.MERGE_COLS:
                flow(array.memory[column].tile, WireBundle.DMA, 3, array.shims[column], WireBundle.DMA, 1)
            kernels = declare_window_kernels(
                cw.KERNEL_SRC,
                {"a": np.ndarray[(WIN, K), np.dtype[bfloat16]], "b": np.ndarray[(K, cw.N // 8), np.dtype[v8bfp16ebs8]],
                 "c": np.ndarray[(cw.M_CORE, cw.N), np.dtype[bfloat16]],
                 "rtp": np.ndarray[(PARAMETERS,), np.dtype[np.int32]], "state": np.ndarray[STATE, np.dtype[np.int32]],
                 "est": np.ndarray[SUMS, np.dtype[np.int32]], "geo": np.ndarray[GEO, np.dtype[np.int32]],
                 "i32": np.int32},
                {"DIM_M": cw.M_CORE, "DIM_K": K, "DIM_N": cw.NH, "include": cw.default_aie_kernels(), "WIN_R": WIN,
                 "GROUP_OUT": cw.GROUP_OUT_ROWS, "RTP_CORE": cw.RTP_CORE, "RTP_PSTEP": cw.RTP_PSTEP,
                 "RTP_PWIN": cw.RTP_PWIN, "RTP_SEG": cw.RTP_SEG, "RTP_EPID": cw.RTP_EPID, "RTP_NPASS": cw.RTP_NPASS,
                 "RTP_PU": cw.RTP_PU, "RTP_PNW": cw.RTP_PNW, "RTP_PIT": cw.RTP_PIT, "RTP_QCH": cw.RTP_QCH},
                schedule.kept, schedule.selection)
            for kernel in kernels.values():
                kernel.resolve()
            core_fn = create_window_worker({
                "EPI": cw.RTP_EPI, "MAT": cw.RTP_MAT, "MAT2": cw.RTP_MAT2, "MATR": cw.RTP_MATR,
                "STAT": cw.RTP_STAT, "COEFB": cw.RTP_COEFB, "COEF": cw.RTP_COEF, "COUNTS": cw.RTP_COUNTS,
                "NPRO": cw.RTP_NPRO, "NTAPS": cw.RTP_NTAPS, "TBASE": cw.RTP_TBASE, "NPASS": cw.RTP_NPASS,
                "MODE": cw.RTP_MODE, "EPID": cw.RTP_EPID, "MSRC": cw.RTP_MSRC, "PRO": cw.RTP_PRO,
                "MINNER": cw.RTP_MINNER, "BDROP": cw.RTP_BDROP, "PCH": cw.RTP_PCH, "PIT": cw.RTP_PIT,
                "PNW": cw.RTP_PNW,
            }, WIN, len(cw.TAPS), schedule.selection)
            nonlocal completed
            completed = {}
            base = core_plan.stack_bytes
            for column in range(cw.COLS):
                for row, binding in enumerate(array.cores[column]):
                    def persistent(shape, at, name):
                        return buffer(binding.tile, np.ndarray[shape, np.dtype[np.int32]], name=f"{name}_{column}_{row}",
                                      initial_value=np.zeros(shape, np.int32), address=base + at)
                    state, geo, sums = persistent(STATE, STATE_AT, "state"), persistent(GEO, GEO_AT, "geo"), \
                        persistent(SUMS, SUMS_AT, "sums")

                    done = lock(binding.tile, lock_id=7, init=0)
                    completed[column, row] = done

                    @core(binding.tile, stack_size=core_plan.stack_bytes)
                    def body():
                        ie, iff, de, df, oe, of, ready = binding.locks
                        xp = WindowPort(binding.arena, cc.frame("in"), iff, ie, binding.cursors, 0)
                        bp = ArenaPort(binding.arena, cc.frame("second"), df, de, binding.cursors, 1)
                        cp = TilePort(binding.arena, cc.frame("out"), oe, of, binding.cursors, 2)
                        gate = DispatchGate(ready, (xp, bp))
                        for _ in range_(0xFFFFFFFF):
                            core_fn(xp, bp, cp, *[kernels.get(symbol) for symbol in WORKER_KERNELS],
                                    binding.parameters, state, sums, geo, gate)
                            use_lock(done, LockAction.Release, value=1)

            @runtime_sequence(schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, S_TYPE)
            def sequence(x, b, c, xe, s):
                tensors = {"x": x, "b": b, "c": c, "xe": xe, "s": s}
                # The tile's free lock counts parts; valid only while drained.
                for column in range(cw.COLS):
                    for row in range(cw.ROWS):
                        npu_write32(address=lock_value_address(column, row + 2, 4), value=PARTS)
                # Copy input 5 counts whole slots, object input 5 counts four
                # row parts. The previous stage's completion markers prove both
                # paths drained before their free-count interpretation changes.
                for column in range(cw.COLS):
                    npu_write32(address=lock_value_address(column, 1, 10), value=2 if copies[column] else 8)
                for column in range(cw.COLS):
                    for row, binding in enumerate(array.cores[column]):
                        for index, value in schedule.params[row * cw.COLS + column]:
                            binding.parameters[index] = value
                for column in range(cw.COLS):
                    for row in range(cw.ROWS):
                        npu_write32(address=lock_value_address(column, row + 2, 6), value=1)
                stage = [t for column in range(cw.COLS) for t in column_stage(column, windows[column], tiles[column], objects, copies[column])]
                stage_tasks = [t for channel in stage for t in channel.tasks]
                counts, bounds = {}, {}
                groups = {}
                for op in schedule.ops:
                    if op.kind == "group":
                        groups[op.group] = []
                        bounds[op.group] = planned_bounds[op.group]
                        if not any(copies):
                            for channel in stage:
                                if channel.end in bounds[op.group]:
                                    channel.ensure(bounds[op.group][channel.end])
                    elif op.kind == "finish":
                        tasks = groups.pop(op.group)
                        if any(copies):
                            copy_group(tasks, tensors, counts, stage)
                            del bounds[op.group]
                            continue
                        drains = [t for t in tasks if t.lease.channel.direction.name == "S2MM"]
                        if drains:
                            dma.retire_drained(tasks, drains)
                            for channel in stage:
                                if channel.end in bounds[op.group]:
                                    n = bounds[op.group][channel.end]
                                    # A dummy B can follow the last tile. Do not
                                    # claim its transfer completed from that tile.
                                    channel.progress(max(0, n - dummy_objects) if channel.end[0] == "B" else n)
                        else:
                            dma.retire_sources(tasks)
                        del bounds[op.group]
                    else:
                        if any(copies):
                            groups[op.group].append(op)
                            continue
                        task = shim_task(op, tensors)
                        dma.start(task)
                        groups[op.group].append(task)
                assert not groups, "every task group finishes"
                markers, drains = completion_tasks(s)
                dma.start(*markers)
                dma.retire_drained(markers + stage_tasks, drains)
        ctx.module.operation.verify()
        if keep_prj:
            (project / "generated.mlir").write_text(str(ctx.module))
        image_path = out / image
        instruction_path = out / f".{key}.bin.tmp"
        report = image_path.with_suffix(".resources.json")
        with (out / f".{image}.lock").open("a") as image_lock:
            fcntl.flock(image_lock, fcntl.LOCK_EX)
            if not image_path.exists():
                for kernel in kernels.values():
                    compile_external_kernel(kernel, str(project), "aie2p")
                temporary = out / f".{image}.tmp"
                compile_mlir_module(ctx.module, insts_path=str(instruction_path), xclbin_path=str(temporary),
                                    work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
                write_code_resources(project, report, image_path.stem, schedule.selection)
                resources = json.loads(report.read_text())
                resources["stream_contract"] = {"completion": completion_binding}
                contract_report = report.with_name(report.name + ".tmp")
                contract_report.write_text(json.dumps(resources, indent=2) + "\n")
                contract_report.replace(report)
                temporary.replace(image_path)
            else:
                if not report.is_file():
                    raise ValueError(f"{image_path}: missing resource report; use a fresh source cache")
                compile_mlir_module(ctx.module, insts_path=str(instruction_path), work_dir=str(project),
                                    options=["--no-compile", "--no-link", "--alloc-scheme=basic-sequential"])


    def nbytes(ty):
        shape, dtype = ty.__args__[0], ty.__args__[1].__args__[0]
        return int(np.prod(shape)) * (9 if dtype is v8bfp16ebs8 else np.dtype(dtype).itemsize)


    (out / ("layout.json" if key == "program" else f"{key}.layout.json")).write_text(json.dumps({
        "stream": stream,
        "key": cw.stream_key(*[stream[n] for n in inspect.signature(cw.stream_key).parameters])
        + ("__" + schedule.selection.identity if schedule.selection else ""),
        "compat_image": (f"conv3x3w-{schedule.selection.identity}.xclbin" if schedule.selection
                         else cw.xclbin_name(stream["program"])),
        "bytes": [nbytes(t) for t in (schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, schedule.S_ty)],
        "completion": completion_binding,
        "windows": windows, "tiles": tiles, "objects": objects, "copies": copies,
        "core_arena": [core_plan.arena_offset, core_plan.arena_bytes]}, indent=2))
    # Existence is the runtime's ready signal. Publish only after lowering
    # and metadata succeed, never while the compiler is writing the stream.
    instruction_path.replace(out / f"{key}.bin")
    if not keep_prj:
        shutil.rmtree(project, ignore_errors=True)
    return key


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep-prj", action="store_true")
    for name, parameter in inspect.signature(cw.stream_schedule).parameters.items():
        ap.add_argument("--" + ("max" if name == "maxp" else name.replace("_", "-")),
                        dest=name, type=type(parameter.default), default=parameter.default)
    args = ap.parse_args()
    stream = {name: getattr(args, name) for name in inspect.signature(cw.stream_schedule).parameters}
    selection = cw.select_window_program(args.engines, args.program)
    key = cw.stream_key(*[stream[n] for n in inspect.signature(cw.stream_key).parameters])
    if selection:
        key += "__" + selection.identity
    image = f"conv3x3w-{selection.identity}.xclbin" if selection else cw.xclbin_name(args.program)
    print(build_shared_window(args.out, image=image, key=key, keep_prj=args.keep_prj, **stream))


if __name__ == "__main__":
    main()
