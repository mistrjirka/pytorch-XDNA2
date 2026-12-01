"""Shape-specific window transfers for a caller-owned shared program.

The descriptor is independent of an image. Its emitter takes the program's
array, DMA allocator and completion locks, so different engines can share one
runtime sequence and one descriptor allocator.
"""
from dataclasses import dataclass
import inspect
from typing import Callable
import numpy as np
from ml_dtypes import bfloat16
import conv3x3w as cw
from broadcast_split_dataflow import lock_value_address
from dma_program import DmaLocks
import split_transfers as transfers
from stage_barriers import worker_completion
from stage_storage import StoragePlan, plan_stage_storage, require_integer
from window_stage import K, OBJECT_RECORDS, OBJ, PART_FREE_LOCK, PART_FULL_LOCK, window_storage
from aie.dialects.aie import DMAChannelDir as D
from aie.dialects.aiex import npu_write32


@dataclass(frozen=True)
class WindowPlacement:
    core: StoragePlan
    memory: StoragePlan

    def __post_init__(self):
        if not isinstance(self.core, StoragePlan) or not isinstance(self.memory, StoragePlan):
            raise ValueError("window profile does not fit", self.core, self.memory)


@dataclass(frozen=True)
class BufferTarget:
    data: object
    origin: int = 0  # elements of the runtime argument, not bytes

    def __post_init__(self):
        require_integer(self.origin, "buffer origin", minimum=0)


@dataclass(frozen=True)
class WindowBuffers:
    x: BufferTarget
    b: BufferTarget
    c: BufferTarget
    xe: BufferTarget
    s: BufferTarget
    carry: BufferTarget | None = None


@dataclass(frozen=True)
class WindowStream:
    options: dict
    schedule: object
    placement: WindowPlacement
    frames: tuple
    argument_types: tuple
    completion: dict
    emit: Callable


BLOCK_REGION = 1 << 28  # bytes per logical operand region (instruction_binding kRegion)
BLOCK_VIEWS = 4096 // 64  # instruction_binding::kWindowLogicalViews
WIDE_PHYSICAL_BASE = 5*(1+2*BLOCK_VIEWS)  # instruction_binding::kWindowLogicalPortEnd


def wide_physical_remap(port,offset,*,views=BLOCK_VIEWS):
    if offset<1<<32: return port,offset
    view,within=divmod(offset,BLOCK_REGION)
    if not 0<=port<5 or view>=views:
        raise ValueError('wide physical operand exceeds its logical views')
    return WIDE_PHYSICAL_BASE+5*view+port,within


def block_operand_remap(block, *, include_base=False):
    """Logical BO map of one replayed block (window_block_patch)."""
    if not block and not include_base:
        return None

    def remap(port, offset):
        if not block and offset < 1 << 32:
            return port,offset
        view, within = divmod(offset, BLOCK_REGION)
        if not 0 <= view < BLOCK_VIEWS:
            raise ValueError('block operand exceeds its logical views')
        return 5 * (1 + view * 2 + block // 16) + port, (block % 16) * BLOCK_REGION + within
    return remap


def create_window_stream(*, placement=None, schedule=None, stage_name='window', tile_rows=cw.M_CORE,
                         window_rows=cw.WIN_ROWS, **stream):
    WIN = window_rows
    WINDOW_ELEMENTS, TILE_ELEMENTS = cw.ROWS*WIN*K, cw.ROWS*tile_rows*cw.N
    WINDOW = WIN*K*2
    PARTS = tile_rows*cw.N*2//1024
    bound = inspect.signature(cw.stream_schedule).bind(**stream)
    bound.apply_defaults()
    stream = bound.arguments
    stream['shared_transport'] = True
    compact_export = stream['sigmoid_backward'] and stream['out_rs'] == cw.COMPACT_EXPORT_CHANNELS
    part_bytes = 16 * cw.COMPACT_EXPORT_CHANNELS if compact_export else 1024
    if schedule is None:
        schedule = cw.stream_schedule(**stream)
    blocks = stream['block_replay']
    group_span = 0
    if blocks:
        from dataclasses import replace

        # Block-major resident replay: one template, replayed per block with
        # only address patches and queue pushes. Every block-varying port is
        # banked through logical regions (see bank_replay_port natively), so
        # no layout uniformity is required: each replayed wave binds exactly
        # what the per-block stream it replaces bound. The worker loops est
        # fragments per block; field scaling below matches the loop it runs.
        # Bank capacity is view-dependent (one logical port per block and
        # view); 512 covers every single-view stream, the native binder
        # enforces the exact per-view limit. Carry-phase epilogues batch K
        # chunks, not output blocks: they replay through the general est
        # loop instead (the native side never sets both flags).
        if not 2 <= blocks <= 512:
            raise ValueError('block replay needs at least two blocks inside the logical bank')
        if stream.get('epi_phases', 0) or stream.get('epi_carry', 0):
            raise ValueError('block replay needs the general est loop, not carry phases')
        has_est = bool(stream['stats'] or stream.get('reduce', 0) or stream['epilogue'])
        has_phase_pool = bool(stream['phase'] or stream['pool'])
        # Block-major group walk, no per-block RTP or arena-cursor reset. B
        # consumes the same number of objects per group throughout the walk.
        group_span = 1 + max(op.group for op in schedule.ops)
        schedule = replace(schedule, ops=[replace(op,group=op.group+ob*group_span)
                           for ob in range(blocks) for op in schedule.ops])
    # Keep completion markers off saved tensors and their sub-buffers. The
    # existing any-BO patcher binds region one of S to a private scratch BO.
    # This preserves the five-tensor XRT ABI without extending real tensors.
    COMPLETION_BASE = 1 << 27  # bf16 elements, one 256 MiB address region
    S_TYPE = np.ndarray[(COMPLETION_BASE + 64,), np.dtype[bfloat16]]
    completion_binding = {"argument": 4, "region_bytes": COMPLETION_BASE * 2, "bytes": 128}

    from window_sigmoid_replay import plan_counted_sigmoid

    epi_objects = schedule.epi_resident_objects
    if placement is None:
        window_core, window_memory, persistent = window_storage(sum_ingress=schedule.sum_second_ingress,
                                                               epi_ingress=bool(epi_objects), stage_name=stage_name,
                                                               tile_rows=tile_rows,window_rows=window_rows)
        placement = WindowPlacement(plan_stage_storage((window_core,), persistent_bytes=persistent),
                                    plan_stage_storage((window_memory,), persistent_bytes=0, capacity_bytes=524288))
    cc, mc = placement.core.stage(stage_name), placement.memory.stage(stage_name)
    counted_sigmoid = None
    if (stream['sigmoid_backward'] and stream['narrow'] and not blocks and not epi_objects
            and any(f.frame.name == 'sigmoid_b' for f in mc.frames)):
        counted_sigmoid = plan_counted_sigmoid(schedule, columns=cw.COLS, rows=cw.ROWS,
                                              object_records=OBJECT_RECORDS)

    def transferred(op):
        """Elements (B: records) one shim op moves."""
        if op.chain is not None and op.chain.parts is not None:
            return sum(int(np.prod(tap.sizes)) for _, tap in op.chain.parts)
        taps = op.chain.taps if op.chain is not None else [op.tap]
        return sum(int(np.prod(tap.sizes)) for tap in taps)


    raster = schedule.pool_raster
    wide_pair = schedule.wide_pair
    epi_pair = bool(epi_objects and stream['narrow'])
    read_carry, save_carry = bool(stream['epi_carry'] & 1), bool(stream['epi_carry'] & 2)
    phased = bool(stream['epi_carry'])
    epi_loop = bool(epi_objects and stream['chunks'] == 3)
    epi_wide_k = bool(epi_objects and (stream['chunks'] > 1 or phased))
    x_windows = 2 if epi_pair else stream['chunks']
    epi_windows = x_windows + int(read_carry) + int(not save_carry) if epi_objects else 2
    epi_b_period = 2*epi_objects-1 if epi_pair else epi_objects
    def count_frames(op, units, epi_objects=0, x_windows=1, wide_pair=False):
        kind = op.fifo[0]
        if epi_objects and kind == 'A':
            return op.tap.sizes[0] * x_windows
        if kind == 'PA' or (epi_objects and kind == 'XE'):
            return op.tap.sizes[0] * (2 if kind == 'PA' and wide_pair else 1)
        if kind == 'CR':
            return op.tap.sizes[0]*(1 + int(op.chain is not None))
        return transferred(op) // units[kind]

    def group_frame_bounds(ops, units, count=None, epi_objects=0, epi_windows=2, epi_b_period=0):
        """One queue start per group's complete demand, not per shim fill.

        A narrow iteration fills B twice. Starting each fill separately can
        use all four queue entries while one depth-two slot ring crosses the
        preceding group's odd object count. Pre-counting the group avoids
        that fragmentation without changing the shim schedule. The count and
        epi arguments stay explicit so the plain (non-epilogue) path stays
        self-contained for callers that extract this helper verbatim.
        """
        if count is None:
            def count(op):
                return transferred(op) // units[op.fifo[0]]
        counts, result = {}, {}
        for op in ops:
            if op.kind == "group":
                result[op.group] = {}
            elif op.kind in ("fill", "drain"):
                n = count(op)
                end = (('A', op.fifo[1]) if op.fifo[0] in ('A1', 'XE', 'PA', 'CR') else
                       ('C', op.fifo[1]) if op.fifo[0] == 'PC' else op.fifo)
                if epi_objects and end == ('A', 0):
                    pending = counts.get(end, 0) + n
                    result[op.group]['B', 0] = pending // epi_windows * epi_b_period
                counts[end] = counts.get(end, 0) + n
                result[op.group][end] = counts[end]
        return result


    def frames_per_column():
        """Objects per FIFO end over the stream: (A, C) per column and B."""
        windows, tiles, copies, objects = [0] * cw.COLS, [0] * cw.COLS, [0] * cw.COLS, 0
        for op in schedule.ops:
            if op.kind not in ("fill", "drain"):
                continue
            kind, column = op.fifo
            n = transferred(op)
            slab_input = kind == 'PA' or (epi_objects and kind in ('A', 'XE', 'CR'))
            unit = 1 if slab_input else units[kind]
            if n % unit:
                raise ValueError(f"{kind} transfer of {n} is not whole frames of {unit}")
            if kind in ('A', 'A1', 'XE', 'PA', 'CR'):
                windows[column] += count_frames(op, units, epi_objects, x_windows, wide_pair)
            elif kind in ('C', 'PC'):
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


    def frame(data, count, offset=0, locks=None, dims=None, packet=None):
        return transfers.frame(data, count, offset, locks, dims, packet)


    units = {"A": WINDOW_ELEMENTS, "A1": WINDOW_ELEMENTS, "XE": WINDOW_ELEMENTS,
             "C": cw.ROWS * PARTS * part_bytes // 2 if compact_export else
                  TILE_ELEMENTS if not raster else cw.ROWS*raster.half_pitch*cw.N, "PC": TILE_ELEMENTS,
             "B": OBJECT_RECORDS, "BPRE": OBJECT_RECORDS,
             "M_IN": cw.MERGE_OBJ, "M_OUT": cw.MERGE_OBJ}
    windows, tiles, objects, copies = frames_per_column()
    sum_ingress = schedule.sum_second_ingress
    if sum_ingress and (objects or any(copies) or any(n != 2*t for n, t in zip(windows, tiles, strict=True))):
        raise ValueError('sum input 5 is exclusive of object/copy traffic and needs two windows per tile')
    if epi_objects:
        preload = [op for op in schedule.ops if op.fifo == ('BPRE', 0)]
        if (sum_ingress or objects or any(copies) or
                any(n != epi_windows*(t-int(not save_carry)) for n,t in zip(windows, tiles, strict=True)) or
                (epi_loop and (preload or any(not op.chain or len(op.chain.parts) != 2 or
                       op.chain.parts[0][0] != 'b' or op.chain.parts[1][0] != 'xe' or
                       op.chain.parts[0][1].strides[0] != 0 or
                       op.chain.parts[0][1].sizes[0] != op.tap.sizes[0]
                       for op in schedule.ops if op.fifo == ('XE', 0)))) or
                (not epi_loop and (len(preload) != 1 or
                       transferred(preload[0]) != epi_objects * OBJECT_RECORDS or
                       any(op.fifo and op.fifo[0] == 'XE' for op in schedule.ops[:schedule.ops.index(preload[0])])))):
            raise ValueError('epilogue input 5 must preload B once, then carry only Xe')
        slab = mc.frame('epi_b')
        if epi_loop:
            mi = mc.frame('in')
            x_end = mi.offset + stream['chunks']*(WIN+(cw.ROWS-1)*tile_rows)*K*2
            b_base = max(slab.offset, x_end)
            if slab.offset != mi.end or b_base + 14*OBJ > slab.end or epi_objects > 28:
                raise ValueError('K3 epilogue needs contiguous X plus two seven-object B slots')
            b_counts = [min(7, epi_objects-i) for i in range(0, epi_objects, 7)]
        elif epi_objects * OBJ > slab.frame.frame_bytes or slab.end > placement.memory.arena_bytes:
            raise ValueError('resident epilogue B slab exceeds memtile placement')
        objects = windows[0] // epi_windows * epi_b_period
    planned_bounds = group_frame_bounds(
        schedule.ops, units,
        lambda op: count_frames(op, units, epi_objects, x_windows, wide_pair),
        epi_objects, epi_windows, epi_b_period)
    dummy_objects = dict(schedule.params[0])[cw.RTP_BDROP]
    exports = stream["exports"]

    def emit(array, dma, completed, buffers, *, complete=None, export_parts=None,
             phase_params=None, phase_tail=False, repeats=()):
        repeated_phase = bool(repeats)
        if repeated_phase and (not read_carry or not save_carry):
            raise ValueError('only a middle epilogue template may repeat')
        """export_parts: (column, row) -> (free, full) part locks of an image
        whose window engine has tagged outputs (ProgramImage.engine_resources)."""
        # Plain and legacy streams also run on an image with tagged outputs:
        # their parameter objects keep tag 0, and they leave the part locks alone.
        if exports and not export_parts:
            raise ValueError("an export stream needs the image's part locks")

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
                self.epoch = 0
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
                    dma.ring_progress(self.ring, (self.epoch*self.whole + min(frames // self.depth, self.whole)) * self.factor)
                if self.last is not None and frames == self.total:
                    dma.ring_progress(self.last, (self.epoch+1)*self.factor)

            def next_phase(self):
                self.progress(self.total)
                self.epoch += 1
                self.queued, self.tail_queued = 0, False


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
            if epi_pair or epi_wide_k:
                mi1 = next(f for f in mc.frames if f.frame.name in ('sum_in', 'epi_xe'))
                x_rows, xe_rows = WIN+(cw.ROWS-1)*tile_rows, WIN//2+(cw.ROWS-1)*tile_rows
                x_bytes = x_windows*x_rows*K*2
                xe_bytes = 2*xe_rows*K*2 if epi_pair else mi1.frame.frame_bytes
                if x_bytes > (b_base-mi.offset if epi_loop else mi.frame.frame_bytes) or xe_bytes > mi1.frame.frame_bytes:
                    raise ValueError('epilogue X/Xe slab exceeds its standalone slot')
                def receive_slot(slot, m, i, length, credits):
                    if slot:
                        return []
                    frames = []
                    if epi_loop and column == 0 and i == 10:
                        frames = [frame(memory.arena, count*OBJ, b_base+(j%2)*7*OBJ,
                                        DmaLocks(ml[12+2*(j%2)], ml[13+2*(j%2)]))
                                  for j,count in enumerate(b_counts)]
                    if phased and i == 10:
                        lengths = ([row_bytes*cw.ROWS] if read_carry else []) + ([] if save_carry else [length])
                        return [frame(memory.arena, n, m.offset, DmaLocks(ml[i], ml[i+1], 4, 4)) for n in lengths]
                    return frames + [frame(memory.arena, length, m.offset, DmaLocks(ml[i], ml[i+1], credits, credits))]

                for m, lock_id, channel, length, credits in ((mi, 0, 4, x_bytes, 4*x_windows), (mi1, 10, 5, xe_bytes, 4)):
                    if lock_id != 10 or read_carry or not save_carry:
                        tasks += slot_tasks(('A', column), memory.tile, D.S2MM, channel, windows, epi_windows,
                            lambda slot, m=m, i=lock_id, length=length, credits=credits:
                                receive_slot(slot, m, i, length, credits))

                def epi_send(source):
                    if read_carry and source == 0:
                        return [frame(memory.arena, row_bytes, mi1.offset+row*row_bytes,
                                      DmaLocks(ml[11], ml[10]), packet=(0, transfers.PACKET_ROWS[row]))
                                for row in range(cw.ROWS)]
                    source -= int(read_carry)
                    if source < x_windows:
                        stride = K*2 if epi_pair else K*2*x_windows
                        base = mi.offset + source*(x_rows*K*2 if epi_pair else K*2)
                        dims = None if epi_pair else ((WIN, stride), (K*2, 1))
                        return [frame(memory.arena, WINDOW, base+row*tile_rows*stride,
                                      DmaLocks(ml[1], ml[0]), dims=dims,
                                      packet=(0, transfers.PACKET_ROWS[row])) for row in range(cw.ROWS)]
                    if epi_pair:
                        return [frame(memory.arena, WINDOW, mi1.offset+row*tile_rows*K*2,
                                      DmaLocks(ml[11], ml[10]),
                                      dims=((2, xe_rows*K*2), (WIN//2, K*2), (K*2, 1)),
                                      packet=(0, transfers.PACKET_ROWS[row])) for row in range(cw.ROWS)]
                    return [frame(memory.arena, WINDOW, mi1.offset+row*part, DmaLocks(ml[11], ml[10]),
                                  dims=((2, cw.NH*2), (WIN//2, cw.N*2), (cw.NH*2, 1)),
                                  packet=(0, transfers.PACKET_ROWS[row])) for row in range(cw.ROWS)]

                tasks += slot_tasks(('A', column), memory.tile, D.MM2S, 0, windows, epi_windows, epi_send)
            elif sum_ingress or epi_objects:
                # Logical ring depth is two windows per group, with one
                # physical slot per source. Separate locks allow independent
                # shim inputs; the single egress serializes src0 then src1.
                mi1 = next(f for f in mc.frames if f.frame.name in ('sum_in', 'epi_xe'))
                source_slots = ((mi, 0, 4), (mi1, 10, 5))
                for m, lock_id, channel in source_slots:
                    tasks += slot_tasks(('A', column), memory.tile, D.S2MM, channel, windows, 2,
                        lambda _, m=m, i=lock_id: [frame(memory.arena, m.frame.frame_bytes, m.slot_offset(0),
                                                       DmaLocks(ml[i], ml[i+1], 4, 4))]
                        if _ == 0 else [])
                tasks += slot_tasks(('A', column), memory.tile, D.MM2S, 0, windows, 2, lambda source: [
                    frame(memory.arena, part, source_slots[source][0].slot_offset(0) + row * part,
                          DmaLocks(ml[source_slots[source][1]+1], ml[source_slots[source][1]]),
                          dims=((2, cw.NH*2), (WIN//2, cw.N*2), (cw.NH*2, 1))
                          if epi_objects and source else None,
                          packet=(0, transfers.PACKET_ROWS[row])) for row in range(4)])
            elif not raster and not wide_pair:
                tasks += slot_tasks(("A", column), memory.tile, D.S2MM, 4, windows, mi.frame.depth, lambda slot: [
                    frame(memory.arena, mi.frame.frame_bytes, mi.slot_offset(slot), DmaLocks(ml[0], ml[1], 4, 4))])
                tasks += slot_tasks(("A", column), memory.tile, D.MM2S, 0, windows, mi.frame.depth, lambda slot: [
                    frame(memory.arena, part, mi.slot_offset(slot) + row * part, DmaLocks(ml[1], ml[0]),
                          packet=(0, transfers.PACKET_ROWS[row])) for row in range(4)])
            export_bytes = PARTS * part_bytes if compact_export else row_bytes
            for row in range(4):
                tasks += slot_tasks(("C", column), memory.tile, D.S2MM, row, tiles, mo.frame.depth, lambda slot, row=row: [
                    frame(memory.arena, export_bytes, mo.slot_offset(slot) + row * row_bytes, DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))])
            # Core DMA stores [half][row][lane] in the existing memory slot.
            # Read it as [row][half][lane] for row-major shim group iteration.
            if epi_pair or wide_pair:
                def epi_output(slot):
                    return [frame(memory.arena, row_bytes//2,
                                  mo.slot_offset(slot)+row*row_bytes+half*(row_bytes//2),
                                  DmaLocks(ml[3+2*row], ml[2+2*row] if half else ml[3+2*row]))
                            for half in range(2) for row in range(cw.ROWS)]
                tasks += slot_tasks(('C', column), memory.tile, D.MM2S, 1, tiles, mo.frame.depth, epi_output)
            elif not raster:
                mdims = ((tile_rows, cw.NH * 2), (2, tile_rows * cw.NH * 2), (cw.NH * 2, 1)) if schedule.interleave_c and not save_carry else None
                tasks += slot_tasks(("C", column), memory.tile, D.MM2S, 1, tiles, mo.frame.depth, lambda slot: [
                    frame(memory.arena, export_bytes, mo.slot_offset(slot) + row * row_bytes,
                          DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row]), mdims)
                    for row in range(4)])
            inp, second, out = cc.frame("in"), cc.frame("second"), cc.frame("out")
            # The core stores a window as 8-channel blocks of all its rows (the
            # compatibility FIFOs' dims_from_stream).
            window_dims = ((WIN, 16), (K // 8, WIN * 16), (16, 1))
            for row, binding in enumerate(array.cores[column]):
                ie, iff, de, df, oe, of, _ = binding.locks
                def core_inputs(slot, b=binding, ie=ie, iff=iff):
                    raw = read_carry and slot == 0
                    return [frame(b.arena, row_bytes if raw else WINDOW, inp.offset,
                                  DmaLocks(ie, iff), None if raw else window_dims)]
                tasks += slot_tasks(('A', column), binding.tile, D.S2MM, 0, windows,
                                    epi_windows if read_carry else inp.frame.depth, core_inputs)
                tasks += slot_tasks(("B", 0), binding.tile, D.S2MM, 1, objects, second.frame.depth, lambda slot, b=binding, de=de, df=df: [
                    frame(b.arena, OBJ, second.slot_offset(slot), DmaLocks(de, df))])
                if exports:
                    # Each export tile leaves as 16 row-major 512-value parts
                    # through the one export slot (window_output.py).
                    free, full = export_parts[column, row]
                    part = cc.frame("export_part")
                    tasks += slot_tasks(("C", column), binding.tile, D.MM2S, 0, tiles, 1,
                        lambda slot, binding=binding, free=free, full=full, part=part: [
                            frame(binding.arena, part_bytes, part.offset, DmaLocks(full, free))], factor=PARTS)
                    continue
                if save_carry:
                    tasks += slot_tasks(('C', column), binding.tile, D.MM2S, 0, tiles, 1,
                        lambda slot, b=binding, of=of, oe=oe: [
                            frame(b.arena, row_bytes, out.offset, DmaLocks(of, oe, PARTS, PARTS))])
                    continue
                tasks += slot_tasks(("C", column), binding.tile, D.MM2S, 0, tiles, 1,
                    lambda slot, binding=binding, of=of, oe=oe: [
                        frame(binding.arena, 1024, out.slot_offset(0), DmaLocks(of, oe),
                              ((PARTS, 1024), (8, 16), (8, 128), (16, 1)))], factor=PARTS)
            if column == 0 and epi_loop:
                tasks += slot_tasks(('B', 0), memory.tile, D.MM2S, 2, objects, epi_b_period,
                    lambda slot: [frame(memory.arena, count*OBJ, b_base+(j%2)*7*OBJ,
                                        DmaLocks(ml[13+2*(j%2)], ml[12+2*(j%2)]))
                                  for j,count in enumerate(b_counts)] if not slot else [])
            elif column == 0 and repeated_phase:
                # The last broadcast returns slab ownership to the B receiver.
                # G-1 bulk sends and one terminal send consume exactly G groups.
                tasks += slot_tasks(('B', 0), memory.tile, D.MM2S, 2, objects-epi_b_period, epi_b_period,
                    lambda slot: [frame(memory.arena, epi_objects*OBJ, slab.offset, DmaLocks(ml[13], ml[13]))]
                    if slot == 0 else [])
                tasks += slot_tasks(('B', 0), memory.tile, D.MM2S, 2, epi_b_period, epi_b_period,
                    lambda slot: [frame(memory.arena, epi_objects*OBJ, slab.offset, DmaLocks(ml[13], ml[12]))]
                    if slot == 0 else [])
                # Bounds are cumulative across tiles; the terminal ring sees only the final group.
                bulk, last = tasks[-2:] if objects > epi_b_period else (None, tasks[-1])
                if bulk is not None:
                    bulk.end = ('Bbulk',0)
                last.end = ('Blast',0)
            elif column == 0 and epi_objects:
                # Ready is produced by the sole channel-5 B prelude. DMA2
                # then reuses the immutable slab; each run returns its token.
                tasks += slot_tasks(('B', 0), memory.tile, D.MM2S, 2, objects, epi_b_period,
                    lambda slot: [frame(memory.arena, count*OBJ, slab.offset, DmaLocks(ml[13], ml[13]))
                                  for count in ((epi_objects-1, epi_objects) if epi_pair else (epi_objects,))]
                    if slot == 0 else [])
            elif column == 0 and counted_sigmoid:
                slab = mc.frame('sigmoid_b')
                ready = ml[13]
                # The single preload is immutable for the whole dispatch.
                # Each run broadcasts the original two object prefixes.
                depth = sum(counted_sigmoid.coefficient_lengths)//OBJECT_RECORDS
                tasks += slot_tasks(('B', 0), memory.tile, D.MM2S, 2, objects, depth,
                    lambda slot: [frame(memory.arena, count*9, slab.offset, DmaLocks(ready, ready))
                                  for count in counted_sigmoid.coefficient_lengths] if not slot else [])
            elif column == 0:  # the object broadcast's memory-tile buffer
                ms = mc.frame("second")
                tasks += slot_tasks(("B", 0), memory.tile, D.S2MM, 5, objects, ms.frame.depth, lambda slot: [
                    frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[10], ml[11], 4, 4))])
                tasks += slot_tasks(("B", 0), memory.tile, D.MM2S, 2, objects, ms.frame.depth, lambda slot: [
                    frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[11], ml[10], 4, 4))])
            return tasks


        def tap_slice(data, tap, begin, end, origin=0):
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

            visit(0, int(tap.offset) + origin, begin, end)
            return result


        def copy_group(ops, tensors, counts, channels, bank_state, block=0):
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
            from math import gcd
            from dma_program import ResidentDmaWave

            # A strip contains whole rows and an integral number of 256-element
            # ring objects. Two slots, four entries and 256 passes bound its
            # size; the shim iteration field bounds an image-pair task to 64.
            limit = 2 * 4 * 256 * cw.MERGE_OBJ
            # A block boundary may leave a partial depth-two pass live; keep
            # one credit for it and one for the final partial slot. This
            # makes every replayed block use the same strip geometry.
            wave_limit = 2 * 2 * 256 * cw.MERGE_OBJ if blocks else limit
            geometry = {}
            for column, pair in pairs.items():
                sizes = tuple(pair['M_IN'].tap.sizes)
                if len(sizes) != 4 or sizes != tuple(pair['M_OUT'].tap.sizes):
                    raise ValueError('copy row strips need matching four-dimensional fill and drain')
                row = sizes[2] * sizes[3]
                if row > limit:
                    raise ValueError('one copy source row exceeds the 4x256 local DMA queue bound')
                quantum = cw.MERGE_OBJ // gcd(cw.MERGE_OBJ, row)
                even_quantum = 2 * cw.MERGE_OBJ // gcd(2 * cw.MERGE_OBJ, row)
                # Prefer whole depth-two passes, so a full strip leaves no
                # partially occupied queue entry for the next strip.
                if even_quantum * row <= wave_limit:
                    quantum = even_quantum
                image_unit = quantum // gcd(quantum, sizes[1])
                rows_per_strip = min(1023, wave_limit // row) // quantum * quantum
                if not rows_per_strip and not (blocks and row % cw.MERGE_OBJ == 0):
                    raise ValueError('one aligned copy source row exceeds the 4x256 local DMA queue bound')
                geometry[column] = sizes, row, quantum, image_unit, rows_per_strip
            positions = {column: 0 for column in pairs}  # logical elements
            banks = bank_state['banks']
            boundary = bank_state['boundary']
            while any(positions[c] < geometry[c][0][0] * geometry[c][0][1] * geometry[c][1] for c in pairs):
                specs, drains = [], []
                crossing = False
                for column, pair in pairs.items():
                    sizes, row, quantum, image_unit, rows_per_strip = geometry[column]
                    element_position = positions[column]
                    position, within_row = divmod(element_position, row)
                    remaining = sizes[0] * sizes[1] - position
                    if not remaining and not within_row:
                        continue

                    def fits_frames(frames):
                        for kind in pair:
                            end = kind, column
                            for ring in channels:
                                if ring.end != end:
                                    continue
                                target = counts.get(end, 0) + frames
                                needed = min((target + ring.depth - 1) // ring.depth, ring.whole)
                                passes = (needed - ring.queued) * ring.factor
                                entries = (passes + 255) // 256
                                entries += int(target > ring.whole * ring.depth and not ring.tail_queued)
                                task = ring.ring or ring.last
                                if task is not None and entries > 4 - dma.resources._occupied(task.lease.channel):
                                    return False
                        return True

                    # A row larger than the stable block budget, or an odd
                    # row larger than three credits after a partial pass, must
                    # be striped at that queue bound; both stripes stay resident.
                    subrow = (row % cw.MERGE_OBJ == 0 and
                              (blocks and row > wave_limit or
                               row // cw.MERGE_OBJ % 2 == 1 and row > 2 * 3 * 256 * cw.MERGE_OBJ))
                    if subrow:
                        stripe_limit = wave_limit if blocks else 2 * 3 * 256 * cw.MERGE_OBJ
                        length = min(row - within_row, stripe_limit)
                        n = length // cw.MERGE_OBJ
                        if not fits_frames(n):
                            raise ValueError('one copy row stripe exceeds the available 4x256 local DMA queue credits')
                        slices = {kind: tap_slice(tensors[op._rt_data].data, op.tap,
                                                  element_position, element_position + length,
                                                  tensors[op._rt_data].origin)
                                  for kind, op in pair.items()}
                        repeat = 0
                        positions[column] += length
                    else:
                        # If whole images (or the minimum aligned image pair) fit,
                        # one BD iterates them in the original image order.
                        images = image_unit if (position % sizes[1] == 0 and
                            remaining >= image_unit * sizes[1] and image_unit <= 64 and
                            image_unit * sizes[1] * row <= wave_limit and sizes[1] <= 1023 and
                            fits_frames(image_unit * sizes[1] * row // cw.MERGE_OBJ)) else 0
                    if not subrow and images:
                        nrows = images * sizes[1]
                        slices = {}
                        for kind, op in pair.items():
                            target, tap = tensors[op._rt_data], op.tap
                            dims = [(images, tap.strides[0]), *zip(tap.sizes[1:], tap.strides[1:])]
                            slices[kind] = [frame(target.data, sizes[1] * row,
                                target.origin + int(tap.offset) + (position // sizes[1]) * tap.strides[0],
                                dims=dims)]
                        repeat = images - 1
                    elif not subrow:
                        within = position % sizes[1]
                        left_in_image = sizes[1] - within
                        # A partial image object is completed by the first rows
                        # of the next image in this same strip. This avoids an
                        # extra wave solely for the image boundary.
                        nrows = (rows_per_strip if left_in_image > rows_per_strip else
                                 (left_in_image + quantum - 1) // quantum * quantum)
                        if nrows > remaining:
                            if remaining * row % cw.MERGE_OBJ:
                                raise ValueError('copy final image has an undrainable partial 256-element object')
                            nrows = remaining
                        while nrows > 0 and not fits_frames(nrows * row // cw.MERGE_OBJ):
                            nrows -= quantum
                        if nrows <= 0:
                            raise ValueError('one aligned copy row exceeds the available 4x256 local DMA queue credits')
                        crossing |= within + nrows > sizes[1]
                        slices = {kind: tap_slice(tensors[op._rt_data].data, op.tap,
                                                 position * row, (position + nrows) * row,
                                                 tensors[op._rt_data].origin)
                                  for kind, op in pair.items()}
                        repeat = 0
                    if sum(map(len, slices.values())) > 16:
                        raise ValueError('one copy row strip exceeds the 16-BD shim bank')
                    if not subrow:
                        n = nrows * row // cw.MERGE_OBJ
                        positions[column] += nrows * row
                    for kind, frames in slices.items():
                        end = (kind, column)
                        counts[end] = counts.get(end, 0) + n
                        for channel in channels:
                            if channel.end == end:
                                channel.ensure(counts[end])
                        output = kind == 'M_OUT'
                        if output:
                            drains.append(len(specs))
                        specs.append((array.shims[column], D.S2MM if output else D.MM2S, 1, frames, repeat, output))
                # Full strips, image-boundary strips and tails keep separate
                # fence-proven banks; offsets alone change on their replays.
                shape = tuple((t.col.value, d, ch, r, token,
                               tuple((f.length, f.packet, f.dimensions) for f in frames))
                              for t, d, ch, frames, r, token in specs)
                # Different image-boundary residues can otherwise occupy the
                # entire 16-BD shim bank. Reconfigure only this fenced bank,
                # at most once per crossed image boundary; full and tail banks
                # remain resident throughout.
                resident = boundary if crossing else banks.setdefault(shape, ResidentDmaWave(dma))
                model = getattr(dma, 'resident_cost', None)
                if crossing and model is not None:
                    model['copy_boundary_waves'] += 1
                    model['copy_boundary_reconfigs'] += int(bank_state['boundary_shape'] is not None and
                                                            bank_state['boundary_shape'] != shape)
                if crossing:
                    bank_state['boundary_shape'] = shape
                before = resident.tasks
                resident.launch(specs, drains, remap=block_operand_remap(block),
                                remap_on_config=bool(block and crossing))
                if not before or resident.tasks[0] is not before[0]:
                    # The drain proves each paired source complete as well;
                    # keep its BD lease, not its now-empty shim queue slot.
                    dma.resources.park_synced(tuple(task.lease for task in resident.tasks))
                for channel in channels:
                    if channel.end in counts:
                        channel.progress(counts[channel.end])


        def completion_tasks(completion):
            return worker_completion(dma, array, cc, mc, completed, completion, COMPLETION_BASE, element_bytes=2)


        def shim_task(op, tensors, *, configure, output_token=None, input_token=False):
            """One schedule fill/drain as a shim task of the profile's channels."""
            kind, column = op.fifo
            shim = array.shims[column]
            direction, channel = {"A": (D.MM2S, 0), "A1": (D.MM2S, 1), "B": (D.MM2S, 1),
                                  "BPRE": (D.MM2S, 1), "XE": (D.MM2S, 1), "CR": (D.MM2S, 1), "PA": (D.MM2S, 0), "C": (D.S2MM, 0), "PC": (D.S2MM, 0),
                                  "M_IN": (D.MM2S, 1), "M_OUT": (D.S2MM, 1)}[kind]

            def bd(argument, tap, whole):
                target = tensors[argument]
                sizes, strides = list(tap.sizes), list(tap.strides)
                n = int(np.prod(sizes[1:])) if whole else int(np.prod(sizes[-3:]))
                return frame(target.data, n, target.origin + int(tap.offset), dims=list(zip(sizes, strides)))

            token = (output_token if output_token is not None and kind in ('C','PC','M_OUT')
                     else input_token or op.wait or kind in ('C','M_OUT'))
            if op.chain is None:  # one BD; its leading size repeats it (IRON's single-BD task)
                repeat = max(op.tap.sizes[0] - 1, 0)
                return configure(shim, direction, channel, [bd(op._rt_data, op.tap, True)],
                                     repeat_count=repeat, issue_token=token)
            if op.chain.parts is not None:
                frames = [bd(t, tap, False) for t, tap in op.chain.parts]
            else:
                frames = [bd(op._rt_data, tap, False) for tap in op.chain.taps]
            return configure(shim, direction, channel, frames,
                                 repeat_count=op.tap.sizes[0]-1 if (epi_loop and kind=='XE') or kind in ('PA','CR') else 0,
                                 issue_token=token if output_token is not None and kind=='C' else op.chain.wait or token)


        def closed_groups():
            pending = {}
            for op in schedule.ops:
                if op.kind == 'group':
                    pending[op.group] = []
                elif op.kind == 'finish':
                    yield op.group, pending.pop(op.group)
                else:
                    pending[op.group].append(op)
            assert not pending

        def complete_waves():
            # Preserve each source-only prelude as an explicit fence boundary.
            wave = []
            for group, ops in closed_groups():
                drains = any(x.kind == 'drain' for x in ops)
                if wave and (raster or wide_pair or phased or (blocks and stream['phase']) or not drains or
                             (blocks and group//group_span != wave[-1][0]//group_span) or
                             not fits_wave([*wave, (group, ops)])):
                    yield wave
                    wave = []
                if drains:
                    wave.append((group, ops))
                else:
                    yield [(group, ops)]
            if wave:
                yield wave

        previous = {}

        def fits_wave(wave):
            # Match the shared shim bank (16 BDs/column) and queue depth
            # (four tasks per endpoint). Standing rings accept four entries
            # of at most 256 repeats each, as in ProgramDma.queue_ring.
            bank, queue = {}, {}
            for _, ops in wave:
                for op in ops:
                    end = op.fifo
                    col = end[1]
                    bds = 1 if op.chain is None else len(op.chain.parts or op.chain.taps)
                    bank[col] = bank.get(col, 0) + bds
                    queue[end] = queue.get(end, 0) + 1
            # A full and a short grouped template coexist. Legacy K>1
            # uses one task per group, so budget half the 16-BD shim bank
            # for each variant. Direct affine waves need just one BD/leg.
            capacity = 8 if blocks and not schedule.interleave_c else 16
            if max(bank.values(), default=0)>capacity or max(queue.values(), default=0)>4:
                return False
            latest = wave_bounds(wave)
            for ring in stage:
                if ring.end not in latest:
                    continue
                frames = latest[ring.end]
                whole = min((frames+ring.depth-1)//ring.depth, ring.whole)
                repeats = (whole-ring.queued)*ring.factor
                entries = (repeats+255)//256
                entries += int(frames>ring.whole*ring.depth and not ring.tail_queued)
                # A B object's lifetime can extend past the last C (dummy
                # B). Retain one queue credit until a later C proves it.
                if entries > (3 if ring.end[0]=='B' and dummy_objects and previous else 4):
                    return False
            return True

        def wave_bounds(wave):
            result = {}
            for group, _ in wave:
                result.update(planned_bounds[group])
            return result

        def emit_waves(tensors, residents=None):
            from dma_program import ResidentDmaWave
            resident, prefill = ResidentDmaWave(dma), ResidentDmaWave(dma)
            block_bank = {}
            # The phase's one B task precedes the same numerical wave in
            # every channel chunk. Keeping it separately avoids duplicating
            # the eight-BD A chains in the 16-BD shim bank.
            phase_source = ResidentDmaWave(dma) if stream['phase'] else None
            # A one-time B source (the epilogue's BPRE preload and each
            # pool K-plane's B) must not ride inside the first numerical
            # wave: that wave would need its own BD geometry, and every later
            # same-geometry wave would reconfigure instead of replaying the
            # resident template. Keep it in its own resident wave, pushed
            # before any receiver on the same shim channel so the in-order
            # task FIFO preserves the original completion order. Phased
            # streams already launch their preload separately; block replay
            # remaps every port per block. Stats keeps its geometry B inside
            # the first wave: dx-class stats streams saturate the col0 MM2S
            # ch1 four-entry queue with per-column A1/B tasks, so a separate
            # preload wave would exceed the queue bound, and its one extra
            # constant template is bounded and fixed across shapes.
            constant_b = (not phased and not blocks and (
                any(op.fifo and op.fifo[0] == 'BPRE' for op in schedule.ops) or
                (raster and any(op.fifo == ('B', 0) for op in schedule.ops))))
            preload = ResidentDmaWave(dma) if constant_b else None
            final_bounds = {}
            numerical_started = False
            # complete_waves greedily packs until the 16 shim BDs or four queue entries are full.
            for wave in complete_waves():
                latest = wave_bounds(wave)
                final_bounds.update(latest)
                if repeated_phase and ('B',0) in latest:
                    total = latest['B',0]
                    latest['Bbulk',0] = min(total,objects-epi_b_period)
                    latest['Blast',0] = max(0,total-(objects-epi_b_period))
                for ring in stage:
                    if ring.end in latest:
                        ring.ensure(latest[ring.end])
                flat, pre_ops = [], []
                for _, ops in wave:
                    for op in ops:
                        if phased and op.fifo and op.fifo[0] == 'BPRE':
                            continue  # the phased branch launches its preload separately
                        constant = preload is not None and op.fifo and (
                            op.fifo[0] == 'BPRE' or (raster and op.fifo == ('B', 0)))
                        if constant:
                            pre_ops.append(op)
                        else:
                            flat.append(op)
                # The last S2MM token proves the earlier drains on its FIFO.
                # Avoid issuing unread earlier tokens into the completion queue.
                terminals = {op.fifo: i for i, op in enumerate(flat) if op.kind=='drain'}
                specs, terminal, phase_specs, pre_specs = [], [], [], []
                def capture(tile, direction, channel, frames, *, repeat_count=0, issue_token=False):
                    specs.append((tile, direction, channel, tuple(frames), repeat_count, issue_token))
                def capture_phase(tile, direction, channel, frames, *, repeat_count=0, issue_token=False):
                    phase_specs.append((tile, direction, channel, tuple(frames), repeat_count, issue_token))
                def capture_preload(tile, direction, channel, frames, *, repeat_count=0, issue_token=False):
                    pre_specs.append((tile, direction, channel, tuple(frames), repeat_count, issue_token))
                for op in pre_ops:
                    shim_task(op, tensors, output_token=False, configure=capture_preload,
                              input_token=not terminals)
                phase_wave = phased and any(op.fifo[0] == 'A' for op in flat)
                for i, op in enumerate(flat):
                    last = terminals.get(op.fifo)==i
                    if op.fifo[0] == 'PA':
                        col = op.fifo[1]
                        length, offsets = schedule.pool_slabs[op.group, col]
                        mem = array.memory[col]
                        mi = mc.frame('in')
                        if length*K*2 > mi.frame.frame_bytes:
                            raise ValueError('compact pool slab exceeds the window slot')
                        locks = mem.locks
                        repeat = op.tap.sizes[0]*(2 if wide_pair else 1)-1
                        capture(mem.tile, D.S2MM, 4,
                            [frame(mem.arena, length*K*2, mi.offset, DmaLocks(locks[0], locks[1], 4, 4))],
                            repeat_count=repeat)
                        capture(mem.tile, D.MM2S, 0, [
                            frame(mem.arena, WINDOW, mi.offset+offset*K*2, DmaLocks(locks[1], locks[0]),
                                  dims=((3, stream['wp']*K*2), (cw.SEG_ROWS, K*2), (K*2, 1)) if wide_pair else None,
                                  packet=(0, transfers.PACKET_ROWS[row])) for row, offset in enumerate(offsets)],
                            repeat_count=repeat)
                    if raster and op.kind == 'drain':
                        col = op.fifo[1]
                        mem = array.memory[col]
                        mo = mc.frame('out')
                        rows = tile_rows if op.fifo[0] == 'PC' else raster.half_pitch
                        tile_bytes = tile_rows*cw.N*2
                        if raster.lanes == cw.N:
                            # Keep each core's slot until its second half has
                            # drained. The max transfer returns the full token
                            # to the same lock, not to the producer.
                            frames = []
                            for half in range(2):
                                for row in range(cw.ROWS):
                                    full = mem.locks[3+2*row]
                                    done = mem.locks[2+2*row] if half else full
                                    frames.append(frame(mem.arena, rows*cw.NH*2,
                                        mo.offset+row*tile_bytes+half*tile_bytes//2, DmaLocks(full, done)))
                        else:
                            frames = [frame(mem.arena, rows*cw.N*2, mo.offset+row*tile_bytes,
                                  DmaLocks(mem.locks[3+2*row], mem.locks[2+2*row]),
                                  ((rows, cw.NH*2), (2, tile_rows*cw.NH*2), (cw.NH*2, 1)))
                                      for row in range(cw.ROWS)]
                        capture(mem.tile, D.MM2S, 1, frames, repeat_count=op.tap.sizes[0]-1)
                    if last:
                        terminal.append(len(specs))
                    separate = phase_source is not None and op.fifo[0] == 'B'
                    shim_task(op, tensors, output_token=last, configure=capture_phase if separate else capture,
                              input_token=separate or not terminals)
                if terminal:
                    block = wave[0][0]//group_span if blocks else 0
                    if phase_specs:
                        # Keep a phase B preload out of the replay signature.
                        # Otherwise waves with/without this single object
                        # retain competing A chains in the same shim bank.
                        phase_source.launch(phase_specs, (0,), remap=block_operand_remap(block), synchronize=False)
                    if not numerical_started:
                        # A source-only prefix is fenced before the numerical
                        # templates claim the shared shim bank once.
                        prefill.finish()
                        numerical_started = True
                    if pre_specs:
                        # The preload's terminal drain is the wave's own C
                        # fence, so no extra token is issued here; a later
                        # K-plane preload replays this bank after the last
                        # consuming wave has fenced its drains.
                        preload.launch(pre_specs, (), synchronize=False)
                    if blocks:
                        # Every port is banked: the template's geometry is one
                        # block's, so each replayed wave moves identical bytes
                        # to identical addresses as the per-block stream it
                        # replaces; only the fixed setup is emitted once.
                        # Logical ports mirror window_block_patch natively:
                        # 5*(1 + view*2 + block//16) + port (2 banks of 16).
                        # Only the first block may claim resident BDs. Later
                        # blocks must replay an exactly compatible template.
                        if any(tile.row.value!=0 for tile, *_ in specs):
                            raise ValueError('window block replay requires shim-only wave templates')
                        variant = ResidentDmaWave.fixed_signature(specs, terminal)
                        if variant not in block_bank:
                            if block:
                                raise ValueError('window block replay changes template geometry after block zero')
                            block_bank[variant] = ResidentDmaWave(dma)
                        block_bank[variant].launch(specs, terminal, remap=block_operand_remap(block))
                    elif phase_wave:
                        # Keep one full-wave chain and, if needed, one short
                        # tail chain per role. Each runs its exact iteration
                        # count, so no partially consumed BD counter is replayed.
                        tail = next(op.tap.sizes[0] for op in flat if op.fifo[0] == 'A') < 64
                        residents[tail].launch(specs, terminal)
                    else:
                        resident.launch(specs, terminal)
                    if phase_specs:
                        phase_source.fence()
                    previous.update(latest)
                    for ring in stage:
                        if ring.end in latest:
                            n = latest[ring.end]
                            ring.progress(max(0,n-dummy_objects) if ring.end[0]=='B' else n)
                elif specs:
                    if numerical_started:
                        raise ValueError('window source-only subgroup after numerical ingress needs a staged resident route')
                    if pre_specs:
                        raise ValueError('a one-time B preload needs its wave\'s terminal drains')
                    prefill.launch(specs,range(len(specs)))
            if not numerical_started:
                prefill.finish()
            for template in block_bank.values():
                template.finish()
            if phase_source is not None:
                phase_source.finish()
            resident.finish()
            if preload is not None:
                # The final C fences prove the preload consumed long before;
                # only its descriptor lease is released here.
                preload.finish()
            if epi_loop:
                # Once per stage: final stats prove every numerical transfer done.
                # The K3 data path uses 23/24 even memtile BDs; free before done markers.
                if any(final_bounds.get(('C', col)) != tiles[col] for col in range(cw.COLS)):
                    raise ValueError('K3 must drain all stats before worker completion')
                dma.free_synced(stage_tasks)
                stage_tasks.clear()

        def emit_counted_sigmoid(tensors):
            from dma_program import ResidentDmaWave

            slab = mc.frame('sigmoid_b')
            mem = array.memory[0]
            for i,value in ((12,1), (13,0)):
                npu_write32(address=lock_value_address(0,1,i), value=value)
            receive = dma.configure(mem.tile,D.S2MM,5,[frame(mem.arena,slab.frame.frame_bytes,slab.offset,
                                     DmaLocks(mem.locks[12],mem.locks[13]))])
            source = shim_task(counted_sigmoid.coefficient,tensors,input_token=True,configure=dma.configure)
            dma.start(receive,source)
            # This token frees the shim BD. Actual memtile readiness is
            # enforced independently by the broadcast ring's lock.
            dma.retire_sources((source,))
            stage_tasks.append(receive)
            resident = ResidentDmaWave(dma)
            for start,count,group in counted_sigmoid.batches():
                latest = planned_bounds[group]
                for ring in stage:
                    ring.ensure(latest[ring.end])
                specs, drains = [], []
                for col, entries in enumerate(counted_sigmoid.columns):
                    incoming, outgoing = [], []
                    for entry in entries:
                        target = tensors[entry.port]
                        dims = ((count,entry.advance),*entry.dimensions) if count > 1 else entry.dimensions
                        f = frame(target.data, int(np.prod([n for n,_ in entry.dimensions])),
                                  target.origin+entry.offset+start*entry.advance, dims=dims)
                        (outgoing if entry.direction == 'drain' else incoming).append(f)
                    shim = array.shims[col]
                    drains.append(len(specs))
                    specs.extend(((shim,D.S2MM,0,tuple(outgoing),count-1,True),
                                  (shim,D.MM2S,0,tuple(incoming),count-1,False)))
                resident.launch(specs,drains)
                for ring in stage:
                    n = latest[ring.end]
                    ring.progress(max(0,n-dummy_objects) if ring.end[0]=='B' else n)
            resident.finish()

        tensors = {"x": buffers.x, "b": buffers.b, "c": buffers.c, "xe": buffers.xe, "s": buffers.s, "carry": buffers.carry}
        # The tile's free lock counts parts; valid only while drained.
        for column in range(cw.COLS):
            for row in range(cw.ROWS):
                npu_write32(address=lock_value_address(column, row + 2, 4), value=PARTS)
                if exports:  # one free export slot, nothing to drain yet
                    npu_write32(address=lock_value_address(column, row + 2, PART_FREE_LOCK), value=1)
                    npu_write32(address=lock_value_address(column, row + 2, PART_FULL_LOCK), value=0)
        # Copy input 5 counts whole slots, object input 5 counts four
        # row parts. The previous stage's completion markers prove both
        # paths drained before their free-count interpretation changes.
        for column in range(cw.COLS):
            npu_write32(address=lock_value_address(column, 1, 10), value=4 if sum_ingress or epi_objects else 2 if copies[column] else 8)
        # Parameter packing and the optimizer leave the memory-tile output
        # free counts at their own depth (2). A count above this ring's
        # depth lets a fast core (copy, sum) refill the slot before the shim
        # drain has read it: intermittent wrong rows. Restore it while drained.
        memory_out_depth = mc.frame("out").frame.depth
        for column in range(cw.COLS):
            for row in range(cw.ROWS):
                npu_write32(address=lock_value_address(column, 1, 2 + 2 * row), value=memory_out_depth)
        if raster or wide_pair or epi_pair or epi_wide_k:
            for column in range(cw.COLS):
                npu_write32(address=lock_value_address(column, 1, 0), value=4 if raster or wide_pair else 4*x_windows)
        uses_objects=bool(objects and not all(copies))
        if uses_objects:
            dma.begin_object_route('window')
        if not phased or phase_params is not None:
            for column in range(cw.COLS):
                for row, binding in enumerate(array.cores[column]):
                    fields = dict(schedule.params[row*cw.COLS+column])
                    if blocks and has_phase_pool and not has_est:
                        fields[cw.RTP_PCH] *= blocks
                    if phase_params is not None:
                        fields.update({cw.RTP_QCH: phase_params[0], cw.RTP_PU: phase_params[1], cw.RTP_EPI: 1})
                    for index,value in fields.items():
                        binding.parameters[index] = value
            for column in range(cw.COLS):
                for row in range(cw.ROWS):
                    npu_write32(address=lock_value_address(column, row + 2, 6), value=1)
        stage = [t for column in range(cw.COLS) for t in column_stage(column, windows[column], tiles[column], objects, copies[column])]
        stage_tasks = [t for channel in stage for t in channel.tasks]
        if epi_loop:
            for i, value in ((12, 1), (13, 0), (14, 1), (15, 0)):
                npu_write32(address=lock_value_address(0, 1, i), value=value)
        elif epi_objects:
            memory = array.memory[0]
            for i, value in ((12, 1), (13, 0)):
                npu_write32(address=lock_value_address(0, 1, i), value=value)
            prepare_pre = dma.configure_ring if repeated_phase else dma.configure
            pre = prepare_pre(memory.tile, D.S2MM, 5,
                [frame(memory.arena, epi_objects*OBJ, slab.offset, DmaLocks(memory.locks[12], memory.locks[13]))])
            # Start before ANY Xe receiver. Channel 5's in-order task FIFO
            # guarantees the B BD completes before the first Xe BD acquires
            # its own slot; both shim channel-1 tasks follow the same order.
            if not repeated_phase:
                dma.start(pre)
            stage_tasks.append(pre)
        def emit_staged_inputs():
            from collections import Counter
            from dma_program import ResidentDmaWave

            banks, usage = ({}, {}), (Counter(), Counter())
            phases = []
            for group, ops in closed_groups():
                side = bool(ops) and all(op.kind == 'drain' and op._rt_data == 's' for op in ops)
                block = group // group_span if blocks else 0
                bank, used = banks[side], usage[side]
                if not blocks and phases and phases[-1][0] and not side:
                    raise ValueError('staged window side drains must follow all numerical waves')
                multiplicity, queue = Counter(), Counter()
                work = []
                for op in ops:
                    def capture(t,d,ch,f,*,repeat_count=0,issue_token=False):
                        return t,d,ch,tuple(f),repeat_count,issue_token

                    # Fence both sides of each split. Keep the same token bit
                    # on the common A chain in the prefix and productive half.
                    spec = shim_task(op,tensors,input_token=True,configure=capture)
                    tile, direction, channel, frames, repeat, token = spec
                    end = tile.col.value, direction, channel
                    # The canonical template geometry: launch() compares this same signature.
                    shape = ResidentDmaWave.fixed_signature((spec,), (0,))
                    key = shape, multiplicity[shape]
                    multiplicity[shape] += 1
                    queue[end] += 1
                    if key not in bank:
                        if block:
                            raise ValueError('staged window block replay changes template geometry after block zero')
                        bank[key] = ResidentDmaWave(dma)
                        used[end[0]] += len(frames)
                    resident = bank[key]
                    if any(resident._patch(f)[1] % 4 for f in frames):
                        raise ValueError('staged window ingress needs word-aligned shim addresses')
                    work.append((op.kind == 'drain', resident, spec))
                if max(queue.values(), default=0) > 4:
                    raise ValueError('staged window ingress exceeds the four-entry shim queue')
                phases.append((side, group, work, block))
            if blocks:
                # Inside one block, no numerical wave may follow its side drains (several
                # terminal side groups are allowed); side drains of a block precede the next block's C.
                closed = set()
                for side, _, _, block in phases:
                    if block in closed and not side:
                        raise ValueError('block replay numerical waves must precede that block\'s side drains')
                    if side:
                        closed.add(block)
            for used in usage:
                if max(used.values(), default=0) > 16:
                    raise ValueError(f'staged window ingress exceeds the 16-BD shim bank: {dict(used)}')
            if blocks:
                # Replayed blocks reuse every key, so numerical and side banks stay live together.
                live = usage[0] + usage[1]
                if max(live.values(), default=0) > 16:
                    raise ValueError(f'staged window ingress and side drains exceed the 16-BD shim bank: {dict(live)}')

            # A_PART = 8 / BDs-per-chunk; each split uses ceil(K / A_PART)
            # parts, with two group phases per narrow C tile. A full prefix
            # costs 8 BDs on each shim, so two independent prefixes plus the
            # B/C BDs cannot fit the 16-BD bank. Fence before repatching A.
            retired = False
            # Prefix groups feed the same live tile; an input token cannot
            # retire their core rings. Queue the demand through the next
            # productive drain as a single set of counted ring passes,
            # instead of using one queue entry per prefix.
            horizons=[]
            horizon={}
            for _,group,work,_ in reversed(phases):
                if any(drains for drains,_,_ in work) or not horizon:
                    horizon=planned_bounds[group]
                horizons.append(horizon)
            for (side,group,work,block),horizon in zip(phases,reversed(horizons),strict=True):
                if side and not retired and not blocks:
                    # Single fenced swap after the last numerical drain frees
                    # the shim bank for statistics (one descriptor per column).
                    for resident in banks[0].values():
                        resident.finish()
                    retired = True
                remap = block_operand_remap(block)
                latest = planned_bounds[group]
                for ring in stage:
                    if ring.end in horizon:
                        ring.ensure(horizon[ring.end])
                # Arm all drains before input pushes; wait only after *all*
                # feeds are queued because the core consumes B and A together.
                work.sort(key=lambda entry: not entry[0])
                for _, resident, spec in work:
                    # Initial BDs use physical windows. Subsequent address
                    # patches have I32 offsets even within the first block;
                    # use its native logical views when a prefix advances.
                    patch=remap
                    if resident.tasks:
                        patch=block_operand_remap(block,include_base=True) if blocks else wide_physical_remap
                    resident.launch((spec,),(0,),synchronize=False,remap=patch)
                for _, resident, _ in reversed(work):
                    resident.fence()
                if work and work[0][0]:
                    for ring in stage:
                        if ring.end in latest:
                            n = latest[ring.end]
                            ring.progress(max(0,n-dummy_objects) if ring.end[0]=='B' else n)
            finished = (*banks[0].values(), *banks[1].values()) if blocks else banks[retired].values()
            for resident in finished:
                resident.finish()

        if phased:
            from dma_program import ResidentDmaWave
            src = ResidentDmaWave(dma)
            data = tuple(ResidentDmaWave(dma) for _ in range(2))
            # K is split by the two-chunk memtile slab. Every middle phase
            # replays the same standing role and is fenced by its C drains.
            for j, phase in enumerate((buffers,*repeats)):
                phase_tensors = {k:getattr(phase,k) for k in ('x','b','c','xe','s','carry')}
                if repeated_phase:
                    dma.queue_ring(pre,1)
                launch = []
                def capture(t,d,ch,f,*,repeat_count=0,issue_token=False):
                    launch.append((t,d,ch,tuple(f),repeat_count,issue_token))
                shim_task(preload[0],phase_tensors,input_token=True,configure=capture)
                src.launch(launch,(0,))
                if repeated_phase:
                    dma.ring_progress(pre,j+1)
                emit_waves(phase_tensors,data)
                if repeated_phase:
                    for ring in stage:
                        ring.next_phase()
            src.finish()
            for template in data:
                template.finish()
        elif any(copies):
            from dma_program import ResidentDmaWave
            counts = {}
            state = None
            for group, ops in closed_groups():
                if state is None:
                    state = {'banks': {}, 'boundary': ResidentDmaWave(dma), 'boundary_shape': None}
                copy_group(ops, tensors, counts, stage, state, group // group_span if blocks else 0)
                if not blocks:
                    for resident in (*state['banks'].values(), state['boundary']):
                        resident.finish()
                    state = None
            if state is not None:
                for resident in (*state['banks'].values(), state['boundary']):
                    resident.finish()
        elif counted_sigmoid:
            emit_counted_sigmoid(tensors)
        elif any(op.kind=='fill' and op.wait for op in schedule.ops):
            emit_staged_inputs()
        else:
            emit_waves(tensors)
        if phased and not phase_tail:
            # All intermediate numerical drains were consumed; the worker
            # remains in its phase loop, waiting on the next carry/X input.
            dma.free_synced(stage_tasks)
        elif complete is None:
            markers, drains = completion_tasks(buffers.s.data)
            dma.start(*markers)
            dma.retire_drained(markers + stage_tasks, drains)
        else:
            # The program owns the barrier and must cover the worker's entire
            # tail before it retires these standing descriptors.
            complete(stage_tasks)
        if uses_objects:
            dma.end_object_route('window')

    return WindowStream(stream, schedule, placement, (windows, tiles, objects, copies),
                        (schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, S_TYPE), completion_binding, emit)
