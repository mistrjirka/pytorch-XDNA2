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
from window_stage import (K, WIN, WINDOW_ELEMENTS, OBJECT_RECORDS, TILE_ELEMENTS, OBJ, WINDOW, PARTS, PART_FREE_LOCK,
                          PART_FULL_LOCK, window_storage)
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


@dataclass(frozen=True)
class WindowStream:
    options: dict
    schedule: object
    placement: WindowPlacement
    frames: tuple
    argument_types: tuple
    completion: dict
    emit: Callable


def create_window_stream(*, placement=None, **stream):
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

    if placement is None:
        window_core, window_memory, persistent = window_storage()
        placement = WindowPlacement(plan_stage_storage((window_core,), persistent_bytes=persistent),
                                    plan_stage_storage((window_memory,), persistent_bytes=0, capacity_bytes=524288))
    cc, mc = placement.core.stage("window"), placement.memory.stage("window")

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


    def frame(data, count, offset=0, locks=None, dims=None, packet=None):
        return transfers.frame(data, count, offset, locks, dims, packet)


    windows, tiles, objects, copies = frames_per_column()
    units = {"A": WINDOW_ELEMENTS, "C": TILE_ELEMENTS, "B": OBJECT_RECORDS,
             "M_IN": cw.MERGE_OBJ, "M_OUT": cw.MERGE_OBJ}
    planned_bounds = group_frame_bounds(schedule.ops, units)
    dummy_objects = dict(schedule.params[0])[cw.RTP_BDROP]
    exports = stream["exports"]

    def emit(array, dma, completed, buffers, *, complete=None, export_parts=None):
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
            for row, binding in enumerate(array.cores[column]):
                ie, iff, de, df, oe, of, _ = binding.locks
                tasks += slot_tasks(("A", column), binding.tile, D.S2MM, 0, windows, inp.frame.depth, lambda slot, b=binding, ie=ie, iff=iff: [
                    frame(b.arena, WINDOW, inp.slot_offset(slot), DmaLocks(ie, iff), window_dims)])
                tasks += slot_tasks(("B", 0), binding.tile, D.S2MM, 1, objects, second.frame.depth, lambda slot, b=binding, de=de, df=df: [
                    frame(b.arena, OBJ, second.slot_offset(slot), DmaLocks(de, df))])
                if exports:
                    # Each export tile leaves as 16 row-major 512-value parts
                    # through the one export slot (window_output.py).
                    free, full = export_parts[column, row]
                    part = cc.frame("export_part")
                    tasks += slot_tasks(("C", column), binding.tile, D.MM2S, 0, tiles, 1,
                        lambda slot, binding=binding, free=free, full=full, part=part: [
                            frame(binding.arena, 1024, part.offset, DmaLocks(full, free))], factor=PARTS)
                    continue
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
                        slices = {kind: tap_slice(tensors[op._rt_data].data, op.tap,
                                                 offsets[column] * cw.MERGE_OBJ, (offsets[column] + n) * cw.MERGE_OBJ,
                                                 tensors[op._rt_data].origin)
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
            return worker_completion(dma, array, cc, mc, completed, completion, COMPLETION_BASE, element_bytes=2)


        def shim_task(op, tensors):
            """One schedule fill/drain as a shim task of the profile's channels."""
            kind, column = op.fifo
            shim = array.shims[column]
            direction, channel = {"A": (D.MM2S, 0), "B": (D.MM2S, 1), "C": (D.S2MM, 0),
                                  "M_IN": (D.MM2S, 1), "M_OUT": (D.S2MM, 1)}[kind]

            def bd(target, tap, whole):
                sizes, strides = list(tap.sizes), list(tap.strides)
                n = int(np.prod(sizes[1:])) if whole else int(np.prod(sizes[-3:]))
                return frame(target.data, n, target.origin + int(tap.offset), dims=list(zip(sizes, strides)))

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


        tensors = {"x": buffers.x, "b": buffers.b, "c": buffers.c, "xe": buffers.xe, "s": buffers.s}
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
        if complete is None:
            markers, drains = completion_tasks(buffers.s.data)
            dma.start(*markers)
            dma.retire_drained(markers + stage_tasks, drains)
        else:
            # The program owns the barrier and must cover the worker's entire
            # tail before it retires these standing descriptors.
            complete(stage_tasks)

    return WindowStream(stream, schedule, placement, (windows, tiles, objects, copies),
                        (schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, S_TYPE), completion_binding, emit)
