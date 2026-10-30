"""Finite stage transfers on the broadcast/split data path.

Each helper returns scheduled DMA tasks for one stage. Chains are finite:
full slot rings plus a tail, never a channel reset on live storage. The
caller starts them with the shim tasks and retires them with the stage's
terminal drains (`ProgramDma.retire_drained`).
"""
from broadcast_split_dataflow import INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS
from dma_program import DmaFrame, DmaLocks


def frame(data, count, offset=0, locks=None, dims=None, packet=None):
    return DmaFrame(data, count, offset, packet, locks, tuple(dims) if dims else None)


def finite_slots(dma, tile, direction, channel, count, depth, slot_frames):
    """Chains over `count` slot uses: full rings plus a tail.

    `slot_frames(slot)` lists one slot use's frames (several for a split or
    interleaved inputs). Every ring starts at slot 0, so the core cursor must
    be reset to slot 0 with these chains.
    """
    whole, tail = divmod(count, depth)
    result = []
    if whole:
        result.append(dma.configure(tile, direction, channel,
                                    [f for slot in range(depth) for f in slot_frames(slot)],
                                    repeat_count=whole - 1))
    if tail:
        result.append(dma.configure(tile, direction, channel,
                                    [f for slot in range(tail) for f in slot_frames(slot)]))
    return result


def _core_inputs(cores, layout, input_dims, second_dims):
    """Per core: (tile, input depth, one slot use's frames on core input 0)."""
    inp = layout.frame("in")
    second = layout.frame("second") if second_dims else None
    result = []
    for binding in cores:
        ie, iff, de, df, _, _, _ = binding.locks

        def slot_frames(slot, binding=binding, ie=ie, iff=iff, de=de, df=df):
            frames = [frame(binding.arena, inp.frame.frame_bytes, inp.slot_offset(slot), DmaLocks(ie, iff), input_dims)]
            if second is not None:
                frames.append(frame(binding.arena, second.frame.frame_bytes, second.slot_offset(slot),
                                    DmaLocks(de, df), second_dims))
            return frames
        result.append((binding.tile, inp.frame.depth, slot_frames))
    return result


def _memory_inputs(memory, layout, split, second_slices):
    """Per memory-tile input channel: (direction, channel, depth, slot frames)."""
    from aie.dialects.aie import DMAChannelDir as D

    arena, ml = memory.arena, memory.locks
    inp = layout.frame("in")
    part = inp.frame.frame_bytes // INPUT_PARTS
    channels = [(D.S2MM, 4, inp.frame.depth, lambda slot: [
        frame(arena, inp.frame.frame_bytes, inp.slot_offset(slot), DmaLocks(ml[0], ml[1], INPUT_PARTS, INPUT_PARTS))])]
    if split:
        channels.append((D.MM2S, 0, inp.frame.depth, lambda slot: [
            frame(arena, part, inp.slot_offset(slot) + row * part, DmaLocks(ml[1], ml[0]),
                  packet=(0, PACKET_ROWS[row])) for row in range(4)]))
        return channels
    second = layout.frame("second") if second_slices else None
    if second is not None:
        channels.append((D.S2MM, 5, second.frame.depth, lambda slot: [
            frame(arena, second.frame.frame_bytes, second.slot_offset(slot),
                  DmaLocks(ml[10], ml[11], INPUT_PARTS, INPUT_PARTS))]))

    def sends(slot):
        frames = [frame(arena, inp.frame.frame_bytes, inp.slot_offset(slot),
                        DmaLocks(ml[1], ml[0], INPUT_PARTS, INPUT_PARTS), packet=(0, PACKET_BROADCAST))]
        if second is not None:
            for row in range(4):
                offset, dims, length = second_slices(row)
                frames.append(frame(arena, length, second.slot_offset(slot) + offset, DmaLocks(ml[11], ml[10]),
                                    dims, packet=(0, PACKET_ROWS[row])))
        return frames
    channels.append((D.MM2S, 0, inp.frame.depth, sends))
    return channels


def core_outputs(dma, cores, layout, outgoing, *, output_bytes=None):
    from aie.dialects.aie import DMAChannelDir as D

    out = layout.frame("out")
    sent = output_bytes or out.frame.frame_bytes
    tasks = []
    for binding in cores:
        _, _, _, _, oe, of, _ = binding.locks
        tasks += finite_slots(dma, binding.tile, D.MM2S, 0, outgoing, out.frame.depth,
                              lambda slot, binding=binding, oe=oe, of=of: [
                                  frame(binding.arena, sent, out.slot_offset(slot), DmaLocks(of, oe))])
    return tasks


def memory_outputs(dma, memory, layout, outgoing, *, output_bytes=None):
    from aie.dialects.aie import DMAChannelDir as D

    arena, ml = memory.arena, memory.locks
    out = layout.frame("out")
    row_bytes = out.frame.frame_bytes // 4
    sent = output_bytes or row_bytes
    tasks = []
    for row in range(4):
        tasks += finite_slots(dma, memory.tile, D.S2MM, row, outgoing, out.frame.depth, lambda slot, row=row: [
            frame(arena, sent, out.slot_offset(slot) + row * row_bytes, DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))])
    tasks += finite_slots(dma, memory.tile, D.MM2S, 1, outgoing, out.frame.depth, lambda slot: [
        frame(arena, sent, out.slot_offset(slot) + row * row_bytes, DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row]))
        for row in range(4)])
    return tasks


def core_transfers(dma, cores, layout, incoming, outgoing, *, input_dims=None, second_dims=None,
                   output_bytes=None):
    """Core input 0 takes each slot's frame, then its second-input frame if any.

    `output_bytes` sends a prefix of each output frame (a stage that fills
    only part of a shared slot).
    """
    from aie.dialects.aie import DMAChannelDir as D

    tasks = []
    for tile, depth, slot_frames in _core_inputs(cores, layout, input_dims, second_dims):
        tasks += finite_slots(dma, tile, D.S2MM, 0, incoming, depth, slot_frames)
    return tasks + core_outputs(dma, cores, layout, outgoing, output_bytes=output_bytes)


def memory_transfers(dma, memory, layout, incoming, outgoing, *, split, second_slices=None, output_bytes=None):
    """Memory-tile side of one stage: input fill, per-core send, gather.

    `split`: each core reads its own quarter of the input group, else every
    core reads the whole group (a broadcast). `second_slices(row)` gives a
    row's (offset, dims, length) inside the second-input slot, sent after the
    window.
    """
    tasks = []
    for direction, channel, depth, slot_frames in _memory_inputs(memory, layout, split, second_slices):
        tasks += finite_slots(dma, memory.tile, direction, channel, incoming, depth, slot_frames)
    return tasks + memory_outputs(dma, memory, layout, outgoing, output_bytes=output_bytes)


def input_rings(dma, cores, memory, layout, *, split, input_dims=None, second_dims=None, second_slices=None,
                core_layout=None):
    """Standing rings for a column's input side, for stages too long for
    finite tasks. Queue them with `ProgramDma.queue_ring` in whole slot
    rings (one pass = every slot once). `layout` is the memory tile's stage
    layout, `core_layout` the cores' (the same stage of the core plan)."""
    from aie.dialects.aie import DMAChannelDir as D

    rings = []
    for tile, depth, slot_frames in _core_inputs(cores, core_layout or layout, input_dims, second_dims):
        rings.append(dma.configure_ring(tile, D.S2MM, 0, [f for slot in range(depth) for f in slot_frames(slot)]))
    for direction, channel, depth, slot_frames in _memory_inputs(memory, layout, split, second_slices):
        rings.append(dma.configure_ring(memory.tile, direction, channel,
                                        [f for slot in range(depth) for f in slot_frames(slot)]))
    return rings


def output_depth(array, depth, columns=range(8)):
    """Set every output free count for the next stage's depth.

    Only valid after a complete drain: every free lock then holds its old depth.
    """
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import lock_value_address

    for column in columns:
        for row in range(4):
            npu_write32(address=lock_value_address(column, row + 2, 4), value=depth)
            npu_write32(address=lock_value_address(column, 1, 2 + 2 * row), value=depth)


def start_dispatch(array, values, columns=range(8)):
    """Write each core's stage parameters, then release its dispatch lock.

    `values(column, row)` lists the parameters. The core reads them all after
    acquiring the dispatch lock and before acquiring any output frame.
    """
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import lock_value_address

    for column in columns:
        for row, binding in enumerate(array.cores[column]):
            for index, value in enumerate(values(column, row)):
                binding.parameters[index] = value
            npu_write32(address=lock_value_address(column, row + 2, 6), value=1)
