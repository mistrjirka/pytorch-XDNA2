"""Worker-tail barriers on the shared broadcast/split data path.

A numerical drain does not cover dummy reads or late runtime-parameter loads.
Each core releases its done lock after returning from its stage. Gather one
four-byte marker per core before the next stage changes parameters or storage.
"""
from dma_program import DmaLocks
from split_transfers import frame


def worker_completion_specs(array, core_layout, memory_layout, done, destination, offset, *, element_bytes):
    from aie.dialects.aie import DMAChannelDir as D

    if element_bytes not in (1, 2, 4):
        raise ValueError("worker markers need a one-, two- or four-byte destination element")
    core_out, memory_out = core_layout.frame("out"), memory_layout.frame("out")
    if core_out.frame.frame_bytes < 4:
        raise ValueError("worker marker source needs at least four bytes")
    for column, cores in enumerate(array.cores):
        if not cores or memory_out.frame.frame_bytes % len(cores) or memory_out.frame.frame_bytes // len(cores) < 4:
            raise ValueError("worker markers need a complete memory-tile row per core")
        if any((column, row) not in done for row in range(len(cores))):
            raise ValueError("worker marker needs every core's completion lock")
    tasks, drains, preceding = [], [], 0
    for column, cores in enumerate(array.cores):
        memory, ml = array.memory[column], array.memory[column].locks
        row_bytes = memory_out.frame.frame_bytes // len(cores)
        for row, binding in enumerate(cores):
            lock = done[column, row]
            tasks.append((binding.tile, D.MM2S, 0, (
                frame(binding.arena, 4, core_out.offset, DmaLocks(lock, lock, 1, 0)),), 0, False))
            tasks.append((memory.tile, D.S2MM, row, (
                frame(memory.arena, 4, memory_out.offset + row * row_bytes,
                      DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row])),), 0, False))
        tasks.append((memory.tile, D.MM2S, 1, tuple(
            frame(memory.arena, 4, memory_out.offset + row * row_bytes,
                  DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row])) for row in range(len(cores))), 0, False))
        drains.append(len(tasks))
        tasks.append((array.shims[column], D.S2MM, 0, (
            frame(destination, len(cores) * 4 // element_bytes, offset + preceding * 4 // element_bytes),), 0, True))
        preceding += len(cores)
    return tasks, drains


def worker_completion(dma, array, core_layout, memory_layout, done, destination, offset, *, element_bytes):
    specs, terminal = worker_completion_specs(array, core_layout, memory_layout, done, destination, offset,
                                               element_bytes=element_bytes)
    tasks = [dma.configure(tile, direction, channel, frames, repeat_count=repeat, issue_token=token)
             for tile, direction, channel, frames, repeat, token in specs]
    return tasks, [tasks[i] for i in terminal]
