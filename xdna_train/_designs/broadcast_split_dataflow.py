"""One compatible data path for column broadcasts, per-row splits and objects.

Per column, core input 0 takes packets from its memory tile: one broadcast ID
for a frame every row reads (dW's window) and one ID per row for frames each
row reads alone (convolution windows, dW's dY slices, optimizer state). Core
input 1 takes the object broadcast from memory tile (0, 1) to all 32 cores
(window-engine weights and parameters): one shim read feeds every core.
Outputs return through the core's memory tile. The builder owns buffers,
locks and routes, not engine arithmetic or scheduling. Five one-hot packet IDs
are a verified workaround for the pinned v1.3.4 router. This is one data-path
profile, not a promise that every engine can use it.
"""
from __future__ import annotations
from dataclasses import dataclass

from dma_resources import DmaChannel, DmaDirection
from stage_storage import StoragePlan, require_integer


PACKET_BROADCAST = 2
PACKET_ROWS = (4, 1, 8, 16)
# Memory-tile input locks count row parts, not whole groups: each split row
# acquires and releases one part, a group fill or broadcast four. A zero-count
# acquire would wait for the lock to equal zero (see `DmaLocks`).
INPUT_PARTS = len(PACKET_ROWS)
OBJECT_COLUMN = 0
DMA_ZERO_BYTES = 4096


def create_broadcast_split_array(core_storage: StoragePlan, memory_storage: StoragePlan, *,
                                 input_depth: int, second_depth: int, output_depth: int,
                                 parameter_count: int = 4, dma_zero: bool = False,
                                 depthwise_partials: bool = False):
    import numpy as np
    from aie.dialects.aie import WireBundle, buffer, flow, lock, packetflow, tile

    for depth in (input_depth, second_depth, output_depth):
        require_integer(depth, "buffer depth")
        if depth > 63:
            raise ValueError("buffer depth exceeds a lock counter")
    require_integer(parameter_count, "parameter count")
    if max(input_depth, second_depth) * INPUT_PARTS > 63:
        raise ValueError("input row parts exceed a lock counter")
    if (not isinstance(core_storage, StoragePlan) or core_storage.required_bytes > 65536
            or core_storage.stack_bytes == 0 or core_storage.persistent_bytes < 32 + 4 * parameter_count):
        raise ValueError("core storage needs a stack, cursors and parameters within 64 KiB")
    zero_bytes = DMA_ZERO_BYTES if dma_zero else 0
    if not isinstance(memory_storage, StoragePlan) or memory_storage.required_bytes > 524288-zero_bytes:
        raise ValueError("memory-tile storage exceeds 512 KiB including the DMA zero source")
    shims, memory, cores = [], [], []
    for column in range(8):
        shim, mt = tile(column, 0), tile(column, 1)
        shims.append(shim)
        mt_arena = buffer(mt, np.ndarray[(memory_storage.arena_bytes,), np.dtype[np.int8]],
                          name=f"memory_arena_{column}", address=memory_storage.arena_offset)
        ml = tuple(lock(mt, lock_id=i, init=input_depth * INPUT_PARTS if i == 0 else second_depth * INPUT_PARTS if i == 10
                        else output_depth if i in (2, 4, 6, 8) else 0) for i in range(12))
        zeros = None
        if dma_zero:
            # Keep immutable CDO data above 128 KiB (the bandwidth probe
            # saw repeated-dispatch corruption at the bottom of the tile).
            zeros = buffer(mt, np.ndarray[(zero_bytes,), np.dtype[np.int8]],
                           name=f"memory_zero_{column}", address=524288-zero_bytes,
                           initial_value=np.zeros(zero_bytes,np.int8))
        partials = (lock(mt, lock_id=16, init=1), lock(mt, lock_id=17, init=0)) if depthwise_partials else None
        memory.append(MemoryBinding(mt, mt_arena, ml, zeros, partials))
        col_cores = []
        for row in range(4):
            ct = tile(column, row + 2)
            arena = buffer(ct, np.ndarray[(core_storage.arena_bytes,), np.dtype[np.int8]],
                           name=f"core_arena_{column}_{row}", address=core_storage.arena_offset)
            cursors = buffer(ct, np.ndarray[(3,), np.dtype[np.int32]], initial_value=np.zeros(3, np.int32),
                             name=f"cursors_{column}_{row}", address=core_storage.stack_bytes)
            locks = tuple(lock(ct, lock_id=i, init=input_depth if i == 0 else second_depth if i == 2
                               else output_depth if i == 4 else 0) for i in range(7))
            # AIE2P aligned buffers need a 32-byte base, including small RTPs.
            parameters = buffer(ct, np.ndarray[(parameter_count,), np.dtype[np.int32]],
                                initial_value=np.zeros(parameter_count, np.int32), use_write_rtp=True,
                                name=f"parameters_{column}_{row}", address=core_storage.stack_bytes + 32)
            col_cores.append(CoreBinding(ct, arena, cursors, parameters, locks))
        cores.append(tuple(col_cores))
        flow(shim, WireBundle.DMA, 0, mt, WireBundle.DMA, 4)
        flow(shim, WireBundle.DMA, 1, mt, WireBundle.DMA, 5)
        flow(mt, WireBundle.DMA, 1, shim, WireBundle.DMA, 0)
        packetflow(PACKET_BROADCAST, mt, WireBundle.DMA, 0,
                   [{"dest": c.tile, "port": WireBundle.DMA, "channel": 0} for c in col_cores],
                   keep_pkt_header=False)
        for row, ct in enumerate(col_cores):
            packetflow(PACKET_ROWS[row], mt, WireBundle.DMA, 0,
                       {"dest": ct.tile, "port": WireBundle.DMA, "channel": 0}, keep_pkt_header=False)
            flow(ct.tile, WireBundle.DMA, 0, mt, WireBundle.DMA, row)
    for column in range(8):
        for core in cores[column]:
            flow(memory[OBJECT_COLUMN].tile, WireBundle.DMA, 2, core.tile, WireBundle.DMA, 1)
    return BroadcastSplitArray(tuple(shims), tuple(memory), tuple(cores))


def lock_value_address(column, row, lock_id):
    DmaChannel(column, row, DmaDirection.S2MM, 0)
    require_integer(lock_id, "lock ID", minimum=0)
    if lock_id >= (64 if row == 1 else 16):
        raise ValueError("lock ID exceeds this tile's lock bank")
    local = 0xC0000 if row == 1 else 0x14000 if row == 0 else 0x1F000
    return (column << 25) | (row << 20) | (local + 16 * lock_id)


@dataclass(frozen=True)
class CoreBinding:
    tile: object
    arena: object
    cursors: object
    parameters: object
    # input free/full, second input free/full, output free/full, dispatch ready
    locks: tuple


@dataclass(frozen=True)
class MemoryBinding:
    tile: object
    arena: object
    # input free/full, four output free/full pairs, second input free/full.
    # Both inputs count row parts (INPUT_PARTS per group).
    locks: tuple
    zero: object = None
    partial_locks: tuple | None = None


@dataclass(frozen=True)
class BroadcastSplitArray:
    shims: tuple
    memory: tuple[MemoryBinding, ...]
    cores: tuple[tuple[CoreBinding, ...], ...]
