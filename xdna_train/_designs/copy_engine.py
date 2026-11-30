"""Paired DDR DMA chains over a lock-protected memory-tile staging slot."""
from dataclasses import dataclass
from math import prod

from dma_resources import DmaChannel, DmaDirection

# Repo limits: conv3x3w_dw.py (MAX_ITER and word stride), and its
# 2 x 512 tap comment (BD dimension <= 1023 words).
MAX_DIM, MAX_ITER, MAX_STEP = 1023, 64, (1 << 20) * 4


@dataclass(frozen=True)
class CopyBlock:
    sources: tuple
    sinks: tuple
    length: int  # bytes per memtile BD execution
    iterations: int = 1


def paired_taps(source, target, axes, capacity):
    """Split inner-first byte axes into legal paired taps in transfer order.

    The two returned taps are (offset, byte length, outer-first dimensions).
    An optional fourth dimension repeats an otherwise complete transfer.
    """
    if capacity < 4 or capacity % 4:
        raise ValueError('copy frame needs a positive word-aligned capacity')
    axes = tuple(axis for axis in axes if axis[0] != 1) or ((1, 4, 4),)
    # Collapse contiguous word axes before checking ND wrap fields. Splitting
    # a flat copy by rows would otherwise spend a BD per row solely because
    # the original row width did not fit the 1023-word wrap.
    while len(axes) > 1 and axes[0][1:] == (4, 4) and axes[1][1:] == (axes[0][0]*4,)*2:
        axes = ((axes[0][0]*axes[1][0], 4, 4), *axes[2:])
    if 1 < len(axes) < 4 and axes[0][1:] == (4, 4) and axes[0][0] > MAX_DIM:
        whole = axes[0][0]
        factor = next((n for n in range(min(whole, MAX_DIM), 1, -1)
                       if whole % n == 0 and whole//n <= MAX_DIM), None)
        if factor and whole*4 <= capacity:
            axes = ((factor,4,4),(whole//factor,factor*4,factor*4),*axes[1:])

    def split(a, b, dims):
        count, ds, dt = dims[-1]
        if len(dims) == 1 and ds == dt == 4:
            # No wrap field for a contiguous BD; use iteration when it saves
            # reprogramming the same full memtile slot for a large flat span.
            whole, tail = divmod(count * 4, capacity)
            for first in range(0, whole, MAX_ITER):
                n = min(whole - first, MAX_ITER)
                step = first * capacity
                pattern = ((n, capacity), (1, 4), (1, 4), (capacity, 1)) if n > 1 else None
                # Explicit innermost wrap cannot hold more than MAX_DIM words.
                if n > 1 and capacity > MAX_DIM * 4:
                    pattern = ((n, capacity), (capacity // 2048, 2048), (1, 4), (2048, 1)) if capacity % 2048 == 0 else None
                if n > 1 and pattern is None:
                    for i in range(n):
                        off = step + i * capacity
                        yield (a + off, capacity, None), (b + off, capacity, None), 1
                else:
                    yield (a + step, capacity, pattern), (b + step, capacity, pattern), n
            if tail:
                yield (a + whole * capacity, tail, None), (b + whole * capacity, tail, None), 1
            return
        inner = dims[:-1]
        inner_bytes = 4 * prod(axis[0] for axis in inner)
        inner_ok = all(n <= MAX_DIM and max(s,t) < MAX_STEP for n,s,t in inner)
        cap = MAX_ITER if len(dims) == 4 else min(MAX_DIM, capacity // inner_bytes)
        if inner_ok and inner_bytes <= capacity and cap and max(ds,dt) < MAX_STEP:
            for first in range(0, count, cap):
                n = min(cap, count - first)
                iterations = n if len(dims) == 4 else 1
                length = inner_bytes * (1 if len(dims) == 4 else n)
                taps = []
                for offset, idx in ((a,1), (b,2)):
                    layout = tuple((axis[0], axis[idx]) for axis in reversed(inner))
                    layout = ((n, dims[-1][idx]), *layout)
                    if len(dims) == 4 and n == 1:
                        layout = layout[1:]
                    # The compiler consumes dimensions in buffer elements
                    # (bytes here); represent the contiguous word axis as bytes.
                    last_n, last_step = layout[-1]
                    if last_step != 4:
                        raise ValueError('copy pattern has no contiguous word axis')
                    layout = (*layout[:-1], (last_n * 4, 1))
                    taps.append((offset + first * dims[-1][idx], length, layout))
                yield *taps, iterations
        elif inner:
            for i in range(count):
                yield from split(a + i * ds, b + i * dt, inner)
        else:
            raise ValueError('copy pattern has no legal contiguous word axis')

    # Retain a singleton word axis when only the outer axes are nontrivial.
    if axes[0][1:] != (4,4):
        axes = ((1,4,4), *axes)
    yield from split(source, target, axes)


def emit_copy_blocks(program, dma, blocks, *, stage, reserved_shim=0, reserved_memtile=0, replay_disjoint=False):
    """One task per channel per epoch; one sink token closes each epoch.

    For N single-BD pairs, open ceil(N/P) sink epochs, where
    P = min(16-Rshim-1, (24-Rmem)//2). A sink chain of Q pairs leaves
    16-Rshim-Q source descriptors: start ceil(Q/(16-Rshim-Q)) source
    parts, retiring only MM2S between parts. Sink and memory BDs stay
    resident until the terminal S2MM token. Raw panels can use unequal BD
    counts; keep those atomic. Iteration BDs stay unchained.
    """
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import DmaFrame, DmaLocks

    # DMA-only staging lane; no compute worker participates. Non-disjoint
    # copies must retain submission order through this single staging slot.
    column = 1
    shim = program.array.shims[column]
    memory = program.array.memory[column]
    temp = program.placement.memory.stage(stage).frame('in')
    shim_limit = len(DmaChannel(column,0,DmaDirection.S2MM,1).descriptor_bank) - reserved_shim
    mem_limit = len(DmaChannel(column,1,DmaDirection.S2MM,5).descriptor_bank) - reserved_memtile

    def epochs():
        batch, used = [], 0
        for block in blocks:
            count = len(block.sources) + len(block.sinks)
            if (not block.sources or not block.sinks or count > shim_limit or mem_limit < 2
                    or not 0 < block.length <= temp.frame.frame_bytes or block.length % 4
                    or not 1 <= block.iterations <= MAX_ITER):
                raise ValueError('copy block exceeds resident DMA capacity')
            paired = len(block.sources) == len(block.sinks) == 1
            extends_pairs = not replay_disjoint and paired and batch and used == 2 * len(batch) and all(
                len(b.sources) == len(b.sinks) == 1 for b in batch)
            fits_shim = (len(batch) + 2 <= shim_limit if extends_pairs else used + count <= shim_limit)
            if batch and (not fits_shim or 2 * (len(batch) + 1) > mem_limit
                          or block.iterations != 1 or batch[0].iterations != 1):
                yield batch, False
                batch, used = [], 0
            batch.append(block)
            used += count
        if not batch:
            raise ValueError('copy needs at least one block')
        yield batch, True

    # The shared second-input lock starts with eight credits (two frames,
    # four parts each); window copies may leave two. This stage has ONE slot.
    # As in window_stream, change the interpretation only while drained.
    free = lock_value_address(column,1,10)
    npu_write32(address=free,value=1)
    if replay_disjoint:
        from dma_program import ResidentDmaWave
        # Owned raw panels only: each destination is independent, so put
        # same-geometry epochs together and refill offsets, not descriptors.
        groups={}
        for batch,_ in epochs():
            repeats=batch[0].iterations-1
            fill=tuple(DmaFrame(memory.arena,b.length,temp.offset,
                locks=DmaLocks(memory.locks[10],memory.locks[11])) for b in batch)
            read=tuple(DmaFrame(memory.arena,b.length,temp.offset,
                locks=DmaLocks(memory.locks[11],memory.locks[10])) for b in batch)
            sources=tuple(f for b in batch for f in b.sources)
            sinks=tuple(f for b in batch for f in b.sinks)
            specs=((memory.tile,D.S2MM,5,fill,repeats,False),(memory.tile,D.MM2S,3,read,repeats,False),
                   (shim,D.MM2S,1,sources,repeats,False),(shim,D.S2MM,1,sinks,repeats,True))
            signature=ResidentDmaWave.fixed_signature(specs,(3,))
            groups.setdefault(signature,[]).append(specs)
        resident=ResidentDmaWave(dma)
        for run in groups.values():
            for specs in run: resident.launch(specs,(3,))
        resident.finish()
        npu_write32(address=free,value=2*INPUT_PARTS)
        return

    # Both memory directions use odd-channel BDs 24..47 and the existing
    # 6-bit queue write in ProgramDma.start (docs/development.md).
    for batch, final in epochs():
        fill = dma.configure(memory.tile,D.S2MM,5,[DmaFrame(memory.arena,b.length,temp.offset,
            locks=DmaLocks(memory.locks[10],memory.locks[11])) for b in batch], repeat_count=batch[0].iterations-1)
        read = dma.configure(memory.tile,D.MM2S,3,[DmaFrame(memory.arena,b.length,temp.offset,
            locks=DmaLocks(memory.locks[11],memory.locks[10])) for b in batch], repeat_count=batch[0].iterations-1)
        # As in weight_update.py, a shim iteration dimension also needs a
        # repeat count in the task's queue start. Never combine it with next_bd.
        repeats = batch[0].iterations - 1
        sources = [f for b in batch for f in b.sources]
        sinks = [f for b in batch for f in b.sinks]
        dst = dma.configure(shim,D.S2MM,1,sinks,repeat_count=repeats,issue_token=True)
        slots = shim_limit - len(sinks)
        for first in range(0, len(sources), slots):
            needs_retirement = first + slots < len(sources)
            src = dma.configure(shim,D.MM2S,1,sources[first:first+slots],repeat_count=repeats,
                                issue_token=needs_retirement)
            if first == 0:
                dma.start(fill,read,dst,src)
            else:
                dma.start(src)
            if needs_retirement:
                dma.retire_sources((src,))
        tasks = (src,fill,read,dst)
        if final:
            dma.retire_drained(tasks,(dst,))
        else:
            dma.retire_copy_epoch(tasks,dst)
    npu_write32(address=free,value=2*INPUT_PARTS)


def copy_engine():
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType

    # The arena is shared with other stages, not added to their peak. It uses
    # the existing shim1 -> mem5 -> mem3 -> shim1 route and no worker code.
    core = StageStorage('copy', (FrameStorage('unused', (64,), StorageType.BYTE),), stack_bytes=1024)
    memory = StageStorage('copy', (FrameStorage('in', (128 * 1024,), StorageType.BYTE),), stack_bytes=0)
    return ImageEngine('copy','dma-v1',core,memory,0,0,1,
                       lambda: PreparedEngine((), lambda *args: lambda: None))
