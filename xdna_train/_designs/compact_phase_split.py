"""K4 transposed dX split with a compact dW publication in the same pass."""
from dataclasses import dataclass
from pathlib import Path

NAME = 'compact_phase_split'
COLUMNS = 8
ROWS = 4
MAX_WIDTH = 128
SOURCE_PITCH, PADDED_PITCH, COMPACT_PITCH = 64, 256, 64  # BF16 elements
INPUT_BYTES = MAX_WIDTH * 8  # C3 and one zero lane, one top or bottom row
PREFIX_BYTES = MAX_WIDTH // 2 * 32
OUTPUT_BYTES = 2 * PREFIX_BYTES


@dataclass(frozen=True)
class CompactPhaseSplit:
    batch: int
    height: int
    width: int
    source_pitch: int = SOURCE_PITCH

    def __post_init__(self):
        if (self.source_pitch not in (4, SOURCE_PITCH) or
                not 0 < self.batch <= COLUMNS * 64 or self.batch % COLUMNS or
                self.height <= 0 or self.height % (2 * ROWS) or
                not 0 < self.width <= MAX_WIDTH or self.width % 2 or self.visits > 1024):
            raise ValueError('compact phase split requires whole row waves on 32 workers')
        from program_catalogue import STREAM_ABI
        image = max(self.source_image_bytes, self.padded_image_bytes)
        # The fourth shim dimension holds the repeated image stride in words.
        if image // 4 > (1 << 20) or self.batch * image > STREAM_ABI['completion']['region_bytes']:
            raise ValueError('compact phase split raster exceeds its shim address region')

    @property
    def visits(self):
        return (self.batch // COLUMNS) * (self.height // (2 * ROWS))

    @property
    def source_image_bytes(self):
        return (self.height + 2) * (self.width + 2) * self.source_pitch * 2

    @property
    def padded_image_bytes(self):
        return (self.height // 2 + 2) * (self.width // 2 + 2) * PADDED_PITCH * 2

    @property
    def compact_image_bytes(self):
        return self.padded_image_bytes // (PADDED_PITCH // COMPACT_PITCH)

    @property
    def key(self):
        suffix = '' if self.source_pitch == SOURCE_PITCH else f'_s{self.source_pitch}'
        return f'compact_phase_split_b{self.batch}_h{self.height}_w{self.width}{suffix}'


def compact_phase_split_engine():
    import numpy as np
    from aie.iron.controlflow import range_
    from arena_port import ArenaPort
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType

    def bank(rows):
        return (FrameStorage('in', (rows * INPUT_BYTES,), StorageType.BYTE),
                FrameStorage('second', (rows * INPUT_BYTES,), StorageType.BYTE),
                FrameStorage('out', (rows * OUTPUT_BYTES,), StorageType.BYTE))

    def prepare():
        fn, = declare_kernels(Path(__file__).with_name('compact_phase_split_kernel.cc'), {
            'i': np.ndarray[(INPUT_BYTES,), np.dtype[np.int8]],
            'o': np.ndarray[(OUTPUT_BYTES,), np.dtype[np.int8]], 'n': np.int32}, {},
            (KernelSpec('compact_phase_split_c3', ('i', 'i', 'o', 'n'), ('-Oz',)),)).values()
        fn.resolve()

        def bind(binding, placement, _column, _row, _done):
            layout = placement.core.stage(NAME)
            ie, ir, de, dr, oe, ready, _ = binding.locks
            top = ArenaPort(binding.arena, layout.frame('in'), ir, ie, binding.cursors, 0)
            bottom = ArenaPort(binding.arena, layout.frame('second'), dr, de, binding.cursors, 1)
            out = ArenaPort(binding.arena, layout.frame('out'), oe, ready, binding.cursors, 2)

            def run():
                for port in (top, bottom, out):
                    port.reset()
                for _ in range_(binding.parameters[0]):
                    fn(top.acquire(1), bottom.acquire(1), out.acquire(1), binding.parameters[1])
                    for port in (top, bottom, out):
                        port.release(1)
            return run

        return PreparedEngine((fn,), bind)

    return ImageEngine(NAME, 'c3-dual-raster-v1', StageStorage(NAME, bank(1), 512),
                       StageStorage(NAME, bank(ROWS), 0), 64, 2, 1, prepare)


def emit_compact_phase_split(program, dma, source, padded, compact, marker, shape):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks
    from split_transfers import frame, output_depth, start_dispatch
    from program_catalogue import STREAM_ABI

    array = program.array
    program.select_engine(NAME)
    output_depth(array,1)
    cs, ms = program.placement.core.stage(NAME), program.placement.memory.stage(NAME)
    ib = shape.width * 8
    pb = shape.width // 2 * 32
    repeats = shape.batch // COLUMNS
    h, w = shape.height // 2, shape.width // 2
    source_row, padded_row, compact_row = (shape.width + 2) * shape.source_pitch * 2, (w + 2) * PADDED_PITCH * 2, (w + 2) * COMPACT_PITCH * 2
    rings, shims, sinks = [], [], []

    def stripe(mem, name):
        return mem.frame(name).offset

    for col, (shim, memory, cores) in enumerate(zip(array.shims, array.memory, array.cores, strict=True)):
        ml = memory.locks
        slots = []
        for index, (name, offset) in enumerate((('in', 0), ('second', source_row))):
            lid = (0, 10)[index]
            npu_write32(address=lock_value_address(col, 1, lid), value=1)
            free, ready = ml[lid:lid+2]
            at = stripe(ms, name)
            slots.append((at, free, ready))
            rings.append(dma.configure_ring(memory.tile, D.S2MM, 4+index,
                         (frame(memory.arena, ROWS*ib, at, DmaLocks(free, ready, 1, ROWS)),)))
            dims = ((repeats, shape.source_image_bytes), (h, 2*source_row),
                    (shape.width, shape.source_pitch*2), (8, 1))
            shims.append(dma.configure(shim, D.MM2S, index, (frame(source, h*ib,
                col*repeats*shape.source_image_bytes+offset, dims=dims),), repeat_count=repeats-1))
        rings.append(dma.configure_ring(memory.tile,D.MM2S,0,tuple(
            frame(memory.arena,ib,at+r*ib,DmaLocks(ready,free,1,int(r+1==ROWS)),packet=(0,PACKET_ROWS[r]))
            for r in range(ROWS) for at,free,ready in slots)))

        out = stripe(ms, 'out')
        for r, core in enumerate(cores):
            ie, ir, de, dr, oe, ready, _ = core.locks
            rings.append(dma.configure_ring(core.tile,D.S2MM,0,(
                frame(core.arena,ib,stripe(cs,'in'),DmaLocks(ie,ir)),
                frame(core.arena,ib,stripe(cs,'second'),DmaLocks(de,dr)))))
            rings.append(dma.configure_ring(core.tile,D.MM2S,0,(
                frame(core.arena,2*pb,stripe(cs,'out'),DmaLocks(ready,oe)),)))
            free, full = ml[2+2*r:4+2*r]
            # One staging slot, two consumers. The next core write waits
            # until *both* drains have released their share of the credit.
            npu_write32(address=lock_value_address(col,1,2+2*r),value=2)
            rings.append(dma.configure_ring(memory.tile,D.S2MM,r,(
                frame(memory.arena,2*pb,out+r*OUTPUT_BYTES,DmaLocks(free,full,2,2)),)))
        for channel, delta, target, image, row, run, stride, size in (
                (1, 0, padded, shape.padded_image_bytes, padded_row, w*4, 64*2, 8),
                (3, pb, compact, shape.compact_image_bytes, compact_row, w, 64*2, 32)):
            rings.append(dma.configure_ring(memory.tile,D.MM2S,channel,tuple(
                frame(memory.arena,pb,out+r*OUTPUT_BYTES+delta,DmaLocks(ml[3+2*r],ml[2+2*r])) for r in range(ROWS))))
            dims = ((repeats,image),(h,row),(run,stride),(size,1))
            sinks.append(dma.configure(shim,D.S2MM,0 if channel==1 else 1,
                (frame(target,h*pb,col*repeats*image,dims=dims),),repeat_count=repeats-1,issue_token=True))

    start_dispatch(array, lambda _c, _r: (shape.visits, w))
    for ring in rings:
        dma.queue_ring(ring,shape.visits)
    dma.start(*shims,*sinks)
    dma.retire_drained([*shims,*sinks],sinks)
    dma.free_synced(rings)
    # Marker drains require one credit; all two-credit slots have drained.
    output_depth(array,1)
    program.complete_stage(NAME,dma,marker,STREAM_ABI['completion']['region_bytes'],element_bytes=1)
