"""Bounded whole-sample fold/unfold; no host remap of BF16 values.

The source descriptor comes from published image rows and points at the first
logical pixel (not the start of the BO). Dense storage uses SampleRows. A
stream consumes complete frames; the worker assembles both lanes of each
word, including at odd channel/spatial boundaries.
"""
from dataclasses import dataclass, replace
from pathlib import Path

from dma_program import DmaFrame
from stage_storage import FrameStorage, StageStorage, StorageType, plan_stage_storage, require_integer

from dense_sample_order import GROUP, at, panel_groups, storage_groups

MAX_ITER = 1 << 6  # shim BD iteration field
MAX_DIM = 1023
MAX_STEP = 1 << 21  # BF16 elements per 2^20 shim words (exclusive)
SLOT_BYTES = 28416
FOLD_FIELDS = tuple('fold_worker_' + name for name in (
    'batch', 'channels', 'height', 'width', 'row_stride', 'padded_width', 'sample_stride', 'base',
    'extent', 'state_channels', 'state_pixels', 'inverse', 'image_zero'))


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class ImageRows:
    batch: int
    channels: int
    height: int
    width: int
    row_stride: int
    padded_width: int
    sample_stride: int
    base: int    # BF16 elements, relative to the image BO
    extent: int  # BF16 elements

    def __post_init__(self):
        for field in self.__dataclass_fields__:
            require_integer(getattr(self, field), field, minimum=0 if field == 'base' else 1)
        if (self.padded_width < self.width or self.row_stride < self.lanes or
                self.sample_stride < ((self.height - 1) * self.padded_width + self.width) * self.row_stride or
                (self.base | self.row_stride | self.sample_stride) & 1):
            raise ValueError('fold needs word-aligned source rows in a single channel plane')
        end = (self.base + (self.batch - 1) * self.sample_stride +
               ((self.height - 1) * self.padded_width + self.width - 1) * self.row_stride + self.lanes)
        if end > self.extent:
            raise ValueError('fold image geometry exceeds the published BO')

    @property
    def lanes(self):
        return 2 * ceil(self.channels, 2)

    @property
    def pixels(self):
        return self.height * self.width

    @property
    def values(self):
        return self.pixels * self.lanes


@dataclass(frozen=True)
class Fold:
    image: ImageRows
    state_channels: int = 0
    state_pixels: int = 0
    inverse: bool = False

    def __post_init__(self):
        require_integer(self.state_channels, 'state channels', minimum=0)
        require_integer(self.state_pixels, 'state pixels', minimum=0)
        if (bool(self.state_channels) != bool(self.state_pixels) or
                self.state_channels and self.state_channels * self.state_pixels != self.logical):
            raise ValueError('fold cannot change logical size')
        if not self.fits():
            raise ValueError('fold sample exceeds bounded worker storage')
        i = self.image
        if (max(i.height, i.width, i.lanes // 2, self.sample_lanes // 64) > MAX_DIM or
                max(i.row_stride, i.padded_width * i.row_stride) >= MAX_STEP):
            raise ValueError('fold image/sample dimensions exceed one shim BD')

    @property
    def logical(self):
        return self.image.channels * self.image.pixels

    @property
    def state_stride(self):
        return ceil(self.state_channels, 64) * 64 if self.state_channels else 0

    @property
    def sample_lanes(self):
        physical = self.state_pixels * self.state_stride if self.state_channels else self.logical
        return ceil(physical, 128) * 128

    @property
    def groups(self):
        return ceil(self.image.batch, GROUP)

    @property
    def sample_extent(self):
        return storage_groups(self.groups)*GROUP*self.sample_lanes

    def fits(self):
        # Identical input and output slot reservations in both directions.
        return max(self.image.values, self.sample_lanes) * 2 <= SLOT_BYTES

    def args(self, *, zero=False):
        i = self.image
        return (i.channels, i.pixels, i.lanes, self.sample_lanes, self.state_channels,
                self.state_pixels, self.state_stride, 2 if zero else int(self.inverse))

    def waves(self):
        # Split once per shim iteration limit, not once per sample/window.
        # An oversized *sample stride* alone forces individually based BDs.
        limit = MAX_ITER if self.image.sample_stride < MAX_STEP else 1
        p=panel_groups(self.groups)
        for g in range(0,self.groups,p):
            valid=min(p*GROUP,self.image.batch-g*GROUP)
            for r in range(0, valid, limit):
                yield g, r, min(limit, valid - r), False
            if not self.inverse:
                for r in range(valid,p*GROUP,MAX_ITER):
                    yield g,r,min(MAX_ITER,p*GROUP-r),True

    def frames(self, image, sample, group, row, count, zero):
        i = self.image
        chunks = self.sample_lanes // 64
        sample_at = at(self.groups,chunks,group,row,0)
        sample_frame = DmaFrame(sample, self.sample_lanes, sample_at, dimensions=(
            (count, 64), (1, 2), (chunks, panel_groups(self.groups)*GROUP*64), (64, 1)))
        if zero:
            return None, sample_frame
        image_at = i.base + (group * GROUP + row) * i.sample_stride
        image_frame = DmaFrame(image, i.values, image_at, dimensions=(
            (count, i.sample_stride if count > 1 else 0),
            (i.height, i.padded_width * i.row_stride), (i.width, i.row_stride), (i.lanes, 1)))
        return (sample_frame, image_frame) if self.inverse else (image_frame, sample_frame)

    def emit(self, dma, tile, mm2s, s2mm, image, sample, emit_wave):
        """Issue actual shim DMA tasks; worker binding owns locks and fences.

        emit_wave(src, dst, iterations, params) must enqueue the worker and
        retire both tasks with the terminal output token before reusing BDs.
        No submitted stage or fence per sample unless a shim stride overflows.
        """
        for group, row, count, zero in self.waves():
            src, dst = self.frames(image, sample, group, row, count, zero)
            rd = None if src is None else dma.configure(tile, mm2s, 0, [src], repeat_count=count - 1)
            wr = dma.configure(tile, s2mm, 0, [dst], repeat_count=count - 1, issue_token=True)
            emit_wave(rd, wr, count, self.args(zero=zero))


def fold_spec(options):
    if set(options) != set(FOLD_FIELDS) or any(type(v) is not int for v in options.values()):
        raise ValueError('fold worker requires independent integer image and sample geometry')
    *image, state_c, state_p, inverse, image_zero = (options[name] for name in FOLD_FIELDS)
    if (inverse, image_zero) not in ((0, 0), (1, 1)):
        raise ValueError('inverse fold requires a prezeroed image destination')
    return Fold(ImageRows(*image), state_c, state_p, bool(inverse))


def fold_key(options):
    return 'fold_worker_' + '_'.join(str(options[name]) for name in FOLD_FIELDS)


def reserve_fold_storage(core, memory):
    # Keep ordinary frame offsets. The fold overlays both existing arenas;
    # StageStorage also accounts for this span in composed images.
    def reserve(stage):
        layout = plan_stage_storage((stage,), persistent_bytes=0, capacity_bytes=524288).stage(stage.name)
        tail = 2 * SLOT_BYTES - layout.arena_bytes
        frames = stage.frames + ((FrameStorage('fold_tail', (tail,), StorageType.BYTE),) if tail > 0 else ())
        return replace(stage, frames=frames)
    return reserve(core), reserve(memory)


def fold_placements():
    from stage_storage import FramePlacement
    return (FramePlacement(FrameStorage('fold_in', (SLOT_BYTES // 2,), StorageType.BF16), 0),
            FramePlacement(FrameStorage('fold_out', (SLOT_BYTES // 2,), StorageType.BF16), SLOT_BYTES))


def bind_fold(binding, kernel):
    from arena_port import frame_view
    from window_stage import WindowPort

    ie, iff, _, _, oe, of, _ = binding.locks
    src, dst = fold_placements()
    xp = WindowPort(binding.arena, src, iff, ie, binding.cursors, 0)
    op = WindowPort(binding.arena, dst, oe, of, binding.cursors, 2)
    return lambda: emit_fold_worker(xp, op, frame_view(binding.arena, src), kernel,
                                   binding.parameters[1], tuple(binding.parameters[i] for i in range(2, 10)))


def dispatch_fold_mode(selector, fold, ordinary):
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType

    mode = arith.constant(IntegerType.get_signless(32), -2)
    branch = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, selector, mode), has_else=True)
    with InsertionPoint(branch.then_block):
        fold()
        scf.yield_([])
    with InsertionPoint(branch.else_block):
        ordinary()
        scf.yield_([])


def emit_fold_stream(program, dma, plan, src, dst, complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame, output_depth, start_dispatch

    array = program.array
    shim, core, memory = array.shims[0], array.cores[0][0], array.memory[0]
    ie, iff, _, _, oe, of, _ = core.locks
    ml = memory.locks
    mi, mo = (p.offset for p in fold_placements())
    image, sample = (dst, src) if plan.inverse else (src, dst)
    program.select_engine('window')

    phases={}
    # Schedule at most 64 image/sample iterations per wave, or one when
    # an image step cannot fit the shim's 20-bit word-stride field.
    for group,row,count,zero in plan.waves():
        rd,wr=plan.frames(image,sample,group,row,count,zero)
        phases.setdefault((count,zero,rd.dimensions if rd else (),wr.dimensions),[]).append((rd,wr))

    def phase(count, zero, waves):
        ni, no = ((plan.sample_lanes, plan.image.values) if plan.inverse else
                  (plan.image.values, plan.sample_lanes))
        ni, no = 2 * ni, 2 * no
        output_depth(array, 1)
        npu_write32(address=lock_value_address(0, 1, 0), value=1)
        start_dispatch(array, lambda col, row: (-2, count*len(waves), *plan.args(zero=zero)) if (col, row) == (0, 0) else (-2,))

        def task(tile, direction, channel, view):
            return (tile,direction,channel,(view,),count-1,False)

        tasks = []
        if not zero:
            tasks.extend((task(memory.tile, D.S2MM, 4, frame(memory.arena, ni, mi, DmaLocks(ml[0], ml[1]))),
                          task(memory.tile, D.MM2S, 0, frame(memory.arena, ni, mi, DmaLocks(ml[1], ml[0]),
                                                            packet=(0, PACKET_ROWS[0]))),
                          task(core.tile, D.S2MM, 0, frame(core.arena, ni, mi, DmaLocks(ie, iff)))))
        tasks.extend((task(core.tile, D.MM2S, 0, frame(core.arena, no, mo, DmaLocks(of, oe))),
                      task(memory.tile, D.S2MM, 0, frame(memory.arena, no, mo, DmaLocks(ml[2], ml[3]))),
                      task(memory.tile, D.MM2S, 1, frame(memory.arena, no, mo, DmaLocks(ml[3], ml[2])))))
        resident=ResidentDmaWave(dma)
        for rd,wr in waves:  # same BD template, bounded iteration waves
            shim_tasks=[(shim,D.MM2S,0,(rd,),count-1,False)] if rd is not None else []
            resident.launch([*tasks,*shim_tasks,(shim,D.S2MM,0,(wr,),count-1,True)],
                            (len(tasks)+len(shim_tasks),))
        resident.finish()
        # Every core takes the stage dispatch, including the idle cores.
        complete()

    for (count,zero,_,_),waves in phases.items():  # fixed template classes: live, zero, and their tails
        phase(count,zero,waves)


def declare_fold_kernel(in_type, out_type):
    import numpy as np
    from kernel_declarations import KernelSpec, declare_kernels

    return declare_kernels(Path(__file__).with_name('dense_sample_fold_kernel.cc'),
                           {'in': in_type, 'out': out_type, 'i32': np.int32}, {},
                           (KernelSpec('dense_sample_fold', ('in', 'out') + ('i32',) * 8, ('-Oz',)),))['dense_sample_fold']


def emit_fold_worker(src, dst, fixed_src, kernel, count, params):
    """Worker body of a fold stage; `fixed_src` is unused in zero mode."""
    from aie.dialects import arith, scf
    from aie.iron.controlflow import range_
    from aie.ir import InsertionPoint, IntegerType

    zero = arith.constant(IntegerType.get_signless(32), 2)
    for _ in range_(count):
        out = dst.acquire(1)
        branch = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, params[-1], zero), has_else=True)
        with InsertionPoint(branch.then_block):
            kernel(fixed_src, out, *params)
            scf.yield_([])
        with InsertionPoint(branch.else_block):
            inp = src.acquire(1)
            kernel(inp, out, *params)
            src.release(1)
            scf.yield_([])
        dst.release(1)
