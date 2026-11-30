"""Exact interleaved P/M/V fields to canonical NPU input rows."""
from dataclasses import dataclass, replace
from functools import cached_property
import struct
from math import prod

from flat_weight_pack import CHUNK, HEADER_WORDS, INPUT_WORDS, STATE_WORDS, ParameterSlice, gather_state_values
from mapped_weight_pack import state_ordinal
from parameter_pack import ParameterSourceView
from stage_storage import require_integer

VALUES = 256
REGION = 1 << 28


@dataclass(frozen=True)
class Initialize:
    pass


@dataclass(frozen=True)
class Gather:
    window: int


@dataclass(frozen=True)
class Finish:
    pass


@dataclass(frozen=True)
class GatherWindow:
    view: ParameterSourceView
    copies: tuple[ParameterSlice, ...]


@dataclass(frozen=True)
class RowTile:
    inputs: tuple[ParameterSlice, ...]
    indices: tuple[int, ...]

    def control(self):
        header=(0,)*14+(3,0)
        return struct.pack('<16i256H',*header,*self.indices)


@dataclass(frozen=True)
class FieldView:
    root_values: int
    offset: int
    sizes: tuple[int, ...]
    strides: tuple[int, ...]

    def __post_init__(self):
        require_integer(self.root_values,'root_values')
        require_integer(self.offset,'offset',minimum=0)
        if len(self.sizes)!=len(self.strides):
            raise ValueError('state field view sizes and strides differ in rank')
        for size in self.sizes:require_integer(size,'size')
        for stride in self.strides:require_integer(stride,'stride',minimum=0)
        limit=(1<<63)-1
        last=self.offset+sum((size-1)*stride for size,stride in zip(self.sizes,self.strides))
        if (self.values>limit or any(stride>limit for stride in self.strides) or last>=self.root_values or
            ((self.root_values+CHUNK-1)//CHUNK)*STATE_WORDS*2>limit):
            raise ValueError('state field view exceeds its bounded source')

    @property
    def values(self):
        return prod(self.sizes)

    def storage_index(self,logical):
        if not 0<=logical<self.values:
            raise ValueError('state field view index is outside its value')
        result=self.offset
        for size,stride in zip(reversed(self.sizes),reversed(self.strides)):
            logical,index=divmod(logical,size)
            result+=index*stride
        return result


@dataclass(frozen=True)
class SpatialPhases:
    source: FieldView
    height_factor: int
    width_factor: int
    channel_stride: int

    def __post_init__(self):
        for name in ('height_factor','width_factor','channel_stride'):
            require_integer(getattr(self,name),name)
        b,c,h,w=self.source.sizes
        if self.channel_stride<c or h%self.height_factor or w%self.width_factor:
            raise ValueError('state field phases need complete spatial groups and channel padding')
        if self.values>(1<<63)-1:
            raise ValueError('state field phase extent overflows')

    @property
    def sizes(self):
        b,c,h,w=self.source.sizes
        return (b,self.height_factor*self.width_factor*self.channel_stride,h//self.height_factor,w//self.width_factor)

    @property
    def values(self):
        b,c,h,w=self.sizes
        return b*c*h*w

    @property
    def root_values(self):return self.source.root_values

    def storage_index(self,logical):
        if not 0<=logical<self.values:
            raise ValueError('state field phase index is outside its value')
        b,c,h,w=self.sizes
        logical,x=divmod(logical,w)
        logical,y=divmod(logical,h)
        batch,channel=divmod(logical,c)
        phase,source_channel=divmod(channel,self.channel_stride)
        if source_channel>=self.source.sizes[1]:return None
        py,px=divmod(phase,self.width_factor)
        _,sc,sh,sw=self.source.sizes
        return self.source.storage_index(((batch*sc+source_channel)*sh+y*self.height_factor+py)*sw+x*self.width_factor+px)


@dataclass(frozen=True)
class SpatialWindows:
    source: FieldView
    kernel: int
    stride: int
    padding: int

    def __post_init__(self):
        require_integer(self.kernel,'kernel')
        require_integer(self.stride,'stride')
        require_integer(self.padding,'padding',minimum=0)
        _,_,h,w=self.source.sizes
        limit=(1<<63)-1
        if (h+2*self.padding>limit or w+2*self.padding>limit or
            min(h,w)+2*self.padding<self.kernel or self.values>limit):
            raise ValueError('state field window exceeds its bounded geometry')

    @property
    def sizes(self):
        b,c,h,w=self.source.sizes
        return (b,c*self.kernel*self.kernel,(h+2*self.padding-self.kernel)//self.stride+1,
                (w+2*self.padding-self.kernel)//self.stride+1)

    @property
    def values(self):
        b,c,h,w=self.sizes
        return b*c*h*w

    @property
    def root_values(self):return self.source.root_values

    def storage_index(self,logical):
        if not 0<=logical<self.values:
            raise ValueError('state field window index is outside its value')
        b,c,h,w=self.sizes
        logical,x=divmod(logical,w)
        logical,y=divmod(logical,h)
        batch,channel=divmod(logical,c)
        channel,tap=divmod(channel,self.kernel*self.kernel)
        ky,kx=divmod(tap,self.kernel)
        sy,sx=y*self.stride+ky-self.padding,x*self.stride+kx-self.padding
        _,sc,sh,sw=self.source.sizes
        if not (0<=sy<sh and 0<=sx<sw):return None
        return self.source.storage_index(((batch*sc+channel)*sh+sy)*sw+sx)


def gather_windows(tiles,source_bytes):
    """Bound sparse physical gathers without widening the source ABI."""
    require_integer(source_bytes,'gather source bytes')
    if source_bytes%2:
        raise ValueError('gather source must contain whole BF16 words')
    parts=sorted((ParameterSlice(part.source,(i+1)*INPUT_WORDS+part.target,part.values)
                  for i,tile in enumerate(tiles) for part in tile.inputs),key=lambda part:part.source)
    result=[]
    current=[]
    first=end=0
    for part in parts:
        if part.values<=0 or (part.source+part.values)*2>source_bytes or part.source<0 or part.values*2>REGION:
            raise ValueError('gather copy exceeds its source envelope')
        if current and (part.source+part.values-first)*2>REGION:
            result.append(GatherWindow(ParameterSourceView(first*2,(end-first)*2),tuple(current)))
            current=[]
        if not current:
            first=end=part.source
        end=max(end,part.source+part.values)
        current.append(part)
    if current:
        result.append(GatherWindow(ParameterSourceView(first*2,(end-first)*2),tuple(current)))
    return tuple(result)


@dataclass(frozen=True)
class StateRows:
    row_batch: int
    row_channels: int
    row_height: int
    row_width: int
    row_read_rows: int
    row_field: int
    row_state_order: int = 0
    first: int = 0
    count: int = 32
    row_phase: str = 'finish'
    row_window: int = 0
    row_source_values: int = 0
    row_source_offset: int = 0
    row_source_stride0: int = 0
    row_source_stride1: int = 0
    row_source_stride2: int = 0
    row_source_stride3: int = 0
    row_source_cin: int = 0
    row_source_cout: int = 0
    row_source_phase_y: int = 0
    row_source_phase_x: int = 0
    row_source_phase_channels: int = 0
    row_source_channels: int = 0
    row_source_height: int = 0
    row_source_width: int = 0
    row_source_kernel: int = 0
    row_source_step: int = 0
    row_source_padding: int = 0

    def __post_init__(self):
        for name in ('row_batch','row_channels','row_height','row_width','row_read_rows','count'):
            require_integer(getattr(self,name),name)
        for name in ('row_field','row_state_order','first','row_window','row_source_values','row_source_offset',
                     'row_source_stride0','row_source_stride1','row_source_stride2','row_source_stride3','row_source_cin','row_source_cout',
                     'row_source_phase_y','row_source_phase_x','row_source_phase_channels','row_source_channels',
                     'row_source_height','row_source_width','row_source_kernel','row_source_step','row_source_padding'):
            require_integer(getattr(self,name),name,minimum=0)
        if self.row_field>2 or self.row_state_order not in (0,1):
            raise ValueError('state rows require a P/M/V field and flat/native order')
        source=self.source
        if not source and any((self.row_source_offset,*self.source_strides,self.row_source_cin,self.row_source_cout)):
            raise ValueError('state source view options need a logical root bound')
        if self.row_state_order:
            if (self.source_cin<=0 or self.source_cout<=0 or self.source_cin%128 or self.source_cout%128 or
                (source and self.source_values!=self.source_cin*self.source_cout*9) or
                (not source and (self.row_height!=3 or self.row_width!=3))):
                raise ValueError('native state rows require128-channel3x3 source geometry')
        elif self.row_source_cin or self.row_source_cout:
            raise ValueError('flat state rows cannot declare native geometry')
        if self.row_read_rows<self.row_batch*(self.row_height+2)*self.wp:
            raise ValueError('state row storage omits padded image rows')
        if self.total_words*2>(1<<63)-1 or self.state_bytes>(1<<63)-1:
            raise ValueError('state row geometry exceeds the byte-offset contract')
        # Bound: one state tile per AIE core per dispatch (adam_layout::kCores
        # = 8 columns x 4 rows; the parameter_pack finish stage runs one tile
        # on each core). Batches tile the state in ceil(tiles / kCores) windows.
        if self.count>32 or self.first>=self.tile_count or self.count>self.tile_count-self.first:
            raise ValueError('state row window exceeds its bounded tiles')
        if self.row_phase not in ('init','gather','finish') or (self.row_phase!='gather' and self.row_window):
            raise ValueError('invalid state row preparation phase')
        if isinstance(self.phase,Gather) and self.row_window>=len(self.gathers):
            raise ValueError('state row source window is unavailable')

    @property
    def phase(self):
        if self.row_phase=='init':
            return Initialize()
        if self.row_phase=='finish':
            return Finish()
        return Gather(self.row_window)

    @property
    def wp(self):
        return self.row_width+2

    @property
    def row_stride(self):
        return 64 if self.row_channels<=64 else 128

    @property
    def blocks(self):
        return (self.row_channels+127)//128

    @property
    def block_words(self):
        return (self.row_read_rows+self.wp+1)*self.row_stride

    @property
    def total_words(self):
        return self.blocks*self.block_words

    @property
    def values(self):
        return self.row_batch*self.row_channels*self.row_height*self.row_width

    @property
    def source_strides(self):
        return (self.row_source_stride0,self.row_source_stride1,self.row_source_stride2,self.row_source_stride3)

    @cached_property
    def source(self):
        shape=(self.row_batch,self.row_channels,self.row_height,self.row_width)
        dimensions=(self.row_source_channels,self.row_source_height,self.row_source_width)
        phase=(self.row_source_phase_y,self.row_source_phase_x,self.row_source_phase_channels)
        window=(self.row_source_kernel,self.row_source_step,self.row_source_padding)
        if any((*phase,*window,*dimensions)):
            if (not all(dimensions) or not self.row_source_values or
                (any(phase) and (not all(phase) or any(window))) or
                (not any(phase) and not all(window[:2]))):
                raise ValueError('state field mapping requires one complete source geometry')
            view=FieldView(self.row_source_values,self.row_source_offset,
                (self.row_batch,*dimensions),self.source_strides)
            result=SpatialPhases(view,*phase) if any(phase) else SpatialWindows(view,*window)
            if result.sizes!=shape:raise ValueError('state field mapping differs from its logical image')
            return result
        if not self.row_source_values:return None
        return FieldView(self.row_source_values,self.row_source_offset,shape,self.source_strides)

    @property
    def source_values(self):
        return self.source.root_values if self.source else self.values

    @property
    def source_cin(self):
        return self.row_source_cin if self.source else self.row_channels

    @property
    def source_cout(self):
        return self.row_source_cout if self.source else self.row_batch

    @property
    def state_bytes(self):
        return ((self.source_values+CHUNK-1)//CHUNK)*STATE_WORDS*2

    @property
    def tile_count(self):
        return (self.total_words+VALUES-1)//VALUES

    def source_index(self,word):
        if not 0<=word<self.total_words:
            return None
        block,local=divmod(word,self.block_words)
        pixel,channel=divmod(local-(self.wp+1)*self.row_stride,self.row_stride)
        if pixel<0:
            return None
        batch,within=divmod(pixel,(self.row_height+2)*self.wp)
        y,x=divmod(within,self.wp)
        channel+=block*128
        if batch>=self.row_batch or y>=self.row_height or x>=self.row_width or channel>=self.row_channels:
            return None
        logical=((batch*self.row_channels+channel)*self.row_height+y)*self.row_width+x
        if self.source:logical=self.source.storage_index(logical)
        if logical is None:return None
        return state_ordinal(logical,self.source_cin,self.source_cout,self.row_state_order)

    @cached_property
    def tiles(self):
        result=[]
        for tile in range(self.first,self.first+self.count):
            indices=tuple(self.source_index(tile*VALUES+i) for i in range(VALUES))
            gathered=gather_state_values(indices,self.source_values,self.row_field)
            result.append(RowTile(gathered.inputs,gathered.indices))
        return tuple(result)

    @cached_property
    def gathers(self):
        return gather_windows(self.tiles,((self.source_values+CHUNK-1)//CHUNK)*STATE_WORDS*2)

    @property
    def source_view(self):
        phase=self.phase
        # Init and finish do not read argument0. The real state owner still
        # supplies its normal ABI handle, without a fabricated source tensor.
        return self.gathers[phase.window].view if isinstance(phase,Gather) else ParameterSourceView(0,32)

    @property
    def target_view(self):
        first=self.first*VALUES
        return ParameterSourceView(first*2,min(self.count*VALUES,self.total_words-first)*2)

    @property
    def key(self):
        source=(f'_v{self.row_source_values}_o{self.row_source_offset}_s'+ '-'.join(map(str,self.source_strides))+
                f'_q{self.row_source_cin}-{self.row_source_cout}') if self.source else ''
        if isinstance(self.source,SpatialPhases):
            source+=(f'_p{self.row_source_phase_y}-{self.row_source_phase_x}-{self.row_source_phase_channels}-'
                     f'{self.row_source_channels}-{self.row_source_height}-{self.row_source_width}')
        if isinstance(self.source,SpatialWindows):
            source+=(f'_k{self.row_source_kernel}-{self.row_source_step}-{self.row_source_padding}-'
                     f'{self.row_source_channels}-{self.row_source_height}-{self.row_source_width}')
        return (f'parameter_pack_rows_b{self.row_batch}_c{self.row_channels}_h{self.row_height}_w{self.row_width}'
                f'_r{self.row_read_rows}_f{self.row_field}_a{self.row_state_order}_i{self.first}_n{self.count}'
                f'{source}_{self.row_phase}{self.row_window}')

    @property
    def output_bytes(self):
        return VALUES*2

    @property
    def control_bytes(self):
        return (HEADER_WORDS+VALUES)*2

    @property
    def scratch_bytes(self):
        return 33*INPUT_WORDS*2

    @property
    def staging_bytes(self):
        return 32*self.output_bytes

    @property
    def argument_bytes(self):
        return REGION+self.target_view.bytes

    @property
    def objects(self):
        return False

    def headers(self):
        dummy=RowTile((),(0xffff,)*VALUES)
        return b''.join((self.tiles[i] if i<len(self.tiles) else dummy).control() for i in range(32))


def emit_state_rows(program,dma,state,headers,output,scratch,spec):
    from parameter_pack import copy_spans, initialize_parameter_frames, run_parameter_frames
    phase=spec.phase
    if isinstance(phase,Initialize):
        initialize_parameter_frames(program,dma,headers,scratch,spec)
    elif isinstance(phase,Gather):
        window=spec.gathers[phase.window]
        first=window.view.offset//2
        copy_spans(program,dma,((state,scratch,p.values*2,(p.source-first)*2,p.target*2) for p in window.copies))
    else:
        run_parameter_frames(program,dma,output,scratch,spec)
        length=spec.target_view.bytes
        copy_spans(program,dma,((output,output,length,0,REGION),))


# Batched replay: every batch of one state-rows input replays inside one
# stream per phase (init, gather, finish), instead of one stream per batch
# phase. Batches tile the state in ceil(tiles / kCores) windows (one tile per
# AIE core per dispatch); the per-batch trip counts below name that bound.
# Shared operands (state, merged controls, staging, rows, partitioned
# scratch) keep one port each, so replays patch absolute addresses. No
# banked ports: banking would multiply runtime arguments with the batch
# count and overflow the 16-region window bank, while every operand here is
# already shared. The terminal shim S2MM token of each launch fences the
# next replay (same idle fence as the per-wave dispatch).
def parse_batched_batches(text):
    batches = []
    for part in text.split(';'):
        first, count = part.split(',')
        batches.append((int(first), int(count)))
    if not batches or any(f < 0 or c <= 0 for f, c in batches):
        raise ValueError('batched state rows need one or more positive windows')
    return batches


def batched_stream_key(shared, batches, base, stream_phase):
    # Mirrors the native lower(): batch-zero init key plus the batch range.
    # Batch interiors are the constructor's deterministic tiling, so the
    # shared spec, range and base identify the emission for the catalogue.
    n = len(batches)
    first, (last_first, last_count) = batches[0][0], batches[-1]
    return (f"{shared.key}_batched_{stream_phase}_n{n}_f{first}_e{last_first + last_count}_s{base}")


def _batched_copy_specs(program, spans, *, stage):
    """Strict single-part epoch specs mirroring emit_copy_blocks legs.

    Same blocks, locks, frames, repeats and tokens as the per-batch emission;
    only the epoch grouping is strict (at most eight 1:1 blocks, so every
    epoch is one fill, one read, one sink and one source task). One launch per
    epoch; same-shape epochs replay, new shapes re-template.
    """
    from aie.dialects.aie import DMAChannelDir as D
    from copy_engine import MAX_ITER, paired_taps
    from dma_program import DmaFrame, DmaLocks
    from dma_resources import DmaChannel, DmaDirection
    from parameter_pack import affine_copy_spans
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS

    column = 1
    arena = program.array.memory[column].arena
    locks = program.array.memory[column].locks
    temp = program.placement.memory.stage(stage).frame('in')
    shim_limit = len(DmaChannel(column, 0, DmaDirection.S2MM, 1).descriptor_bank)
    mem_limit = len(DmaChannel(column, 1, DmaDirection.S2MM, 5).descriptor_bank)

    blocks = []
    capacity = temp.frame.frame_bytes
    for source, target, length, src, dst, count, ss, ts in affine_copy_spans(spans):
        for (a, n, ad), (b, _, bd), iterations in paired_taps(src, dst, ((length // 4, 4, 4), (count, ss, ts)), capacity):
            blocks.append((source, target, n, a, b, ad, bd, iterations))

    epochs, batch, used = [], [], 0
    for source, target, length, src, dst, ad, bd, iterations in blocks:
        if length <= 0 or length % 4 or length > capacity or not 1 <= iterations <= MAX_ITER:
            raise ValueError('batched copy block exceeds resident DMA capacity')
        # At most four 1:1 blocks per epoch: the copy template stays resident
        # next to the run template, so 2 x 4 shim BDs plus the run legs must
        # fit the 16-entry shim bank (with headroom for completion markers).
        if batch and (len(batch) >= 4 or used + 2 > shim_limit or 2 * (len(batch) + 1) > mem_limit or
                      iterations != 1 or batch[0][7] != 1):
            epochs.append(batch)
            batch, used = [], 0
        batch.append((source, target, length, src, dst, ad, bd, iterations))
        used += 2
    if batch:
        epochs.append(batch)
    if not epochs:
        raise ValueError('batched copy needs at least one block')

    result = []
    for epoch in epochs:
        fill_frames = tuple(DmaFrame(arena, length, temp.offset, locks=DmaLocks(locks[10], locks[11]))
                            for _, _, length, _, _, _, _, _ in epoch)
        read_frames = tuple(DmaFrame(arena, length, temp.offset, locks=DmaLocks(locks[11], locks[10]))
                            for _, _, length, _, _, _, _, _ in epoch)
        sources = tuple(DmaFrame(source, length, src, dimensions=ad)
                        for source, _, length, src, _, ad, _, _ in epoch)
        sinks = tuple(DmaFrame(target, length, dst, dimensions=bd)
                      for _, target, length, _, dst, _, bd, _ in epoch)
        if len(sources) > shim_limit - len(sinks):
            raise ValueError('batched copy epoch needs one source part (strict packing)')
        repeat = epoch[0][7] - 1
        specs = ((program.array.memory[column].tile, D.S2MM, 5, fill_frames, repeat, False),
                 (program.array.memory[column].tile, D.MM2S, 3, read_frames, repeat, False),
                 (program.array.shims[column], D.S2MM, 1, sinks, repeat, True),
                 (program.array.shims[column], D.MM2S, 1, sources, repeat, False))
        result.append((specs, (2,)))
    return result


def _batched_run_specs(program, spec, scratch_region):
    """Run-leg specs mirroring run_parameter_frames (one batch, absolute)."""
    from aie.dialects.aie import DMAChannelDir as D
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS
    from dma_program import DmaLocks
    from split_transfers import frame

    size = INPUT_WORDS * 2
    sent = spec.output_bytes
    core = program.placement.core.stage('parameter_pack')
    memory = program.placement.memory.stage('parameter_pack')
    specs = []
    for column in range(8):
        for binding in program.array.cores[column]:
            ie, iff, _, _, _, _, _ = binding.locks
            inp = core.frame('in')
            specs.append((binding.tile, D.S2MM, 0, (frame(binding.arena, inp.frame.frame_bytes,
                                                          inp.slot_offset(0), DmaLocks(ie, iff)),), 0, False))
        for binding in program.array.cores[column]:
            _, _, _, _, oe, of, _ = binding.locks
            out = core.frame('out')
            specs.append((binding.tile, D.MM2S, 0, (frame(binding.arena, sent,
                                                          out.slot_offset(0), DmaLocks(of, oe)),), 0, False))
        arena, ml = program.array.memory[column].arena, program.array.memory[column].locks
        inp = memory.frame('in')
        part = inp.frame.frame_bytes // INPUT_PARTS
        specs.append((program.array.memory[column].tile, D.S2MM, 4, (frame(
            arena, inp.frame.frame_bytes, inp.slot_offset(0),
DmaLocks(ml[0], ml[1], INPUT_PARTS, INPUT_PARTS)),), 0, False))
        specs.append((program.array.memory[column].tile, D.MM2S, 0, tuple(frame(
            arena, part, inp.slot_offset(0) + row * part, DmaLocks(ml[1], ml[0]),
            packet=(0, PACKET_ROWS[row])) for row in range(4)), 0, False))
        out = memory.frame('out')
        row_bytes = out.frame.frame_bytes // 4
        for row in range(4):
            specs.append((program.array.memory[column].tile, D.S2MM, row, (frame(
                arena, sent, out.slot_offset(0) + row * row_bytes,
                DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row])),), 0, False))
        specs.append((program.array.memory[column].tile, D.MM2S, 1, tuple(frame(
            arena, sent, out.slot_offset(0) + row * row_bytes,
            DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row])) for row in range(4)), 0, False))
    terminal = []
    for column in range(8):
        specs.append((program.array.shims[column], D.MM2S, 0, (frame(
            scratch_region[0], 4 * size, scratch_region[1] + (1 + 4 * column) * size),), 0, False))
        specs.append((program.array.shims[column], D.S2MM, 0, (frame(
            scratch_region[2], 4 * sent, 4 * column * sent),), 0, True))
        terminal.append(len(specs) - 1)
    return specs, tuple(terminal)


def emit_batched_rows(program, dma, state, headers, output, scratch, shared, batches, base, stream_phase, complete):
    """One stream per op phase; every batch replays inside its template.

    Mirrors emit_state_rows per batch (StateRows and RawRows share the phase
    protocol); do not add gradient-gather extras here, the batched raw path
    replays the same per-batch emission as the old raw streams.
    """
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import ResidentDmaWave
    from split_transfers import output_depth, start_dispatch

    size = INPUT_WORDS * 2
    program.select_engine('parameter_pack')
    output_depth(program.array, 2)
    free = lock_value_address(1, 1, 10)
    # One resident per leg type: run and copy legs alternate per batch, so a
    # single resident would re-template on every switch. Separate residents
    # keep one template per leg type with replays across batches.
    copy_resident = ResidentDmaWave(dma)
    run_resident = ResidentDmaWave(dma)

    def launch_copy(spans, resident=None):
        # Same per-batch free discipline as the retired emission: establish
        # the drained one-slot interpretation before the batch, restore the
        # shared credits after it.
        npu_write32(address=free, value=1)
        for specs, terminal in _batched_copy_specs(program, spans, stage='parameter_pack'):
            (resident or copy_resident).launch(specs, terminal)
        npu_write32(address=free, value=2 * INPUT_PARTS)

    if stream_phase == 'init':
        for index, (first, count) in enumerate(batches):
            batch = shared if (first, count) == (shared.first, shared.count) else replace(shared, first=first, count=count)
            region = index * shared.scratch_bytes
            region_ctrl = index * 32 * shared.control_bytes
            spans = []
            for i in range(32):
                dst = region + (i + 1) * size
                spans.append((scratch, scratch, size, region, dst))
                spans.append((headers, scratch, shared.control_bytes, region_ctrl + i * shared.control_bytes, dst))
            launch_copy(spans)
    elif stream_phase == 'gather':
        for index, (first, count) in enumerate(batches):
            batch = shared if (first, count) == (shared.first, shared.count) else replace(shared, first=first, count=count)
            region = index * shared.scratch_bytes
            for window in batch.gathers:
                spans = [(state, scratch, p.values * 2, base + p.source * 2, region + p.target * 2)
                         for p in window.copies]
                launch_copy(spans)
    else:
        for index, (first, count) in enumerate(batches):
            batch = shared if (first, count) == (shared.first, shared.count) else replace(shared, first=first, count=count)
            region = index * shared.scratch_bytes
            start_dispatch(program.array, lambda column, row: (1,))
            specs, terminal = _batched_run_specs(program, batch, (scratch, region, output))
            run_resident.launch(specs, terminal)
            destination = batch.target_view
            rows_abs = destination.offset
            launch_copy([(output, output, destination.bytes, 0, REGION + rows_abs)])
    copy_resident.finish()
    run_resident.finish()
    complete()
