"""Drain existing3x3 dW tiles into the original weight's interleaved flat G.

Raw DDR results remain immutable for lazy host readers. The tee uses completed
memory-tile output before worker completion reuses it, with no new core math.
"""
from dataclasses import dataclass

from stage_storage import require_integer


@dataclass(frozen=True)
class MapOutput:
    """Native permanent G layout; a streamed column yields eight BF16 subtiles."""
    cin: int
    cout: int
    interleaved: bool = False
    panel: int = 0

    def __post_init__(self):
        require_integer(self.cin, 'map physical input channels')
        require_integer(self.cout, 'map output channels')

    @property
    def ci_chunks(self):
        return (self.cin + 127) // 128 * 2

    @property
    def co_blocks(self):
        return (self.cout + 127) // 128

    @property
    def chunk_stride(self):
        return 5120 if self.interleaved else 1024  # BF16 elements

    @property
    def values(self):
        return self.ci_chunks * self.co_blocks * 8 * self.chunk_stride

    def drain(self, co, ci_pass, column, repeats):
        if not 0 <= column < 6:
            raise ValueError('1x1 dW drain column is outside its six-port map')
        return self.drain_run(co, ci_pass * 6 + column, repeats, 6)

    def drain_run(self, co, ci, repeats, pitch):
        if not (0 <= co < self.co_blocks and 1 <= pitch <= 6 and
                0 < repeats <= 64 and 0 <= ci <= ci + pitch * (repeats - 1) < self.ci_chunks):
            raise ValueError('1x1 dW drain is outside its BF16 coefficient chunks')
        stride = self.chunk_stride
        if self.panel:
            from dense_state_order import chunk, panel
            _,width=panel(co*128,self.co_blocks*128,self.panel)
            offset=chunk(co*128,ci*64,self.ci_chunks*64,self.co_blocks*128,self.panel)*stride
            return offset+(1024 if self.interleaved else 0), ((repeats,pitch*(width//16)*stride),(1,2),(8,stride),(1024,1))
        offset = (co * self.ci_chunks + ci) * 8 * stride + (1024 if self.interleaved else 0)
        # The shim encoder checks every non-innermost stride in words,
        # even for size-one axes. Keep the iteration axis in slot four.
        return offset, ((repeats, pitch * 8 * stride), (1, 2), (8, stride), (1024, 1))


# Common with dense fwd/dX: each group holds one 1024-row plane per
# physical 64-channel chunk. A 16-row map step makes the contiguous 64ci
# payload exactly 512 words, leaving two ND dimensions for dY's step and
# chunk axes and one for repeating a full ci pass.
from dense_sample_order import GROUP as MAP_GROUP

MAP_STEP = 16
# A two-slot input ring accepts 4 queue entries of at most 256 repetitions.
# At 64 steps/ci-pass that is 32 ci passes, below the shim's 64 iterations.
MAP_ITER = 4 * 256 * 2 // (MAP_GROUP // MAP_STEP)


@dataclass(frozen=True)
class MapSchedule:
    rows: int
    output: MapOutput

    def __post_init__(self):
        require_integer(self.rows, 'map sample rows')

    @property
    def groups(self):
        return (self.rows + MAP_GROUP - 1) // MAP_GROUP

    @property
    def steps_per_group(self):
        # SampleRows already zeros the last live frame. Do not fetch the
        # remaining empty frames of a lone physical group.
        samples=min(self.rows,MAP_GROUP) if self.iterated else MAP_GROUP
        return (samples+MAP_STEP-1)//MAP_STEP

    @property
    def ci_passes(self):
        return (self.output.ci_chunks + 5) // 6

    @property
    def iterated(self):
        # D has [K-repeat][step][chunk][step-payload]. Adding a group
        # dimension exceeds DmaFrame's four-dimensional limit. Its only
        # zero stride is the K repeat in dim 4. Chaining group BDs loses
        # this iteration axis. Keep each ci pass's groups adjacent.
        return self.groups == 1

    def waves(self, *, bias=False):
        limit = MAP_ITER if self.iterated else 1
        for co in range(self.output.co_blocks):
            if bias:
                yield co, 0, 1
            for ci in range(int(bias), self.ci_passes, limit):
                yield co, ci, min(limit, self.ci_passes - ci)

    def column_passes(self, ci_pass, count, column):
        remaining = self.output.ci_chunks - ci_pass * 6 - column
        return min(count, max(0, (remaining + 5) // 6))

    def inputs(self, co, ci_pass, column, count, group=0):
        if not 0 <= column < 6:
            raise ValueError('dW input column is outside its six-port map')
        return self.input_run(co, ci_pass * 6 + column, count, 6, group)

    def group_waves(self):
        from dense_sample_order import panel_groups
        plane=MAP_GROUP*64
        panel=panel_groups(self.groups) if self.output.panel else self.groups
        strides=(plane,plane) if self.output.panel else (plane*self.output.ci_chunks,plane*2*self.output.co_blocks)
        # A group occupies the six-bit iteration axis. Keep one of the
        # four 256-pass input-ring entries for the previous wave's tail.
        # A 20-bit stride overflow or a physical panel boundary cuts the run.
        cap=min(1<<6,3*256*2//(MAP_GROUP//MAP_STEP)) if max(strides)//2<1<<20 else 1
        first=0
        while first<self.groups:
            count=min(cap,self.groups-first,panel-first%panel)
            yield first,count,strides
            first+=count

    def group_inputs(self, co, ci_pass, column, first, count, strides):
        # Only outer iteration changes. Old step-major / dY-half order is
        # untouched, and adjacent groups reach the same accumulator in order.
        return tuple((at,length,((count,stride if count>1 else 0),*dims[1:]))
                     for (at,length,dims),stride in zip(self.inputs(co,ci_pass,column,1,first),strides,strict=True))

    def input_run(self, co, ci, count, pitch, group=0):
        """Shim frame specs: (offset in BF16, length within one iteration, dims)."""
        if not (0 <= co < self.output.co_blocks and 0 <= group < self.groups
                and 1 <= pitch <= 6 and 0 < count <= MAP_ITER
                and 0 <= ci <= ci + pitch * (count - 1) < self.output.ci_chunks
                and (self.iterated or count == 1)):
            raise ValueError('dW input iteration exceeds its group or chunk geometry')
        plane = MAP_GROUP * 64
        run = MAP_STEP * 64
        step_count = self.steps_per_group
        x_at=(group*self.output.ci_chunks+ci)*plane
        d_at=(group*self.output.co_blocks*2+co*2)*plane
        step=plane
        if self.output.panel:
            from dense_sample_order import at,panel_groups
            x_at=at(self.groups,self.output.ci_chunks,group,0,ci)
            d_at=at(self.groups,self.output.co_blocks*2,group,0,co*2)
            step*=panel_groups(self.groups)
        live=step_count*run
        x = (x_at,live,((count,pitch*step if count>1 else 0),(1,2),(step_count,run),(run,1)))
        d = (d_at,2*live,((count,0),(step_count,run),(2,step),(run,1)))
        return x, d


@dataclass(frozen=True)
class GradientSlice:
    offset: int  # FP32 elements of the member's interleaved S view
    values: int
    stride: int


@dataclass(frozen=True)
class Drain:
    column: int
    offset: int  # bytes relative to the memory tile's dW output frame
    length: int  # bytes per BD iteration, excluding the leading dimension
    dimensions: tuple[tuple[int, int], ...]
    sinks: tuple[GradientSlice, ...]


@dataclass(frozen=True)
class FlatOutput:
    input_channels: int
    output_channels: int
    kernel: int = 3
    phase_stride: int = 0
    stem_stride: int = 0
    stem_padding: int = 0
    pixel_channels: int = 0
    pixels: int = 0

    def __post_init__(self):
        require_integer(self.input_channels, 'flat dW input channels')
        require_integer(self.output_channels, 'flat dW output channels')
        require_integer(self.kernel, 'flat dW kernel')
        require_integer(self.phase_stride, 'flat phase stride', minimum=0)
        require_integer(self.stem_stride, 'flat stem stride', minimum=0)
        require_integer(self.stem_padding, 'flat stem padding', minimum=0)
        require_integer(self.pixel_channels, 'flat pixel channels', minimum=0)
        require_integer(self.pixels, 'flat pixel count', minimum=0)
        input_limit = 4096 if self.pixel_channels or self.pixels else 2048
        if self.input_channels > input_limit or self.output_channels > 2048:
            raise ValueError('flat dW dimensions exceed the native producer contract')
        if self.pixel_channels or self.pixels:
            if (not self.pixel_channels or not self.pixels or self.kernel != 1 or self.phase_stride or
                    self.stem_stride or self.stem_padding or self.pixel_channels*self.pixels != self.input_channels or
                    self.pixel_width*self.pixels > 4096):
                raise ValueError('flat pixel gradient differs from its original matrix')
        elif self.stem_stride:
            if self.kernel > 64 or self.phase_stride or self.stem_geometry()[2] > 64:
                raise ValueError('flat stem projection exceeds its source channels')
        elif (self.kernel not in (1, 3, 4) or self.stem_padding or
              (self.kernel == 4 and not self.input_channels <= self.phase_stride <= 512) or
              (self.kernel != 4 and self.phase_stride)):
            raise ValueError('flat output requires its actual source projection')

    @property
    def pixel_width(self):
        return (self.pixel_channels + 63)//64*64

    def stem_geometry(self):
        first = (-self.stem_padding) // self.stem_stride
        last = (self.kernel - 1 - self.stem_padding) // self.stem_stride
        groups = (last - first) // 3 + 1
        return first, groups, groups * groups * self.stem_stride ** 2 * self.input_channels

    def key(self, base):
        suffix = (f'_K1X{self.pixel_channels}P{self.pixels}' if self.pixel_channels else
                  f'_K{self.kernel}S{self.stem_stride}P{self.stem_padding}' if self.stem_stride else
                  f'_K4R{self.phase_stride}' if self.kernel == 4 else '_K1' if self.kernel == 1 else '')
        return f'{base}_F{self.input_channels}x{self.output_channels}' + suffix

    def state_words(self, chunk, object_words):
        require_integer(chunk, 'flat gradient chunk')
        require_integer(object_words, 'flat state object words')
        if chunk % 2 or object_words != 5 * chunk // 2:
            raise ValueError('flat output requires interleaved FP32 G and BF16 P/M/V')
        values = self.input_channels * self.output_channels * self.kernel ** 2
        return ((values + chunk - 1) // chunk) * object_words

    def effective_channels(self, s2=0):
        require_integer(s2, 'stride-two flag', minimum=0)
        if s2 not in (0, 1) or (s2 and (self.stem_stride or self.kernel != 3 or self.input_channels % 64 or self.input_channels > 512)):
            raise ValueError('invalid flat stride-two projection')
        if self.pixel_channels:
            return self.pixel_width*self.pixels
        if self.stem_stride:
            return 64
        return 4 * self.phase_stride if self.kernel == 4 else self.input_channels * (4 if s2 else 1)

    def drains(self, *, chunks, cochunks, ci_pass, co_pass, chunk, object_words, s2=0, s2_columns=()):
        """Original-weight values only, with at most16 shim BDs per wave."""
        self.state_words(chunk, object_words)
        effective = self.effective_channels(s2)
        if s2 and (len(s2_columns) != 6 or any(phase not in range(4) or dy not in range(3)
                                               for phase, dy in s2_columns)):
            raise ValueError('flat stride-two output requires the actual producer column map')
        for name, value in [('chunks', chunks), ('cochunks', cochunks)]:
            require_integer(value, name)
        for name, value in [('ci_pass', ci_pass), ('co_pass', co_pass)]:
            require_integer(value, name, minimum=0)
        input_passes = chunks // 4 if s2 else (chunks + 1) // 2
        if (chunks != (effective + 63) // 64 or cochunks != (self.output_channels + 63) // 64 or
                ci_pass >= input_passes or co_pass >= (cochunks + 1) // 2):
            raise ValueError('flat dW output does not match the producer pass')
        stride = self.kernel ** 2
        channel_step = self.pixels if self.pixel_channels else 1
        for column in range(6):
            phase, dy = s2_columns[column] if s2 else (0, column % 3)
            source_first = (ci_pass if s2 else 2 * ci_pass + column // 3) * 64
            if source_first >= effective:
                continue
            # A physical64-channel chunk can cross phase boundaries or padded
            # gaps. Split those first, then split partial8-channel source blocks.
            runs, at = [], 0
            while at < min(64, effective - source_first):
                logical = source_first + at
                current_phase = phase
                if self.pixel_channels:
                    current_phase, logical = divmod(logical, self.pixel_width)
                    span = min(64-at, self.pixel_width-logical)
                elif self.stem_stride:
                    _, _, active = self.stem_geometry()
                    if logical >= active:
                        break
                    current_phase, logical = divmod(logical, self.input_channels)
                    span = min(64 - at, self.input_channels - logical)
                elif self.kernel == 4:
                    current_phase, logical = divmod(logical, self.phase_stride)
                    span = min(64 - at, self.phase_stride - logical)
                else:
                    span = min(64 - at, self.input_channels - logical)
                valid = max(0, min(span, (self.pixel_channels or self.input_channels) - logical))
                ci = logical*self.pixels+current_phase if self.pixel_channels else logical
                first, remaining = at, valid
                while remaining:
                    if first % 8 or remaining < 8:
                        blocks, lanes = 1, min(remaining, 8 - first % 8)
                    else:
                        blocks, lanes = remaining // 8, 8
                    count = blocks * lanes
                    runs.append((first, blocks, lanes, ci, current_phase))
                    first += count
                    ci += count*channel_step
                    remaining -= count
                at += span
            for row in range(4):
                for cob in range(4):
                    co_base = co_pass * 128 + row * 32 + cob * 8
                    # Pixel strides can span three G chunks per channel. Two
                    # outputs keep the existing raw mover's eight-sink bound.
                    per_output = 2 if self.pixel_channels else 8
                    for output_first in range(0, min(8, self.output_channels-co_base), per_output):
                        co = co_base+output_first
                        outputs = min(per_output, self.output_channels-co)
                        for dx in range(3):
                            for first, blocks, lanes, ci, phase in runs:
                                if self.stem_stride:
                                    origin, groups, _ = self.stem_geometry()
                                    index, b = divmod(phase, self.stem_stride)
                                    index, a = divmod(index, self.stem_stride)
                                    gy, gx = divmod(index, groups)
                                    ky = self.stem_stride * (dy + origin + 3 * gy) + a + self.stem_padding
                                    kx = self.stem_stride * (dx + origin + 3 * gx) + b + self.stem_padding
                                else:
                                    ky, kx = ((2 * dy - 1 + phase // 2, 2 * dx - 1 + phase % 2)
                                              if s2 or self.kernel == 4 else (dy, dx))
                                if self.kernel == 1 and not self.stem_stride:
                                    if (ky, kx) != (1, 1):
                                        continue
                                elif not 0 <= ky < self.kernel or not 0 <= kx < self.kernel:
                                    continue
                                tap = ky * self.kernel + kx if self.kernel != 1 else 0
                                count, sinks = blocks * lanes, []
                                for e in range(outputs):
                                    at = 0
                                    while at < count:
                                        logical = ((co + e) * self.input_channels + ci + at*channel_step) * stride + tap
                                        lane = logical % chunk
                                        take = min(count - at, (chunk - 1 - lane) // (stride*channel_step) + 1)
                                        sinks.append(GradientSlice(logical // chunk * object_words + lane, take, stride*channel_step))
                                        at += take
                                dimensions = ((outputs, 4), (blocks, 1024), (lanes, 32), (4, 1))
                                offset = (row * 6144 + dx * 2048 + cob * 64 + output_first + first // 8 * 256 + first % 8 * 8) * 4
                                if len(sinks) > 16 or sum(s.values for s in sinks) != count * outputs:
                                    raise ValueError('flat dW drain exceeds the shim descriptor bank')
                                yield Drain(column, offset, count * 4, dimensions, tuple(sinks))


def emit_raw_snapshot(program, dma, raw, *, columns, values_per_column):
    """Retain completed dW tiles before the completion marker reuses their arena."""
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import frame

    require_integer(columns, 'raw dW columns')
    require_integer(values_per_column, 'raw dW values per column')
    output = program.placement.memory.stage('dw').frame('out')
    if columns > len(program.array.memory) or values_per_column * 4 > output.frame.frame_bytes:
        raise ValueError('raw dW snapshot exceeds its producer frame')
    for column in range(columns):
        memory = program.array.memory[column]
        source = dma.configure(memory.tile, D.MM2S, 1,
                               [frame(memory.arena, values_per_column * 4, output.offset)])
        sink = dma.configure(program.array.shims[column], D.S2MM, 0,
                             [frame(raw, values_per_column, column * values_per_column)], issue_token=True)
        dma.start(source, sink)
        dma.retire_drained([source, sink], [sink])


def emit_flat_output(program, dma, state, spec, *, chunks, cochunks, ci_pass, co_pass, chunk, object_words,
                     s2=0, s2_columns=()):
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import frame

    output = program.placement.memory.stage('dw').frame('out')
    for drain in spec.drains(chunks=chunks, cochunks=cochunks, ci_pass=ci_pass, co_pass=co_pass,
                             chunk=chunk, object_words=object_words, s2=s2, s2_columns=s2_columns):
        memory = program.array.memory[drain.column]
        # dw_sequence retired every producer/input/output task. No core can
        # overwrite this arena until another dispatch. Retire each tee before
        # the common completion marker can reuse the output frame.
        source = dma.configure(memory.tile, D.MM2S, 1, [frame(
            memory.arena, drain.length, output.offset + drain.offset, dims=drain.dimensions)],
            repeat_count=drain.dimensions[0][0] - 1)
        sink = dma.configure(program.array.shims[drain.column], D.S2MM, 0, [
            frame(state, part.values, part.offset, dims=((part.values, part.stride),))
            for part in drain.sinks], issue_token=True)
        dma.start(source, sink)
        dma.retire_drained([source, sink], [sink])
