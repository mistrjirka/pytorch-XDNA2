"""Ownership of resident flat Adam P chunks for a four-phase coefficient pack."""
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from math import prod

from flat_weight_pack import CHUNK, HEADER_WORDS, ObjectBand, STATE_WORDS, pointwise_object_tiles
from parameter_pack import ParameterPack

GROUP_LANES = 8
BAND_GROUPS = 16
# Four 9-byte records are the smallest independently quantized, word-aligned
# output range. Joining ownership at this granularity avoids atomics or gaps.
SLICE_GROUPS = 4
SLICE_BYTES = SLICE_GROUPS * 9
MISSING = 0xffff
ROWS = 4
MAX_CHUNKS = 8
MAX_SLICES = 128  # per worker in a resident wave
WORD_BYTES = 2
RECORD_BYTES = STATE_WORDS * WORD_BYTES
PMV_BYTES = 3 * CHUNK * WORD_BYTES
P_BYTES = CHUNK * WORD_BYTES
MAP_BYTES = MAX_SLICES * GROUP_LANES * SLICE_GROUPS * WORD_BYTES
PACK_BYTES = MAX_SLICES * SLICE_BYTES
CORE_IN = MAX_CHUNKS * P_BYTES + MAP_BYTES
CORE_OUT = max(PMV_BYTES, PACK_BYTES)
ENGINE = 'conv4_adam'


def engine():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    from adam import PRM, default_aie_kernels
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType as T

    slots = (FrameStorage('in', (CORE_IN // 2,), T.BF16),
             FrameStorage('out', (CORE_OUT // 2,), T.BF16),
             FrameStorage('params', (PRM,), T.F32))
    memories = (FrameStorage('in', (max(MAX_CHUNKS * RECORD_BYTES, ROWS * MAP_BYTES),), T.BYTE),
                FrameStorage('pmv', (MAX_CHUNKS * PMV_BYTES,), T.BYTE),
                FrameStorage('coefficients', (ROWS * PACK_BYTES,), T.BYTE),
                FrameStorage('out', (ROWS * 64,), T.BYTE))

    def prepare():
        from aie.dialects import arith, scf
        from aie.iron.controlflow import range_
        from aie.ir import InsertionPoint, IntegerType
        from arena_port import ArenaPort, frame_view

        source = Path(__file__).with_name('adam_kernel.cc')
        types = {'input': np.ndarray[(CORE_IN // 2,), np.dtype[bfloat16]],
                 'out': np.ndarray[(CORE_OUT // 2,), np.dtype[bfloat16]],
                 'prm': np.ndarray[(PRM,), np.dtype[np.float32]], 'i32': np.int32}
        flags = ('-O2', '-I{include}')
        params, update = 'conv4_adam_params', 'conv4_adam_chunk'
        kernels = declare_kernels(source, types, {'include': default_aie_kernels()}, (
            KernelSpec(params, ('input', 'prm'), flags + ('-DPARAMS_ONLY', f'-Dadam_params={params}')),
            KernelSpec(update, ('input', 'out', 'prm', 'i32'), flags + ('-DCONV_ADAM_ONLY', f'-Dadam_chunk_g32={update}')),
            KernelSpec('pack_resident_four', ('input', 'out', 'i32', 'i32'), flags + ('-DCONV4_PACK_ONLY',)),
        ))
        for kernel in kernels.values():
            kernel.resolve()

        def bind(core, placement, column, row, done):
            layout = placement.core.stage(ENGINE)
            ie, iff, _, _, oe, of, _ = core.locks
            inp = ArenaPort(core.arena, layout.frame('in'), iff, ie, core.cursors, 0)
            out = ArenaPort(core.arena, layout.frame('out'), oe, of, core.cursors, 2)

            def emit():
                i32 = IntegerType.get_signless(32)
                zero = arith.constant(i32, 0)
                prm = frame_view(core.arena, layout.frame('params'))
                mode, count = core.parameters[0], core.parameters[1]
                inp.reset(); out.reset()
                scalars = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, mode, zero), has_else=True)
                with InsertionPoint(scalars.then_block):
                    kernels[params](inp.acquire(1), prm)
                    inp.release(1)
                    scf.yield_([])
                with InsertionPoint(scalars.else_block):
                    stepping = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, mode, arith.constant(i32, 1)), has_else=True)
                    with InsertionPoint(stepping.then_block):
                        for _ in range_(count):
                            kernels[update](inp.acquire(1), out.acquire(1), prm, zero)
                            out.release(1)
                            inp.release(1)
                        scf.yield_([])
                    with InsertionPoint(stepping.else_block):
                        kernels['pack_resident_four'](inp.acquire(1), out.acquire(1),
                                                      arith.constant(i32, MAX_CHUNKS * CHUNK), count)
                        out.release(1)
                        inp.release(1)
                        scf.yield_([])
                    scf.yield_([])
            return emit
        return PreparedEngine(tuple(kernels.values()), bind)

    return ImageEngine(ENGINE, ENGINE + ':v1', StageStorage(ENGINE, slots, 0x2000),
                       StageStorage(ENGINE, memories, 0), 64, 2, 1, prepare)


@dataclass(frozen=True)
class PackSlice:
    direction: int
    destination: int
    sources: tuple[int, ...]


@dataclass(frozen=True)
class ResidentBand:
    chunks: tuple[int, ...]
    slices: tuple[PackSlice, ...]

    @property
    def p_bytes(self):
        return len(self.chunks) * CHUNK * 2

    def workers(self, rows=4):
        ordered = sorted(self.slices, key=lambda s: (s.direction, s.destination))
        return tuple(tuple(ordered[len(ordered) * row // rows:len(ordered) * (row + 1) // rows])
                     for row in range(rows))


def drain_runs(slices):
    """Match adjacent records, then rows, then object slots in DDR order."""
    from dense_weight_pack import MAX_STRIDE

    for direction, parts in groupby(slices, key=lambda s: s.direction):
        addresses = [s.destination for s in parts]
        i = 0
        while i < len(addresses):
            first = i
            at = addresses[i]
            i += 1
            while (i < len(addresses) and addresses[i] - addresses[i-1] == SLICE_BYTES
                   and (i - first + 1) * SLICE_BYTES // 4 < 1024):
                i += 1
            width = i - first
            inner = width * SLICE_BYTES
            rows = objects = 1
            row_stride = addresses[i] - at if i < len(addresses) else inner
            if inner <= row_stride <= MAX_STRIDE * 4:
                while (rows < 1023 and i + width <= len(addresses)
                       and all(addresses[i+j] == at + rows * row_stride + j * SLICE_BYTES for j in range(width))):
                    i += width
                    rows += 1
            area = width * rows
            slot_stride = addresses[i] - at if i < len(addresses) else rows * row_stride
            if (rows-1)*row_stride+inner <= slot_stride <= MAX_STRIDE*4:
                while (objects < 1023 and i + area <= len(addresses)
                       and all(addresses[i+j] == at + objects * slot_stride + (j//width)*row_stride + (j%width)*SLICE_BYTES
                               for j in range(area))):
                    i += area
                    objects += 1
            dims = tuple((n, step) for n, step in ((objects, slot_stride), (rows, row_stride)) if n > 1)
            yield direction, at, dims + ((inner, 1),)


@dataclass(frozen=True)
class Conv4AdamFused:
    cin: int
    cout: int
    forward_mode: int
    reverse_bias: int = 0
    directions: int = 3
    stem_stride: int | None = None
    stem_padding: int | None = None
    kernel: int = 4
    dx_slot: int = 10

    def __post_init__(self):
        if self.directions not in (1, 2, 3):
            raise ValueError('resident Adam requires a forward or reverse four-phase consumer')
        if (self.stem_stride is None) != (self.stem_padding is None):
            raise ValueError('a stem resident pack declares its stride and padding together')
        if self.stem_stride is not None and self.directions != 1:
            raise ValueError('a stem resident pack serves its forward consumer only')
        if self.kernel not in (1, 4) or self.dx_slot not in (9, 10) or (self.kernel == 4 and self.dx_slot != 10):
            raise ValueError('unsupported resident optimizer coefficient recipe')
        if self.kernel == 1 and (self.stem_stride is not None or self.reverse_bias):
            raise ValueError('pointwise resident pack needs ordinary K1 coefficient objects')

    @property
    def key(self):
        base = f'{ENGINE}_i{self.cin}_o{self.cout}_f{self.forward_mode}_b{self.reverse_bias}_d{self.directions}'
        if self.kernel == 1:
            return base + f'_k1_t{self.dx_slot}'
        if self.stem_stride is None:
            return base
        return base + f'_s{self.stem_stride}_p{self.stem_padding}'

    @cached_property
    def recipes(self):
        if self.kernel == 1:
            return (ParameterPack(self.cin, self.cout, 1, objects=1, count=1, stride2=self.forward_mode),
                    ParameterPack(self.cin, self.cout, 1, transpose=1, objects=1, count=1, slot=self.dx_slot))
        if self.stem_stride is not None:
            forward = ParameterPack(self.cin, self.cout, 4, objects=1, count=1,
                                    projection='stem', stride=self.stem_stride, padding=self.stem_padding)
        else:
            forward = ParameterPack(self.cin, self.cout, 4, objects=1, count=1,
                                    stride2=self.forward_mode, projection='four')
        return (
            forward,
            ParameterPack(self.cin, self.cout, 4, transpose=1, objects=1, count=1,
                          stride2=1, projection='four', reverse_bias=self.reverse_bias),
        )

    @property
    def values(self):
        return self.cin * self.cout * self.kernel**2

    @property
    def chunks(self):
        return (self.values + CHUNK - 1) // CHUNK

    @cached_property
    def bands(self):
        parent = list(range(self.chunks))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        work = []
        for direction, recipe in enumerate(self.recipes):
            if not self.directions & (1 << direction):
                continue
            objects = recipe.object_layout()
            tiles = (recipe.mapping.tiles(recipe.mapped_taps()) if recipe.mapping else
                     pointwise_object_tiles(recipe.cin, recipe.cout, bool(recipe.transpose), objects))
            for tile in tiles:
                band, = tile.records
                base = objects.band_offset(band)
                if not isinstance(band, ObjectBand) or band.length != SLICE_BYTES * 4 or base % 4:
                    raise ValueError('unexpected four-phase object band')
                # Resolve the legacy gather headers back to their owning flat
                # P addresses. Aligned envelopes may include unused lanes.
                addresses = {span.target - HEADER_WORDS - GROUP_LANES * BAND_GROUPS + j: span.source + j
                             for span in tile.inputs for j in range(span.values)}
                for first in range(0, BAND_GROUPS, SLICE_GROUPS):
                    if self.kernel == 1:
                        n = self.cin if recipe.transpose else self.cout
                        if band.n + first >= ((n + 7) // 8) * 8:
                            continue
                    src = tuple(-1 if index == MISSING else addresses[index]
                                for lane in range(GROUP_LANES)
                                for j in range(first, first + SLICE_GROUPS)
                                for index in (tile.indices[lane * BAND_GROUPS + j],))
                    owners = sorted({i // STATE_WORDS for i in src if i >= 0})
                    if not owners:
                        # The old pack writes zero here, even if a caller
                        # supplies a nonzero initial value for this band.
                        owners = [0]
                    anchor = owners[0]
                    for owner in owners[1:]:
                        parent[root(owner)] = root(anchor)
                    work.append((anchor, direction, base + first * 9, src))

        chunks = {}
        for i in range(self.chunks):
            chunks.setdefault(root(i), []).append(i)
        packed = {owner: [] for owner in chunks}
        positions = {i: slot * CHUNK for band in chunks.values() for slot, i in enumerate(band)}
        for anchor, direction, dest, src in work:
            local = []
            for i in src:
                if i < 0:
                    local.append(MISSING)
                    continue
                chunk, lane = divmod(i, STATE_WORDS)
                at = positions[chunk] + lane - 2 * CHUNK
                if not 2 * CHUNK <= lane < 3 * CHUNK or not 0 <= at < MISSING:
                    raise ValueError('resident four-phase pack source is not addressable P')
                local.append(at)
            packed[root(anchor)].append(PackSlice(direction, dest, tuple(local)))
        return tuple(ResidentBand(tuple(chunks[owner]), tuple(packed[owner])) for owner in sorted(chunks))

    def controls(self):
        """Immutable relocation payload: FP32 Adam scalars then per-band maps."""
        import numpy as np
        maps = np.zeros((len(self.bands), ROWS, MAP_BYTES // 2), np.uint16)
        for i, band in enumerate(self.bands):
            for row, slices in enumerate(band.workers()):
                flat = [at for part in slices for at in part.sources]
                if len(flat) > maps.shape[2] or len(band.chunks) > MAX_CHUNKS:
                    raise ValueError('four-phase resident wave exceeds its data budget')
                maps[i, row, :len(flat)] = flat
        return maps


def emit(program, dma, s, controls, o, f, d, spec, complete, *, columns, map_offset=16):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_BROADCAST, PACKET_ROWS, lock_value_address
    from dma_program import DmaFrame as Frame, DmaLocks as Locks

    if not 1 <= columns <= 8:
        raise ValueError('invalid resident column count')
    spec.controls()  # check all geometry against the declared frame bounds
    array = program.array
    co = program.placement.core.stage(ENGINE)
    me = program.placement.memory.stage(ENGINE)
    ci, xo = (co.frame(k).offset for k in ('in', 'out'))
    mi, pmv, coeff = (me.frame(k).offset for k in ('in', 'pmv', 'coefficients'))

    def set_lock(col, row, lock, value):
        npu_write32(address=lock_value_address(col, row, lock), value=value)

    def phase(mode, counts):
        program.select_engine(ENGINE, active=lambda c, r: c < len(counts) and counts[c][r] > 0)
        for col, cores in enumerate(array.cores):
            for row, core in enumerate(cores):
                core.parameters[0] = mode
                core.parameters[1] = counts[col][row] if col < len(counts) else 0
                set_lock(col, row + 2, 4, 1)
                set_lock(col, row + 2, 6, 1)

    def input_gate(mem):
        return Locks(mem.locks[0], mem.locks[1]), Locks(mem.locks[1], mem.locks[0])

    phase(0, [(1,) * ROWS] * columns)
    setup = []
    for c in range(columns):
        mem, shim = array.memory[c], array.shims[c]
        put, get = input_gate(mem)
        setup.extend((dma.configure(shim, D.MM2S, 0, [Frame(controls, 16)]),
                      dma.configure(mem.tile, D.S2MM, 4, [Frame(mem.arena, 32, mi, locks=put)]),
                      dma.configure(mem.tile, D.MM2S, 0, [Frame(mem.arena, 32, mi, packet=(0, PACKET_BROADCAST), locks=get)])))
        for core in array.cores[c]:
            setup.append(dma.configure(core.tile, D.S2MM, 0, [Frame(core.arena, 32, ci, locks=Locks(*core.locks[:2]))]))
    dma.start(*setup)
    complete(setup)

    for first in range(0, len(spec.bands), columns):
        wave = spec.bands[first:first + columns]
        # Tiny-by-construction: Adam owns whole 1024-lane chunks, so e.g.
        # 3→32 uses two update workers. Pack workers still share the records.
        phase(1, [tuple(len(range(r, len(b.chunks), ROWS)) for r in range(ROWS)) for b in wave])
        tasks, drains = [], []
        for c, band in enumerate(wave):
            mem, shim = array.memory[c], array.shims[c]
            put, get = input_gate(mem)
            n = len(band.chunks)
            tasks.extend((dma.configure(shim, D.MM2S, 0, [Frame(s, STATE_WORDS, i * STATE_WORDS) for i in band.chunks]),
                          dma.configure(mem.tile, D.S2MM, 4, [Frame(mem.arena, n * RECORD_BYTES, mi, locks=put)]),
                          dma.configure(mem.tile, D.MM2S, 0, [Frame(mem.arena, RECORD_BYTES, mi + k * RECORD_BYTES,
                                                                  packet=(0, PACKET_ROWS[k % ROWS]),
                                                                  locks=get if k == 0 else None) for k in range(n)])))
            for row, core in enumerate(array.cores[c]):
                slots = range(row, n, ROWS)
                if not slots:
                    continue
                ie, iff, _, _, oe, of, _ = core.locks
                mf, md = mem.locks[2 + 2 * row:4 + 2 * row]
                set_lock(c, 1, 2 + 2 * row, len(slots))
                tasks.extend((dma.configure(core.tile, D.S2MM, 0, [Frame(core.arena, RECORD_BYTES, ci, locks=Locks(ie, iff)) for _ in slots]),
                              dma.configure(core.tile, D.MM2S, 0, [Frame(core.arena, PMV_BYTES, xo, locks=Locks(of, oe)) for _ in slots]),
                              dma.configure(mem.tile, D.S2MM, row, [Frame(mem.arena, PMV_BYTES, pmv + k * PMV_BYTES, locks=Locks(mf, md)) for k in slots])))
            tasks.append(dma.configure(mem.tile, D.MM2S, 1, [Frame(mem.arena, PMV_BYTES, pmv + k * PMV_BYTES,
                                             locks=Locks(mem.locks[3 + 2 * (k % ROWS)], mem.locks[2 + 2 * (k % ROWS)])) for k in range(n)]))
            drains.append(dma.configure(shim, D.S2MM, 0, [Frame(o, 3 * CHUNK, i * STATE_WORDS + 2 * CHUNK) for i in band.chunks], issue_token=True))
        dma.start(*tasks, *drains)
        dma.retire_drained(tasks + drains, drains)
        complete(())

        workers = [band.workers() for band in wave]
        phase(2, [tuple(map(len, rows)) for rows in workers])
        tasks, transfer = [], []
        for c, (band, rows) in enumerate(zip(wave, workers, strict=True)):
            mem, shim = array.memory[c], array.shims[c]
            put, get = input_gate(mem)
            maps_at = map_offset + (first + c) * ROWS * MAP_BYTES // 2
            tasks.extend((dma.configure(shim, D.MM2S, 0, [Frame(controls, ROWS * MAP_BYTES // 2, maps_at)]),
                          dma.configure(mem.tile, D.S2MM, 4, [Frame(mem.arena, ROWS * MAP_BYTES, mi, locks=put)])))
            packets, drain = [], []
            for row, slices in enumerate(rows):
                if not slices:
                    continue
                core = array.cores[c][row]
                ie, iff, other, _, oe, of, _ = core.locks
                mf, md = mem.locks[2 + 2 * row:4 + 2 * row]
                set_lock(c, 1, 2 + 2 * row, 1)
                set_lock(c, row + 2, 2, 1)
                length = len(slices) * SLICE_BYTES
                map_length = len(slices) * GROUP_LANES * SLICE_GROUPS * WORD_BYTES
                ps = band.p_bytes
                packet = (0, PACKET_ROWS[row])
                packets.extend((Frame(mem.arena, ps, pmv, packet=packet,
                                       dimensions=((len(band.chunks), PMV_BYTES), (P_BYTES, 1))),
                                Frame(mem.arena, map_length, mi + row * MAP_BYTES, packet=packet,
                                      locks=get if not packets else None)))
                tasks.extend((dma.configure(core.tile, D.S2MM, 0, [Frame(core.arena, ps, ci, locks=Locks(ie, iff, 1, 0)),
                                                                   Frame(core.arena, map_length, ci + MAX_CHUNKS * P_BYTES, locks=Locks(other, iff))]),
                              dma.configure(core.tile, D.MM2S, 0, [Frame(core.arena, length, xo, locks=Locks(of, oe))]),
                              dma.configure(mem.tile, D.S2MM, row, [Frame(mem.arena, length, coeff + row * PACK_BYTES, locks=Locks(mf, md))])))
                offset = coeff + row * PACK_BYTES
                for i, (direction, at, dims) in enumerate(drain_runs(slices)):
                    size = prod(n for n, _ in dims)
                    halfword_dims = tuple((n, step // 2) for n, step in dims[:-1]) + ((dims[-1][0] // 2, 1),)
                    drain.append((Frame(mem.arena, size, offset, locks=Locks(md, mf) if i == 0 else None),
                                  Frame((f, d)[direction], size // 2, at // 2, dimensions=halfword_dims)))
                    offset += size
            tasks.append(dma.configure(mem.tile, D.MM2S, 0, packets))
            transfer.append(drain)
        dma.start(*tasks)
        # Bounded descriptor batches retain the complete local coefficient
        # slab. Only these final F/D bytes cross DDR, not the intermediate P.
        for j in range(0, max(map(len, transfer)), 8):
            sends, receives = [], []
            for c, drain in enumerate(transfer):
                if not (batch := drain[j:j + 8]):
                    continue
                read, write = zip(*batch, strict=True)
                sends.append(dma.configure(array.memory[c].tile, D.MM2S, 1, read))
                receives.append(dma.configure(array.shims[c], D.S2MM, 0, write, issue_token=True))
            dma.start(*sends, *receives)
            dma.retire_drained([*sends, *receives], receives)
        complete(tasks)
