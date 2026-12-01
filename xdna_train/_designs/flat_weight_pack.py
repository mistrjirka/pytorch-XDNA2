"""Aligned reads of flat BF16 P for the existing BFP16 record quantizer.

A source tap can start at an odd BF16 element. Read aligned envelopes instead
of losing that halfword in shim address lowering. The core selects the values.
"""
from dataclasses import dataclass

from stage_storage import require_integer

CHUNK = 1024
STATE_WORDS = 5 * CHUNK
INPUT_WORDS = 5 * CHUNK
HEADER_WORDS = 32  # sixteen int32 fields, followed by BF16 data
OUTPUT_BYTES = 3 * CHUNK * 2
OBJECT_BYTES = 9216


@dataclass(frozen=True)
class WeightObjects:
    blocks: int
    objects_per_block: int
    slots: dict[tuple[int, int], int]

    @property
    def bytes(self):
        return self.blocks * self.objects_per_block * OBJECT_BYTES

    def band_offset(self, band):
        slot = band.slot if isinstance(band,ObjectBand) else self.slots[band.k_group // 8, band.tap]
        record = ((band.n % 128) // 16 * 8 + band.k_group % 8) * 16 + band.n % 16
        return (band.n // 128 * self.objects_per_block + slot) * OBJECT_BYTES + record * 9


@dataclass(frozen=True)
class DensePack:
    """Direct F/D pack geometry from the tiled BF16 Adam P field.

    Addresses use 32-bit shim words. Each core consumes four 1024-value P
    chunks and emits one 4608-byte half via the existing pack_half kernel.
    Neither mode uses per-tile headers, scratch DDR or a scatter mover.
    """
    cin: int
    cout: int
    transpose: bool = False
    bias: bool = False

    def __post_init__(self):
        require_integer(self.cin, 'dense pack input width')
        require_integer(self.cout, 'dense pack output width')
        if type(self.transpose) is not bool or type(self.bias) is not bool or self.transpose and self.bias:
            raise ValueError('invalid dense pack direction/bias')

    @property
    def ci_chunks(self):
        return (self.cin + 127) // 128 * 2

    @property
    def co_chunks(self):
        return (self.cout + 127) // 128 * 2

    @property
    def blocks(self):
        return (self.ci_chunks if self.transpose else self.co_chunks) // 2

    @property
    def chunks(self):
        return self.co_chunks if self.transpose else self.ci_chunks

    @property
    def per_block(self):
        return self.chunks + int(self.bias)

    @property
    def result_bytes(self):
        return self.blocks * self.per_block * OBJECT_BYTES

    def run(self, line, first, half, stripe):
        """Offset and dimensions for the two independently addressed tasks."""
        lines, extent = (self.chunks, self.blocks) if self.transpose else (self.blocks, self.chunks)
        if not 0 <= line < lines or not 0 <= first < extent or half not in (0, 1) or stripe < 1:
            raise ValueError('dense pack run outside coefficient grid')
        block, reduction = (first, line) if self.transpose else (line, first)
        if self.transpose:
            source = ((reduction // 2 * self.ci_chunks + block * 2 + half) * 8 + reduction % 2 * 4)
        else:
            source = (block * self.ci_chunks + reduction) * 8 + half * 4
        word_stride = STATE_WORDS // 2
        source = source * word_stride + CHUNK
        target = ((block * self.per_block + reduction) * OBJECT_BYTES + half * (OBJECT_BYTES // 2)) // 4
        source_stride = stripe * word_stride * (16 if self.transpose else 8)
        target_stride = stripe * OBJECT_BYTES // 4 * (self.per_block if self.transpose else 1)
        # repeat_count in a shim task is eight bits; above this bound the
        # caller starts the next part without restarting pack_half's loop.
        repeats = min(256, (extent - first + stripe - 1) // stripe)
        if max(source_stride, target_stride) >= 1 << 20:
            repeats = 1
        if repeats == 1:
            source_stride = target_stride = 0
        piece = OBJECT_BYTES // 16
        return (source, ((repeats, source_stride), (2, 2 * word_stride), (2, word_stride), (CHUNK // 2, 1))), (
                target, ((repeats, target_stride), (1, 0), (2, piece), (piece, 1)))


def consumer_chunks(channels):
    require_integer(channels, 'consumer channels')
    return 1 if channels<=64 else ((channels+127)//128)*2


def weight_objects(cin, cout, kernel, transpose=False, slot=10, stride2=0, phase_slots=None):
    if not 1 <= kernel <= 4 or slot not in (9,10) or stride2 < 0 or (stride2 and kernel not in (1,3)) or (transpose and kernel==1 and stride2):
        raise ValueError('unsupported window object geometry (at most16 plain taps)')
    n,k=(cin,cout) if transpose else (cout,cin)
    chunks=consumer_chunks(k)
    if kernel==3 and stride2:
        if phase_slots is None:
            raise ValueError('phase objects require the actual consumer tap table')
        slots,used=phase_slots
        if (set(slots)!=set((ch,t) for ch in range(chunks) for t in range(9)) or
                type(used) is not int or used<=0 or any(type(value) is not int or not 0<=value<used for value in slots.values()) or
                len(set(slots.values()))!=len(slots)):
            raise ValueError('phase objects omit or alias source taps')
        objects=used+(13 if transpose else 2)
    else:
        pro=(slot==10) if transpose else (not stride2 or bool(stride2&2))
        taps=kernel*kernel
        # Original B-object order: channel chunk, then spatial tap. The
        # backward object reverses the tap order; its optional prologue is
        # still the first slot. Keep the legacy centre-only dX slot for K1.
        per=(slot if transpose else 10 if kernel==3 else 1+int(pro)) if kernel in (1,3) else taps+int(pro)
        slots={(ch,t):ch*per+(4 if transpose and kernel==1 else taps-1-t if transpose else t)+int(pro)
               for ch in range(chunks) for t in range(taps)}
        objects=chunks*per+(13 if transpose else 4)
    return WeightObjects((n+127)//128,objects,dict(slots))


@dataclass(frozen=True)
class ParameterSlice:
    source: int  # BF16 elements of the member's interleaved S view
    target: int  # BF16 elements of the core input frame
    values: int


@dataclass(frozen=True)
class RecordBand:
    tap: int
    n: int
    k_group: int
    source: int  # bytes of the core output frame
    length: int


@dataclass(frozen=True)
class ObjectBand:
    slot: int
    n: int
    k_group: int
    source: int
    length: int


@dataclass(frozen=True)
class PackTile:
    header: tuple[int, ...]
    inputs: tuple[ParameterSlice, ...]
    records: tuple[RecordBand, ...]

    def control(self):
        import struct
        return struct.pack('<16i',*self.header)


@dataclass(frozen=True)
class GatherTile(PackTile):
    indices: tuple[int, ...]

    def control(self):
        import struct
        return super().control()+struct.pack('<128H',*self.indices)


@dataclass(frozen=True)
class GatheredValues:
    inputs: tuple[ParameterSlice, ...]
    indices: tuple[int, ...]
    data_first: int


def gather_bf16_words(source_words, capacity):
    """Gather explicit physical halfwords through aligned source lines."""
    require_integer(capacity,'source word capacity')
    if not 0<len(source_words)<=256 or len(source_words)%16:
        raise ValueError('a BF16 gather needs16..256 word indices')
    data_first=HEADER_WORDS+len(source_words)
    lines,indices={},[]
    for word in source_words:
        if word is None:
            indices.append(0xffff)
            continue
        if type(word) is not int or not 0<=word<capacity:
            raise ValueError('gather word is outside its source')
        first=word//16*16
        if first+16>capacity:
            raise ValueError('gather line exceeds its source')
        if first not in lines:
            lines[first]=len(lines)
        indices.append(lines[first]*16+word%16)
    if data_first+16*len(lines)>INPUT_WORDS:
        raise ValueError('gathered words exceed the core input frame')
    slices=tuple(ParameterSlice(first,data_first+position*16,16) for first,position in lines.items())
    return GatheredValues(slices,tuple(indices),data_first)


def gather_state_values(source_indices, values, field=0):
    """Map actual P/M/V values to the common physical gather plan."""
    require_integer(values,'state values')
    require_integer(field,'state field',minimum=0)
    if field>2:
        raise ValueError('a state gather requires a P/M/V field')
    words=[]
    for index in source_indices:
        if index is None:
            words.append(None)
            continue
        if type(index) is not int or not 0<=index<values:
            raise ValueError('mapped value is outside the state field')
        chunk,lane=divmod(index,CHUNK)
        words.append(chunk*STATE_WORDS+(2+field)*CHUNK+lane)
    return gather_bf16_words(words,((values+CHUNK-1)//CHUNK)*STATE_WORDS)


def gather_weight_group(source_indices, values, band):
    """One exact exponent group map, before quantization, with no pixel reads."""
    require_integer(values,'parameter values')
    if values>2**31-1 or len(source_indices)!=128 or band.length!=144 or band.source!=0:
        raise ValueError('a mapped pack tile contains16 groups of8 coefficients')
    gathered=gather_state_values(source_indices,values)
    header=(values,0,0,0,0,0,0,0,0,1,0,0,16,8,1,0)
    return GatherTile(header,gathered.inputs,(band,),gathered.indices)


def pointwise_object_tiles(cin, cout, transpose, objects):
    """The existing K1 object slots, expressed as whole BFP exponent groups."""
    n, k = (cin, cout) if transpose else (cout, cin)
    # The legacy flat tiles write a full 8-by-16 tail, but leave the
    # other object slots untouched (including padded consumer chunks).
    padded_k = ((k + 15) // 16) * 16
    for (chunk, tap), slot in objects.slots.items():
        if tap != 0:
            raise ValueError('pointwise object layout has a noncentral coefficient')
        for first_n in range(0, n, 16):
            for first_k in range(0, min(64, padded_k - 64 * chunk), 8):
                def source(row, col):
                    if row >= n or col >= k:
                        return None
                    return col * cin + row if transpose else row * cin + col

                indices = tuple(source(first_n + row, 64 * chunk + first_k + lane)
                                for lane in range(8) for row in range(16))
                yield gather_weight_group(indices, cin * cout, ObjectBand(slot, first_n, first_k // 8, 0, 144))


def parameter_slices(first, values, target, field=0):
    """Split only at real P/M/V field boundaries, retaining alignment."""
    require_integer(field,'state field',minimum=0)
    if field>2:
        raise ValueError('unknown state field')
    while values:
        chunk, lane = divmod(first, CHUNK)
        take = min(values, CHUNK - lane)
        yield ParameterSlice(chunk * STATE_WORDS + (2+field) * CHUNK + lane, target, take)
        first += take
        target += take
        values -= take


def weight_pack_tiles(cin, cout, kernel, transpose=False, *, first=0, count=None):
    """Produce compact BFP16 bands, independent of consumer object-slot order."""
    for name, value in [('input channels', cin), ('output channels', cout), ('kernel', kernel)]:
        require_integer(value, name)
    if type(transpose) is not bool or cin > (4096 if kernel == 1 else 2048) or cout > 2048 or kernel > 64:
        raise ValueError('invalid flat parameter geometry')
    if cin * cout * kernel * kernel > (1 << 31) - 1:
        raise ValueError('flat parameter offsets exceed the core integer contract')
    taps = kernel * kernel
    nstep, kstep = (8, 16) if taps <= 16 else (4, 8)
    nvalues, kvalues = (cin, cout) if transpose else (cout, cin)
    ktiles=(kvalues+kstep-1)//kstep
    taptiles=(taps+15)//16
    total=((nvalues+nstep-1)//nstep)*ktiles*taptiles
    require_integer(first,'first parameter tile',minimum=0)
    if count is None:
        count=total-first
    require_integer(count,'parameter tile count')
    if first>=total or count>total-first:
        raise ValueError('parameter tile window exceeds its geometry')
    for tile in range(first,first+count):
        position,tap_index=divmod(tile,taptiles)
        n_index,k_index=divmod(position,ktiles)
        n,k,tap=n_index*nstep,k_index*kstep,tap_index*16
        co,ci=(k,n) if transpose else (n,k)
        co_tile,ci_tile=(kstep,nstep) if transpose else (nstep,kstep)
        valid_co,valid_ci=min(co_tile,cout-co),min(ci_tile,cin-ci)
        ntaps = min(16, taps - tap)
        span = (valid_ci - 1) * taps + ntaps
        row_words = ((span + 15 + 15) // 16) * 16
        split = HEADER_WORDS + co_tile * row_words > INPUT_WORDS
        if split:
            row_words = 32
            rows = co_tile * ci_tile
        else:
            rows = co_tile
        if HEADER_WORDS + rows * row_words > INPUT_WORDS:
            raise ValueError('flat pack input exceeds the state frame')
        slices = []
        for c in range(valid_co):
            for i in range(valid_ci if split else 1):
                logical = ((co + c) * cin + ci + i) * taps + tap
                first_value = logical // 16 * 16
                values = ntaps if split else span
                length = ((logical - first_value + values + 15) // 16) * 16
                # The aligned tail only reads the member's chunk padding.
                target = HEADER_WORDS + (c * ci_tile + i if split else c) * row_words
                slices.extend(parameter_slices(first_value, length, target))
        records, at = [], 0
        for t in range(tap, tap + ntaps):
            for group in range(kstep // 8):
                length = nstep * 9
                records.append(RecordBand(t, n, k // 8 + group, at, length))
                at += length
        if at > OUTPUT_BYTES:
            raise ValueError('flat pack output exceeds the state frame')
        header = (cin, cout, kernel, int(transpose), co, ci, co_tile, ci_tile,
                  tap, ntaps, row_words, int(split), nstep, kstep, 0, 0)
        yield PackTile(header, tuple(slices), tuple(records))
