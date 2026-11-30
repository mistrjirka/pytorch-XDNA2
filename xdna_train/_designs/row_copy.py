"""Checked physical row patterns and legacy rectangle descriptors."""
from dataclasses import dataclass
from functools import cached_property
from mapped_weight_pack import compact_key
from program_catalogue import IMAGE_ENGINES


@dataclass(frozen=True)
class RowCopy:
    row_copy: str

    def __post_init__(self):
        _ = self.parts

    @cached_property
    def parts(self):
        try:
            sections = self.row_copy.split('x')
            source, target = map(int, sections[0].split(','))
            copies = tuple(tuple(map(int, section.removeprefix('p').split(','))) for section in sections[1:])
        except (ValueError, AttributeError) as error:
            raise ValueError('row copy needs its checked physical rectangles') from error
        if not copies or min(source, target) <= 0 or max(source, target) > 1 << 28:
            raise ValueError('row copy exceeds the bounded argument ABI')
        for section, copy in zip(sections[1:], copies):
            if section.startswith('p'):
                if len(copy) not in (5, 8, 11, 14):
                    raise ValueError('row copy pattern needs one to four axes')
                a, b, *rest = copy
                axes = tuple(zip(rest[::3], rest[1::3], rest[2::3]))
                if min(a,b) < 0 or (a|b)%4 or axes[0][1:] != (4,4):
                    raise ValueError('row copy pattern needs a word-aligned origin and word axis')
                if any(min(n,s,t) <= 0 or (s|t)%4 for n,s,t in axes):
                    raise ValueError('row copy pattern needs positive word strides and extents')
                if (a + 4 + sum((n-1)*s for n,s,t in axes) > source or
                        b + 4 + sum((n-1)*t for n,s,t in axes) > target):
                    raise ValueError('row copy pattern exceeds its physical allocation')
                continue
            if len(copy) != 6:
                raise ValueError('row copy rectangle needs six byte coordinates')
            start, destination, width, count, step, target_step = copy
            if min(start, destination) < 0 or min(width, count) <= 0 or step < width or target_step < width:
                raise ValueError('row copy rectangle is empty or overlapping')
            if any(value % 4 for value in (start, destination, width, step, target_step)):
                raise ValueError('row copy requires word-aligned BF16 spans')
            if start + (count-1)*step + width > source or destination + (count-1)*target_step + width > target:
                raise ValueError('row copy rectangle exceeds its physical allocation')
        return source, target, copies

    def engine_key(self, engine):
        return IMAGE_ENGINES[engine].prefix + 'rowcopy_' + compact_key(self.row_copy)

    @property
    def key(self):
        return self.engine_key('parameter_pack')

    def patterns(self):
        for section, copy in zip(self.row_copy.split('x')[1:], self.parts[2]):
            if section.startswith('p'):
                a,b,*rest = copy
                yield a,b,tuple(zip(rest[::3],rest[1::3],rest[2::3]))
            else:
                a,b,w,n,s,t = copy
                yield a,b,(((w*n//4,4,4),) if s==t==w else ((w//4,4,4),(n,s,t)))


REGION = 1 << 28
CAT_SOURCES = 8  # the signed 32-bit DMA offset addresses eight relocation regions


@dataclass(frozen=True)
class MultiRowCopy:
    row_copy: str

    @cached_property
    def geometry(self):
        # Compact cat: all source bands have the same number of outer rows.
        tag, rows, pitch, start, *widths = self.row_copy.split(',')
        rows, pitch, start, *widths = map(int, (rows, pitch, start, *widths))
        if (tag!='cat' or not 0<len(widths)<=CAT_SOURCES or min(rows,pitch,*widths)<=0 or
                min(start,pitch-start-sum(widths))<0 or any(v%4 for v in (pitch,start,*widths)) or
                rows*pitch>REGION):
            raise ValueError('cat copy requires bounded aligned disjoint byte bands')
        return rows,pitch,start,widths

    def __post_init__(self):
        _ = self.geometry

    @property
    def sizes(self):
        rows,pitch,_,widths=self.geometry
        return (len(widths)-1)*REGION+rows*widths[-1],rows*pitch

    @property
    def key(self):
        return 'copy_rowcopy_'+compact_key(self.row_copy)

    def patterns(self):
        rows,pitch,start,widths=self.geometry
        for i,width in enumerate(widths):
            yield i*REGION,start,((width//4,4,4),(rows,width,pitch))
            start+=width

    def taps(self, capacity, *, patterns=None):
        from copy_engine import MAX_DIM, MAX_ITER, MAX_STEP, paired_taps

        for a, b, axes in self.patterns() if patterns is None else patterns:
            (words, _, _), (rows, ss, ds) = axes
            width = words * 4
            # Disjoint destination bands may visit frame chunks before batch
            # rows. Iterate a full frame over rows instead of emitting a pair
            # for every (row, chunk). Split the frame wrap into two legal axes.
            unit = min(2048, capacity)
            if (width >= capacity and capacity % unit == 0 and
                    unit // 4 <= MAX_DIM and capacity // unit <= MAX_DIM and
                    max(ss, ds) < MAX_STEP):
                frames, tail = divmod(width, capacity)
                for chunk in range(frames):
                    off = chunk * capacity
                    for r in range(0, rows, MAX_ITER):
                        n = min(rows - r, MAX_ITER)
                        wraps = ((capacity // unit, unit), (1, 4), (unit, 1))
                        src = ((n, ss), *wraps) if n > 1 else None
                        dst = ((n, ds), *wraps) if n > 1 else None
                        yield (a + r*ss + off, capacity, src), (b + r*ds + off, capacity, dst), n
                if tail:
                    off = frames * capacity
                    yield from paired_taps(a + off, b + off, ((tail // 4, 4, 4), (rows, ss, ds)), capacity)
            else:
                yield from paired_taps(a, b, axes, capacity)


def parallel_patterns(a, b, axes, columns=8):
    """Split one ordered pattern across shims only on a disjoint target axis."""
    from column_workers import split_range

    def separates(i):
        n,_,step=axes[i]
        extent=4+sum((count-1)*stride for j,(count,_,stride) in enumerate(axes) if j!=i)
        return n>1 and step>=extent

    choices=[i for i in range(len(axes)) if separates(i)]
    if not choices:
        # A singleton is tiny; arbitrary interleaved/overlapping patterns
        # without a separating axis retain their specified transfer order.
        return ((a,b,axes),)
    axis=max(choices,key=lambda i: axes[i][0])
    n,ss,ts=axes[axis]
    return tuple((a+rs.start*ss,b+rs.start*ts,(*axes[:axis],(len(rs),ss,ts),*axes[axis+1:]))
                 for rs in split_range(n,min(n,columns)))


def row_copy_epochs(taps):
    """Up to eight paired BDs (16 shim, 24 odd memtile BDs), or one iteration BD."""
    tile=[]
    for tap in taps:
        repeat=tap[2]
        if repeat!=1:
            if tile:
                yield tuple(tile)
                tile=[]
            yield (tap,)
        else:
            tile.append(tap)
            if len(tile)==8:
                yield tuple(tile)
                tile=[]
    if tile:
        yield tuple(tile)


def emit_row_copy(program, dma, source, target, spec, *, stage='parameter_pack'):
    from itertools import zip_longest
    from copy_engine import paired_taps

    capacity=program.placement.memory.stage(stage).frame('in').frame.frame_bytes

    def waves():
        # A rectangle is a semantic boundary: separate rectangles can overwrite the same target.
        for a,b,axes in spec.patterns():
            shards=parallel_patterns(a,b,axes)
            feeds=(row_copy_epochs(spec.taps(capacity,patterns=(shard,)) if isinstance(spec,MultiRowCopy)
                                   else paired_taps(*shard,capacity)) for shard in shards)
            yield from zip_longest(*feeds)

    emit_copy_waves(program,dma,source,target,waves(),stage=stage)


def emit_copy_waves(program, dma, source, target, waves, *, stage='parameter_pack'):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import DmaFrame, DmaLocks, ResidentDmaWave

    slot=program.placement.memory.stage(stage).frame('in')
    resident=ResidentDmaWave(dma)
    initialized=set()
    for wave in waves:
        specs,terminal=[],[]
        for col,taps in enumerate(wave):
            if not taps:
                continue
            m=program.array.memory[col]
            s=program.array.shims[col]
            if col not in initialized:
                npu_write32(address=lock_value_address(col,1,10),value=1)
                initialized.add(col)
            free,ready=m.locks[10:12]
            reads,writes,fill,drain=[],[],[],[]
            repeat=taps[0][2]-1
            for (sa,n,sd),(da,_,dd),_ in taps:  # <=8 paired descriptors
                reads.append(DmaFrame(source,n,sa,dimensions=sd))
                writes.append(DmaFrame(target,n,da,dimensions=dd))
                fill.append(DmaFrame(m.arena,n,slot.offset,locks=DmaLocks(free,ready)))
                drain.append(DmaFrame(m.arena,n,slot.offset,locks=DmaLocks(ready,free)))
            specs.extend(((m.tile,D.S2MM,5,tuple(fill),repeat,False),
                          (m.tile,D.MM2S,3,tuple(drain),repeat,False),
                          (s,D.MM2S,1,tuple(reads),repeat,False)))
            terminal.append(len(specs))
            specs.append((s,D.S2MM,1,tuple(writes),repeat,True))
        resident.launch(tuple(specs),tuple(terminal))
    resident.finish()
    for col in sorted(initialized):
        npu_write32(address=lock_value_address(col,1,10),value=2*INPUT_PARTS)
