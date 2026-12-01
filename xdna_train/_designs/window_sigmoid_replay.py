"""Count affine narrow-window sigmoid backward pairs without changing worker order."""
from dataclasses import dataclass
from math import prod

from dense_weight_pack import MAX_ITER, MAX_STRIDE
from dma_resources import DmaChannel, DmaDirection

# Max live coefficient objects in a supported pair. The two broadcasts
# read prefixes of the same slab (2+3 objects), not separate DDR layouts.
SIGMOID_B_OBJECTS = 3


@dataclass(frozen=True)
class CountedTransfer:
    port: str
    direction: str
    offset: int
    dimensions: tuple[tuple[int, int], ...]
    advance: int = 0  # BF16 elements per complete pair


@dataclass(frozen=True)
class CountedSigmoid:
    groups: tuple[int, ...]
    columns: tuple[tuple[CountedTransfer, ...], ...]
    coefficient: object
    coefficient_lengths: tuple[int, int]  # BFP records, in stream order

    def batches(self):
        for start in range(0, len(self.groups), MAX_ITER):
            end = min(start + MAX_ITER, len(self.groups))
            yield start, end-start, self.groups[end-1]


def plan_counted_sigmoid(schedule, *, columns, rows, object_records):
    """Return a schedule only when every pair is an affine translation.

    Preserve the old row and operand order explicitly. The existing per-row
    iteration of saved and C becomes a short descriptor chain; its liberated
    iteration dimension now advances through whole two-group worker visits.
    """
    pairs, pending = [], {}
    for op in schedule.ops:
        if op.kind == 'group':
            pending[op.group] = []
        elif op.kind == 'finish':
            pairs.append((op.group, pending.pop(op.group)))
        elif (op.kind == 'fill' and not op.wait) or (op.kind == 'drain' and op.wait):
            pending[op.group].append(op)
        else:
            return None
    if not pairs or pending:
        return None

    def partition(ops):
        result = [[] for _ in range(columns)]
        coefficient = []
        for op in ops:
            role, col = op.fifo
            if role == 'B' and col == 0 and op.chain is None:
                coefficient.append(op)
                continue
            if role == 'A' and op._rt_data == 'x' and op.chain is not None and op.chain.parts is None:
                if len(op.chain.taps) != rows or any(t.sizes[0] != 1 for t in op.chain.taps):
                    return None
                accesses = [(t, 0) for t in op.chain.taps]
            elif op.chain is None and op.tap.sizes[0] == rows and (
                    (role, op._rt_data) in (('A', 'xe'), ('C', 'c'))):
                accesses = [(op.tap, row*op.tap.strides[0]) for row in range(rows)]
            else:
                return None
            for tap, shift in accesses:
                dims = tuple((int(n), int(s)) for n,s in zip(tap.sizes[1:],tap.strides[1:],strict=True))
                if len(dims) != 3 or dims[-1][1] != 1 or dims[-1][0]%2 or any(not 0 < n < 1024 or
                        not 0 < s <= 2*MAX_STRIDE for n,s in dims) or (tap.offset+shift)%2:
                    return None
                result[col].append(CountedTransfer(op._rt_data, op.kind, int(tap.offset+shift), dims))
        if len(coefficient) != 2 or coefficient[0].tap.offset != coefficient[1].tap.offset:
            return None
        b = tuple(int(prod(op.tap.sizes)) for op in coefficient)
        if (b != ((SIGMOID_B_OBJECTS-1)*object_records, SIGMOID_B_OBJECTS*object_records)
                or any(tuple(op.tap.sizes) != (1, 1, 1, n) or op.tap.strides[-1] != 1
                       for op, n in zip(coefficient, b, strict=True))):
            return None
        bank = len(DmaChannel(0,0,DmaDirection.MM2S,0).descriptor_bank)
        if any(len(ops) > bank or tuple(x.port for x in ops) != ('x',)*(2*rows)+('xe',)*rows+('c',)*rows
               for ops in result):
            return None
        return result, coefficient[1], b

    first = partition(pairs[0][1])
    if first is None:
        return None
    initial, preload, lengths = first
    cohort = initial
    for i, (_, ops) in enumerate(pairs[1:], 1):
        actual = partition(ops)
        if actual is None or actual[1].tap.offset != preload.tap.offset or actual[2] != lengths:
            return None
        columns_out = []
        for expected, column in zip(cohort, actual[0], strict=True):
            values = []
            for old, new in zip(expected,column,strict=True):
                step = new.offset-old.offset if i == 1 else old.advance
                if (old.port,old.direction,old.dimensions) != (new.port,new.direction,new.dimensions) or not (
                        0 < step <= 2*MAX_STRIDE and step%2 == 0 and new.offset == old.offset+i*step):
                    return None
                values.append(CountedTransfer(old.port,old.direction,old.offset,old.dimensions,step))
            columns_out.append(tuple(values))
        cohort = columns_out
    return CountedSigmoid(tuple(g for g,_ in pairs),tuple(tuple(col) for col in cohort),preload,lengths)
