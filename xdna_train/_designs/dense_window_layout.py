"""Host-only physical geometry for the one-tap FP32 window mode.

Offsets/counts for X and C are in BF16 elements; B is in 9-byte records.
A and C share the no-halo sample layout with the Linear dW producer/consumer.
"""
from dataclasses import dataclass

from stage_storage import require_integer
from dense_sample_order import at, panel_groups, storage_groups

M = 32
K = 64
N = 128
ROWS, COLS = 4, 8
GROUP = M * ROWS * COLS
RECORDS = K * N // 8
MAX_TASK = 256  # shim queue command, repeat_count + 1
MAX_DIM = 1023
MAX_STRIDE_WORDS = (1 << 20) - 1


@dataclass(frozen=True)
class Pattern:
    offset: int
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    repeats: int = 1


@dataclass(frozen=True)
class DenseWindow:
    batch: int
    chunks: int
    blocks: int
    bias: int = 0

    def __post_init__(self):
        for name in ('batch', 'chunks', 'blocks'):
            require_integer(getattr(self, name), name)
        require_integer(self.bias, 'bias', minimum=0)
        if self.bias > 1:
            raise ValueError('the dense stage has at most one bias chunk')
        if self.groups * self.blocks > (1 << 31) - 1 or self.chunks + self.bias > (1 << 31) - 1:
            raise ValueError('dense core loop exceeds its i32 parameter')

    @property
    def groups(self):
        return (self.batch + GROUP - 1) // GROUP

    @property
    def x_elements(self):
        return storage_groups(self.groups) * self.chunks * GROUP * K

    @property
    def b_records(self):
        return self.blocks * (self.chunks + self.bias) * RECORDS

    @property
    def c_elements(self):
        return storage_groups(self.groups) * self.blocks * GROUP * N

    def valid_rows(self, group, column, row):
        n = self.batch - group * GROUP - column * ROWS * M - row * M
        return max(0, min(M, n))

    def x(self, group, column, first, count, blocks=1):
        # A column holds ROWS contiguous windows per input chunk. The
        # counted third axis is K; the outer iteration axis replays the
        # complete reduction for each block without rewriting the shim BD.
        if not 0 <= group < self.groups or not 0 <= column < COLS:
            raise ValueError('dense X is outside its sample groups')
        if not 0 <= first < self.chunks or not 1 <= count <= min(MAX_DIM, self.chunks - first):
            raise ValueError('the X task exceeds a bounded reduction part')
        if not 1 <= blocks <= min(MAX_TASK, self.blocks) or (blocks > 1 and (first or count != self.chunks)):
            raise ValueError('cannot replay an incomplete reduction per block')
        offset = at(self.groups,self.chunks,group,column*ROWS*M,first)
        return Pattern(offset,(blocks,count,ROWS*M,K),(0,panel_groups(self.groups)*GROUP*K,K,1),blocks)

    def b(self, first, count):
        total = self.blocks * (self.chunks + self.bias)
        if not 0 <= first < total or not 1 <= count <= min(MAX_DIM, total - first):
            raise ValueError('the B task exceeds a bounded weight part')
        # Four 2304-byte pieces are each 576 shim words. Records themselves
        # are not word-addressable, but every dimension here is aligned.
        return Pattern(first * RECORDS, (1, count, 4, RECORDS // 4), (0, RECORDS, RECORDS // 4, 1))

    def c(self, group, column, first, count):
        if not 0 <= group < self.groups or not 0 <= column < COLS:
            raise ValueError('dense C is outside its sample groups')
        if not 0 <= first < self.blocks or not 1 <= count <= min(MAX_TASK, self.blocks - first):
            raise ValueError('the C task exceeds a bounded output block part')
        # Memtile drains half-major across the four cores. Each half reaches
        # one chunk64 plane and is contiguous across all of the column's rows.
        start = at(self.groups,2*self.blocks,group,column*ROWS*M,2*first)
        plane = panel_groups(self.groups)*GROUP*K
        return Pattern(start,(count,2,ROWS*M//8,8*K),(2*plane,plane,8*K,1),count)
