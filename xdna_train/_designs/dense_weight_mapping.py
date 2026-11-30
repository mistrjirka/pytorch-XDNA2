"""Host reference for dense coefficient address equivalence, not a runtime mover.

The runtime maps sample columns before a contraction; BF16 state never
moves between layouts. These byte coordinates check the equivalent
coefficient permutation independently of the sample mapping.
"""
from dataclasses import dataclass

from flat_weight_pack import CHUNK, STATE_WORDS
from stage_storage import require_integer


def _ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Order:
    k: int
    o: int
    channels: int
    pixels: int

    def __post_init__(self):
        require_integer(self.k, 'logical K')
        require_integer(self.o, 'logical O')
        require_integer(self.channels, 'fold channels', minimum=0)
        require_integer(self.pixels, 'fold pixels', minimum=0)
        if bool(self.channels) != bool(self.pixels) or self.channels and self.channels * self.pixels != self.k:
            raise ValueError('dense fold changes the logical coefficient count')

    @property
    def pixel_stride(self):
        return _ceil(self.channels, 64) * 64

    @property
    def ci_blocks(self):
        physical = self.pixel_stride * self.pixels if self.channels else self.k
        return _ceil(physical, 128) * 2

    @property
    def chunks(self):
        return _ceil(self.o, 128) * self.ci_blocks * 8

    def logical(self, physical):
        if not self.channels:
            return physical if physical < self.k else None
        pixel, c = divmod(physical, self.pixel_stride)
        return c * self.pixels + pixel if pixel < self.pixels and c < self.channels else None

    def physical(self, logical):
        return logical % self.pixels * self.pixel_stride + logical // self.pixels if self.channels else logical

    @property
    def panel(self):
        from dense_state_order import panel_channels
        return panel_channels(self.pixel_stride)

    def origin(self,tile):
        panel_id,local=divmod(tile,self.panel*self.ci_blocks//16)
        start=panel_id*self.panel
        width=min(self.panel,_ceil(self.o,128)*128-start)
        ci,co=divmod(local,width//16)
        return start+co//2*32,ci*64+co%2*32

    def cell(self, co, ci):
        start=co//self.panel*self.panel
        width=min(self.panel,_ceil(self.o,128)*128-start)
        chunk = start*self.ci_blocks//16+ci//64*(width//16)+(co-start)//32*2+ci//32%2
        lane = ((ci % 32 // 8 * 4 + co % 32 // 8) * 8 + ci % 8) * 8 + co % 8
        return chunk, lane


@dataclass(frozen=True)
class DenseWeightMapping:
    k: int
    o: int
    dense_map_kind: int  # 0 canonical P -> consumer P, 1 private dW -> canonical private G
    state_channels: int = 0
    state_pixels: int = 0
    consumer_channels: int = 0
    consumer_pixels: int = 0

    def __post_init__(self):
        require_integer(self.dense_map_kind, 'dense map kind', minimum=0)
        if self.dense_map_kind not in (0, 1) or self.state == self.consumer:
            raise ValueError('dense remap requires distinct compatible coefficient orders')

    @property
    def state(self):
        return Order(self.k, self.o, self.state_channels, self.state_pixels)

    @property
    def consumer(self):
        return Order(self.k, self.o, self.consumer_channels, self.consumer_pixels)

    @property
    def orders(self):
        return (self.consumer, self.state) if self.dense_map_kind else (self.state, self.consumer)

    @property
    def key(self):
        return (f'dense_map_m{self.dense_map_kind}_i{self.k}_o{self.o}'
                f'_c{self.state_channels}p{self.state_pixels}_c{self.consumer_channels}p{self.consumer_pixels}')

    def span_bytes(self, order):
        return order.chunks * (CHUNK if self.dense_map_kind else STATE_WORDS) * 2

    def spans(self):
        """Yield (zero, source, target, bytes); skipped destination fields are preserved."""
        src, dst = self.orders
        stride, field = (CHUNK, 0) if self.dense_map_kind else (STATE_WORDS, 2 * CHUNK)
        pending = None
        for tile in range(dst.chunks):
            co0,ci0=dst.origin(tile)
            for lane in range(0, CHUNK, 2):
                co = co0 + lane // 64 % 4 * 8 + lane % 8
                ci = ci0 + lane // 256 * 8 + lane // 8 % 8
                logical = dst.logical(ci)
                zero = co >= dst.o or logical is None
                source = 0
                if not zero:
                    chunk, at = src.cell(co, src.physical(logical))
                    source = 2 * (chunk * stride + field + at)
                target = 2 * (tile * stride + field + lane)
                if pending is not None:
                    z, s, t, n = pending
                    if z == zero and t + n == target and (n < CHUNK * 2 if zero else s + n == source):
                        pending = (z, s, t, n + 4)
                        continue
                    yield pending
                pending = (zero, source, target, 4)
        if pending is not None:
            yield pending
