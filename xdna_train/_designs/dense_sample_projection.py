"""Unregistered address contract for projected dense dX egress.

The destination owns complete words. The source half-word address is computed
from a logical NCHW flatten index, never from the destination's physical
column index. This module doesn't emit a DMA task per mapped word: the reader
address method is the reference for an eventual bounded on-core gather, not
an instruction generator. No frozen image imports this module.
"""
from dataclasses import dataclass

from dense_sample_stream import GROUP, LANES, SampleStream, ceil


@dataclass(frozen=True)
class ProjectedEgress:
    # The destination geometry is a compact allocation or a canonical raster.
    # For a raster, the runtime must prove clean halo/margins before publishing.
    plain: SampleStream
    source_channels: int  # folded image channels, or zero for logical order
    source_pixels: int    # folded image pixels, or zero for logical order
    source_lanes: int     # total SampleRows columns, including outer padding

    def __post_init__(self):
        if not self.plain.inverse:
            raise ValueError('projected dX needs an inverse destination')
        c, p = self.source_channels, self.source_pixels
        if (c, p) == (0, 0):
            width = self.logical_columns
        elif min(c, p) > 0 and c * p == self.logical_columns:
            width = ceil(c, LANES) * LANES * p
        else:
            raise ValueError('source projection changes the logical column count')
        if self.source_lanes < width or self.source_lanes % LANES or self.source_extent >= 1 << 62:
            raise ValueError('invalid projected SampleRows extent')

    @property
    def logical_columns(self):
        return self.plain.channels * self.plain.height * self.plain.width

    @property
    def source_extent(self):
        return ceil(self.plain.batch, GROUP) * GROUP * self.source_lanes

    def source_element(self, batch, logical_column):
        if not 0 <= batch < self.plain.batch or not 0 <= logical_column < self.logical_columns:
            raise ValueError('projected coordinate is outside the logical matrix')
        ci = logical_column
        if self.source_pixels:
            channel, pixel = divmod(ci, self.source_pixels)
            ci = pixel * (ceil(self.source_channels, LANES) * LANES) + channel
        group, row = divmod(batch, GROUP)
        chunk, lane = divmod(ci, LANES)
        return ((group * (self.source_lanes // LANES) + chunk) * GROUP + row) * LANES + lane

    def source_word(self, batch, logical_column):
        """Aligned BF16 element offset and the selected half within its word."""
        element = self.source_element(batch, logical_column)
        return element & ~1, element & 1

    def compact_word(self, destination):
        """Map a destination word relative to a dedicated compact allocation.

        Odd-width rows can share a word. Calculate the logical row separately
        for each half. Only the final allocation-owned spare half becomes zero.
        """
        if self.plain.kind or destination % 2 or not 0 <= destination < self.plain.extent:
            raise ValueError('not an aligned compact destination word')
        k = self.logical_columns
        return tuple(self.source_word(*divmod(i, k)) if i < self.plain.batch * k else None
                     for i in (destination, destination + 1))

    def raster_word(self, batch, y, x, channel):
        """Return (destination BF16 offset, aligned sources for two lanes).

        All logical-pixel channel padding is written as zero. Spatial halo,
        plane gaps, extra rows and margins do not have word coordinates here.
        """
        p = self.plain
        channel_slots = ceil(p.channels, p.row_stride) * p.row_stride if p.kind else 0
        if (not p.kind or not 0 <= batch < p.batch or not 0 <= y < p.height or not 0 <= x < p.width or
                channel % 2 or not 0 <= channel < channel_slots):
            raise ValueError('not an aligned logical-pixel raster destination word')
        plane, lane = divmod(channel, p.row_stride)
        target_row = (batch * (p.height + 2) + y) * p.wp + x
        destination = p.base + plane * p.block_stride + target_row * p.row_stride + lane
        pixels = p.height * p.width
        pixel = y * p.width + x
        return destination, tuple(self.source_word(batch, c * pixels + pixel) if c < p.channels else None
                                  for c in (channel, channel + 1))
